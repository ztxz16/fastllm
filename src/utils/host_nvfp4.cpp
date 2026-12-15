#include "utils/host_nvfp4.h"
#include "gguf.h"
#include "devices/cpu/cpudevice.h"
#include "devices/cpu/computeutils.h"
#include "utils.h"
#if defined(__AVX2__) && (defined(_MSC_VER) || (defined(__F16C__) && defined(__FMA__)))
#include <immintrin.h>
#if defined(__AVX512F__)
#include "ggml-iq-native.h"
#endif
#ifndef _MSC_VER
#include <cpuid.h>
#endif
#define FASTLLM_HOST_NVFP4_AVX2 1
#endif
#include <algorithm>
#include <atomic>
#include <chrono>
#include <type_traits>
#include <cmath>
#include <cstring>
#include <memory>
#include <vector>
#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#if defined(_MSC_VER)
#include <dxgi1_4.h>
#endif
#elif defined(__linux__)
#include <unistd.h>
#endif

namespace fastllm {
bool HostExpertPinHeadroom() {
#if defined(_WIN32)
    MEMORYSTATUSEX m{};
    m.dwLength = sizeof(m);
    if (!GlobalMemoryStatusEx(&m)) return false;
    const uint64_t floor = std::min<uint64_t>(3584ULL << 20, m.ullTotalPhys / 8);
    return m.ullAvailPhys > floor;
#elif defined(__linux__)
    const long available = sysconf(_SC_AVPHYS_PAGES), page = sysconf(_SC_PAGESIZE);
    return available > 0 && page > 0 && uint64_t(available) * page > (1ULL << 30);
#else
    return false;
#endif
}

size_t HostExpertPinBudget(const char *luid, unsigned nodeMask, size_t &pageSize) {
    pageSize = 0;
    if (!HostExpertPinHeadroom()) return 0;
#if defined(_WIN32)
    SYSTEM_INFO sys{};
    GetSystemInfo(&sys);
    pageSize = sys.dwPageSize;
    MEMORYSTATUSEX m{};
    m.dwLength = sizeof(m);
    if (!GlobalMemoryStatusEx(&m)) return 0;
    uint64_t limit = m.ullTotalPhys / 3;
#if defined(_MSC_VER)
    // DXGI reports the calling process's non-local memory budget. Match
    // the actual CUDA adapter on hybrid graphics laptops.
    HMODULE dxgi = LoadLibraryExW(L"dxgi.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
    if (!dxgi) return 0;
    auto create = reinterpret_cast<decltype(&CreateDXGIFactory1)>(GetProcAddress(dxgi, "CreateDXGIFactory1"));
    IDXGIFactory1 *factory = nullptr;
    if (create && luid && nodeMask && SUCCEEDED(create(IID_PPV_ARGS(&factory)))) {
        IDXGIAdapter1 *adapter = nullptr;
        for (UINT i = 0; factory->EnumAdapters1(i, &adapter) == S_OK; ++i) {
            DXGI_ADAPTER_DESC1 desc{};
            IDXGIAdapter3 *budget = nullptr;
            if (SUCCEEDED(adapter->GetDesc1(&desc)) && !std::memcmp(&desc.AdapterLuid, luid, 8) &&
                SUCCEEDED(adapter->QueryInterface(IID_PPV_ARGS(&budget)))) {
                for (UINT node = 0; node < 32; ++node) {
                    if (!(nodeMask & (1u << node))) continue;
                    DXGI_QUERY_VIDEO_MEMORY_INFO info{};
                    if (FAILED(budget->QueryVideoMemoryInfo(node, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, &info)) ||
                        !info.Budget) continue;
                    const uint64_t reserve = std::max<uint64_t>(1ULL << 30, info.Budget / 20);
                    const uint64_t free = info.Budget - std::min(info.Budget, info.CurrentUsage);
                    limit = std::min<uint64_t>(limit, free > reserve ? free - reserve : 0);
                }
                budget->Release();
            }
            adapter->Release();
        }
        factory->Release();
    }
    FreeLibrary(dxgi);
#endif
    return size_t(limit);
#elif defined(__linux__)
    const long page = sysconf(_SC_PAGESIZE), available = sysconf(_SC_AVPHYS_PAGES);
    if (page <= 0 || available <= 0) return 0;
    pageSize = size_t(page);
    return size_t(available) / 2 * pageSize;
#else
    return 0;
#endif
}

bool HostNVFP4DecodeSupported(DataType activation) {
#ifdef FASTLLM_HOST_NVFP4_AVX2
    extern CPUInstructInfo cpuInstructInfo;
    static const bool fmaAndF16c = [] {
        constexpr unsigned required = (1u << 12) | (1u << 29);
#ifdef _MSC_VER
        int regs[4];
        __cpuid(regs, 1);
        return (regs[2] & required) == required;
#else
        unsigned a, b, c, d;
        return __get_cpuid(1, &a, &b, &c, &d) && (c & required) == required;
#endif
    }();
    return cpuInstructInfo.hasAVX2 && fmaAndF16c && (activation == FLOAT16 || activation == FLOAT32);
#else
    return false;
#endif
}

#ifdef FASTLLM_HOST_NVFP4_AVX2
static inline __m128i CompactNVFP4HalfBytes() {
    // Every E2M1 number has a zero low byte when represented as IEEE half.
    return _mm_setr_epi8(0,56,60,62,64,66,68,70,-128,-72,-68,-66,-64,-62,-60,-58);
}

static inline __m256 CompactNVFP4Dot16(const float *x, __m128i lo, __m128i hi) {
    return _mm256_fmadd_ps(_mm256_loadu_ps(x + 8), _mm256_cvtph_ps(hi),
                           _mm256_mul_ps(_mm256_loadu_ps(x), _mm256_cvtph_ps(lo)));
}

static inline __m256 CompactNVFP4Block(const float *x, const uint8_t *packed) {
    const __m128i bytes = _mm_loadl_epi64(reinterpret_cast<const __m128i *>(packed));
    const __m128i codes = _mm_unpacklo_epi8(bytes, _mm_srli_epi16(bytes, 4));
    const __m128i values = _mm_shuffle_epi8(CompactNVFP4HalfBytes(), _mm_and_si128(codes, _mm_set1_epi8(15)));
    const __m128i zero = _mm_setzero_si128();
    return CompactNVFP4Dot16(x, _mm_unpacklo_epi8(zero, values), _mm_unpackhi_epi8(zero, values));
}

// AVX2 unpacks each 128-bit lane separately. The low unpack produces
// blocks 0 and 2, the high unpack blocks 1 and 3. Accumulate in order.
static inline __m256 CompactNVFP4Four(const float *x, const uint8_t *packed,
                                      const uint8_t *scales, const float *table, __m256 sum) {
    const __m256i lut = _mm256_broadcastsi128_si256(CompactNVFP4HalfBytes());
    const __m256i bytes = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(packed));
    const __m256i high = _mm256_srli_epi16(bytes, 4);
    const __m256i mask = _mm256_set1_epi8(15);
    const __m256i even = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_unpacklo_epi8(bytes, high), mask));
    const __m256i odd = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_unpackhi_epi8(bytes, high), mask));
    const __m256i zero = _mm256_setzero_si256();
    const __m256i a = _mm256_unpacklo_epi8(zero, even), b = _mm256_unpackhi_epi8(zero, even);
    const __m256i c = _mm256_unpacklo_epi8(zero, odd), d = _mm256_unpackhi_epi8(zero, odd);
    auto add = [&](int block, __m128i lo, __m128i hi) {
        sum = _mm256_fmadd_ps(CompactNVFP4Dot16(x + block * 16, lo, hi),
                              _mm256_set1_ps(table[scales[block]]), sum);
    };
    add(0, _mm256_castsi256_si128(a), _mm256_castsi256_si128(b));
    add(1, _mm256_castsi256_si128(c), _mm256_castsi256_si128(d));
    add(2, _mm256_extracti128_si256(a, 1), _mm256_extracti128_si256(b, 1));
    add(3, _mm256_extracti128_si256(c, 1), _mm256_extracti128_si256(d, 1));
    return sum;
}

static inline float ReduceNVFP4Row(__m256 sum) {
    __m128 v = _mm_add_ps(_mm256_castps256_ps128(sum), _mm256_extractf128_ps(sum, 1));
    v = _mm_add_ps(v, _mm_movehl_ps(v, v));
    return _mm_cvtss_f32(_mm_add_ss(v, _mm_shuffle_ps(v, v, 1)));
}

// Keep independent row accumulators so the CPU can issue the next FMA
// while the previous one completes. The order within each row is fixed.
template<int Columns, bool Gate>
static void CompactNVFP4Rows(const Data &w, const float *input, float *output,
                             int first, int last, DataType activation, const uint8_t *payload) {
    static constexpr FP8E4M3ToFP32Manager e4m3;
    const int rows = w.dims[0], cols = Columns ? Columns : w.dims[1];
    const auto *scales = payload + size_t(rows) * (cols / 2);
    auto roundActivation = [activation](float f) {
        if (activation == FLOAT32) return f;
        return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtps_ph(_mm_set_ss(f), _MM_FROUND_TO_NEAREST_INT)));
    };
    const float g0 = w.scales[0], g1 = w.scales[Gate ? 1 : 0];
    // One scale per 16 weights, but only 256 possible E4M3 bytes. Fold
    // the global scale once per row task. Keep gate and up independent.
    // The product rounds to FP32 before broadcast, as in the scalar path.
    alignas(32) float table[Gate ? 2 : 1][256];
    if constexpr (Columns != 0) {
        for (int j = 0; j < 256; j += 8) {
            const __m256 v = _mm256_loadu_ps(e4m3.dict + j);
            _mm256_store_ps(table[0] + j, _mm256_mul_ps(v, _mm256_set1_ps(g0)));
            if constexpr (Gate)
                _mm256_store_ps(table[1] + j, _mm256_mul_ps(v, _mm256_set1_ps(g1)));
        }
    }
    auto scale0 = [&](uint8_t code) {
        if constexpr (Columns != 0) return table[0][code];
        else return e4m3.dict[code] * g0;
    };
    auto scale1 = [&](uint8_t code) {
        if constexpr (Columns != 0) return table[Gate ? 1 : 0][code];
        else return e4m3.dict[code] * g1;
    };
    int i = first;
    for (; i + (Gate ? 0 : 1) < last; i += Gate ? 1 : 2) {
        const int j = Gate ? i + rows / 2 : i + 1;
        const auto *p0 = payload + size_t(i) * (cols / 2), *p1 = payload + size_t(j) * (cols / 2);
        const auto *s0 = scales + size_t(i) * (cols / 16), *s1 = scales + size_t(j) * (cols / 16);
        if constexpr (!Gate && Columns == 512) {
            // Each Down pair consumes 512 packed bytes and 64 scale bytes.
            // Fetch six pairs ahead within the current worker's row range.
            constexpr int ahead = 12;
            if (last - i > ahead + 1) {
                _mm_prefetch(reinterpret_cast<const char *>(s0 + ahead * (Columns / 16)), _MM_HINT_T0);
                for (int k = 0; k < Columns / 2; k += 64) {
                    _mm_prefetch(reinterpret_cast<const char *>(p0 + ahead * (Columns / 2) + k), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char *>(p1 + ahead * (Columns / 2) + k), _MM_HINT_T0);
                }
            }
        }
        __m256 lo = _mm256_setzero_ps(), hi = _mm256_setzero_ps();
        if constexpr (Columns != 0 && Columns % 64 == 0) {
            for (int b = 0; b < cols / 16; b += 4) {
                if constexpr (Gate && Columns == 2048) {
                    // Spread hints across the dot product instead of issuing a
                    // full row at once. Stay inside this task's two row ranges.
                    const int lead = i + 1 < last ? 768 : 0;
                    _mm_prefetch(reinterpret_cast<const char *>(p0 + lead + b * 8), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char *>(p1 + lead + b * 8), _MM_HINT_T0);
                }
                const auto *x = input + b * 16;
                lo = CompactNVFP4Four(x, p0 + b * 8, s0 + b, table[0], lo);
#ifdef _MSC_VER
                // Keep MSVC from holding two rows' activation loads in
                // registers at once and spilling the FP32 accumulators.
                std::atomic_signal_fence(std::memory_order_acq_rel);
#endif
                hi = CompactNVFP4Four(x, p1 + b * 8, s1 + b, table[Gate ? 1 : 0], hi);
            }
        } else {
            for (int b = 0; b < cols / 16; ++b) {
                const auto *x = input + b * 16;
                lo = _mm256_fmadd_ps(CompactNVFP4Block(x, p0 + b * 8), _mm256_set1_ps(scale0(s0[b])), lo);
                hi = _mm256_fmadd_ps(CompactNVFP4Block(x, p1 + b * 8), _mm256_set1_ps(scale1(s1[b])), hi);
            }
        }
        const float a = roundActivation(ReduceNVFP4Row(lo)), b = roundActivation(ReduceNVFP4Row(hi));
        if constexpr (Gate) output[i] = roundActivation((a / (1.f + std::exp(-a))) * b);
        else {
            output[i] = a;
            output[j] = b;
        }
    }
    if (!Gate && i < last) {
        const auto *p = payload + size_t(i) * (cols / 2);
        const auto *s = scales + size_t(i) * (cols / 16);
        __m256 sum = _mm256_setzero_ps();
        for (int b = 0; b < cols / 16; ++b)
            sum = _mm256_fmadd_ps(CompactNVFP4Block(input + b * 16, p + b * 8),
                                  _mm256_set1_ps(scale0(s[b])), sum);
        output[i] = roundActivation(ReduceNVFP4Row(sum));
    }
}
#endif

void HostNVFP4DecodeRows(const Data &w, const float *input, float *output,
                         int first, int last, bool gate, DataType activation, const uint8_t *payload) {
#ifdef FASTLLM_HOST_NVFP4_AVX2
    if (!payload) payload = w.cpuData;
    if (first >= last) return;
    if (gate) {
        if (w.dims[1] == 2048) return CompactNVFP4Rows<2048, true>(w, input, output, first, last, activation, payload);
        return CompactNVFP4Rows<0, true>(w, input, output, first, last, activation, payload);
    }
    if (w.dims[1] == 512) return CompactNVFP4Rows<512, false>(w, input, output, first, last, activation, payload);
    return CompactNVFP4Rows<0, false>(w, input, output, first, last, activation, payload);
#else
    throw std::runtime_error("Compact host NVFP4 decode requires AVX2, F16C and FMA");
#endif
}

// Compact exchange homes keep the checkpoint row order. Decode each weight
// vector once for all the tokens sharing it, retaining FP32 accumulation.
template<int N>
static void CanonicalRowDots(const float *weight, const float *input, int cols, float *out, int stride) {
    int c = 0;
    float values[N]{};
#if defined(__AVX512F__)
    __m512 sum[N];
    for (auto &v : sum) v = _mm512_setzero_ps();
    for (; c + 16 <= cols; c += 16) {
        const auto w = _mm512_loadu_ps(weight + c);
        for (int i = 0; i < N; ++i) sum[i] = _mm512_fmadd_ps(w, _mm512_loadu_ps(input + size_t(i)*cols + c), sum[i]);
    }
    for (int i = 0; i < N; ++i) values[i] = _mm512_reduce_add_ps(sum[i]);
#elif defined(FASTLLM_HOST_NVFP4_AVX2)
    __m256 sum[N];
    for (auto &v : sum) v = _mm256_setzero_ps();
    for (; c + 8 <= cols; c += 8) {
        const auto w = _mm256_loadu_ps(weight + c);
        for (int i = 0; i < N; ++i) sum[i] = _mm256_fmadd_ps(w, _mm256_loadu_ps(input + size_t(i)*cols + c), sum[i]);
    }
    for (int i = 0; i < N; ++i) {
        float lanes[8]; _mm256_storeu_ps(lanes, sum[i]);
        for (float v : lanes) values[i] += v;
    }
#endif
    for (; c < cols; ++c) for (int i = 0; i < N; ++i) values[i] += weight[c] * input[size_t(i)*cols + c];
    for (int i = 0; i < N; ++i) out[size_t(i)*stride] = values[i];
}

#if defined(__AVX512F__) && defined(FASTLLM_HOST_NVFP4_AVX2)
// E4M3's seven magnitude bits occupy consecutive FP16 exponent/mantissa
// positions. The exponent bias difference is exactly eight, including subnormals.
static inline __m512 ExpandFp8Block(const uint8_t *weight) {
    const auto q = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i *>(weight)));
    // Sign extension copies the sign to bit 8. Shift it to bit 15,
    // then clear the original sign in bit 14.
    const auto h = _mm256_andnot_si256(_mm256_set1_epi16(0x4000), _mm256_slli_epi16(q, 7));
    return _mm512_mul_ps(_mm512_cvtph_ps(h), _mm512_set1_ps(256.f));
}

template<int N, bool FullBlocks = false>
static void CanonicalFp8Dots(const uint8_t *weight, const float *scales, int block, const float *input,
                             int cols, float *out, int stride) {
    __m512 sum[N];
    for (auto &v : sum) v = _mm512_setzero_ps();
    for (int first = 0; first < cols; first += block) {
        __m512 part[N];
        for (auto &v : part) v = _mm512_setzero_ps();
        const int end = FullBlocks ? first + block : std::min(first+block, cols);
        for (int c = first; c < end; c += 16) {
            const auto w = ExpandFp8Block(weight + c);
            for (int i = 0; i < N; ++i)
                part[i] = _mm512_fmadd_ps(w, _mm512_loadu_ps(input + size_t(i)*cols+c), part[i]);
        }
        const auto scale = _mm512_set1_ps(scales[first/block]);
        for (int i = 0; i < N; ++i) sum[i] = _mm512_fmadd_ps(part[i], scale, sum[i]);
    }
    for (int i = 0; i < N; ++i) out[size_t(i)*stride] = _mm512_reduce_add_ps(sum[i]);
}

// Share each register-decoded K block across the routed activation rows.
// Keep the single-row FP32 reduction order and the original activations.
template<int N, class Block>
static void KQuantProjection(const Block *weights, const float *input, int cols,
                             int first, int last, float *output) {
    constexpr bool iq3xxs = std::is_same_v<Block, block_iq3_xxs>;
    constexpr bool iq = iq3xxs || std::is_same_v<Block, block_iq3_s> || std::is_same_v<Block, block_iq4_xs>;
    const int blocks = cols / QK_K;
    for (int row = first; row < last; ++row) {
        __m512 sum[N];
        for (auto &s : sum) s = _mm512_setzero_ps();
        for (int b = 0; b < blocks; ++b) {
            const Block &w = weights[size_t(row)*blocks+b];
            const float d = half_to_float(w.d);
            for (int sub = 0; sub < 8; ++sub) {
                float scale[2], offset = 0;
                __m256i decoded;
                uint32_t signs = 0;
                if constexpr (iq) {
                    scale[0] = scale[1] = d * iq_native::scale(w, sub) * iq_native::block_scale<Block>();
                    if constexpr (iq3xxs) {
                        // Gather eight codewords directly and apply their signs
                        // after widening, leaving more registers for the row tile.
                        const auto ids = _mm_loadl_epi64(reinterpret_cast<const __m128i *>(w.qs + 8 * sub));
                        decoded = _mm256_i32gather_epi32(reinterpret_cast<const int *>(iq3xxs_grid),
                                                       _mm256_cvtepu8_epi32(ids), 4);
                        const uint32_t meta = iq_native::iq3_xxs_metadata(w, sub);
                        for (int i = 0; i < 4; ++i)
                            signs |= uint32_t(ksigns_iq2xs[(meta >> (7 * i)) & 127]) << (8 * i);
                    } else {
                        decoded = iq_native::unpack(w, sub);
                    }
                } else if constexpr (std::is_same_v<Block, block_q6_K>) {
                    scale[0] = d*w.scales[sub*2];
                    scale[1] = d*w.scales[sub*2+1];
                } else {
                    const auto *s = w.scales;
                    const int factor = sub < 4 ? s[sub]&63 : (s[sub+4]&15) | ((s[sub-4]>>6)<<4);
                    const int minimum = sub < 4 ? s[sub+4]&63 : (s[sub+4]>>4) | ((s[sub]>>6)<<4);
                    scale[0] = scale[1] = d*factor;
                    offset = half_to_float(w.dmin)*minimum;
                }
                for (int half = 0; half < 2; ++half) {
                    const int pos = 16*half;
                    __m128i codes;
                    if constexpr (iq) {
                        codes = half ? _mm256_extracti128_si256(decoded, 1) : _mm256_castsi256_si128(decoded);
                    } else if constexpr (std::is_same_v<Block, block_q6_K>) {
                        auto lo = _mm_loadu_si128(reinterpret_cast<const __m128i *>(w.ql + (sub/4)*64 + (sub&1)*32 + pos));
                        auto hi = _mm_loadu_si128(reinterpret_cast<const __m128i *>(w.qh + (sub/4)*32 + pos));
                        lo = _mm_and_si128(_mm_srli_epi16(lo, (sub&2)*2), _mm_set1_epi8(15));
                        hi = _mm_and_si128(_mm_srli_epi16(hi, (sub&3)*2), _mm_set1_epi8(3));
                        codes = _mm_sub_epi8(_mm_or_si128(lo, _mm_slli_epi16(hi,4)), _mm_set1_epi8(32));
                    } else {
                        codes = _mm_loadu_si128(reinterpret_cast<const __m128i *>(w.qs + (sub/2)*32 + pos));
                        codes = _mm_and_si128(_mm_srli_epi16(codes, (sub&1)*4), _mm_set1_epi8(15));
                        if constexpr (std::is_same_v<Block, block_q5_K>) {
                            const auto hi = _mm_loadu_si128(reinterpret_cast<const __m128i *>(w.qh + pos));
                            const auto set = _mm_and_si128(_mm_srli_epi16(hi, sub), _mm_set1_epi8(1));
                            codes = _mm_or_si128(codes, _mm_slli_epi16(set,4));
                        }
                    }
                    auto q = _mm512_cvtepi8_epi32(codes);
                    if constexpr (iq3xxs)
                        q = _mm512_mask_sub_epi32(q, __mmask16(signs >> pos), _mm512_setzero_si512(), q);
                    auto v = _mm512_mul_ps(_mm512_cvtepi32_ps(q), _mm512_set1_ps(scale[half]));
                    if constexpr (!iq && !std::is_same_v<Block, block_q6_K>) v = _mm512_sub_ps(v, _mm512_set1_ps(offset));
                    const float *x = input + b*QK_K + sub*32 + pos;
                    for (int i = 0; i < N; ++i)
                        sum[i] = _mm512_fmadd_ps(v, _mm512_loadu_ps(x + size_t(i)*cols), sum[i]);
                }
            }
        }
        for (int i = 0; i < N; ++i)
            output[size_t(i)*(last-first) + row-first] = _mm512_reduce_add_ps(sum[i]);
    }
}
#endif

// Apply a row kernel to all routed tokens, sharing each weight vector across its tile.
template<class F>
static void ForProjectionRows(int count, F dot) {
    int i = 0;
    auto tile = [&](auto n) {
        dot(i, n);
        i += decltype(n)::value;
    };
    while (i + 8 <= count) tile(std::integral_constant<int, 8>{});
    if (i + 4 <= count) tile(std::integral_constant<int, 4>{});
    if (i + 2 <= count) tile(std::integral_constant<int, 2>{});
    if (i < count) tile(std::integral_constant<int, 1>{});
}

#ifdef FASTLLM_HOST_NVFP4_AVX2
#ifndef __AVX512F__
// The seven magnitude bits of E4M3 form a half at 1/256 of the value.
// Decode in registers and apply the scale before the FMA, just as in the
// scalar unpack + CanonicalRowDots path. The payload stays in checkpoint order.
static float ExchangeFp8Dot128(const uint8_t *q, const float *scales, const float *x, int cols) {
    __m256 sum = _mm256_setzero_ps();
    for (int c = 0; c < cols; c += 128) {
        const __m256 scale = _mm256_set1_ps(scales[c / 128] * 256.f);
        for (int k = c; k < c + 128; k += 16) {
            const auto bytes = _mm_loadu_si128(reinterpret_cast<const __m128i *>(q + k));
            const auto h = _mm256_andnot_si256(_mm256_set1_epi16(0x4000),
                _mm256_slli_epi16(_mm256_cvtepi8_epi16(bytes), 7));
            const auto lo = _mm256_cvtph_ps(_mm256_castsi256_si128(h));
            const auto hi = _mm256_cvtph_ps(_mm256_extracti128_si256(h, 1));
            sum = _mm256_fmadd_ps(_mm256_mul_ps(lo, scale), _mm256_loadu_ps(x + k), sum);
            sum = _mm256_fmadd_ps(_mm256_mul_ps(hi, scale), _mm256_loadu_ps(x + k + 8), sum);
        }
    }
    float lanes[8], result = 0;
    _mm256_storeu_ps(lanes, sum);
    for (float v : lanes) result += v;
    return result;
}
#endif

// The exchange stores ordinary Q8_0 blocks. Keep the same FMA and lane
// reduction order as CanonicalRowDots without materializing a float row.
template<int N>
static void Q8ExchangeDots(const block_q8_0 *weight, const float *input, int cols, float *out, int stride) {
#ifdef __AVX512F__
    __m512 sum[N]{};
#else
    __m256 sum[N]{};
#endif
    for (int c = 0; c < cols; c += QK8_0, ++weight) {
        const float scale = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(weight->d)));
#ifdef __AVX512F__
        for (int j = 0; j < QK8_0; j += 16) {
            const auto q = _mm_loadu_si128(reinterpret_cast<const __m128i *>(weight->qs + j));
            const auto v = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q)), _mm512_set1_ps(scale));
            for (int i = 0; i < N; ++i)
                sum[i] = _mm512_fmadd_ps(v, _mm512_loadu_ps(input + size_t(i)*cols + c + j), sum[i]);
        }
#else
        for (int j = 0; j < QK8_0; j += 8) {
            const auto q = _mm_loadl_epi64(reinterpret_cast<const __m128i *>(weight->qs + j));
            const auto v = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q)), _mm256_set1_ps(scale));
            for (int i = 0; i < N; ++i)
                sum[i] = _mm256_fmadd_ps(v, _mm256_loadu_ps(input + size_t(i)*cols + c + j), sum[i]);
        }
#endif
    }
    for (int i = 0; i < N; ++i) {
#ifdef __AVX512F__
        out[size_t(i)*stride] = _mm512_reduce_add_ps(sum[i]);
#else
        float lanes[8], value = 0;
        _mm256_storeu_ps(lanes, sum[i]);
        for (float v : lanes) value += v;
        out[size_t(i)*stride] = value;
#endif
    }
}
#endif

static void CanonicalProjection(const Data &w, const uint8_t *payload, const float *input,
                                int count, int first, int last, float *out) {
    const int cols = w.dims[1], stride = last - first;
    if (w.dataType == FLOAT16) {
        MultiThreadLinearFloat32Float16Op(const_cast<float *>(input),
            reinterpret_cast<uint16_t *>(const_cast<uint8_t *>(payload)) + size_t(first)*cols,
            nullptr, out, count, cols, stride, 0, stride).Run();
        return;
    }
#ifdef FASTLLM_HOST_NVFP4_AVX2
#ifndef __AVX512F__
    if (w.dataType == FP8_E4M3 && count == 1 && cols % 128 == 0 && w.blockM == 128 && w.blockK > 0) {
        for (int row = first; row < last; ++row)
            out[row - first] = ExchangeFp8Dot128(payload + size_t(row) * cols,
                w.scales.data() + size_t(row / w.blockK) * (cols / 128), input, cols);
        return;
    }
#endif
    if (w.dataType == DATA_GGUF_FORMAT && w.ggmlType == GGML_TYPE_Q8_0 && cols % QK8_0 == 0) {
        const auto *blocks = reinterpret_cast<const block_q8_0 *>(payload);
        ForProjectionRows(count, [&](int i, auto n) {
            for (int row = first; row < last; ++row)
                Q8ExchangeDots<decltype(n)::value>(blocks + size_t(row)*(cols/QK8_0),
                    input + size_t(i)*cols, cols, out + size_t(i)*stride + row-first, stride);
        });
        return;
    }
#endif
#if defined(__AVX512F__) && defined(FASTLLM_HOST_NVFP4_AVX2)
    if (w.dataType == FP8_E4M3 && cols % 16 == 0 && w.blockM > 0 && w.blockM % 16 == 0) {
        const int blocks = (cols + w.blockM - 1) / w.blockM;
        const bool full = count == 1 && w.blockM == 128 && cols % 128 == 0;
        for (int row = first; row < last; ++row) {
            const auto *q = payload + size_t(row) * cols;
            const auto *scales = w.scales.data() + size_t(row / w.blockK) * blocks;
            if (full) {
                // Fixed-length K loop for decode, with the same per-block FP32 reduction.
                CanonicalFp8Dots<1, true>(q, scales, 128, input, cols, out + (row - first), stride);
            } else {
                ForProjectionRows(count, [&](int i, auto n) {
                    CanonicalFp8Dots<decltype(n)::value>(q, scales, w.blockM, input + size_t(i)*cols, cols,
                                                         out + size_t(i)*stride + (row - first), stride);
                });
            }
        }
        return;
    }
    if (w.dataType == DATA_GGUF_FORMAT && cols % QK_K == 0) {
        auto project = [&](const auto *weights) {
            ForProjectionRows(count, [&](int i, auto n) {
                KQuantProjection<decltype(n)::value>(weights, input + size_t(i)*cols,
                                                    cols, first, last, out + size_t(i)*stride);
            });
        };
        switch (w.ggmlType) {
            case GGML_TYPE_Q4_K: return project(reinterpret_cast<const block_q4_K *>(payload));
            case GGML_TYPE_Q5_K: return project(reinterpret_cast<const block_q5_K *>(payload));
            case GGML_TYPE_Q6_K: return project(reinterpret_cast<const block_q6_K *>(payload));
            case GGML_TYPE_IQ3_S: return project(reinterpret_cast<const block_iq3_s *>(payload));
            case GGML_TYPE_IQ3_XXS: return project(reinterpret_cast<const block_iq3_xxs *>(payload));
            case GGML_TYPE_IQ4_XS: return project(reinterpret_cast<const block_iq4_xs *>(payload));
        }
    }
#endif
    thread_local std::vector<float> decoded;
    decoded.resize(cols);
    for (int row = first; row < last; ++row) {
        if (w.dataType == FP8_E4M3) {
            static constexpr FP8E4M3ToFP32Manager lut;
            const int blocks = (cols + w.blockM - 1) / w.blockM;
            const uint8_t *q = payload + size_t(row)*cols;
            for (int b = 0; b < blocks; ++b) {
                const float scale = w.scales[size_t(row / w.blockK)*blocks + b];
                int c = b*w.blockM, end = std::min(cols, c+w.blockM);
                for (; c < end; ++c) decoded[c] = lut.dict[q[c]] * scale;
            }
        } else {
            const auto type = static_cast<ggml_type>(w.ggmlType);
            ggml_type_to_float(type)(payload + row * ggml_row_size(type, cols), decoded.data(), cols);
        }
        ForProjectionRows(count, [&](int i, auto n) {
            CanonicalRowDots<decltype(n)::value>(decoded.data(), input + size_t(i)*cols, cols,
                                                 out + size_t(i)*stride + row-first, stride);
        });
    }
}

static void CanonicalExpertRows(const Data &w, const uint8_t *payload, const float *input, float *output,
                                int count, int first, int last, bool gate, DataType activation) {
    CanonicalProjection(w, payload, input, count, first, last, output);
    const size_t elements = size_t(count) * (last-first);
    const auto round = [activation](float v) { return activation == FLOAT16 ? half_to_float(float_to_half(v)) : v; };
    if (gate) {
        thread_local std::vector<float> up;
        up.resize(elements);
        const int offset = w.dims[0]/2;
        CanonicalProjection(w, payload, input, count, first+offset, last+offset, up.data());
        for (size_t i = 0; i < elements; ++i) {
            const float g = round(output[i]);
            output[i] = round(g / (1.f + std::exp(-g)) * round(up[i]));
        }
    } else if (activation == FLOAT16) {
        for (size_t i = 0; i < elements; ++i) output[i] = round(output[i]);
    }
}

void HostExchangeDecodeRows(const Data &w, const float *input, float *output,
                            int first, int last, bool gate, DataType activation, const uint8_t *payload) {
    if (w.dataType == NVFP4_BLOCK_16_E4M3) {
        HostNVFP4DecodeRows(w, input, output, first, last, gate, activation, payload);
    } else {
        CanonicalExpertRows(w, payload, input, output + first, 1, first, last, gate, activation);
    }
}

void HostNVFP4HalfToFloat(const uint16_t *src, float *dst, size_t count) {
    size_t i = 0;
#if defined(__AVX512F__)
    extern CPUInstructInfo cpuInstructInfo;
    if (cpuInstructInfo.hasAVX512F) {
        for (; i + 16 <= count; i += 16) {
            __m256i h = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(src + i));
            _mm512_storeu_ps(dst + i, _mm512_cvtph_ps(h));
        }
    }
#endif
#ifdef FASTLLM_HOST_NVFP4_AVX2
    for (; i + 8 <= count; i += 8) {
        __m128i h = _mm_loadu_si128(reinterpret_cast<const __m128i *>(src + i));
        _mm256_storeu_ps(dst + i, _mm256_cvtph_ps(h));
    }
#endif
    for (; i < count; ++i) {
        dst[i] = half_to_float(src[i]);
    }
}

namespace {
struct alignas(64) PaddedSpinLock {
    std::atomic<uint8_t> flag{0};
};

struct alignas(64) PaddedAtomicInt {
    std::atomic<int> value{0};
};

static inline void AccumulateRowLocked(PaddedSpinLock *locks, int lockIdx,
                                       float *dst, const float *src, int width, float score) {
    auto &flag = locks[lockIdx].flag;
    while (flag.exchange(1, std::memory_order_acquire)) {
        while (flag.load(std::memory_order_relaxed)) {
#if defined(__x86_64__) || defined(_M_X64)
            _mm_pause();
#endif
        }
    }
    int c = 0;
#if defined(__AVX512F__)
    const __m512 sv = _mm512_set1_ps(score);
    for (; c + 16 <= width; c += 16) {
        _mm512_storeu_ps(dst + c, _mm512_fmadd_ps(_mm512_loadu_ps(src + c), sv, _mm512_loadu_ps(dst + c)));
    }
#elif defined(FASTLLM_HOST_NVFP4_AVX2)
    const __m256 sv = _mm256_set1_ps(score);
    for (; c + 8 <= width; c += 8) {
        _mm256_storeu_ps(dst + c, _mm256_fmadd_ps(_mm256_loadu_ps(src + c), sv, _mm256_loadu_ps(dst + c)));
    }
#endif
    for (; c < width; ++c) dst[c] += score * src[c];
    flag.store(0, std::memory_order_release);
}

#if defined(__AVX512F__)
static inline __m128i NVFP4LutI8() {
    // 2x E2M1 values fit exactly in int8_t; scale table incorporates 0.5f factor (bit-exact FP32!)
    return _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12,
                         0, -1, -2, -3, -4, -6, -8, -12);
}

static inline void DecodeTwoBlocks512(const uint8_t *packed, const uint8_t *scales,
                                      const float *halfTable, __m128i lut, __m128i mask0f,
                                      __m512 &w0, __m512 &w1) {
    const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i *>(packed));
    const __m128i lo = _mm_and_si128(raw, mask0f);
    const __m128i hi = _mm_and_si128(_mm_srli_epi16(raw, 4), mask0f);
    const __m128i i0 = _mm_shuffle_epi8(lut, _mm_unpacklo_epi8(lo, hi));
    const __m128i i1 = _mm_shuffle_epi8(lut, _mm_unpackhi_epi8(lo, hi));
    w0 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(i0)), _mm512_set1_ps(halfTable[scales[0]]));
    w1 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(i1)), _mm512_set1_ps(halfTable[scales[1]]));
}

template <int NR>
static void RunPrefillTaskAVX512(const HostNVFP4PrefillTask &task,
                                 const float *input, int inStride, const float *scores, float *output,
                                 PaddedSpinLock *locks, int colTile, int colBlocks,
                                 int topk, int hidden, int inter, DataType activation) {
    static constexpr FP8E4M3ToFP32Manager e4m3;
    const __m128i lut = NVFP4LutI8();
    const __m128i mask0f = _mm_set1_epi8(0x0F);

    int tok[NR];
    float sc[NR];
    const float *xp[NR];
    constexpr int kPackStride = 2048 + 16; // 64B staggered to avoid 4K/8K L1D set aliasing
    alignas(64) float stackX[(NR >= 3 && NR <= 5) ? (NR * kPackStride) : 1];
    const bool usePackX = (NR >= 3 && NR <= 5 && hidden <= 2048);
    for (int r = 0; r < NR; ++r) {
        const int route = task.order[r];
        tok[r] = route / topk;
        sc[r] = scores[route];
        const float *src = input + size_t(tok[r]) * inStride;
        if (usePackX) {
            float *dst = stackX + size_t(r) * kPackStride;
            std::memcpy(dst, src, size_t(hidden) * sizeof(float));
            xp[r] = dst;
        } else {
            xp[r] = src;
        }
    }

    auto roundAct = [activation](float f) -> float {
        if (activation == FLOAT32) return f;
        return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtps_ph(_mm_set_ss(f), _MM_FROUND_TO_NEAREST_INT)));
    };

    // Gate + Up + SwiGLU -> mid[NR][inter] (<= 24 KiB for NR <= 12, 100% L1D resident!)
    alignas(64) float stackMid[12 * 512];
    std::vector<float> heapMid;
    float *mid = stackMid;
    if (NR * inter > 12 * 512) {
        heapMid.resize(size_t(NR) * inter);
        mid = heapMid.data();
    }

    const uint8_t *gPayload = task.gatePayload;
    const uint8_t *gScales = gPayload + size_t(2 * inter) * (hidden / 2);
    const float g0 = task.gate->scales[0], g1 = task.gate->scales[1];
    alignas(64) float gTable[256], uTable[256];
    const __m512 gv0 = _mm512_set1_ps(0.5f * g0), gv1 = _mm512_set1_ps(0.5f * g1);
    for (int j = 0; j < 256; j += 16) {
        const __m512 v = _mm512_loadu_ps(e4m3.dict + j);
        _mm512_store_ps(gTable + j, _mm512_mul_ps(v, gv0));
        _mm512_store_ps(uTable + j, _mm512_mul_ps(v, gv1));
    }

    const int hBlocks = hidden / 16;
    const size_t gRowBytes = hidden / 2;
    const size_t gScaleBytes = hBlocks;

    int i = 0;
    if constexpr (NR <= 4) {
        // Process 2 Gate+Up pairs (4 weight rows) at once: reuses each xp[r] load 4x!
        for (; i + 2 <= inter; i += 2) {
            const uint8_t *pG0 = gPayload + size_t(i + 0) * gRowBytes;
            const uint8_t *pG1 = gPayload + size_t(i + 1) * gRowBytes;
            const uint8_t *pU0 = gPayload + size_t(i + inter + 0) * gRowBytes;
            const uint8_t *pU1 = gPayload + size_t(i + inter + 1) * gRowBytes;
            const uint8_t *sG0 = gScales + size_t(i + 0) * gScaleBytes;
            const uint8_t *sG1 = gScales + size_t(i + 1) * gScaleBytes;
            const uint8_t *sU0 = gScales + size_t(i + inter + 0) * gScaleBytes;
            const uint8_t *sU1 = gScales + size_t(i + inter + 1) * gScaleBytes;
            const bool hasNext = (i + 3 < inter);
            if (hasNext) {
                _mm_prefetch(reinterpret_cast<const char *>(sG0 + 2 * gScaleBytes), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char *>(sU0 + 2 * gScaleBytes), _MM_HINT_T0);
            }
            __m512 accG0[NR], accG1[NR], accU0[NR], accU1[NR];
            for (int r = 0; r < NR; ++r) {
                accG0[r] = accG1[r] = accU0[r] = accU1[r] = _mm512_setzero_ps();
            }
            for (int b = 0; b < hBlocks; b += 2) {
                if (hasNext && (b & 7) == 0) {
                    _mm_prefetch(reinterpret_cast<const char *>(pG0 + 2 * gRowBytes + b * 8), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char *>(pG1 + 2 * gRowBytes + b * 8), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char *>(pU0 + 2 * gRowBytes + b * 8), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char *>(pU1 + 2 * gRowBytes + b * 8), _MM_HINT_T0);
                }
                __m512 wG0a, wG0b, wG1a, wG1b, wU0a, wU0b, wU1a, wU1b;
                DecodeTwoBlocks512(pG0 + b * 8, sG0 + b, gTable, lut, mask0f, wG0a, wG0b);
                DecodeTwoBlocks512(pG1 + b * 8, sG1 + b, gTable, lut, mask0f, wG1a, wG1b);
                DecodeTwoBlocks512(pU0 + b * 8, sU0 + b, uTable, lut, mask0f, wU0a, wU0b);
                DecodeTwoBlocks512(pU1 + b * 8, sU1 + b, uTable, lut, mask0f, wU1a, wU1b);
                for (int r = 0; r < NR; ++r) {
                    const __m512 xv0 = _mm512_loadu_ps(xp[r] + b * 16);
                    const __m512 xv1 = _mm512_loadu_ps(xp[r] + b * 16 + 16);
                    accG0[r] = _mm512_fmadd_ps(xv0, wG0a, _mm512_fmadd_ps(xv1, wG0b, accG0[r]));
                    accG1[r] = _mm512_fmadd_ps(xv0, wG1a, _mm512_fmadd_ps(xv1, wG1b, accG1[r]));
                    accU0[r] = _mm512_fmadd_ps(xv0, wU0a, _mm512_fmadd_ps(xv1, wU0b, accU0[r]));
                    accU1[r] = _mm512_fmadd_ps(xv0, wU1a, _mm512_fmadd_ps(xv1, wU1b, accU1[r]));
                }
            }
            float gAv[NR], uAv[NR], gBv[NR], uBv[NR];
            for (int r = 0; r < NR; ++r) {
                gAv[r] = roundAct(_mm512_reduce_add_ps(accG0[r]));
                uAv[r] = roundAct(_mm512_reduce_add_ps(accU0[r]));
                gBv[r] = roundAct(_mm512_reduce_add_ps(accG1[r]));
                uBv[r] = roundAct(_mm512_reduce_add_ps(accU1[r]));
            }
            for (int r = 0; r < NR; ++r) {
                mid[size_t(r) * inter + i + 0] = roundAct((gAv[r] / (1.f + std::exp(-gAv[r]))) * uAv[r]);
                mid[size_t(r) * inter + i + 1] = roundAct((gBv[r] / (1.f + std::exp(-gBv[r]))) * uBv[r]);
            }
        }
    }
    for (; i < inter; ++i) {
        const uint8_t *pG = gPayload + size_t(i) * gRowBytes;
        const uint8_t *pU = gPayload + size_t(i + inter) * gRowBytes;
        const uint8_t *sG = gScales + size_t(i) * gScaleBytes;
        const uint8_t *sU = gScales + size_t(i + inter) * gScaleBytes;
        __m512 accG[NR], accU[NR];
        for (int r = 0; r < NR; ++r) {
            accG[r] = _mm512_setzero_ps();
            accU[r] = _mm512_setzero_ps();
        }
        const bool hasNext = (i + 1 < inter);
        if (hasNext) {
            _mm_prefetch(reinterpret_cast<const char *>(sG + gScaleBytes), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char *>(sU + gScaleBytes), _MM_HINT_T0);
        }
        for (int b = 0; b < hBlocks; b += 2) {
            if (hasNext && (b & 7) == 0) {
                _mm_prefetch(reinterpret_cast<const char *>(pG + gRowBytes + b * 8), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char *>(pU + gRowBytes + b * 8), _MM_HINT_T0);
            }
            __m512 wG0, wG1, wU0, wU1;
            DecodeTwoBlocks512(pG + b * 8, sG + b, gTable, lut, mask0f, wG0, wG1);
            DecodeTwoBlocks512(pU + b * 8, sU + b, uTable, lut, mask0f, wU0, wU1);
            for (int r = 0; r < NR; ++r) {
                const __m512 xv0 = _mm512_loadu_ps(xp[r] + b * 16);
                const __m512 xv1 = _mm512_loadu_ps(xp[r] + b * 16 + 16);
                accG[r] = _mm512_fmadd_ps(xv0, wG0, _mm512_fmadd_ps(xv1, wG1, accG[r]));
                accU[r] = _mm512_fmadd_ps(xv0, wU0, _mm512_fmadd_ps(xv1, wU1, accU[r]));
            }
        }
        float gv[NR], uv[NR];
        for (int r = 0; r < NR; ++r) {
            gv[r] = roundAct(_mm512_reduce_add_ps(accG[r]));
            uv[r] = roundAct(_mm512_reduce_add_ps(accU[r]));
        }
        for (int r = 0; r < NR; ++r) {
            mid[size_t(r) * inter + i] = roundAct((gv[r] / (1.f + std::exp(-gv[r]))) * uv[r]);
        }
    }

    // Down projection: [NR, inter] x [hidden, inter]^T -> lock-striped accumulate into output
    const uint8_t *dPayload = task.downPayload;
    const uint8_t *dScales = dPayload + size_t(hidden) * (inter / 2);
    const float ds = task.down->scales[0];
    alignas(64) float dTable[256];
    const __m512 dsv = _mm512_set1_ps(0.5f * ds);
    for (int j = 0; j < 256; j += 16)
        _mm512_store_ps(dTable + j, _mm512_mul_ps(_mm512_loadu_ps(e4m3.dict + j), dsv));

    const int iBlocks = inter / 16;
    const size_t dRowBytes = inter / 2;
    const size_t dScaleBytes = iBlocks;
    alignas(64) float tileOut[NR * 512];

    for (int blk = 0; blk < colBlocks; ++blk) {
        const int colBase = blk * colTile;
        const int width = std::min(colTile, hidden - colBase);
        const int colEnd = colBase + width;
        int j = colBase;
        if constexpr (NR <= 4) {
            for (; j + 4 <= colEnd; j += 4) {
                const uint8_t *p0 = dPayload + size_t(j + 0) * dRowBytes;
                const uint8_t *p1 = dPayload + size_t(j + 1) * dRowBytes;
                const uint8_t *p2 = dPayload + size_t(j + 2) * dRowBytes;
                const uint8_t *p3 = dPayload + size_t(j + 3) * dRowBytes;
                const uint8_t *s0 = dScales + size_t(j + 0) * dScaleBytes;
                const uint8_t *s1 = dScales + size_t(j + 1) * dScaleBytes;
                const uint8_t *s2 = dScales + size_t(j + 2) * dScaleBytes;
                const uint8_t *s3 = dScales + size_t(j + 3) * dScaleBytes;
                if (j + 8 <= colEnd) {
                    _mm_prefetch(reinterpret_cast<const char *>(p0 + 4 * dRowBytes), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char *>(p1 + 4 * dRowBytes), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char *>(p2 + 4 * dRowBytes), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char *>(p3 + 4 * dRowBytes), _MM_HINT_T0);
                }
                __m512 a0[NR], a1[NR], a2[NR], a3[NR];
                for (int r = 0; r < NR; ++r) {
                    a0[r] = a1[r] = a2[r] = a3[r] = _mm512_setzero_ps();
                }
                for (int b = 0; b < iBlocks; b += 2) {
                    __m512 w0a, w0b, w1a, w1b, w2a, w2b, w3a, w3b;
                    DecodeTwoBlocks512(p0 + b * 8, s0 + b, dTable, lut, mask0f, w0a, w0b);
                    DecodeTwoBlocks512(p1 + b * 8, s1 + b, dTable, lut, mask0f, w1a, w1b);
                    DecodeTwoBlocks512(p2 + b * 8, s2 + b, dTable, lut, mask0f, w2a, w2b);
                    DecodeTwoBlocks512(p3 + b * 8, s3 + b, dTable, lut, mask0f, w3a, w3b);
                    for (int r = 0; r < NR; ++r) {
                        const float *mr = mid + size_t(r) * inter + b * 16;
                        const __m512 m0 = _mm512_loadu_ps(mr);
                        const __m512 m1 = _mm512_loadu_ps(mr + 16);
                        a0[r] = _mm512_fmadd_ps(m0, w0a, _mm512_fmadd_ps(m1, w0b, a0[r]));
                        a1[r] = _mm512_fmadd_ps(m0, w1a, _mm512_fmadd_ps(m1, w1b, a1[r]));
                        a2[r] = _mm512_fmadd_ps(m0, w2a, _mm512_fmadd_ps(m1, w2b, a2[r]));
                        a3[r] = _mm512_fmadd_ps(m0, w3a, _mm512_fmadd_ps(m1, w3b, a3[r]));
                    }
                }
                const int c = j - colBase;
                for (int r = 0; r < NR; ++r) {
                    tileOut[r * colTile + c + 0] = roundAct(_mm512_reduce_add_ps(a0[r]));
                    tileOut[r * colTile + c + 1] = roundAct(_mm512_reduce_add_ps(a1[r]));
                    tileOut[r * colTile + c + 2] = roundAct(_mm512_reduce_add_ps(a2[r]));
                    tileOut[r * colTile + c + 3] = roundAct(_mm512_reduce_add_ps(a3[r]));
                }
            }
        } else {
            for (; j + 2 <= colEnd; j += 2) {
                const uint8_t *p0 = dPayload + size_t(j + 0) * dRowBytes;
                const uint8_t *p1 = dPayload + size_t(j + 1) * dRowBytes;
                const uint8_t *s0 = dScales + size_t(j + 0) * dScaleBytes;
                const uint8_t *s1 = dScales + size_t(j + 1) * dScaleBytes;
                if (j + 6 <= colEnd) {
                    _mm_prefetch(reinterpret_cast<const char *>(p0 + 4 * dRowBytes), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char *>(p1 + 4 * dRowBytes), _MM_HINT_T0);
                }
                __m512 a0[NR], a1[NR];
                for (int r = 0; r < NR; ++r) {
                    a0[r] = a1[r] = _mm512_setzero_ps();
                }
                for (int b = 0; b < iBlocks; b += 2) {
                    __m512 w0a, w0b, w1a, w1b;
                    DecodeTwoBlocks512(p0 + b * 8, s0 + b, dTable, lut, mask0f, w0a, w0b);
                    DecodeTwoBlocks512(p1 + b * 8, s1 + b, dTable, lut, mask0f, w1a, w1b);
                    for (int r = 0; r < NR; ++r) {
                        const float *mr = mid + size_t(r) * inter + b * 16;
                        const __m512 m0 = _mm512_loadu_ps(mr);
                        const __m512 m1 = _mm512_loadu_ps(mr + 16);
                        a0[r] = _mm512_fmadd_ps(m0, w0a, _mm512_fmadd_ps(m1, w0b, a0[r]));
                        a1[r] = _mm512_fmadd_ps(m0, w1a, _mm512_fmadd_ps(m1, w1b, a1[r]));
                    }
                }
                const int c = j - colBase;
                for (int r = 0; r < NR; ++r) {
                    tileOut[r * colTile + c + 0] = roundAct(_mm512_reduce_add_ps(a0[r]));
                    tileOut[r * colTile + c + 1] = roundAct(_mm512_reduce_add_ps(a1[r]));
                }
            }
        }
        for (; j < colEnd; ++j) {
            const uint8_t *p0 = dPayload + size_t(j) * dRowBytes;
            const uint8_t *s0 = dScales + size_t(j) * dScaleBytes;
            __m512 a0[NR];
            for (int r = 0; r < NR; ++r) a0[r] = _mm512_setzero_ps();
            for (int b = 0; b < iBlocks; b += 2) {
                __m512 w0a, w0b;
                DecodeTwoBlocks512(p0 + b * 8, s0 + b, dTable, lut, mask0f, w0a, w0b);
                for (int r = 0; r < NR; ++r) {
                    const float *mr = mid + size_t(r) * inter + b * 16;
                    a0[r] = _mm512_fmadd_ps(_mm512_loadu_ps(mr), w0a, _mm512_fmadd_ps(_mm512_loadu_ps(mr + 16), w0b, a0[r]));
                }
            }
            const int c = j - colBase;
            for (int r = 0; r < NR; ++r) tileOut[r * colTile + c] = roundAct(_mm512_reduce_add_ps(a0[r]));
        }

        for (int r = 0; r < NR; ++r) {
            AccumulateRowLocked(locks, tok[r],
                                output + size_t(tok[r]) * hidden + colBase,
                                tileOut + size_t(r) * colTile, width, sc[r]);
        }
    }
}
#endif

static void RunPrefillTaskFallback(const HostNVFP4PrefillTask &task,
                                   const float *input, const float *scores, float *output,
                                   PaddedSpinLock *locks, int colTile, int colBlocks,
                                   int topk, int hidden, int inter, DataType activation) {
    std::vector<float> mid(inter), out(hidden);
    for (int r = 0; r < task.count; ++r) {
        const int route = task.order[r], tok = route / topk;
        HostNVFP4DecodeRows(*task.gate, input + size_t(tok) * hidden, mid.data(), 0, inter, true,
                            activation, task.gatePayload);
        HostNVFP4DecodeRows(*task.down, mid.data(), out.data(), 0, hidden, false,
                            activation, task.downPayload);
        AccumulateRowLocked(locks, tok, output + size_t(tok) * hidden,
                            out.data(), hidden, scores[route]);
    }
}

static void RunPrefillTaskDispatch(const HostNVFP4PrefillTask &task,
                                   const float *input, int inStride, const float *rawInput,
                                   const float *scores, float *output,
                                   PaddedSpinLock *locks, int colTile, int colBlocks,
                                   int topk, int hidden, int inter, DataType activation, bool useAvx512) {
    if (task.gate->dataType != NVFP4_BLOCK_16_E4M3) {
        thread_local std::vector<float> inputs, middle, result;
        inputs.resize(size_t(task.count)*hidden);
        middle.resize(size_t(task.count)*inter);
        result.resize(inputs.size());
        for (int r = 0; r < task.count; ++r)
            std::copy_n(input + size_t(task.order[r]/topk)*inStride, hidden, inputs.data() + size_t(r)*hidden);
        CanonicalExpertRows(*task.gate, task.gatePayload, inputs.data(), middle.data(), task.count, 0, inter, true, activation);
        CanonicalExpertRows(*task.down, task.downPayload, middle.data(), result.data(), task.count, 0, hidden, false, activation);
        for (int r = 0; r < task.count; ++r) {
            const int route = task.order[r], row = route/topk;
            AccumulateRowLocked(locks, row, output + size_t(row)*hidden, result.data() + size_t(r)*hidden, hidden, scores[route]);
        }
        return;
    }
#if defined(__AVX512F__)
    if (useAvx512 && (hidden & 31) == 0 && (inter & 31) == 0 && task.count >= 1 && task.count <= 9) {
        switch (task.count) {
            case 1: RunPrefillTaskAVX512<1>(task, input, inStride, scores, output, locks, colTile, colBlocks, topk, hidden, inter, activation); return;
            case 2: RunPrefillTaskAVX512<2>(task, input, inStride, scores, output, locks, colTile, colBlocks, topk, hidden, inter, activation); return;
            case 3: RunPrefillTaskAVX512<3>(task, input, inStride, scores, output, locks, colTile, colBlocks, topk, hidden, inter, activation); return;
            case 4: RunPrefillTaskAVX512<4>(task, input, inStride, scores, output, locks, colTile, colBlocks, topk, hidden, inter, activation); return;
            case 5: RunPrefillTaskAVX512<5>(task, input, inStride, scores, output, locks, colTile, colBlocks, topk, hidden, inter, activation); return;
            case 6: RunPrefillTaskAVX512<6>(task, input, inStride, scores, output, locks, colTile, colBlocks, topk, hidden, inter, activation); return;
            case 7: RunPrefillTaskAVX512<7>(task, input, inStride, scores, output, locks, colTile, colBlocks, topk, hidden, inter, activation); return;
            case 8: RunPrefillTaskAVX512<8>(task, input, inStride, scores, output, locks, colTile, colBlocks, topk, hidden, inter, activation); return;
            case 9: RunPrefillTaskAVX512<9>(task, input, inStride, scores, output, locks, colTile, colBlocks, topk, hidden, inter, activation); return;
        }
    }
#endif
    RunPrefillTaskFallback(task, rawInput, scores, output, locks, colTile, colBlocks, topk, hidden, inter, activation);
}

struct PrefillGroupedWorkerOp : MultiThreadBaseOp {
    const std::vector<HostNVFP4PrefillTask> *tasks;
    const std::vector<std::vector<int>> *buckets;
    PaddedAtomicInt *cursors;
    PaddedAtomicInt *zeroBarrier;
    int workerIdx;
    int totalWorkers;
    int numBuckets;
    int preferredBucket;
    const float *input;
    const float *scores;
    float *output;
    PaddedSpinLock *locks;
    int rows, colTile, colBlocks, topk, hidden, inter;
    DataType activation;
    bool useAvx512;
    std::chrono::steady_clock::time_point *completed = nullptr;

    void Run() override {
        // Parallel zeroing of output [rows, hidden] across all workers (~5 us!)
        const int rBegin = (rows * workerIdx) / totalWorkers;
        const int rEnd = (rows * (workerIdx + 1)) / totalWorkers;
        if (rEnd > rBegin) {
            std::memset(output + size_t(rBegin) * hidden, 0, size_t(rEnd - rBegin) * hidden * sizeof(float));
        }
        zeroBarrier->value.fetch_add(1, std::memory_order_acq_rel);
        while (zeroBarrier->value.load(std::memory_order_acquire) < totalWorkers) {
#if defined(__x86_64__) || defined(_M_X64)
            _mm_pause();
#endif
        }
        for (int offset = 0; offset < numBuckets; ++offset) {
            const int b = (preferredBucket + offset) % numBuckets;
            const auto &list = (*buckets)[b];
            const int total = int(list.size());
            while (true) {
                const int idx = cursors[b].value.fetch_add(1, std::memory_order_relaxed);
                if (idx >= total) break;
                RunPrefillTaskDispatch((*tasks)[list[idx]], input, hidden, input, scores, output, locks,
                                       colTile, colBlocks, topk, hidden, inter, activation, useAvx512);
            }
        }
        if (completed) *completed = std::chrono::steady_clock::now();
    }
};

#if defined(__AVX512F__)
template <int NR>
static void RunDecodeGateChunkAVX512(const HostNVFP4PrefillTask &task, int rBase,
                                     const float *input, float *midBase,
                                     const float *gTable, const float *uTable,
                                     int i0, int i1, int topk, int hidden, int inter,
                                     DataType activation) {
    const __m128i lut = NVFP4LutI8();
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    const float *xp[NR];
    for (int r = 0; r < NR; ++r) {
        const int tok = task.order[rBase + r] / topk;
        xp[r] = input + size_t(tok) * hidden;
    }
    auto roundAct = [activation](float f) -> float {
        if (activation == FLOAT32) return f;
        return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtps_ph(_mm_set_ss(f), _MM_FROUND_TO_NEAREST_INT)));
    };
    const uint8_t *gPayload = task.gatePayload;
    const uint8_t *gScales = gPayload + size_t(2 * inter) * (hidden / 2);
    const int hBlocks = hidden / 16;
    const size_t gRowBytes = hidden / 2;
    const size_t gScaleBytes = hBlocks;
    int i = i0;
    for (; i + 2 <= i1; i += 2) {
        const uint8_t *pG0 = gPayload + size_t(i + 0) * gRowBytes;
        const uint8_t *pG1 = gPayload + size_t(i + 1) * gRowBytes;
        const uint8_t *pU0 = gPayload + size_t(i + inter + 0) * gRowBytes;
        const uint8_t *pU1 = gPayload + size_t(i + inter + 1) * gRowBytes;
        const uint8_t *sG0 = gScales + size_t(i + 0) * gScaleBytes;
        const uint8_t *sG1 = gScales + size_t(i + 1) * gScaleBytes;
        const uint8_t *sU0 = gScales + size_t(i + inter + 0) * gScaleBytes;
        const uint8_t *sU1 = gScales + size_t(i + inter + 1) * gScaleBytes;
        __m512 accG0[NR], accG1[NR], accU0[NR], accU1[NR];
        for (int r = 0; r < NR; ++r) accG0[r] = accG1[r] = accU0[r] = accU1[r] = _mm512_setzero_ps();
        for (int b = 0; b < hBlocks; b += 2) {
            __m512 wG0a, wG0b, wG1a, wG1b, wU0a, wU0b, wU1a, wU1b;
            DecodeTwoBlocks512(pG0 + b * 8, sG0 + b, gTable, lut, mask0f, wG0a, wG0b);
            DecodeTwoBlocks512(pG1 + b * 8, sG1 + b, gTable, lut, mask0f, wG1a, wG1b);
            DecodeTwoBlocks512(pU0 + b * 8, sU0 + b, uTable, lut, mask0f, wU0a, wU0b);
            DecodeTwoBlocks512(pU1 + b * 8, sU1 + b, uTable, lut, mask0f, wU1a, wU1b);
            for (int r = 0; r < NR; ++r) {
                const __m512 xv0 = _mm512_loadu_ps(xp[r] + b * 16);
                const __m512 xv1 = _mm512_loadu_ps(xp[r] + b * 16 + 16);
                accG0[r] = _mm512_fmadd_ps(xv0, wG0a, _mm512_fmadd_ps(xv1, wG0b, accG0[r]));
                accG1[r] = _mm512_fmadd_ps(xv0, wG1a, _mm512_fmadd_ps(xv1, wG1b, accG1[r]));
                accU0[r] = _mm512_fmadd_ps(xv0, wU0a, _mm512_fmadd_ps(xv1, wU0b, accU0[r]));
                accU1[r] = _mm512_fmadd_ps(xv0, wU1a, _mm512_fmadd_ps(xv1, wU1b, accU1[r]));
            }
        }
        for (int r = 0; r < NR; ++r) {
            const float g0 = roundAct(_mm512_reduce_add_ps(accG0[r]));
            const float u0 = roundAct(_mm512_reduce_add_ps(accU0[r]));
            const float g1 = roundAct(_mm512_reduce_add_ps(accG1[r]));
            const float u1 = roundAct(_mm512_reduce_add_ps(accU1[r]));
            midBase[size_t(rBase + r) * inter + i + 0] = roundAct((g0 / (1.f + std::exp(-g0))) * u0);
            midBase[size_t(rBase + r) * inter + i + 1] = roundAct((g1 / (1.f + std::exp(-g1))) * u1);
        }
    }
    for (; i < i1; ++i) {
        const uint8_t *pG = gPayload + size_t(i) * gRowBytes;
        const uint8_t *pU = gPayload + size_t(i + inter) * gRowBytes;
        const uint8_t *sG = gScales + size_t(i) * gScaleBytes;
        const uint8_t *sU = gScales + size_t(i + inter) * gScaleBytes;
        __m512 accG[NR], accU[NR];
        for (int r = 0; r < NR; ++r) accG[r] = accU[r] = _mm512_setzero_ps();
        for (int b = 0; b < hBlocks; b += 2) {
            __m512 wG0, wG1, wU0, wU1;
            DecodeTwoBlocks512(pG + b * 8, sG + b, gTable, lut, mask0f, wG0, wG1);
            DecodeTwoBlocks512(pU + b * 8, sU + b, uTable, lut, mask0f, wU0, wU1);
            for (int r = 0; r < NR; ++r) {
                const __m512 xv0 = _mm512_loadu_ps(xp[r] + b * 16);
                const __m512 xv1 = _mm512_loadu_ps(xp[r] + b * 16 + 16);
                accG[r] = _mm512_fmadd_ps(xv0, wG0, _mm512_fmadd_ps(xv1, wG1, accG[r]));
                accU[r] = _mm512_fmadd_ps(xv0, wU0, _mm512_fmadd_ps(xv1, wU1, accU[r]));
            }
        }
        for (int r = 0; r < NR; ++r) {
            const float g = roundAct(_mm512_reduce_add_ps(accG[r]));
            const float u = roundAct(_mm512_reduce_add_ps(accU[r]));
            midBase[size_t(rBase + r) * inter + i] = roundAct((g / (1.f + std::exp(-g))) * u);
        }
    }
}

template <int NR>
static void RunDecodeDownChunkAVX512(const HostNVFP4PrefillTask &task, int rBase,
                                     const float *midBase, const float *scores, float *output,
                                     const float *dTable, int j0, int j1,
                                     int topk, int hidden, int inter, DataType activation) {
    const __m128i lut = NVFP4LutI8();
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    int tok[NR];
    float sc[NR];
    for (int r = 0; r < NR; ++r) {
        const int route = task.order[rBase + r];
        tok[r] = route / topk;
        sc[r] = scores[route];
    }
    auto roundAct = [activation](float f) -> float {
        if (activation == FLOAT32) return f;
        return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtps_ph(_mm_set_ss(f), _MM_FROUND_TO_NEAREST_INT)));
    };
    const uint8_t *dPayload = task.downPayload;
    const uint8_t *dScales = dPayload + size_t(hidden) * (inter / 2);
    const int iBlocks = inter / 16;
    const size_t dRowBytes = inter / 2;
    const size_t dScaleBytes = iBlocks;
    int j = j0;
    for (; j + 4 <= j1; j += 4) {
        const uint8_t *p0 = dPayload + size_t(j + 0) * dRowBytes;
        const uint8_t *p1 = dPayload + size_t(j + 1) * dRowBytes;
        const uint8_t *p2 = dPayload + size_t(j + 2) * dRowBytes;
        const uint8_t *p3 = dPayload + size_t(j + 3) * dRowBytes;
        const uint8_t *s0 = dScales + size_t(j + 0) * dScaleBytes;
        const uint8_t *s1 = dScales + size_t(j + 1) * dScaleBytes;
        const uint8_t *s2 = dScales + size_t(j + 2) * dScaleBytes;
        const uint8_t *s3 = dScales + size_t(j + 3) * dScaleBytes;
        __m512 a0[NR], a1[NR], a2[NR], a3[NR];
        for (int r = 0; r < NR; ++r) a0[r] = a1[r] = a2[r] = a3[r] = _mm512_setzero_ps();
        for (int b = 0; b < iBlocks; b += 2) {
            __m512 w0a, w0b, w1a, w1b, w2a, w2b, w3a, w3b;
            DecodeTwoBlocks512(p0 + b * 8, s0 + b, dTable, lut, mask0f, w0a, w0b);
            DecodeTwoBlocks512(p1 + b * 8, s1 + b, dTable, lut, mask0f, w1a, w1b);
            DecodeTwoBlocks512(p2 + b * 8, s2 + b, dTable, lut, mask0f, w2a, w2b);
            DecodeTwoBlocks512(p3 + b * 8, s3 + b, dTable, lut, mask0f, w3a, w3b);
            for (int r = 0; r < NR; ++r) {
                const float *mr = midBase + size_t(rBase + r) * inter + b * 16;
                const __m512 m0 = _mm512_loadu_ps(mr);
                const __m512 m1 = _mm512_loadu_ps(mr + 16);
                a0[r] = _mm512_fmadd_ps(m0, w0a, _mm512_fmadd_ps(m1, w0b, a0[r]));
                a1[r] = _mm512_fmadd_ps(m0, w1a, _mm512_fmadd_ps(m1, w1b, a1[r]));
                a2[r] = _mm512_fmadd_ps(m0, w2a, _mm512_fmadd_ps(m1, w2b, a2[r]));
                a3[r] = _mm512_fmadd_ps(m0, w3a, _mm512_fmadd_ps(m1, w3b, a3[r]));
            }
        }
        for (int r = 0; r < NR; ++r) {
            float *dst = output + size_t(tok[r]) * hidden + j;
            dst[0] += roundAct(_mm512_reduce_add_ps(a0[r])) * sc[r];
            dst[1] += roundAct(_mm512_reduce_add_ps(a1[r])) * sc[r];
            dst[2] += roundAct(_mm512_reduce_add_ps(a2[r])) * sc[r];
            dst[3] += roundAct(_mm512_reduce_add_ps(a3[r])) * sc[r];
        }
    }
    for (; j < j1; ++j) {
        const uint8_t *p0 = dPayload + size_t(j) * dRowBytes;
        const uint8_t *s0 = dScales + size_t(j) * dScaleBytes;
        __m512 a0[NR];
        for (int r = 0; r < NR; ++r) a0[r] = _mm512_setzero_ps();
        for (int b = 0; b < iBlocks; b += 2) {
            __m512 w0a, w0b;
            DecodeTwoBlocks512(p0 + b * 8, s0 + b, dTable, lut, mask0f, w0a, w0b);
            for (int r = 0; r < NR; ++r) {
                const float *mr = midBase + size_t(rBase + r) * inter + b * 16;
                a0[r] = _mm512_fmadd_ps(_mm512_loadu_ps(mr), w0a, _mm512_fmadd_ps(_mm512_loadu_ps(mr + 16), w0b, a0[r]));
            }
        }
        for (int r = 0; r < NR; ++r)
            output[size_t(tok[r]) * hidden + j] += roundAct(_mm512_reduce_add_ps(a0[r])) * sc[r];
    }
}
#endif

struct DecodeParallelJob {
    int taskIdx;
    int i0;
    int i1;
};

struct DecodeParallelWorkerOp : MultiThreadBaseOp {
    const std::vector<HostNVFP4PrefillTask> *tasks = nullptr;
    const std::vector<int> *taskRouteBase = nullptr;
    const float *tables = nullptr;
    const std::vector<std::vector<DecodeParallelJob>> *gateBuckets = nullptr;
    PaddedAtomicInt *gateCursors = nullptr;
    PaddedAtomicInt *phase1Barrier = nullptr;
    PaddedAtomicInt *colCursor = nullptr;
    int numBuckets = 1;
    int preferredBucket = 0;
    int totalWorkers = 1;
    int colChunk = 32;
    int numColBlocks = 0;
    const float *input = nullptr;
    const float *scores = nullptr;
    float *midBuf = nullptr;
    float *output = nullptr;
    int rows = 0, topk = 0, hidden = 0, inter = 0;
    DataType activation = FLOAT32;
    bool useAvx512 = false;
    std::chrono::steady_clock::time_point *completed = nullptr;

    void Run() override {
        const bool fastAvx = useAvx512 && tasks->front().gate->dataType == NVFP4_BLOCK_16_E4M3 &&
            (hidden & 31) == 0 && (inter & 31) == 0;
        // Phase 1: Gate + Up + SwiGLU across NUMA-bucketed (task, interChunk) jobs.
        for (int offset = 0; offset < numBuckets; ++offset) {
            const int b = (preferredBucket + offset) % numBuckets;
            const auto &list = (*gateBuckets)[b];
            const int total = int(list.size());
            while (true) {
                const int idx = gateCursors[b].value.fetch_add(1, std::memory_order_relaxed);
                if (idx >= total) break;
                const auto &job = list[idx];
                const auto &t = (*tasks)[job.taskIdx];
                float *midBase = midBuf + size_t((*taskRouteBase)[job.taskIdx]) * inter;
#if defined(__AVX512F__)
                if (fastAvx) {
                    const float *gTbl = tables + size_t(job.taskIdx) * 768;
                    const float *uTbl = gTbl + 256;
                    for (int r0 = 0; r0 < t.count; r0 += 4) {
                        const int nr = std::min(4, t.count - r0);
                        switch (nr) {
                            case 1: RunDecodeGateChunkAVX512<1>(t, r0, input, midBase, gTbl, uTbl, job.i0, job.i1, topk, hidden, inter, activation); break;
                            case 2: RunDecodeGateChunkAVX512<2>(t, r0, input, midBase, gTbl, uTbl, job.i0, job.i1, topk, hidden, inter, activation); break;
                            case 3: RunDecodeGateChunkAVX512<3>(t, r0, input, midBase, gTbl, uTbl, job.i0, job.i1, topk, hidden, inter, activation); break;
                            case 4: RunDecodeGateChunkAVX512<4>(t, r0, input, midBase, gTbl, uTbl, job.i0, job.i1, topk, hidden, inter, activation); break;
                        }
                    }
                    continue;
                }
#endif
                for (int r = 0; r < t.count; ++r) {
                    const int tok = t.order[r] / topk;
                    HostExchangeDecodeRows(*t.gate, input + size_t(tok) * hidden,
                                        midBase + size_t(r) * inter, job.i0, job.i1, true,
                                        activation, t.gatePayload);
                }
            }
        }
        // Barrier: wait for all midBuf entries across all workers.
        phase1Barrier->value.fetch_add(1, std::memory_order_acq_rel);
        while (phase1Barrier->value.load(std::memory_order_acquire) < totalWorkers) {
#if defined(__x86_64__) || defined(_M_X64)
            _mm_pause();
#endif
        }
        // Phase 2: Lock-free column-partitioned Down projection + score-weighted accumulation.
        const int nTasks = int(tasks->size());
        while (true) {
            const int blk = colCursor->value.fetch_add(1, std::memory_order_relaxed);
            if (blk >= numColBlocks) break;
            const int j0 = blk * colChunk;
            const int j1 = std::min(hidden, j0 + colChunk);
            const int width = j1 - j0;
            for (int tok = 0; tok < rows; ++tok)
                std::memset(output + size_t(tok) * hidden + j0, 0, size_t(width) * sizeof(float));
            for (int ti = 0; ti < nTasks; ++ti) {
                const auto &t = (*tasks)[ti];
                const float *midBase = midBuf + size_t((*taskRouteBase)[ti]) * inter;
#if defined(__AVX512F__)
                if (fastAvx) {
                    const float *dTbl = tables + size_t(ti) * 768 + 512;
                    for (int r0 = 0; r0 < t.count; r0 += 4) {
                        const int nr = std::min(4, t.count - r0);
                        switch (nr) {
                            case 1: RunDecodeDownChunkAVX512<1>(t, r0, midBase, scores, output, dTbl, j0, j1, topk, hidden, inter, activation); break;
                            case 2: RunDecodeDownChunkAVX512<2>(t, r0, midBase, scores, output, dTbl, j0, j1, topk, hidden, inter, activation); break;
                            case 3: RunDecodeDownChunkAVX512<3>(t, r0, midBase, scores, output, dTbl, j0, j1, topk, hidden, inter, activation); break;
                            case 4: RunDecodeDownChunkAVX512<4>(t, r0, midBase, scores, output, dTbl, j0, j1, topk, hidden, inter, activation); break;
                        }
                    }
                    continue;
                }
#endif
                float tmp[64];
                for (int r = 0; r < t.count; ++r) {
                    const int route = t.order[r], tok = route / topk;
                    if (t.down->dataType == NVFP4_BLOCK_16_E4M3)
                        HostNVFP4DecodeRows(*t.down, midBase + size_t(r) * inter,
                                            tmp - j0, j0, j1, false, activation, t.downPayload);
                    else CanonicalExpertRows(*t.down, t.downPayload, midBase + size_t(r)*inter,
                                             tmp, 1, j0, j1, false, activation);
                    const float sc = scores[route];
                    float *dst = output + size_t(tok) * hidden + j0;
                    for (int c = 0; c < width; ++c) dst[c] += tmp[c] * sc;
                }
            }
        }
        if (completed) *completed = std::chrono::steady_clock::now();
    }
};

} // namespace

void HostNVFP4PrefillGrouped(const std::vector<HostNVFP4PrefillTask> &tasks,
                             const float *input, const float *scores, float *output,
                             int rows, int topk, int hidden, int inter,
                             DataType activation,
                             const std::vector<std::vector<int>> &numaWorkers,
                             const std::function<void()> &whileRunning, double *workerUs) {
    if (workerUs) *workerUs = 0.0;
    if (tasks.empty() || rows <= 0 || hidden <= 0 || inter <= 0) {
        if (whileRunning) whileRunning();
        return;
    }
    extern CPUInstructInfo cpuInstructInfo;
#if defined(__AVX512F__)
    const bool useAvx512 = cpuInstructInfo.hasAVX512F;
#else
    const bool useAvx512 = false;
#endif
    const int colTile = std::min(512, hidden);
    const int colBlocks = (hidden + colTile - 1) / colTile;

    static thread_local std::unique_ptr<PaddedSpinLock[]> lockBuf;
    static thread_local int lockCap = 0;
    if (lockCap < rows) {
        lockBuf.reset(new PaddedSpinLock[rows]);
        lockCap = rows;
    }

    auto *pool = GetAlivePool();
    if (pool && rows <= 64) {
        int numBuckets = 1;
        std::vector<std::pair<int, int>> allWorkers;
        if (!numaWorkers.empty()) {
            numBuckets = int(numaWorkers.size());
            for (int b = 0; b < numBuckets; ++b)
                for (int tid : numaWorkers[b])
                    allWorkers.push_back({tid, b});
        }
        if (allWorkers.empty()) {
            numBuckets = 1;
            const auto interval = pool->curActivateThreadInterval;
            for (int tid = interval.first; tid < interval.second; ++tid)
                allWorkers.push_back({tid, 0});
        }
        const int nWorkers = int(allWorkers.size());
        if (nWorkers > 1 && int(tasks.size()) * 2 <= nWorkers) {
            static constexpr FP8E4M3ToFP32Manager e4m3;
            static thread_local std::vector<float> midBuf;
            static thread_local std::vector<float> tablesBuf;
            std::vector<int> taskRouteBase(tasks.size());
            int totalRoutes = 0;
            for (size_t ti = 0; ti < tasks.size(); ++ti) {
                taskRouteBase[ti] = totalRoutes;
                totalRoutes += tasks[ti].count;
            }
            if (int(midBuf.size()) < totalRoutes * inter) midBuf.resize(size_t(totalRoutes) * inter);
#if defined(__AVX512F__)
            const bool fastAvx = useAvx512 && tasks.front().gate->dataType == NVFP4_BLOCK_16_E4M3 &&
                (hidden & 31) == 0 && (inter & 31) == 0;
            if (fastAvx) {
                if (tablesBuf.size() < tasks.size() * 768) tablesBuf.resize(tasks.size() * 768);
                for (size_t ti = 0; ti < tasks.size(); ++ti) {
                    float *gTbl = tablesBuf.data() + ti * 768;
                    float *uTbl = gTbl + 256;
                    float *dTbl = gTbl + 512;
                    const __m512 gv0 = _mm512_set1_ps(0.5f * tasks[ti].gate->scales[0]);
                    const __m512 gv1 = _mm512_set1_ps(0.5f * tasks[ti].gate->scales[1]);
                    const __m512 dsv = _mm512_set1_ps(0.5f * tasks[ti].down->scales[0]);
                    for (int j = 0; j < 256; j += 16) {
                        const __m512 v = _mm512_loadu_ps(e4m3.dict + j);
                        _mm512_storeu_ps(gTbl + j, _mm512_mul_ps(v, gv0));
                        _mm512_storeu_ps(uTbl + j, _mm512_mul_ps(v, gv1));
                        _mm512_storeu_ps(dTbl + j, _mm512_mul_ps(v, dsv));
                    }
                }
            }
#endif
            // Choose interChunk so tasks.size() * (inter / interChunk) >= nWorkers when possible.
            int interChunk = 32;
            if (int(tasks.size()) * ((inter + 31) / 32) < nWorkers) interChunk = 16;
            if (int(tasks.size()) * ((inter + 15) / 16) < nWorkers) interChunk = 8;
            if (inter < interChunk) interChunk = inter;
            std::vector<std::vector<DecodeParallelJob>> gateBuckets(numBuckets);
            for (int ti = 0; ti < int(tasks.size()); ++ti) {
                const int b = numBuckets > 1 ? ((tasks[ti].numaNode % numBuckets) + numBuckets) % numBuckets : 0;
                for (int i0 = 0; i0 < inter; i0 += interChunk) {
                    gateBuckets[b].push_back({ti, i0, std::min(inter, i0 + interChunk)});
                }
            }
            const int colChunk = 32;
            const int numColBlocks = (hidden + colChunk - 1) / colChunk;
            std::unique_ptr<PaddedAtomicInt[]> gateCursors(new PaddedAtomicInt[numBuckets]);
            PaddedAtomicInt phase1Barrier, colCursor;
            using Clock = std::chrono::steady_clock;
            const auto start = workerUs ? Clock::now() : Clock::time_point{};
            std::vector<Clock::time_point> completed(workerUs ? nWorkers : 0);
            std::vector<DecodeParallelWorkerOp> ops(nWorkers);
            for (int i = 0; i < nWorkers; ++i) {
                auto &op = ops[i];
                op.tasks = &tasks;
                op.taskRouteBase = &taskRouteBase;
                op.tables = tablesBuf.data();
                op.gateBuckets = &gateBuckets;
                op.gateCursors = gateCursors.get();
                op.phase1Barrier = &phase1Barrier;
                if (workerUs) op.completed = &completed[i];
                op.colCursor = &colCursor;
                op.numBuckets = numBuckets;
                op.preferredBucket = allWorkers[i].second;
                op.totalWorkers = nWorkers;
                op.colChunk = colChunk;
                op.numColBlocks = numColBlocks;
                op.input = input;
                op.scores = scores;
                op.midBuf = midBuf.data();
                op.output = output;
                op.rows = rows;
                op.topk = topk;
                op.hidden = hidden;
                op.inter = inter;
                op.activation = activation;
                op.useAvx512 = useAvx512;
                pool->PushOp(allWorkers[i].first, &op);
            }
            if (whileRunning) {
                try {
                    whileRunning();
                } catch (...) {
                    for (int i = 0; i < nWorkers; ++i) pool->Wait(allWorkers[i].first);
                    throw;
                }
            }
            for (int i = 0; i < nWorkers; ++i) pool->Wait(allWorkers[i].first);
            if (workerUs)
                *workerUs = std::chrono::duration<double, std::micro>(*std::max_element(completed.begin(), completed.end()) - start).count();
            return;
        }
    }
    auto runSerial = [&] {
        using Clock = std::chrono::steady_clock;
        if (whileRunning) whileRunning();
        const auto start = workerUs ? Clock::now() : Clock::time_point{};
        std::memset(output, 0, size_t(rows) * hidden * sizeof(float));
        for (const auto &t : tasks)
            RunPrefillTaskDispatch(t, input, hidden, input, scores, output, lockBuf.get(),
                                   colTile, colBlocks, topk, hidden, inter, activation, useAvx512);
        if (workerUs) *workerUs = std::chrono::duration<double, std::micro>(Clock::now() - start).count();
    };
    if (!pool || tasks.size() == 1) return runSerial();

    int numBuckets = 1;
    std::vector<std::pair<int, int>> activeWorkers;
    if (!numaWorkers.empty()) {
        numBuckets = int(numaWorkers.size());
        for (int b = 0; b < numBuckets; ++b)
            for (int tid : numaWorkers[b])
                activeWorkers.push_back({tid, b});
    }
    if (activeWorkers.empty()) {
        numBuckets = 1;
        const auto interval = pool->curActivateThreadInterval;
        const int count = std::min<int>(interval.second - interval.first, int(tasks.size()));
        for (int i = 0; i < count; ++i)
            activeWorkers.push_back({interval.first + i, 0});
    }
    if (activeWorkers.size() <= 1) return runSerial();

    std::vector<std::vector<int>> buckets(numBuckets);
    for (int i = 0; i < int(tasks.size()); ++i) {
        const int b = numBuckets > 1 ? ((tasks[i].numaNode % numBuckets) + numBuckets) % numBuckets : 0;
        buckets[b].push_back(i);
    }
    for (auto &list : buckets) {
        std::stable_sort(list.begin(), list.end(), [&](int a, int b) {
            return tasks[a].count > tasks[b].count;
        });
    }

    std::unique_ptr<PaddedAtomicInt[]> cursors(new PaddedAtomicInt[numBuckets]);
    PaddedAtomicInt zeroBarrier;
    const int nWorkers = int(activeWorkers.size());
    using Clock = std::chrono::steady_clock;
    const auto start = workerUs ? Clock::now() : Clock::time_point{};
    std::vector<Clock::time_point> completed(workerUs ? nWorkers : 0);
    std::vector<PrefillGroupedWorkerOp> ops(nWorkers);
    for (int i = 0; i < nWorkers; ++i) {
        auto &op = ops[i];
        op.tasks = &tasks;
        op.buckets = &buckets;
        op.cursors = cursors.get();
        op.zeroBarrier = &zeroBarrier;
        op.workerIdx = i;
        op.totalWorkers = nWorkers;
        op.numBuckets = numBuckets;
        op.preferredBucket = activeWorkers[i].second;
        op.input = input;
        op.scores = scores;
        op.output = output;
        op.locks = lockBuf.get();
        op.rows = rows;
        op.colTile = colTile;
        op.colBlocks = colBlocks;
        op.topk = topk;
        op.hidden = hidden;
        op.inter = inter;
        op.activation = activation;
        op.useAvx512 = useAvx512;
        if (workerUs) op.completed = &completed[i];
        pool->PushOp(activeWorkers[i].first, &op);
    }
    if (whileRunning) {
        try {
            whileRunning();
        } catch (...) {
            for (int i = 0; i < nWorkers; ++i) pool->Wait(activeWorkers[i].first);
            throw;
        }
    }
    for (int i = 0; i < nWorkers; ++i) {
        pool->Wait(activeWorkers[i].first);
    }
    if (workerUs)
        *workerUs = std::chrono::duration<double, std::micro>(*std::max_element(completed.begin(), completed.end()) - start).count();
}

// ============================================================================
// Ordinary Mode Grouped NVFP4_BLOCK_16_E4M3_PACKED (crossSwiglu) Prefill Engine
// - Zero weight repacking, zero expandInput/gateUpOutput/downOutput buffers.
// - 24-ZMM AVX512-BF16 vdpbf16ps + vpshufb int8 decode (up to 8.6 TFLOP/s, 336 GB/s).
// - NUMA multi-shard (numShards == 2): 1 PushOp/Wait, 1 mid-barrier, disjoint per-shard locks.
// - CPU single-shard (numShards == 1): 1 PushOp/Wait, ZERO mid-barrier, 12 KiB L1D stack midBf.
// ============================================================================
namespace {

static inline void SpinBarrier(PaddedAtomicInt &counter, int target) {
    counter.value.fetch_add(1, std::memory_order_acq_rel);
    while (counter.value.load(std::memory_order_acquire) < target) {
#if defined(__x86_64__) || defined(_M_X64)
        _mm_pause();
#endif
    }
}

static inline uint16_t FloatToBf16Rne(float v) {
    uint32_t u;
    std::memcpy(&u, &v, sizeof(u));
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

static inline void ConvertFp32ToBf16Range(const float *src, uint16_t *dst, size_t count) {
    size_t i = 0;
#if defined(__AVX512BF16__) && defined(__AVX512F__)
    for (; i + 32 <= count; i += 32) {
        const __m512 a = _mm512_loadu_ps(src + i);
        const __m512 b = _mm512_loadu_ps(src + i + 16);
        _mm512_storeu_si512(dst + i, (__m512i)_mm512_cvtne2ps_pbh(b, a));
    }
#endif
    for (; i < count; ++i) dst[i] = FloatToBf16Rne(src[i]);
}

#if defined(__AVX512BF16__) && defined(__AVX512F__)
static inline __m512bh DecodeTwoPackedBlocksToBf16(const uint8_t *blk0, const float *halfTable,
                                                   __m128i lut, __m128i mask0f) {
    uint64_t q0, q1;
    std::memcpy(&q0, blk0, sizeof(uint64_t));
    std::memcpy(&q1, blk0 + 9, sizeof(uint64_t));
    const __m128i raw = _mm_set_epi64x(static_cast<long long>(q1), static_cast<long long>(q0));
    const __m128i lo = _mm_and_si128(raw, mask0f);
    const __m128i hi = _mm_and_si128(_mm_srli_epi16(raw, 4), mask0f);
    const __m128i i0 = _mm_shuffle_epi8(lut, _mm_unpacklo_epi8(lo, hi));
    const __m128i i1 = _mm_shuffle_epi8(lut, _mm_unpackhi_epi8(lo, hi));
    const __m512 w0 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(i0)),
                                    _mm512_set1_ps(halfTable[blk0[8]]));
    const __m512 w1 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(i1)),
                                    _mm512_set1_ps(halfTable[blk0[17]]));
    return _mm512_cvtne2ps_pbh(w1, w0);
}

template <int NR>
static void PackedGateUpShardAVX512BF16(const uint8_t *gateShard, int pairCount, int interOffset,
                                        const uint16_t *bf16Input, int bf16Stride, const int *order, int topk,
                                        uint16_t *midBfDst, int midStride, int hidden) {
    static constexpr FP8E4M3ToFP32Manager e4m3;
    const __m128i lut = NVFP4LutI8();
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    const int hBlocks = hidden / 16;
    const size_t rowStride = sizeof(float) + size_t(hBlocks) * 9;

    const uint16_t *xp[NR];
    for (int r = 0; r < NR; ++r) {
        const int tok = order[r] / topk;
        xp[r] = bf16Input + size_t(tok) * bf16Stride;
    }

    float gGlobal = 1.0f, uGlobal = 1.0f;
    if (pairCount > 0) {
        std::memcpy(&gGlobal, gateShard, sizeof(float));
        std::memcpy(&uGlobal, gateShard + rowStride, sizeof(float));
    }
    alignas(64) float gTable[256], uTable[256];
    const __m512 gv = _mm512_set1_ps(0.5f * gGlobal), uv = _mm512_set1_ps(0.5f * uGlobal);
    for (int j = 0; j < 256; j += 16) {
        const __m512 v = _mm512_loadu_ps(e4m3.dict + j);
        _mm512_store_ps(gTable + j, _mm512_mul_ps(v, gv));
        _mm512_store_ps(uTable + j, _mm512_mul_ps(v, uv));
    }

    int i = 0;
    if constexpr (NR <= 6) {
        for (; i + 2 <= pairCount; i += 2) {
            const uint8_t *pG0 = gateShard + size_t(2 * i + 0) * rowStride + sizeof(float);
            const uint8_t *pU0 = gateShard + size_t(2 * i + 1) * rowStride + sizeof(float);
            const uint8_t *pG1 = gateShard + size_t(2 * i + 2) * rowStride + sizeof(float);
            const uint8_t *pU1 = gateShard + size_t(2 * i + 3) * rowStride + sizeof(float);
            __m512 aG0[NR], aU0[NR], aG1[NR], aU1[NR];
            for (int r = 0; r < NR; ++r) aG0[r] = aU0[r] = aG1[r] = aU1[r] = _mm512_setzero_ps();
            for (int b = 0; b < hBlocks; b += 2) {
                if (i + 3 < pairCount && (b & 7) == 0) {
                    _mm_prefetch(reinterpret_cast<const char *>(pG0 + 4 * rowStride + size_t(b) * 9), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char *>(pU0 + 4 * rowStride + size_t(b) * 9), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char *>(pG1 + 4 * rowStride + size_t(b) * 9), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char *>(pU1 + 4 * rowStride + size_t(b) * 9), _MM_HINT_T0);
                }
                const __m512bh wG0 = DecodeTwoPackedBlocksToBf16(pG0 + size_t(b) * 9, gTable, lut, mask0f);
                const __m512bh wU0 = DecodeTwoPackedBlocksToBf16(pU0 + size_t(b) * 9, uTable, lut, mask0f);
                const __m512bh wG1 = DecodeTwoPackedBlocksToBf16(pG1 + size_t(b) * 9, gTable, lut, mask0f);
                const __m512bh wU1 = DecodeTwoPackedBlocksToBf16(pU1 + size_t(b) * 9, uTable, lut, mask0f);
                for (int r = 0; r < NR; ++r) {
                    const __m512bh xv = (__m512bh)_mm512_loadu_si512(xp[r] + b * 16);
                    aG0[r] = _mm512_dpbf16_ps(aG0[r], xv, wG0);
                    aU0[r] = _mm512_dpbf16_ps(aU0[r], xv, wU0);
                    aG1[r] = _mm512_dpbf16_ps(aG1[r], xv, wG1);
                    aU1[r] = _mm512_dpbf16_ps(aU1[r], xv, wU1);
                }
            }
            float g0v[NR], u0v[NR], g1v[NR], u1v[NR];
            for (int r = 0; r < NR; ++r) {
                g0v[r] = _mm512_reduce_add_ps(aG0[r]);
                u0v[r] = _mm512_reduce_add_ps(aU0[r]);
                g1v[r] = _mm512_reduce_add_ps(aG1[r]);
                u1v[r] = _mm512_reduce_add_ps(aU1[r]);
            }
            for (int r = 0; r < NR; ++r) {
                midBfDst[size_t(r) * midStride + interOffset + i + 0] = FloatToBf16Rne((g0v[r] / (1.0f + std::exp(-g0v[r]))) * u0v[r]);
                midBfDst[size_t(r) * midStride + interOffset + i + 1] = FloatToBf16Rne((g1v[r] / (1.0f + std::exp(-g1v[r]))) * u1v[r]);
            }
        }
    }
    for (; i < pairCount; ++i) {
        const uint8_t *pG0 = gateShard + size_t(2 * i + 0) * rowStride + sizeof(float);
        const uint8_t *pU0 = gateShard + size_t(2 * i + 1) * rowStride + sizeof(float);
        __m512 aG0[NR], aU0[NR];
        for (int r = 0; r < NR; ++r) aG0[r] = aU0[r] = _mm512_setzero_ps();
        for (int b = 0; b < hBlocks; b += 2) {
            if (i + 1 < pairCount && (b & 7) == 0) {
                _mm_prefetch(reinterpret_cast<const char *>(pG0 + 2 * rowStride + size_t(b) * 9), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char *>(pU0 + 2 * rowStride + size_t(b) * 9), _MM_HINT_T0);
            }
            const __m512bh wG0 = DecodeTwoPackedBlocksToBf16(pG0 + size_t(b) * 9, gTable, lut, mask0f);
            const __m512bh wU0 = DecodeTwoPackedBlocksToBf16(pU0 + size_t(b) * 9, uTable, lut, mask0f);
            for (int r = 0; r < NR; ++r) {
                const __m512bh xv = (__m512bh)_mm512_loadu_si512(xp[r] + b * 16);
                aG0[r] = _mm512_dpbf16_ps(aG0[r], xv, wG0);
                aU0[r] = _mm512_dpbf16_ps(aU0[r], xv, wU0);
            }
        }
        float g0v[NR], u0v[NR];
        for (int r = 0; r < NR; ++r) {
            g0v[r] = _mm512_reduce_add_ps(aG0[r]);
            u0v[r] = _mm512_reduce_add_ps(aU0[r]);
        }
        for (int r = 0; r < NR; ++r) {
            midBfDst[size_t(r) * midStride + interOffset + i] = FloatToBf16Rne((g0v[r] / (1.0f + std::exp(-g0v[r]))) * u0v[r]);
        }
    }
}

template <int NR>
static void PackedDownShardAVX512BF16(const uint8_t *downShard, int outCount, int outOffset,
                                      const uint16_t *midBfSrc, int midStride,
                                      const int *order, const float *scores, float *output,
                                      PaddedSpinLock *locks, int shardLockIdx, int numShards,
                                      int topk, int hidden, int inter) {
    static constexpr FP8E4M3ToFP32Manager e4m3;
    const __m128i lut = NVFP4LutI8();
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    const int iBlocks = inter / 16;
    const size_t rowStride = sizeof(float) + size_t(iBlocks) * 9;

    float dGlobal = 1.0f;
    if (outCount > 0) std::memcpy(&dGlobal, downShard, sizeof(float));
    alignas(64) float dTable[256];
    const __m512 dv = _mm512_set1_ps(0.5f * dGlobal);
    for (int j = 0; j < 256; j += 16)
        _mm512_store_ps(dTable + j, _mm512_mul_ps(_mm512_loadu_ps(e4m3.dict + j), dv));

    int tok[NR];
    float sc[NR];
    for (int r = 0; r < NR; ++r) {
        tok[r] = order[r] / topk;
        sc[r] = scores[order[r]];
    }

    constexpr int kColTile = 512;
    alignas(64) float tileOut[NR * kColTile];
    for (int colBase = 0; colBase < outCount; colBase += kColTile) {
        const int width = std::min(kColTile, outCount - colBase);
        const int colEnd = colBase + width;
        int j = colBase;
        if constexpr (NR <= 6) {
            for (; j + 4 <= colEnd; j += 4) {
                const uint8_t *p0 = downShard + size_t(j + 0) * rowStride + sizeof(float);
                const uint8_t *p1 = downShard + size_t(j + 1) * rowStride + sizeof(float);
                const uint8_t *p2 = downShard + size_t(j + 2) * rowStride + sizeof(float);
                const uint8_t *p3 = downShard + size_t(j + 3) * rowStride + sizeof(float);
                if (j + 8 <= colEnd) {
                    _mm_prefetch(reinterpret_cast<const char *>(p0 + 4 * rowStride), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char *>(p1 + 4 * rowStride), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char *>(p2 + 4 * rowStride), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char *>(p3 + 4 * rowStride), _MM_HINT_T0);
                }
                __m512 a0[NR], a1[NR], a2[NR], a3[NR];
                for (int r = 0; r < NR; ++r) a0[r] = a1[r] = a2[r] = a3[r] = _mm512_setzero_ps();
                for (int b = 0; b < iBlocks; b += 2) {
                    const __m512bh w0 = DecodeTwoPackedBlocksToBf16(p0 + size_t(b) * 9, dTable, lut, mask0f);
                    const __m512bh w1 = DecodeTwoPackedBlocksToBf16(p1 + size_t(b) * 9, dTable, lut, mask0f);
                    const __m512bh w2 = DecodeTwoPackedBlocksToBf16(p2 + size_t(b) * 9, dTable, lut, mask0f);
                    const __m512bh w3 = DecodeTwoPackedBlocksToBf16(p3 + size_t(b) * 9, dTable, lut, mask0f);
                    for (int r = 0; r < NR; ++r) {
                        const __m512bh mv = (__m512bh)_mm512_loadu_si512(midBfSrc + size_t(r) * midStride + b * 16);
                        a0[r] = _mm512_dpbf16_ps(a0[r], mv, w0);
                        a1[r] = _mm512_dpbf16_ps(a1[r], mv, w1);
                        a2[r] = _mm512_dpbf16_ps(a2[r], mv, w2);
                        a3[r] = _mm512_dpbf16_ps(a3[r], mv, w3);
                    }
                }
                const int c = j - colBase;
                for (int r = 0; r < NR; ++r) {
                    tileOut[r * kColTile + c + 0] = _mm512_reduce_add_ps(a0[r]);
                    tileOut[r * kColTile + c + 1] = _mm512_reduce_add_ps(a1[r]);
                    tileOut[r * kColTile + c + 2] = _mm512_reduce_add_ps(a2[r]);
                    tileOut[r * kColTile + c + 3] = _mm512_reduce_add_ps(a3[r]);
                }
            }
        } else {
            for (; j + 2 <= colEnd; j += 2) {
                const uint8_t *p0 = downShard + size_t(j + 0) * rowStride + sizeof(float);
                const uint8_t *p1 = downShard + size_t(j + 1) * rowStride + sizeof(float);
                if (j + 6 <= colEnd) {
                    _mm_prefetch(reinterpret_cast<const char *>(p0 + 4 * rowStride), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char *>(p1 + 4 * rowStride), _MM_HINT_T0);
                }
                __m512 a0[NR], a1[NR];
                for (int r = 0; r < NR; ++r) a0[r] = a1[r] = _mm512_setzero_ps();
                for (int b = 0; b < iBlocks; b += 2) {
                    const __m512bh w0 = DecodeTwoPackedBlocksToBf16(p0 + size_t(b) * 9, dTable, lut, mask0f);
                    const __m512bh w1 = DecodeTwoPackedBlocksToBf16(p1 + size_t(b) * 9, dTable, lut, mask0f);
                    for (int r = 0; r < NR; ++r) {
                        const __m512bh mv = (__m512bh)_mm512_loadu_si512(midBfSrc + size_t(r) * midStride + b * 16);
                        a0[r] = _mm512_dpbf16_ps(a0[r], mv, w0);
                        a1[r] = _mm512_dpbf16_ps(a1[r], mv, w1);
                    }
                }
                const int c = j - colBase;
                for (int r = 0; r < NR; ++r) {
                    tileOut[r * kColTile + c + 0] = _mm512_reduce_add_ps(a0[r]);
                    tileOut[r * kColTile + c + 1] = _mm512_reduce_add_ps(a1[r]);
                }
            }
        }
        for (; j < colEnd; ++j) {
            const uint8_t *p0 = downShard + size_t(j) * rowStride + sizeof(float);
            __m512 a0[NR];
            for (int r = 0; r < NR; ++r) a0[r] = _mm512_setzero_ps();
            for (int b = 0; b < iBlocks; b += 2) {
                const __m512bh w0 = DecodeTwoPackedBlocksToBf16(p0 + size_t(b) * 9, dTable, lut, mask0f);
                for (int r = 0; r < NR; ++r) {
                    const __m512bh mv = (__m512bh)_mm512_loadu_si512(midBfSrc + size_t(r) * midStride + b * 16);
                    a0[r] = _mm512_dpbf16_ps(a0[r], mv, w0);
                }
            }
            const int c = j - colBase;
            for (int r = 0; r < NR; ++r) tileOut[r * kColTile + c] = _mm512_reduce_add_ps(a0[r]);
        }
        for (int r = 0; r < NR; ++r) {
            AccumulateRowLocked(locks, tok[r] * numShards + shardLockIdx,
                                output + size_t(tok[r]) * hidden + outOffset + colBase,
                                tileOut + size_t(r) * kColTile, width, sc[r]);
        }
    }
}
#endif

static void PackedGateUpFallback(const uint8_t *gateShard, int pairCount, int interOffset,
                                 const uint16_t *bf16Input, int bf16Stride, const int *order, int count, int topk,
                                 uint16_t *midBfDst, int midStride, int hidden) {
    static constexpr FP8E4M3ToFP32Manager e4m3;
    static constexpr float e2m1[16] = {0.f,.5f,1.f,1.5f,2.f,3.f,4.f,6.f,-0.f,-.5f,-1.f,-1.5f,-2.f,-3.f,-4.f,-6.f};
    const int hBlocks = hidden / 16;
    const size_t rowStride = sizeof(float) + size_t(hBlocks) * 9;
    auto dotRow = [&](const uint8_t *rowPtr, const uint16_t *xBf) -> float {
        float gs; std::memcpy(&gs, rowPtr, sizeof(float));
        const uint8_t *p = rowPtr + sizeof(float);
        float sum = 0.0f;
        for (int b = 0; b < hBlocks; ++b) {
            const float sc = e4m3.dict[p[8]] * gs;
            for (int k = 0; k < 8; ++k) {
                uint32_t u0 = uint32_t(xBf[b * 16 + k * 2 + 0]) << 16;
                uint32_t u1 = uint32_t(xBf[b * 16 + k * 2 + 1]) << 16;
                float x0, x1; std::memcpy(&x0, &u0, 4); std::memcpy(&x1, &u1, 4);
                sum += x0 * (e2m1[p[k] & 15] * sc) + x1 * (e2m1[p[k] >> 4] * sc);
            }
            p += 9;
        }
        return sum;
    };
    for (int r = 0; r < count; ++r) {
        const uint16_t *xBf = bf16Input + size_t(order[r] / topk) * bf16Stride;
        for (int i = 0; i < pairCount; ++i) {
            const float g = dotRow(gateShard + size_t(2 * i + 0) * rowStride, xBf);
            const float u = dotRow(gateShard + size_t(2 * i + 1) * rowStride, xBf);
            midBfDst[size_t(r) * midStride + interOffset + i] = FloatToBf16Rne((g / (1.0f + std::exp(-g))) * u);
        }
    }
}

static void PackedDownFallback(const uint8_t *downShard, int outCount, int outOffset,
                               const uint16_t *midBfSrc, int midStride,
                               const int *order, int count, const float *scores, float *output,
                               PaddedSpinLock *locks, int shardLockIdx, int numShards,
                               int topk, int hidden, int inter) {
    static constexpr FP8E4M3ToFP32Manager e4m3;
    static constexpr float e2m1[16] = {0.f,.5f,1.f,1.5f,2.f,3.f,4.f,6.f,-0.f,-.5f,-1.f,-1.5f,-2.f,-3.f,-4.f,-6.f};
    const int iBlocks = inter / 16;
    const size_t rowStride = sizeof(float) + size_t(iBlocks) * 9;
    std::vector<float> tmp(outCount);
    for (int r = 0; r < count; ++r) {
        const uint16_t *mBf = midBfSrc + size_t(r) * midStride;
        for (int j = 0; j < outCount; ++j) {
            const uint8_t *rowPtr = downShard + size_t(j) * rowStride;
            float gs; std::memcpy(&gs, rowPtr, sizeof(float));
            const uint8_t *p = rowPtr + sizeof(float);
            float sum = 0.0f;
            for (int b = 0; b < iBlocks; ++b) {
                const float sc = e4m3.dict[p[8]] * gs;
                for (int k = 0; k < 8; ++k) {
                    uint32_t u0 = uint32_t(mBf[b * 16 + k * 2 + 0]) << 16;
                    uint32_t u1 = uint32_t(mBf[b * 16 + k * 2 + 1]) << 16;
                    float x0, x1; std::memcpy(&x0, &u0, 4); std::memcpy(&x1, &u1, 4);
                    sum += x0 * (e2m1[p[k] & 15] * sc) + x1 * (e2m1[p[k] >> 4] * sc);
                }
                p += 9;
            }
            tmp[j] = sum;
        }
        const int tok = order[r] / topk;
        AccumulateRowLocked(locks, tok * numShards + shardLockIdx,
                            output + size_t(tok) * hidden + outOffset,
                            tmp.data(), outCount, scores[order[r]]);
    }
}

static void DispatchPackedGateUp(const uint8_t *gateShard, int pairCount, int interOffset,
                                 const uint16_t *bf16Input, int bf16Stride, const int *order, int count, int topk,
                                 uint16_t *midBfDst, int midStride, int hidden, bool useBf16Avx512) {
#if defined(__AVX512BF16__) && defined(__AVX512F__)
    if (useBf16Avx512 && (hidden & 31) == 0 && count >= 1 && count <= 12) {
        switch (count) {
            case  1: PackedGateUpShardAVX512BF16< 1>(gateShard, pairCount, interOffset, bf16Input, bf16Stride, order, topk, midBfDst, midStride, hidden); return;
            case  2: PackedGateUpShardAVX512BF16< 2>(gateShard, pairCount, interOffset, bf16Input, bf16Stride, order, topk, midBfDst, midStride, hidden); return;
            case  3: PackedGateUpShardAVX512BF16< 3>(gateShard, pairCount, interOffset, bf16Input, bf16Stride, order, topk, midBfDst, midStride, hidden); return;
            case  4: PackedGateUpShardAVX512BF16< 4>(gateShard, pairCount, interOffset, bf16Input, bf16Stride, order, topk, midBfDst, midStride, hidden); return;
            case  5: PackedGateUpShardAVX512BF16< 5>(gateShard, pairCount, interOffset, bf16Input, bf16Stride, order, topk, midBfDst, midStride, hidden); return;
            case  6: PackedGateUpShardAVX512BF16< 6>(gateShard, pairCount, interOffset, bf16Input, bf16Stride, order, topk, midBfDst, midStride, hidden); return;
            case  7: PackedGateUpShardAVX512BF16< 7>(gateShard, pairCount, interOffset, bf16Input, bf16Stride, order, topk, midBfDst, midStride, hidden); return;
            case  8: PackedGateUpShardAVX512BF16< 8>(gateShard, pairCount, interOffset, bf16Input, bf16Stride, order, topk, midBfDst, midStride, hidden); return;
            case  9: PackedGateUpShardAVX512BF16< 9>(gateShard, pairCount, interOffset, bf16Input, bf16Stride, order, topk, midBfDst, midStride, hidden); return;
            case 10: PackedGateUpShardAVX512BF16<10>(gateShard, pairCount, interOffset, bf16Input, bf16Stride, order, topk, midBfDst, midStride, hidden); return;
            case 11: PackedGateUpShardAVX512BF16<11>(gateShard, pairCount, interOffset, bf16Input, bf16Stride, order, topk, midBfDst, midStride, hidden); return;
            case 12: PackedGateUpShardAVX512BF16<12>(gateShard, pairCount, interOffset, bf16Input, bf16Stride, order, topk, midBfDst, midStride, hidden); return;
        }
    }
#endif
    PackedGateUpFallback(gateShard, pairCount, interOffset, bf16Input, bf16Stride, order, count, topk, midBfDst, midStride, hidden);
}

static void DispatchPackedDown(const uint8_t *downShard, int outCount, int outOffset,
                               const uint16_t *midBfSrc, int midStride,
                               const int *order, int count, const float *scores, float *output,
                               PaddedSpinLock *locks, int shardLockIdx, int numShards,
                               int topk, int hidden, int inter, bool useBf16Avx512) {
#if defined(__AVX512BF16__) && defined(__AVX512F__)
    if (useBf16Avx512 && (inter & 31) == 0 && count >= 1 && count <= 12) {
        switch (count) {
            case  1: PackedDownShardAVX512BF16< 1>(downShard, outCount, outOffset, midBfSrc, midStride, order, scores, output, locks, shardLockIdx, numShards, topk, hidden, inter); return;
            case  2: PackedDownShardAVX512BF16< 2>(downShard, outCount, outOffset, midBfSrc, midStride, order, scores, output, locks, shardLockIdx, numShards, topk, hidden, inter); return;
            case  3: PackedDownShardAVX512BF16< 3>(downShard, outCount, outOffset, midBfSrc, midStride, order, scores, output, locks, shardLockIdx, numShards, topk, hidden, inter); return;
            case  4: PackedDownShardAVX512BF16< 4>(downShard, outCount, outOffset, midBfSrc, midStride, order, scores, output, locks, shardLockIdx, numShards, topk, hidden, inter); return;
            case  5: PackedDownShardAVX512BF16< 5>(downShard, outCount, outOffset, midBfSrc, midStride, order, scores, output, locks, shardLockIdx, numShards, topk, hidden, inter); return;
            case  6: PackedDownShardAVX512BF16< 6>(downShard, outCount, outOffset, midBfSrc, midStride, order, scores, output, locks, shardLockIdx, numShards, topk, hidden, inter); return;
            case  7: PackedDownShardAVX512BF16< 7>(downShard, outCount, outOffset, midBfSrc, midStride, order, scores, output, locks, shardLockIdx, numShards, topk, hidden, inter); return;
            case  8: PackedDownShardAVX512BF16< 8>(downShard, outCount, outOffset, midBfSrc, midStride, order, scores, output, locks, shardLockIdx, numShards, topk, hidden, inter); return;
            case  9: PackedDownShardAVX512BF16< 9>(downShard, outCount, outOffset, midBfSrc, midStride, order, scores, output, locks, shardLockIdx, numShards, topk, hidden, inter); return;
            case 10: PackedDownShardAVX512BF16<10>(downShard, outCount, outOffset, midBfSrc, midStride, order, scores, output, locks, shardLockIdx, numShards, topk, hidden, inter); return;
            case 11: PackedDownShardAVX512BF16<11>(downShard, outCount, outOffset, midBfSrc, midStride, order, scores, output, locks, shardLockIdx, numShards, topk, hidden, inter); return;
            case 12: PackedDownShardAVX512BF16<12>(downShard, outCount, outOffset, midBfSrc, midStride, order, scores, output, locks, shardLockIdx, numShards, topk, hidden, inter); return;
        }
    }
#endif
    PackedDownFallback(downShard, outCount, outOffset, midBfSrc, midStride, order, count, scores, output, locks, shardLockIdx, numShards, topk, hidden, inter);
}

struct PackedPrefillWorkerOp : MultiThreadBaseOp {
    const std::vector<HostNVFP4PackedPrefillTask> *tasks;
    const std::vector<int> *taskOrder;
    PaddedAtomicInt *gateCursors;
    PaddedAtomicInt *downCursors;
    PaddedAtomicInt *bar0;
    PaddedAtomicInt *bar1;
    int workerIdx;
    int totalWorkers;
    int numShards;
    int myShard;
    const float *input;
    uint16_t *bf16Input;
    int bf16Stride;
    uint16_t *midBf;
    const float *scores;
    float *output;
    PaddedSpinLock *locks;
    int rows, topk, hidden, inter;
    bool useBf16Avx512;

    void Run() override {
        const int rBegin = (rows * workerIdx) / totalWorkers;
        const int rEnd = (rows * (workerIdx + 1)) / totalWorkers;
        if (rEnd > rBegin) {
            const size_t off = size_t(rBegin) * hidden;
            const size_t cnt = size_t(rEnd - rBegin) * hidden;
            if (bf16Stride == hidden) {
                ConvertFp32ToBf16Range(input + off, bf16Input + off, cnt);
            } else {
                for (int r = rBegin; r < rEnd; ++r)
                    ConvertFp32ToBf16Range(input + size_t(r) * hidden, bf16Input + size_t(r) * bf16Stride, size_t(hidden));
            }
            std::memset(output + off, 0, cnt * sizeof(float));
        }
        SpinBarrier(*bar0, totalWorkers);

        const int totalTasks = int(tasks->size());
        if (numShards == 1) {
            alignas(64) uint16_t stackMid[12 * 512];
            std::vector<uint16_t> heapMid;
            while (true) {
                const int idx = gateCursors[0].value.fetch_add(1, std::memory_order_relaxed);
                if (idx >= totalTasks) break;
                const auto &t = (*tasks)[(*taskOrder)[idx]];
                uint16_t *mPtr = stackMid;
                if (t.count * inter > 12 * 512) {
                    heapMid.resize(size_t(t.count) * inter);
                    mPtr = heapMid.data();
                }
                DispatchPackedGateUp(t.gateShards[0], inter, 0, bf16Input, bf16Stride, t.order, t.count, topk,
                                     mPtr, inter, hidden, useBf16Avx512);
                DispatchPackedDown(t.downShards[0], hidden, 0, mPtr, inter, t.order, t.count,
                                   scores, output, locks, 0, 1, topk, hidden, inter, useBf16Avx512);
            }
            return;
        }

        const int pairPerShard = inter / numShards;
        const int outPerShard = hidden / numShards;
        const int prefShard = myShard >= 0 ? myShard : (workerIdx % numShards);

        for (int off = 0; off < numShards; ++off) {
            const int s = (prefShard + off) % numShards;
            while (true) {
                const int idx = gateCursors[s].value.fetch_add(1, std::memory_order_relaxed);
                if (idx >= totalTasks) break;
                const auto &t = (*tasks)[(*taskOrder)[idx]];
                DispatchPackedGateUp(t.gateShards[s], pairPerShard, s * pairPerShard,
                                     bf16Input, bf16Stride, t.order, t.count, topk,
                                     midBf + size_t(t.routeOffset) * inter, inter, hidden, useBf16Avx512);
            }
        }
        SpinBarrier(*bar1, totalWorkers);

        for (int off = 0; off < numShards; ++off) {
            const int s = (prefShard + off) % numShards;
            while (true) {
                const int idx = downCursors[s].value.fetch_add(1, std::memory_order_relaxed);
                if (idx >= totalTasks) break;
                const auto &t = (*tasks)[(*taskOrder)[idx]];
                DispatchPackedDown(t.downShards[s], outPerShard, s * outPerShard,
                                   midBf + size_t(t.routeOffset) * inter, inter,
                                   t.order, t.count, scores, output, locks, s, numShards,
                                   topk, hidden, inter, useBf16Avx512);
            }
        }
    }
};
} // namespace

void HostNVFP4PackedPrefillGrouped(const std::vector<HostNVFP4PackedPrefillTask> &tasks,
                                   int totalCpuRoutes,
                                   const float *input, const float *scores, float *output,
                                   int rows, int topk, int hidden, int inter,
                                   const std::vector<std::vector<int>> &numaWorkers,
                                   const std::function<void()> &whileRunning) {
    if (tasks.empty() || rows <= 0 || hidden <= 0 || inter <= 0) {
        if (whileRunning) whileRunning();
        return;
    }
    extern CPUInstructInfo cpuInstructInfo;
#if defined(__AVX512BF16__) && defined(__AVX512F__)
    const bool useBf16Avx512 = cpuInstructInfo.hasAVX512BF16 && cpuInstructInfo.hasAVX512F;
#else
    const bool useBf16Avx512 = false;
#endif
    const int numShards = tasks[0].numShards;

    static thread_local std::vector<uint16_t> bf16Input;
    static thread_local std::vector<uint16_t> midBf;
    static thread_local std::unique_ptr<PaddedSpinLock[]> lockBuf;
    static thread_local int lockCap = 0;
    const int bf16Stride = (((hidden * int(sizeof(uint16_t))) & 4095) == 0) ? (hidden + 32) : hidden;
    if (bf16Input.size() < size_t(rows) * bf16Stride) bf16Input.resize(size_t(rows) * bf16Stride);
    if (numShards > 1 && midBf.size() < size_t(totalCpuRoutes) * inter)
        midBf.resize(size_t(totalCpuRoutes) * inter);
    if (lockCap < rows * numShards) {
        lockBuf.reset(new PaddedSpinLock[rows * numShards]);
        lockCap = rows * numShards;
    }

    auto *pool = GetAlivePool();
    std::vector<std::pair<int, int>> activeWorkers;
    if (pool) {
        if (numShards > 1 && int(numaWorkers.size()) == numShards) {
            for (int n = 0; n < numShards; ++n)
                for (int tid : numaWorkers[n])
                    activeWorkers.push_back({tid, n});
        }
        if (activeWorkers.empty()) {
            const auto interval = pool->curActivateThreadInterval;
            const int count = interval.second - interval.first;
            for (int i = 0; i < count; ++i)
                activeWorkers.push_back({interval.first + i, -1});
        }
    }
    const int nWorkers = int(activeWorkers.size());
    if (!pool || nWorkers <= 1) {
        if (whileRunning) whileRunning();
        ConvertFp32ToBf16Range(input, bf16Input.data(), size_t(rows) * hidden);
        std::memset(output, 0, size_t(rows) * hidden * sizeof(float));
        const int pairPerShard = inter / numShards, outPerShard = hidden / numShards;
        for (const auto &t : tasks) {
            for (int s = 0; s < numShards; ++s) {
                DispatchPackedGateUp(t.gateShards[s], pairPerShard, s * pairPerShard,
                                     bf16Input.data(), hidden, t.order, t.count, topk,
                                     midBf.data() + size_t(t.routeOffset) * inter, inter, hidden, useBf16Avx512);
            }
            for (int s = 0; s < numShards; ++s) {
                DispatchPackedDown(t.downShards[s], outPerShard, s * outPerShard,
                                   midBf.data() + size_t(t.routeOffset) * inter, inter,
                                   t.order, t.count, scores, output, lockBuf.get(), s, numShards,
                                   topk, hidden, inter, useBf16Avx512);
            }
        }
        return;
    }

    std::vector<int> taskOrder(tasks.size());
    for (int i = 0; i < int(tasks.size()); ++i) taskOrder[i] = i;
    std::stable_sort(taskOrder.begin(), taskOrder.end(), [&](int a, int b) {
        return tasks[a].count > tasks[b].count;
    });
    std::unique_ptr<PaddedAtomicInt[]> gateCursors(new PaddedAtomicInt[numShards]);
    std::unique_ptr<PaddedAtomicInt[]> downCursors(new PaddedAtomicInt[numShards]);
    PaddedAtomicInt bar0, bar1;
    std::vector<PackedPrefillWorkerOp> ops(nWorkers);
    for (int i = 0; i < nWorkers; ++i) {
        auto &op = ops[i];
        op.tasks = &tasks;
        op.taskOrder = &taskOrder;
        op.gateCursors = gateCursors.get();
        op.downCursors = downCursors.get();
        op.bar0 = &bar0;
        op.bar1 = &bar1;
        op.workerIdx = i;
        op.totalWorkers = nWorkers;
        op.numShards = numShards;
        op.myShard = activeWorkers[i].second;
        op.input = input;
        op.bf16Input = bf16Input.data();
        op.bf16Stride = bf16Stride;
        op.midBf = numShards > 1 ? midBf.data() : nullptr;
        op.scores = scores;
        op.output = output;
        op.locks = lockBuf.get();
        op.rows = rows;
        op.topk = topk;
        op.hidden = hidden;
        op.inter = inter;
        op.useBf16Avx512 = useBf16Avx512;
        pool->PushOp(activeWorkers[i].first, &op);
    }
    if (whileRunning) {
        try {
            whileRunning();
        } catch (...) {
            for (int i = 0; i < nWorkers; ++i) pool->Wait(activeWorkers[i].first);
            throw;
        }
    }
    for (int i = 0; i < nWorkers; ++i) {
        pool->Wait(activeWorkers[i].first);
    }
}
}
