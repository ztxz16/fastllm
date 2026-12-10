#include "utils/host_nvfp4.h"
#include "devices/cpu/cpudevice.h"
#include "utils.h"
#if defined(__AVX2__) && (defined(_MSC_VER) || (defined(__F16C__) && defined(__FMA__)))
#include <immintrin.h>
#ifndef _MSC_VER
#include <cpuid.h>
#endif
#define FASTLLM_HOST_NVFP4_AVX2 1
#endif
#include <algorithm>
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

}
