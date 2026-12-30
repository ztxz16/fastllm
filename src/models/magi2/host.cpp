#include "host.h"
#ifdef MAGI_CPU_BF16
#include <immintrin.h>
#include <sys/mman.h>
#include <cmath>
#include <algorithm>
#include <cstring>

#include <numeric>
namespace fastllm::magi2 {
namespace {
using U = uint8_t;
using BF = uint16_t;
float decode8(int x) {
    int exp = (x >> 3) & 15, m = x & 7;
    return ldexpf(exp ? 1 + m / 8.f : m / 8.f, exp ? exp - 7 : -6) * (x & 128 ? -1 : 1);
}
float fp(BF x) {
    uint32_t bits = uint32_t(x) << 16;
    float y;
    memcpy(&y, &bits, 4);
    return y;
}
BF bf(float x) {
    uint32_t bits;
    memcpy(&bits, &x, 4);
    return (bits + 0x7fff + ((bits >> 16) & 1)) >> 16;
}
struct Bank {
    const U *w, *s;
    float g[256], scales[256];
    Bank(const Checkpoint &ck, const string &prefix, string name, int head) {
        string p = prefix + "W_" + name;
        w = (const U *)ck.at(p + ".weight").data;
        s = (const U *)ck.at(p + ".weight_scale").data;
        memcpy(g, ck.at(p + ".weight_scale_2").data + head * sizeof(g), sizeof(g));
        auto stride = size_t(256) * 512 * 2048 * (name == "down" ? 1 : 2);
        w += stride * head / 2;
        s += stride * head / 16;
        for (int i = 0; i < 256; i++)
            scales[i] = decode8(i);
    }
};
// Decode one 32-column tile into pairs consumed by VDPBF16PS. Only a
// private 32- or 128-KiB tile per worker is widened at a time.
void block(const Bank &b, int e, int row, int k, uint32_t *dst) {
    auto table = _mm512_setr_ps(0, .5, 1, 1.5, 2, 3, 4, 6, -0.f, -.5, -1, -1.5, -2, -3, -4, -6);
    auto stride = _mm256_setr_epi32(0, 32, 64, 96, 128, 160, 192, 224);
    for (int j = 0; j < 32; j++) {
        int a = row + j;
        auto w = b.w + size_t(a) * k / 2;
        auto s = b.s + (a / 128) * (k / 64) * 512 + (a % 32) * 16 + (a / 32 % 4) * 4;
        for (int l = 0; l < k / 16; l++) {
            auto bytes = _mm_loadl_epi64((__m128i *)(w + l * 8));
            auto idx = _mm_and_si128(_mm_unpacklo_epi8(_mm_srli_epi16(bytes, 4), bytes), _mm_set1_epi8(15));
            auto v = _mm512_permutexvar_ps(_mm512_cvtepu8_epi32(idx), table);
            float scale = b.g[e] * b.scales[s[l / 4 * 512 + l % 4]];
            auto pack = (__m256i)_mm512_cvtneps_pbh(_mm512_mul_ps(v, _mm512_set1_ps(scale)));
            _mm256_i32scatter_epi32(dst + l * 256 + j, stride, pack, 4);
        }
    }
}
template <int M> void kernel(const BF *x, const uint32_t *w, BF *y, int n, int k, int count) {
    __m512 acc[M][2];
    for (int i = 0; i < M; i++)
        acc[i][0] = acc[i][1] = _mm512_setzero_ps();
    for (int t = 0; t < k / 2; t++) {
        __m512bh a = (__m512bh)_mm512_load_si512(w + t * 32), b = (__m512bh)_mm512_load_si512(w + t * 32 + 16);
#pragma GCC unroll 12
        for (int i = 0; i < M; i++) {
            uint32_t pair;
            memcpy(&pair, x + (i < count ? i : 0) * k + t * 2, 4);
            __m512bh v = (__m512bh)_mm512_set1_epi32(pair);
            acc[i][0] = _mm512_dpbf16_ps(acc[i][0], v, a);
            acc[i][1] = _mm512_dpbf16_ps(acc[i][1], v, b);
        }
    }
    for (int i = 0; i < count; i++)
        _mm512_storeu_si512(y + i * n, (__m512i)_mm512_cvtne2ps_pbh(acc[i][1], acc[i][0]));
}

// Full BF16 input domain. Preserve the original gate arithmetic.
struct Activation {
    float values[65536];
    Activation() {
        for (int i = 0; i < 65536; ++i) {
            float a = std::min(7.f, fp(i));
            values[i] = a * (1.f / (1.f + expf(-1.702f * a)));
        }
    }
};
inline void activate(const float *lut, const BF *a, const BF *b, BF *y) {
    auto part = [&](int t) {
        auto ix = _mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i *)(a + t)));
        auto g = _mm512_i32gather_ps(ix, lut, 4);
        auto x = _mm512_cvtpbh_ps((__m256bh)_mm256_loadu_si256((const __m256i *)(b + t)));
        auto v = _mm512_min_ps(_mm512_set1_ps(7), _mm512_max_ps(_mm512_set1_ps(-7), x));
        return _mm512_mul_ps(g, _mm512_add_ps(v, _mm512_set1_ps(1)));
    };
    _mm512_storeu_si512(y, (__m512i)_mm512_cvtne2ps_pbh(part(16), part(0)));
}

void computeExperts(const Bank &upBank, const Bank &downBank, const int *offsets, const BF *x, BF *hidden, BF *y,
                    int threads) {
    constexpr int M = 10;
    static const Activation table;
    int order[256], count = 0;
    for (int e = 0; e < 256; e++)
        if (offsets[e + 1] != offsets[e])
            order[count++] = e;
    std::sort(order, order + count,
              [&](int a, int b) { return offsets[a + 1] - offsets[a] > offsets[b + 1] - offsets[b]; });
#pragma omp parallel num_threads(threads)
    {
        // The same private storage holds two W1 tiles or one W2 tile.
        alignas(64) uint32_t tmp[2048 / 2 * 32];
        alignas(64) BF g[M * 32], u[M * 32];
        uint32_t *gate = tmp, *up = tmp + 512 / 2 * 32;
#pragma omp for schedule(dynamic, 2)
        for (int j = 0; j < count * 64; j++) {
            int e = order[j / 64], r = j * 32 % 2048;
            block(upBank, e, e * 4096 + r, 512, gate);
            block(upBank, e, e * 4096 + r + 2048, 512, up);
            for (int i = offsets[e]; i < offsets[e + 1]; i += M) {
                auto src = x + size_t(i) * 512;
                int m = std::min(M, offsets[e + 1] - i);
                kernel<M>(src, gate, g, 32, 512, m);
                kernel<M>(src, up, u, 32, 512, m);
                for (int t = 0; t < m; t++)
                    activate(table.values, g + t * 32, u + t * 32, hidden + size_t(i + t) * 2048 + r);
            }
        }
#pragma omp for schedule(dynamic, 2)
        for (int j = 0; j < count * 16; j++) {
            int e = order[j / 16], r = j * 32 % 512;
            block(downBank, e, e * 512 + r, 2048, tmp);
            for (int i = offsets[e]; i < offsets[e + 1]; i += M)
                kernel<M>(hidden + size_t(i) * 2048, tmp, y + size_t(i) * 512 + r, 512, 2048,
                          std::min(M, offsets[e + 1] - i));
        }
    }
}
BF *allocate(size_t n) {
    constexpr size_t huge = 2 * 1024 * 1024;
    size_t bytes = n * sizeof(BF);
    size_t align = bytes >= huge ? huge : 64;
    bytes = (bytes + align - 1) / align * align;
    auto p = static_cast<BF *>(std::aligned_alloc(align, bytes));
    if (!p)
        throw std::bad_alloc();
    if (align == huge)
        madvise(p, bytes, MADV_HUGEPAGE);
    return p;
}
} // namespace
void HostBatch::compute(const Checkpoint &ck, const string &prefix) {
    constexpr int chunk = 24576;
    if (!packed) {
        size_t capacity = std::min(rows, chunk) * 8;
        perm.resize(capacity);
        hidden.reset(allocate(capacity * 2048));
        result.reset(allocate(capacity * 512));
        packed.reset(allocate(capacity * 512));
    }
    for (int h = 0; h < heads; ++h) {
        Bank up(ck, prefix, "gate_up", 16 - heads + h), down(ck, prefix, "down", 16 - heads + h);
        for (int start = 0; start < rows; start += chunk) {
            int m = std::min(rows - start, chunk), n = m * 8;
            size_t base = (size_t(h) * rows + start) * 8;
            int offsets[257] = {};
            for (int i = 0; i < n; i++)
                ++offsets[ids[base + i] + 1];
            std::partial_sum(offsets, offsets + 257, offsets);
            int next[256];
            std::copy_n(offsets, 256, next);
            for (int i = 0; i < n; ++i)
                perm[i] = next[ids[base + i]]++;
#pragma omp parallel for num_threads(threads)
            for (int i = 0; i < n; i++) {
                auto src = input.data() + (size_t(start + i / 8) * heads + h) * 512;
                memcpy(packed.get() + size_t(perm[i]) * 512, src, 512 * sizeof(BF));
            }
            computeExperts(up, down, offsets, packed.get(), hidden.get(), result.get(), threads);
#pragma omp parallel for num_threads(threads)
            for (int i = 0; i < m; i++) {
                auto dst = output.data() + (size_t(start + i) * heads + h) * 512;
                for (int j = 0; j < 512; ++j) {
                    float a = 0;
                    for (int k = 0; k < 8; k++)
                        a += probs[base + i * 8 + k] * fp(result[perm[i * 8 + k] * 512 + j]);
                    dst[j] = bf(a);
                }
            }
        }
    }
}
} // namespace fastllm::magi2
#else
void fastllm::magi2::HostBatch::compute(const Checkpoint &, const string &) {
    throw std::runtime_error("CPU experts require the AVX-512 BF16 build");
}
#endif
