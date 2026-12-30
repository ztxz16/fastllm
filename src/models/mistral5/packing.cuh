#pragma once
#include "device.cuh"

namespace fastllm::mistral5 {

// Re-encode the already rounded E4M3 inputs for cuBLASLt. A smaller
// power-of-two scale can be used losslessly when a group has headroom.
// The scale plane follows the data in 128-row by 4-block tiles.
inline size_t packedBytes(int rows, int cols) {
    return size_t(rows) * cols + size_t((rows + 127) / 128) * 128 * (cols / 32);
}

static __global__ void PackDense(const BF *input, unsigned char *out, int rows, int cols) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * cols / 8) return;
    int row = i / (cols / 8), col = i % (cols / 8) * 8;
    Vec8 a = reinterpret_cast<const Vec8 *>(input)[i];
    float x[8], m = 0.f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        x[j] = float(a.a[j]);
        m = fmaxf(m, fabsf(x[j]));
    }
    m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, 2));
    m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, 1));
    float scale = m ? scale8(m) : 1.f;
    float inv = 1.f / scale;
    #pragma unroll
    for (float &v : x) v *= inv;
    __nv_fp8x4_e4m3 lo(make_float4(x[0], x[1], x[2], x[3]));
    __nv_fp8x4_e4m3 hi(make_float4(x[4], x[5], x[6], x[7]));
    reinterpret_cast<uint2 *>(out)[i] = make_uint2(lo.__x, hi.__x);
    if (!(i % 4)) {
        int offset = scaleIndex(row, col, cols);
        out[rows * cols + offset] = __float_as_uint(scale) >> 23;
    }
}

template<bool Check = false>
__global__ void ExpandDense(const unsigned char *packed, BF *dst, int rows, int cols, int first, int count,
                            int *bad = nullptr) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count * cols / 8) return;
    int pos = first * cols / 8 + i;
    uint2 q = reinterpret_cast<const uint2 *>(packed)[pos];
    int scale = packed[rows * cols + scaleIndex(pos * 8 / cols, pos * 8 % cols, cols)];
    Vec8 a;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 v = expandPair((j < 2 ? q.x : q.y) >> (16 * (j % 2)), scale);
        a.a[j * 2] = BF(v.x);
        a.a[j * 2 + 1] = BF(v.y);
        if constexpr (Check) {
            BF *p = dst + 8 * i + 2 * j;
#if CUDART_VERSION >= 13050 && defined(__CUDA_ARCH_FAMILY_SPECIFIC__) && __CUDA_ARCH__ / 10 == 120
            // Reject any underflow or other mismatch in the decode instruction.
            unsigned short bits = (j < 2 ? q.x : q.y) >> (16 * (j % 2));
            if (scaledPair(bits, scale) != *reinterpret_cast<const unsigned *>(p)) atomicExch(bad, 1);
#endif
            if (scale >= 247 || __float_as_uint(float(p[0])) != __float_as_uint(v.x) ||
                __float_as_uint(float(p[1])) != __float_as_uint(v.y)) atomicExch(bad, 1);
        }
    }
    if constexpr (!Check) reinterpret_cast<Vec8 *>(dst)[i] = a;
}

template<bool FixedPitch = false>
static __global__ void InspectVocab(const unsigned short *input, VocabHead::Row *layout) {
    __shared__ unsigned mask;
    int row = blockIdx.x, t = threadIdx.x;
    if (!t) mask = 0;
    __syncthreads();
    for (int b = 0; b < VocabHead::Blocks; ++b) {
        unsigned e = (input[row * Hidden + b * 256 + t] >> 7) & 255;
        if (e - VocabHead::MinExponent >= 16) atomicOr(&mask, 1u << b);
    }
    __syncthreads();
    // Fixed-pitch rows keep their original byte range across format
    // changes. Offsets are in 128-byte units, i.e. 64 BF16 elements.
    if (!t) layout[row] = {mask, FixedPitch ? unsigned(row * (Hidden / 64)) : 0u};
}

template<bool InPlace = false>
static __global__ void PackVocab(const unsigned short *input, const VocabHead::Row *layout, unsigned *data) {
    int row = blockIdx.x, block = threadIdx.x / 32, lane = threadIdx.x & 31;
    auto meta = layout[row];
    unsigned *dst = data + meta.start(block);
    const auto *src = input + row * Hidden + block * 256 + lane * 8;
    // Keep the low byte and encode the three low exponent bits of the
    // high byte relative to the common range. The signs occupy bits 7
    // and 3. For outliers, the remaining four bits are a lossless XOR.
    constexpr unsigned bias = VocabHead::MinExponent / 2;
    unsigned lo = 0, hi = 0, codes = 0, extra = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        unsigned a = src[i], b = src[i + 4];
        lo |= (a & 255) << (8 * i);
        hi |= (b & 255) << (8 * i);
        a >>= 8;
        b >>= 8;
        unsigned x = ((a - bias) & 7) | (a & 128);
        unsigned y = ((b - bias) & 7) | (b & 128);
        codes |= (x | ((y & 7) << 4) | ((y & 128) >> 4)) << (8 * i);
        extra |= (((a ^ (x + bias)) >> 3) | ((b ^ (y + bias)) << 1)) << (8 * i);
    }
    // One CTA owns the entire row. Read every source byte before
    // overwriting any of it in the fixed-pitch layout.
    if constexpr (InPlace) __syncthreads();
    reinterpret_cast<uint2 *>(dst)[lane] = make_uint2(lo, hi);
    dst[64 + lane] = codes;
    if (meta.exceptions & (1u << block)) data[meta.correction(block) + lane] = extra;
    if constexpr (InPlace) {
        if (block >= __popc(meta.exceptions))
            data[meta.start(VocabHead::Blocks) + 32 * block + lane] = 0;
    }
}

// Restore four high bytes per word without carries across byte boundaries.
// The two main loads depend only on the row offset, even for outliers.
__device__ inline uint4 rowPairs(PackedRows head, PackedRows::Row meta, int block, int lane) {
    static_assert(PackedRows::MinExponent % 2 == 0 && PackedRows::MinExponent <= 240);
    constexpr unsigned bias = (PackedRows::MinExponent / 2) * 0x01010101u;
    const unsigned *src = head.data + meta.start(block);
    uint2 low = reinterpret_cast<const uint2 *>(src)[lane];
    unsigned codes = src[64 + lane];
    unsigned a = (codes & 0x87878787u) + bias;
    unsigned b = (((codes >> 4) & 0x07070707u) | ((codes << 4) & 0x80808080u)) + bias;
    if (meta.exceptions & (1u << block)) {
        unsigned extra = head.data[meta.correction(block) + lane];
        a ^= (extra << 3) & 0x78787878u;
        b ^= (extra >> 1) & 0x78787878u;
    }
    return make_uint4(__byte_perm(low.x, a, 0x5140), __byte_perm(low.x, a, 0x7362),
                      __byte_perm(low.y, b, 0x5140), __byte_perm(low.y, b, 0x7362));
}

// Validate the exact decoder used by both projection and expansion
// before retiring the source. Do not materialize another BF16 matrix.
static __global__ void CheckRows(const unsigned short *input, PackedRows packed, unsigned *failed) {
    int b = threadIdx.x / 32, lane = threadIdx.x & 31;
    uint4 x = rowPairs(packed, packed.rows[blockIdx.x], b, lane);
    uint4 ref = reinterpret_cast<const uint4 *>(input + blockIdx.x * Hidden)[threadIdx.x];
    if (x.x != ref.x || x.y != ref.y || x.z != ref.z || x.w != ref.w) atomicExch(failed, 1u);
}

} // namespace fastllm::mistral5
