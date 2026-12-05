#pragma once

// Narrow, compensated NVFP4 projections. The two activation components
// use the same native weight tile; each warp keeps both FP32 products until the
// final FP16 rounding and fused epilogue.
namespace fastllm_native_prefill::narrow_fp4 {
constexpr int rows = 32, columns = 64, threads = 128;
constexpr int tileRows = 2 * rows + columns;
template<int depth> constexpr int stageBytes = tileRows * (depth / 2 + depth / 16);
template<int depth> constexpr int sharedBytes = 2 * stageBytes<depth>;

template<int depth> __device__ __forceinline__ int CodeOffset(int row, int byte) {
    // XOR the 16-byte segments to keep matrix loads on separate shared banks.
    return row * (depth / 2) + ((byte / 16) ^ (row % (depth / 32))) * 16;
}

template<bool Gate, int depth> __device__ __forceinline__ void Stage(uint8_t *shared, const uint8_t *codes, const uint8_t *scales,
                                      const uint8_t *weight, const uint8_t *weightScales,
                                      int column, int tile, int n, int k) {
    constexpr int segments = depth / 32, scaleWords = depth / 64;
    for (int i = threadIdx.x; i < tileRows * segments; i += threads) {
        const int row = i / segments, byte = (i % segments) * 16;
        const bool input = row < 2 * rows;
        const int local = row - 2 * rows;
        const int sourceRow = input ? row : column + (Gate ? local % 32 + (local / 32) * (n / 2) : local);
        const uint8_t *src = (input ? codes : weight) + size_t(sourceRow) * (k / 2) + tile * (depth / 2) + byte;
        unsigned dst = fresh_nvfp4::smem(shared + CodeOffset<depth>(row, byte));
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src) : "memory");
    }
    uint8_t *sharedScales = shared + tileRows * (depth / 2);
    for (int i = threadIdx.x; i < tileRows * scaleWords; i += threads) {
        const int row = i / scaleWords, group = tile * (depth / 16) + (i % scaleWords) * 4;
        const bool input = row < 2 * rows;
        const int local = row - 2 * rows;
        const int sourceRow = input ? row : column + (Gate ? local % 32 + (local / 32) * (n / 2) : local);
        const uint8_t *src = (input ? scales : weightScales) + fresh_nvfp4::bsindex(sourceRow, group, k);
        unsigned dst = fresh_nvfp4::smem(sharedScales + i * 4);
        asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" :: "r"(dst), "l"(src) : "memory");
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}

template<bool Gate> static __global__ void Project(const uint8_t *codes, const uint8_t *scales, const uint8_t *weight,
                               const uint8_t *weightScales, const float *rowScales, const float *weightGlobal,
                               half *output, int m, int n, int k, bool addResidual) {
    extern __shared__ __align__(16) uint8_t buffer[];
    constexpr int depth = Gate ? 256 : 512;
    const int column = blockIdx.x * (Gate ? columns / 2 : columns), warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int warpRow = (warp / 2) * 16, warpColumn = (warp % 2) * (Gate ? 16 : 32);
    float acc[2][4][4] = {};
    Stage<Gate, depth>(buffer, codes, scales, weight, weightScales, column, 0, n, k);
    for (int tile = 0; tile < k / depth; ++tile) {
        uint8_t *shared = buffer + (tile % 2) * stageBytes<depth>;
        if (tile + 1 < k / depth) {
            Stage<Gate, depth>(buffer + ((tile + 1) % 2) * stageBytes<depth>, codes, scales, weight, weightScales, column, tile + 1, n, k);
            asm volatile("cp.async.wait_group 1;" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
        }
        __syncthreads();
        const auto *sf = reinterpret_cast<const unsigned *>(shared + tileRows * (depth / 2));
#pragma unroll
        for (int t = 0; t < depth / 64; ++t) {
            unsigned b[4][2], sb[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int row = 2 * rows + warpColumn + (Gate ? (j % 2) * 8 + (j / 2) * 32 : j * 8);
                unsigned ptr = fresh_nvfp4::smem(shared + CodeOffset<depth>(row + lane % 8, t * 32 + ((lane / 8) % 2) * 16));
                asm("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];" : "=r"(b[j][0]), "=r"(b[j][1]) : "r"(ptr));
                sb[j] = sf[(row + lane / 4) * (depth / 64) + t];
            }
#pragma unroll
            for (int component = 0; component < 2; ++component) {
                const int row = warpRow + component * rows;
                unsigned a[4], ptr = fresh_nvfp4::smem(shared + CodeOffset<depth>(row + lane % 16, t * 32 + (lane / 16) * 16));
                asm("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                    : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3]) : "r"(ptr));
                unsigned sa = sf[(row + lane / 4 + (lane & 1) * 8) * (depth / 64) + t];
#pragma unroll
                for (int j = 0; j < 4; ++j) fresh_nvfp4::mma(acc[component][j], a, b[j], sa, sb[j]);
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int row = warpRow + lane / 4 + h * 8;
        if (row >= m) continue;
        float scale = rowScales[row] * (*weightGlobal / 128.f);
#pragma unroll
        for (int j = 0; j < (Gate ? 2 : 4); ++j) {
            int col = column + warpColumn + j * 8 + (lane % 4) * 2;
            float x = acc[0][j][h * 2] + acc[1][j][h * 2];
            float y = acc[0][j][h * 2 + 1] + acc[1][j][h * 2 + 1];
            half2 value = __floats2half2_rn(x * scale, y * scale);
            if constexpr (Gate) {
                float u = acc[0][j + 2][h * 2] + acc[1][j + 2][h * 2];
                float v = acc[0][j + 2][h * 2 + 1] + acc[1][j + 2][h * 2 + 1];
                half2 up = __floats2half2_rn(u * scale, v * scale);
                *reinterpret_cast<half2 *>(output + size_t(row) * (n / 2) + col) =
                    __hmul2(__h2div(value, __hadd2(__float2half2_rn(1.f), h2exp(__hneg2(value)))), up);
            } else {
                auto *dst = reinterpret_cast<half2 *>(output + size_t(row) * n + col);
                *dst = addResidual ? __hadd2(*dst, value) : value;
            }
        }
    }
}
} // namespace fastllm_native_prefill::narrow_fp4
