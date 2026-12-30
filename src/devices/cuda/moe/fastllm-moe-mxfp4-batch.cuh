#pragma once
#include "fastllm-moe-deepseekv41-cache.cuh"

namespace fastllm { namespace cuda { namespace dsv41_cache {
namespace batch_mma {
constexpr int Tokens = kExpertMmaRouteTile;
__device__ inline uint32_t Pair(const uint8_t *matrix, int row, int block, int pair,
        int inner, int outputs, bool planar) {
    const int blocks = inner / 32;
    const uint8_t *w = matrix + size_t(row) * blocks * (planar ? 16 : 17) + block * (planar ? 16 : 17);
    const unsigned scale = planar ? matrix[size_t(outputs) * inner / 2 + size_t(row) * blocks + block] : w[16];
    const float2 values = FP4Pair(w[pair], scale);
    const __nv_bfloat162 packed = __floats2bfloat162_rn(values.x, values.y);
    return *reinterpret_cast<const uint32_t *>(&packed);
}
__device__ inline void Mma(uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
        uint32_t b0, uint32_t b1, float *d) {
#if __CUDA_ARCH__ >= 800 && !defined(CUDA_NO_TENSOR_CORE)
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
}
}

// Four output fragments cover 32 gate and 32 up channels. Four independent
// K slices keep a whole FP8 activation block inside one CTA for its epilogue.
__device__ __forceinline__ void GateMmaBatchBody(const __nv_bfloat16 *input, const int32_t *slots,
        const uint8_t *records, const float *scores, __nv_bfloat16 *activation,
        int hidden, int inter, size_t stride, float limit, int topk,
        const int32_t *routeMap, int selected, int count, bool planar, const float *siluTable = nullptr) {
#if __CUDA_ARCH__ >= 800 && !defined(CUDA_NO_TENSOR_CORE)
    using namespace batch_mma;
    const uint8_t *record = records + size_t(slots[selected]) * stride;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int group = lane / 4, part = lane % 4;
    const int split = warp / 4, fragment = warp % 4;
    const int col = blockIdx.x * 32 + (fragment % 2) * 16 + group;
    const int weightRow = col + (fragment / 2) * inter;
    float accum[2][4] = {};
    for (int block = split; block < hidden / 32; block += 4) {
#pragma unroll
        for (int step = 0; step < 2; ++step) {
            const int pair = step * 8 + part;
            const uint32_t a0 = Pair(record,weightRow,block,pair,hidden,2*inter,planar);
            const uint32_t a1 = Pair(record,weightRow+8,block,pair,hidden,2*inter,planar);
            const uint32_t a2 = Pair(record,weightRow,block,pair+4,hidden,2*inter,planar);
            const uint32_t a3 = Pair(record,weightRow+8,block,pair+4,hidden,2*inter,planar);
#pragma unroll
            for (int tile = 0; tile < 2; ++tile) if (tile * 8 < count) {
                uint32_t b0 = 0, b1 = 0;
                if (tile * 8 + group < count) {
                    const int at = selected + tile * 8 + group;
                    const int route = routeMap ? routeMap[at] : at;
                    const auto *x = input + size_t(route / topk) * hidden + block * 32 + step * 16 + part * 2;
                    b0 = *reinterpret_cast<const uint32_t *>(x);
                    b1 = *reinterpret_cast<const uint32_t *>(x + 8);
                }
                Mma(a0,a1,a2,a3,b0,b1,accum[tile]);
            }
        }
    }
    __shared__ float partial[4][2][16][32];
#pragma unroll
    for (int tile = 0; tile < 2; ++tile) {
        const int c = (fragment % 2) * 16 + group;
        partial[split][fragment/2][tile*8+part*2][c] = accum[tile][0];
        partial[split][fragment/2][tile*8+part*2+1][c] = accum[tile][1];
        partial[split][fragment/2][tile*8+part*2][c+8] = accum[tile][2];
        partial[split][fragment/2][tile*8+part*2+1][c+8] = accum[tile][3];
    }
    __syncthreads();
    if (warp < count) {
        float gate = 0, up = 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) { gate += partial[k][0][warp][lane]; up += partial[k][1][warp][lane]; }
        const int route = routeMap ? routeMap[selected+warp] : selected+warp;
        const float value = ScoredGate(make_float2(gate, up), scores[route], limit, siluTable);
        StoreGateBlock(value, activation, route, inter, lane);
    }
#endif
}

__device__ __forceinline__ void DownMmaBatchBody(const __nv_bfloat16 *activation, const int32_t *slots,
        const uint8_t *records, float *output, int hidden, int inter, size_t stride,
        size_t downOffset, const int32_t *routeMap, int selected, int count, bool planar) {
#if __CUDA_ARCH__ >= 800 && !defined(CUDA_NO_TENSOR_CORE)
    using namespace batch_mma;
    const auto *matrix=records+size_t(slots[selected])*stride+downOffset;
    const int warp=threadIdx.x/32,lane=threadIdx.x%32,group=lane/4,part=lane%4;
    const int col=blockIdx.x*16+group;
    float accum[2][4]={};
    for(int block=warp;block<inter/32;block+=8){
#pragma unroll
        for(int step=0;step<2;++step){
            const int pair=step*8+part;
            const uint32_t a0=Pair(matrix,col,block,pair,inter,hidden,planar);
            const uint32_t a1=Pair(matrix,col+8,block,pair,inter,hidden,planar);
            const uint32_t a2=Pair(matrix,col,block,pair+4,inter,hidden,planar);
            const uint32_t a3=Pair(matrix,col+8,block,pair+4,inter,hidden,planar);
#pragma unroll
            for(int tile=0;tile<2;++tile)if(tile*8<count){
                uint32_t b0=0,b1=0;
                if(tile*8+group<count){
                    const int at=selected+tile*8+group,route=routeMap?routeMap[at]:at;
                    const auto *x=activation+size_t(route)*inter+block*32+step*16+part*2;
                    b0=*reinterpret_cast<const uint32_t*>(x);b1=*reinterpret_cast<const uint32_t*>(x+8);
                }
                Mma(a0,a1,a2,a3,b0,b1,accum[tile]);
            }
        }
    }
    __shared__ float partial[8][16][16];
#pragma unroll
    for(int tile=0;tile<2;++tile){
        partial[warp][tile*8+part*2][group]=accum[tile][0];
        partial[warp][tile*8+part*2+1][group]=accum[tile][1];
        partial[warp][tile*8+part*2][group+8]=accum[tile][2];
        partial[warp][tile*8+part*2+1][group+8]=accum[tile][3];
    }
    __syncthreads();
    const int token=threadIdx.x/16,channel=threadIdx.x%16;
    if(token<count){
        float value=0;
#pragma unroll
        for(int k=0;k<8;++k)value+=partial[k][token][channel];
        const int route=routeMap?routeMap[selected+token]:selected+token;
        output[size_t(route)*hidden+blockIdx.x*16+channel]=BFloat(value);
    }
#endif
}
// A CTA visits the eligible expert groups in one bounded route tile. Empty
// work scales with tiles instead of launching a full output grid per route.
__global__ void GateMmaBatch(const __nv_bfloat16 *input, const int32_t *slots,
        const uint8_t *records, const float *scores, __nv_bfloat16 *activation,
        int hidden, int inter, size_t stride, float limit, int topk,
        const int32_t *routeMap, int routes, bool planar, const float *siluTable = nullptr) {
    constexpr int capacity = batch_mma::Tokens;
    const int end = min(routes, int(blockIdx.y + 1) * capacity);
    for (int selected = blockIdx.y * capacity; selected < end;) {
        const int count = ExpertRouteTile<capacity>(slots, selected, routes);
        if (count > 1) {
            GateMmaBatchBody(input,slots,records,scores,activation,hidden,inter,
                stride,limit,topk,routeMap,selected,count,planar,siluTable);
            __syncthreads();
        }
        selected += max(count,1);
    }
}
__global__ void DownMmaBatch(const __nv_bfloat16 *activation, const int32_t *slots,
        const uint8_t *records, float *output, int hidden, int inter, size_t stride,
        size_t downOffset, const int32_t *routeMap, int routes, bool planar) {
    constexpr int capacity = batch_mma::Tokens;
    const int end = min(routes, int(blockIdx.y + 1) * capacity);
    for (int selected = blockIdx.y * capacity; selected < end;) {
        const int count = ExpertRouteTile<capacity>(slots, selected, routes);
        if (count > 1) {
            DownMmaBatchBody(activation,slots,records,output,hidden,inter,
                stride,downOffset,routeMap,selected,count,planar);
            __syncthreads();
        }
        selected += max(count,1);
    }
}

namespace planar_mma {
// Each lane reads four adjacent packed pairs. Use the same permutation
// for the activation and weights: the two MMA instructions still cover
// all 32 columns with FP32 accumulation. Planar records only.
struct FourPairs {
    uint32_t codes;
    unsigned exponent;

    __device__ FourPairs(const uint8_t *matrix, int row, int block, int part, int inner, int outputs) {
        const size_t index = size_t(row) * (inner / 32) + block;
        codes = reinterpret_cast<const uint32_t *>(matrix)[index * 4 + part];
        exponent = matrix[size_t(outputs) * inner / 2 + index];
    }
    __device__ uint32_t get(int i) const {
        const auto v = FP4Pair((codes >> (i * 8)) & 255u, exponent);
        const auto bits = __floats2bfloat162_rn(v.x, v.y);
        return *reinterpret_cast<const uint32_t *>(&bits);
    }
};

// A sorted run can cross a tile boundary. Start a new group there so
// every live route belongs to exactly one CTA, including singletons.
constexpr int Tokens = 8;
__device__ inline int GroupSize(const int32_t *slots, int start, int routes) {
    const int slot = slots[start];
    if (slot < 0 || (start % Tokens && slots[start - 1] == slot)) return 0;
    int end = start + 1;
    while (end % Tokens && end < routes && slots[end] == slot) ++end;
    return end - start;
}

using batch_mma::Mma;

template<int Splits>
__device__ __forceinline__ void Project(const uint8_t *matrix, int row, const __nv_bfloat16 *x,
        int inner, int outputs, int split, int part, float *accum) {
    for (int block = split; block < inner / 32; block += Splits) {
        FourPairs lo(matrix, row, block, part, inner, outputs);
        FourPairs hi(matrix, row + 8, block, part, inner, outputs);
        const auto b = *reinterpret_cast<const uint4 *>(x + block * 32 + part * 8);
        Mma(lo.get(0), hi.get(0), lo.get(1), hi.get(1), b.x, b.y, accum);
        Mma(lo.get(2), hi.get(2), lo.get(3), hi.get(3), b.z, b.w, accum);
    }
}

__device__ __forceinline__ uint32_t UnpackPair(uint32_t codes, unsigned exponent, int i) {
    const auto v = FP4Pair((codes >> (i * 8)) & 255u, exponent);
    const auto bits = __floats2bfloat162_rn(v.x, v.y);
    return *reinterpret_cast<const uint32_t *>(&bits);
}

__device__ inline int Route(const int32_t *map, int index) {
    return map ? map[index] : index;
}
} // namespace planar_mma

// Four output fragments cover 32 gate and 32 up channels. Four independent
// K slices keep a whole FP8 activation block inside one CTA for its epilogue.
// Double-buffered cp.async stages 8-block (128B) weight tiles into conflict-free
// shared memory while preserving the exact per-split accumulation order.
__global__ __launch_bounds__(512, 2)
void GatePlanarBatch(const __nv_bfloat16 *input, const int32_t *slots,
        const uint8_t *records, const float *scores, __nv_bfloat16 *activation,
        int hidden, int inter, size_t stride, float limit, int topk,
        const int32_t *routeMap, int routes, const float *siluTable = nullptr) {
#if __CUDA_ARCH__ >= 800 && !defined(CUDA_NO_TENSOR_CORE)
    using namespace planar_mma;
    const int selected = blockIdx.y;
    const int count = GroupSize(slots, selected, routes);
    if (!count) return;
    const uint8_t *record = records + size_t(slots[selected]) * stride;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int group = lane / 4, part = lane % 4;
    const int split = warp / 4, fragment = warp % 4;
    const int c = (fragment % 2) * 16 + group;
    const int colBase = blockIdx.x * 32;
    const int col = colBase + c;
    const int weightRow = col + (fragment / 2) * inter;
    float accum[4] = {};
    const int route = Route(routeMap, selected + (group < count ? group : 0));
    const auto *x = input + size_t(route / topk) * hidden;

    union Shared {
        struct {
            uint32_t codes[2][2][32][36];
            uint8_t scales[2][2][32][16];
        } tile;
        float partial[4][2][Tokens][32];
    };
    __shared__ __align__(16) Shared smem;

    const int blocks = hidden / 32;
    const bool useCpAsync = hidden >= 256 && (hidden % 256) == 0 && (reinterpret_cast<uintptr_t>(record) & 15u) == 0u;
    if (useCpAsync) {
        const int tiles = blocks / 8;
        const size_t scaleOffset = size_t(2 * inter) * (hidden / 2);
        const uint8_t *scaleBase = record + scaleOffset;
        const int tid = threadIdx.x;
        const int cpUp = tid >> 8;
        const int cpRow = (tid >> 3) & 31;
        const int cpBlk = tid & 7;
        const size_t cpRowBase = size_t(colBase + cpUp * inter + cpRow) * blocks;
        const int scUp = tid >> 5;
        const int scRow = tid & 31;
        const size_t scRowBase = size_t(colBase + scUp * inter + scRow) * blocks;

        auto prefetch = [&](int t) {
            const int stage = t & 1;
            const uint8_t *srcCode = record + (cpRowBase + size_t(t) * 8 + cpBlk) * 16;
            const unsigned dstCode = __cvta_generic_to_shared(&smem.tile.codes[stage][cpUp][cpRow][cpBlk * 4]);
            asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" :: "r"(dstCode), "l"(srcCode) : "memory");
            if (tid < 64) {
                const uint8_t *srcSc = scaleBase + scRowBase + size_t(t) * 8;
                const unsigned dstSc = __cvta_generic_to_shared(&smem.tile.scales[stage][scUp][scRow][0]);
                asm volatile("cp.async.ca.shared.global [%0], [%1], 8;" :: "r"(dstSc), "l"(srcSc) : "memory");
            }
            asm volatile("cp.async.commit_group;" ::: "memory");
        };

        const int isUp = fragment / 2;
        const int rLo = c, rHi = c + 8;
        prefetch(0);
        for (int t = 0; t < tiles; ++t) {
            if (t + 1 < tiles) prefetch(t + 1);
            if (t + 1 < tiles) asm volatile("cp.async.wait_group 1;" ::: "memory");
            else asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncthreads();
            const int stage = t & 1;
#pragma unroll
            for (int step = 0; step < 2; ++step) {
                const int bLocal = split + step * 4;
                const int block = t * 8 + bLocal;
                const uint32_t cLo = smem.tile.codes[stage][isUp][rLo][bLocal * 4 + part];
                const uint32_t cHi = smem.tile.codes[stage][isUp][rHi][bLocal * 4 + part];
                const unsigned eLo = smem.tile.scales[stage][isUp][rLo][bLocal];
                const unsigned eHi = smem.tile.scales[stage][isUp][rHi][bLocal];
                const auto b = *reinterpret_cast<const uint4 *>(x + block * 32 + part * 8);
                Mma(UnpackPair(cLo, eLo, 0), UnpackPair(cHi, eHi, 0),
                    UnpackPair(cLo, eLo, 1), UnpackPair(cHi, eHi, 1), b.x, b.y, accum);
                Mma(UnpackPair(cLo, eLo, 2), UnpackPair(cHi, eHi, 2),
                    UnpackPair(cLo, eLo, 3), UnpackPair(cHi, eHi, 3), b.z, b.w, accum);
            }
            __syncthreads();
        }
    } else {
        Project<4>(record, weightRow, x, hidden, 2 * inter, split, part, accum);
    }

    smem.partial[split][fragment / 2][part * 2][c] = accum[0];
    smem.partial[split][fragment / 2][part * 2 + 1][c] = accum[1];
    smem.partial[split][fragment / 2][part * 2][c + 8] = accum[2];
    smem.partial[split][fragment / 2][part * 2 + 1][c + 8] = accum[3];
    __syncthreads();
    if (warp < count) {
        float gate = 0, up = 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            gate += smem.partial[k][0][warp][lane];
            up += smem.partial[k][1][warp][lane];
        }
        const int dst = Route(routeMap, selected + warp);
        const float value = ScoredGate(make_float2(gate, up), scores[dst], limit, siluTable);
        StoreGateBlock(value, activation, dst, inter, lane);
    }
#endif
}

__global__ __launch_bounds__(256, 4)
void DownPlanarBatch(const __nv_bfloat16 *activation, const int32_t *slots,
        const uint8_t *records, float *output, int hidden, int inter, size_t stride,
        size_t downOffset, const int32_t *routeMap, int routes) {
#if __CUDA_ARCH__ >= 800 && !defined(CUDA_NO_TENSOR_CORE)
    using namespace planar_mma;
    const int selected = blockIdx.y;
    const int count = GroupSize(slots, selected, routes);
    if (!count) return;
    const auto *matrix = records + size_t(slots[selected]) * stride + downOffset;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int group = lane / 4, part = lane % 4;
    const int colBase = blockIdx.x * 16;
    const int col = colBase + group;
    float accum[4] = {};
    const int route = Route(routeMap, selected + (group < count ? group : 0));
    const auto *x = activation + size_t(route) * inter;

    union Shared {
        struct {
            uint32_t codes[2][16][36];
            uint8_t scales[2][16][16];
        } tile;
        float partial[8][Tokens][16];
    };
    __shared__ __align__(16) Shared smem;

    const int blocks = inter / 32;
    const bool useCpAsync = inter >= 256 && (inter % 256) == 0 && (reinterpret_cast<uintptr_t>(matrix) & 15u) == 0u;
    if (useCpAsync) {
        const int tiles = blocks / 8;
        const uint8_t *scaleBase = matrix + size_t(hidden) * (inter / 2);
        const int tid = threadIdx.x;
        const int cpRow = tid >> 3;
        const int cpBlk = tid & 7;
        const size_t cpRowBase = size_t(colBase + cpRow) * blocks;

        auto prefetch = [&](int t) {
            const int stage = t & 1;
            if (tid < 128) {
                const uint8_t *srcCode = matrix + (cpRowBase + size_t(t) * 8 + cpBlk) * 16;
                const unsigned dstCode = __cvta_generic_to_shared(&smem.tile.codes[stage][cpRow][cpBlk * 4]);
                asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" :: "r"(dstCode), "l"(srcCode) : "memory");
            } else if (tid < 144) {
                const int scRow = tid - 128;
                const uint8_t *srcSc = scaleBase + size_t(colBase + scRow) * blocks + size_t(t) * 8;
                const unsigned dstSc = __cvta_generic_to_shared(&smem.tile.scales[stage][scRow][0]);
                asm volatile("cp.async.ca.shared.global [%0], [%1], 8;" :: "r"(dstSc), "l"(srcSc) : "memory");
            }
            asm volatile("cp.async.commit_group;" ::: "memory");
        };

        const int rLo = group, rHi = group + 8;
        prefetch(0);
        for (int t = 0; t < tiles; ++t) {
            if (t + 1 < tiles) prefetch(t + 1);
            if (t + 1 < tiles) asm volatile("cp.async.wait_group 1;" ::: "memory");
            else asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncthreads();
            const int stage = t & 1;
            const int block = t * 8 + warp;
            const uint32_t cLo = smem.tile.codes[stage][rLo][warp * 4 + part];
            const uint32_t cHi = smem.tile.codes[stage][rHi][warp * 4 + part];
            const unsigned eLo = smem.tile.scales[stage][rLo][warp];
            const unsigned eHi = smem.tile.scales[stage][rHi][warp];
            const auto b = *reinterpret_cast<const uint4 *>(x + block * 32 + part * 8);
            Mma(UnpackPair(cLo, eLo, 0), UnpackPair(cHi, eHi, 0),
                UnpackPair(cLo, eLo, 1), UnpackPair(cHi, eHi, 1), b.x, b.y, accum);
            Mma(UnpackPair(cLo, eLo, 2), UnpackPair(cHi, eHi, 2),
                UnpackPair(cLo, eLo, 3), UnpackPair(cHi, eHi, 3), b.z, b.w, accum);
            __syncthreads();
        }
    } else {
        Project<8>(matrix, col, x, inter, hidden, warp, part, accum);
    }

    smem.partial[warp][part * 2][group] = accum[0];
    smem.partial[warp][part * 2 + 1][group] = accum[1];
    smem.partial[warp][part * 2][group + 8] = accum[2];
    smem.partial[warp][part * 2 + 1][group + 8] = accum[3];
    __syncthreads();
    const int token = threadIdx.x / 16, channel = threadIdx.x % 16;
    if (token < count) {
        float value = 0;
#pragma unroll
        for (int k = 0; k < 8; ++k) value += smem.partial[k][token][channel];
        const int dst = Route(routeMap, selected + token);
        output[size_t(dst) * hidden + blockIdx.x * 16 + channel] = BFloat(value);
    }
#endif
}
} } }
