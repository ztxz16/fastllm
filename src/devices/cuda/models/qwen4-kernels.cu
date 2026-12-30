#include "devices/cuda/fastllm-cuda-conv.cuh"
#include "fastllm-cuda.cuh"
#include "../moe/fastllm-moe-gguf-reduce.cuh"
#include "qwen4-kernel-image.cuh"
#ifndef USE_ROCM
#include "qwen4-hc-repack-sm75.cuh"
#endif
#include "devices/cuda/fastllm-splitk-workspace.h"
#include "devices/cuda/qwen4-fusion-backend.h"
#include "devices/cuda/qwen4-fusion-kernels.h"
#include "devices/cuda/attention/fastllm-fp4-kv.cuh"
#include "devices/cuda/qwen4-qsa-workspace.h"
#include "devices/cuda/fastllm-cuda-hybrid-dsa.h"
#include "fastllm-cuda-rope.cuh"
#include "utils.h"
#include "fastllm-kernel-benchmark.cuh"
#include "models/qwen4_kvmem.h"
#include <stdexcept>

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#ifndef USE_ROCM
#include <cublasLt.h>
#endif
#if !defined(USE_ROCM) && !defined(CUDA_NO_TENSOR_CORE)
#include <mma.h>
#endif
#include <cub/block/block_scan.cuh>

#include <algorithm>
#include <atomic>
#include <cfloat>
#include <condition_variable>
#include <cstdint>
#include <cmath>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <thread>
#include <type_traits>
#include <vector>

#include "qwen4-kvmem.cuh"
#ifndef USE_ROCM
#include "qwen4-prefill-l2.cuh"
#endif
#include "causal-conv-decode.cuh"

namespace {
    struct Fp8Lookup { float values[256]; };
    __global__ void DecodeFp8Lookup(const uint8_t *input, float *output, int count, Fp8Lookup lookup) {
        __shared__ float table[256];
        table[threadIdx.x] = lookup.values[threadIdx.x];
        __syncthreads();
        const int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i < count) output[i] = table[input[i]];
    }

    struct PageTableTile {
        static constexpr int capacity = 192;
        FastllmPageTableEntry entries[capacity];
    };
    __global__ void WritePageTableEntries(PageTableTile tile, int count) {
        const int i = threadIdx.x;
        if (i < count) *tile.entries[i].destination = tile.entries[i].value;
    }
    template <typename IdT>
    __device__ __forceinline__ int Qwen4LoadTokenId(const IdT *ids, int row) {
        if constexpr (std::is_same_v<IdT, float>) {
            return (int)(ids[row] + 1e-9f);
        } else {
            return (int)ids[row];
        }
    }

    template <typename IdT = int32_t>
    __global__ __launch_bounds__(256)
    void Qwen4EmbedRepeatBf16ToFp32Kernel(
            const IdT * __restrict__ tokenIds,
            const uint16_t * __restrict__ embedTable,
            float * __restrict__ outHidden,
            int hiddenDim, int hcCount, int vocabSize) {
        const int row = blockIdx.x;
        const int tok = Qwen4LoadTokenId(tokenIds, row);
        const bool valid = tok >= 0 && tok < vocabSize;
        const uint16_t *src = valid ? (embedTable + (size_t)tok * hiddenDim) : nullptr;
        float *rowOut = outHidden + (size_t)row * hcCount * hiddenDim;
        if ((hiddenDim & 3) == 0 && (reinterpret_cast<uintptr_t>(embedTable) & 7) == 0 &&
            (reinterpret_cast<uintptr_t>(outHidden) & 15) == 0) {
            for (int d = threadIdx.x * 4; d < hiddenDim; d += blockDim.x * 4) {
                float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                if (src) {
                    const uint2 raw = *reinterpret_cast<const uint2 *>(src + d);
                    const __nv_bfloat162 *b2 = reinterpret_cast<const __nv_bfloat162 *>(&raw);
                    const float2 f0 = __bfloat1622float2(b2[0]);
                    const float2 f1 = __bfloat1622float2(b2[1]);
                    v = make_float4(f0.x, f0.y, f1.x, f1.y);
                }
                for (int g = 0; g < hcCount; ++g) {
                    *reinterpret_cast<float4 *>(rowOut + (size_t)g * hiddenDim + d) = v;
                }
            }
        } else {
            for (int d = threadIdx.x; d < hiddenDim; d += blockDim.x) {
                float v = 0.0f;
                if (src) {
                    const __nv_bfloat16 b = *reinterpret_cast<const __nv_bfloat16 *>(src + d);
                    v = __bfloat162float(b);
                }
                for (int g = 0; g < hcCount; ++g) {
                    rowOut[(size_t)g * hiddenDim + d] = v;
                }
            }
        }
    }
}

namespace {
    template <typename IdT = int32_t>
    __global__ __launch_bounds__(256)
    void Qwen4EmbedRepeatFp32ToFp32Kernel(
            const IdT * __restrict__ tokenIds,
            const float * __restrict__ embedTable,
            float * __restrict__ outHidden,
            int hiddenDim, int hcCount, int vocabSize) {
        const int row = blockIdx.x;
        const int tok = Qwen4LoadTokenId(tokenIds, row);
        const bool valid = tok >= 0 && tok < vocabSize;
        const float *src = valid ? (embedTable + (size_t)tok * hiddenDim) : nullptr;
        float *rowOut = outHidden + (size_t)row * hcCount * hiddenDim;
        if ((hiddenDim & 3) == 0 && (reinterpret_cast<uintptr_t>(embedTable) & 15) == 0 &&
            (reinterpret_cast<uintptr_t>(outHidden) & 15) == 0) {
            for (int d = threadIdx.x * 4; d < hiddenDim; d += blockDim.x * 4) {
                float4 v = src ? *reinterpret_cast<const float4 *>(src + d)
                               : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                for (int g = 0; g < hcCount; ++g) {
                    *reinterpret_cast<float4 *>(rowOut + (size_t)g * hiddenDim + d) = v;
                }
            }
        } else {
            for (int d = threadIdx.x; d < hiddenDim; d += blockDim.x) {
                float v = src ? src[d] : 0.0f;
                for (int g = 0; g < hcCount; ++g) {
                    rowOut[(size_t)g * hiddenDim + d] = v;
                }
            }
        }
    }

    template <typename IdT = int32_t>
    __global__ __launch_bounds__(256)
    void Qwen4EmbedRepeatFp16ToFp32Kernel(
            const IdT * __restrict__ tokenIds,
            const uint16_t * __restrict__ embedTable,
            float * __restrict__ outHidden,
            int hiddenDim, int hcCount, int vocabSize) {
        const int row = blockIdx.x;
        const int tok = Qwen4LoadTokenId(tokenIds, row);
        const bool valid = tok >= 0 && tok < vocabSize;
        const uint16_t *src = valid ? (embedTable + (size_t)tok * hiddenDim) : nullptr;
        float *rowOut = outHidden + (size_t)row * hcCount * hiddenDim;
        if ((hiddenDim & 3) == 0 && (reinterpret_cast<uintptr_t>(embedTable) & 7) == 0 &&
            (reinterpret_cast<uintptr_t>(outHidden) & 15) == 0) {
            for (int d = threadIdx.x * 4; d < hiddenDim; d += blockDim.x * 4) {
                float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                if (src) {
                    const uint2 raw = *reinterpret_cast<const uint2 *>(src + d);
                    const __half2 *h2 = reinterpret_cast<const __half2 *>(&raw);
                    const float2 f0 = __half22float2(h2[0]);
                    const float2 f1 = __half22float2(h2[1]);
                    v = make_float4(f0.x, f0.y, f1.x, f1.y);
                }
                for (int g = 0; g < hcCount; ++g) {
                    *reinterpret_cast<float4 *>(rowOut + (size_t)g * hiddenDim + d) = v;
                }
            }
        } else {
            for (int d = threadIdx.x; d < hiddenDim; d += blockDim.x) {
                float v = 0.0f;
                if (src) {
                    const __half h = *reinterpret_cast<const __half *>(src + d);
                    v = __half2float(h);
                }
                for (int g = 0; g < hcCount; ++g) {
                    rowOut[(size_t)g * hiddenDim + d] = v;
                }
            }
        }
    }
}

bool fastllm::qwen4::RepeatDecodeEmbedding(const Data &ids, const Data &table, Data &hidden, int groups) {
    const int rows = ids.Count(0), hiddenDim = table.dims[1];
    auto dispatch = [&](auto idTag) -> bool {
        using IdT = decltype(idTag);
        if (table.dataType == DataType::BFLOAT16) {
            Qwen4EmbedRepeatBf16ToFp32Kernel<IdT><<<rows, 256, 0, cudaStreamPerThread>>>(
                static_cast<const IdT *>(ids.cudaData), static_cast<const uint16_t *>(table.cudaData),
                static_cast<float *>(hidden.cudaData), hiddenDim, groups, table.dims[0]);
        } else if (table.dataType == DataType::FLOAT32) {
            Qwen4EmbedRepeatFp32ToFp32Kernel<IdT><<<rows, 256, 0, cudaStreamPerThread>>>(
                static_cast<const IdT *>(ids.cudaData), static_cast<const float *>(table.cudaData),
                static_cast<float *>(hidden.cudaData), hiddenDim, groups, table.dims[0]);
        } else if (table.dataType == DataType::FLOAT16) {
            Qwen4EmbedRepeatFp16ToFp32Kernel<IdT><<<rows, 256, 0, cudaStreamPerThread>>>(
                static_cast<const IdT *>(ids.cudaData), static_cast<const uint16_t *>(table.cudaData),
                static_cast<float *>(hidden.cudaData), hiddenDim, groups, table.dims[0]);
        } else {
            return false;
        }
        return cudaGetLastError() == cudaSuccess;
    };
    if (ids.dataType == DataType::INT32) return dispatch(int32_t{});
    if (ids.dataType == DataType::FLOAT32) return dispatch(float{});
    return false;
}


namespace {
    struct Qwen4EosMaskRows {
        int ids[16];
        int count;
        uint32_t rowMask;
    };
    __global__ void Qwen4MaskEosLogitsKernel(
            float * __restrict__ logits, int rows, int vocab, Qwen4EosMaskRows spec) {
        const int idx = blockIdx.x * blockDim.x + threadIdx.x;
        const int total = rows * spec.count;
        if (idx >= total) return;
        const int row = idx / spec.count;
        if (((spec.rowMask >> row) & 1u) == 0u) return;
        const int id = spec.ids[idx - row * spec.count];
        if (id >= 0 && id < vocab) {
            logits[(size_t)row * vocab + id] = -1.0e9f;
        }
    }
}

bool FastllmCudaQwen4MaskEosLogits(
        float *logits, int rows, int vocab, const int *eosIds, int count, uint32_t rowMask) {
    if (!logits || rows <= 0 || vocab <= 0 || count <= 0 || rowMask == 0u) return true;
    if (!eosIds || count > 16 || rows > 32) return false;
    Qwen4EosMaskRows spec{};
    spec.count = count;
    spec.rowMask = rowMask;
    for (int i = 0; i < count; ++i) spec.ids[i] = eosIds[i];
    const int total = rows * count;
    Qwen4MaskEosLogitsKernel<<<(total + 31) / 32, 32, 0, cudaStreamPerThread>>>(logits, rows, vocab, spec);
    return cudaGetLastError() == cudaSuccess;
}

bool FastllmCudaDecodeFp8Lookup(const uint8_t *input, float *output, int count, const float *lookup) {
    if (!input || !output || count <= 0 || !lookup) return false;
    Fp8Lookup table;
    std::copy_n(lookup, 256, table.values);
    DecodeFp8Lookup<<<(count-1)/256+1,256,0,cudaStreamPerThread>>>(input, output, count, table);
    return cudaGetLastError() == cudaSuccess;
}

bool FastllmCudaWritePageTableEntries(const FastllmPageTableEntry *entries, int count) {
    for (int first = 0; first < count; first += PageTableTile::capacity) {
        const int n = std::min(count-first, PageTableTile::capacity);
        PageTableTile tile{};
        std::copy_n(entries+first, n, tile.entries);
        WritePageTableEntries<<<1, PageTableTile::capacity, 0, cudaStreamPerThread>>>(tile, n);
        if (cudaGetLastError() != cudaSuccess) return false;
    }
    return true;
}


namespace {
    // FP32 sequence recurrence with independent column tiles and register state.
    __global__ void Qwen4PrefillNormalizeKernel(const float *qkv, float *qk,
            int keyHeads, int valueHeads, float eps, float inv) {
        const int head = blockIdx.x % keyHeads, row = blockIdx.x / keyHeads;
        const int lane = threadIdx.x;
        const size_t channels = size_t(2 * keyHeads + valueHeads) * 128;
        const float *qp = qkv + size_t(row) * channels + head * 128;
        const float *kp = qp + keyHeads * 128;
        float4 q = reinterpret_cast<const float4 *>(qp)[lane];
        float4 k = reinterpret_cast<const float4 *>(kp)[lane];
        float qs = q.x*q.x + q.y*q.y + q.z*q.z + q.w*q.w;
        float ks = k.x*k.x + k.y*k.y + k.z*k.z + k.w*k.w;
        for (int shift = 16; shift; shift >>= 1) {
            qs += __shfl_down_sync(0xffffffffu, qs, shift);
            ks += __shfl_down_sync(0xffffffffu, ks, shift);
        }
        const float qn = rsqrtf(__shfl_sync(0xffffffffu, qs, 0) / 128 + eps);
        const float kn = rsqrtf(__shfl_sync(0xffffffffu, ks, 0) / 128 + eps);
        q.x = (q.x * qn * inv) * inv; q.y = (q.y * qn * inv) * inv;
        q.z = (q.z * qn * inv) * inv; q.w = (q.w * qn * inv) * inv;
        k.x = k.x * kn * inv; k.y = k.y * kn * inv;
        k.z = k.z * kn * inv; k.w = k.w * kn * inv;
        float *target = qk + size_t(blockIdx.x) * 256;
        reinterpret_cast<float4 *>(target)[lane] = q;
        reinterpret_cast<float4 *>(target + 128)[lane] = k;
    }

    template<typename T>
    __global__ void Qwen4PrefillGatesKernel(const T *alpha, const T *beta,
            const float *aLog, const float *dtBias, float2 *gates,
            int heads, size_t count, bool betaIsProbability) {
        for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
             i < count; i += size_t(gridDim.x) * blockDim.x) {
            const int h = i % heads;
            const float x = float(alpha[i]) + dtBias[h];
            const float sp = x > 20.f ? x : log1p(expf(x));
            gates[i] = make_float2(expf(-expf((double)aLog[h]) * sp),
                                   betaIsProbability ? float(beta[i]) : 1.0 / (1.0 + expf(-float(beta[i]))));
        }
    }

    template <typename GateT>
    __device__ __forceinline__ float Qwen4GdnGateToFloat(GateT v) {
        if constexpr (std::is_same_v<GateT, half>) return __half2float(v);
        else if constexpr (std::is_same_v<GateT, __nv_bfloat16>) return __bfloat162float(v);
        else return float(v);
    }

    __device__ __forceinline__ float4 Qwen4GdnLoad4(const half *ptr, int lane) {
        const uint2 raw = __ldg(reinterpret_cast<const uint2 *>(ptr) + lane);
        const half2 h0 = *reinterpret_cast<const half2 *>(&raw.x);
        const half2 h1 = *reinterpret_cast<const half2 *>(&raw.y);
        const float2 f0 = __half22float2(h0);
        const float2 f1 = __half22float2(h1);
        return make_float4(f0.x, f0.y, f1.x, f1.y);
    }

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    // WMMA leaves the mapping between accumulator registers and matrix coordinates
    // unspecified. Load a numbered tile through the same API to get the coordinates
    // used by this device. All warps can then reuse the original shared storage.
    struct GdnAccumulatorLayout {
        using Fragment = nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float>;
        int offsets[Fragment::num_elements];

        __device__ explicit GdnAccumulatorLayout(float *scratch) {
            for (int i = threadIdx.x; i < 256; i += blockDim.x) scratch[i] = float(i);
            __syncthreads();
            Fragment positions;
            nvcuda::wmma::load_matrix_sync(positions, scratch, 16, nvcuda::wmma::mem_row_major);
            #pragma unroll
            for (int i = 0; i < Fragment::num_elements; ++i) offsets[i] = int(positions.x[i]);
            __syncthreads();
        }

        template <typename F>
        __device__ __forceinline__ void Visit(const Fragment &fragment, F emit) const {
            #pragma unroll
            for (int i = 0; i < Fragment::num_elements; ++i)
                emit(offsets[i] / 16, offsets[i] % 16, fragment.x[i]);
        }

        __device__ __forceinline__ void StoreHalf(const Fragment &fragment, half *tile, int stride) const {
            Visit(fragment, [&](int row, int col, float value) { tile[row * stride + col] = __float2half_rn(value); });
        }
    };
#endif

    template <typename GateT>
    __global__ __launch_bounds__(256, 2)
    void Qwen4GdnChunkPrepareWU_8W(
            const half * __restrict__ qkv,
            const GateT * __restrict__ alpha, const GateT * __restrict__ beta,
            const float * __restrict__ aLog, const float * __restrict__ dtBias,
            half * __restrict__ outW, half * __restrict__ outU,
            half * __restrict__ outM,
            half * __restrict__ outQ, half * __restrict__ outK,
            float * __restrict__ outG,
            int keyHeads, int valueHeads, int sequence, int numChunks,
            float eps, float inv, bool betaIsProb) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        using namespace nvcuda;
        const int chunk = blockIdx.x;
        const int head = blockIdx.y;
        const int headsPerKey = valueHeads / keyHeads;
        const int keyHead = head / headsPerKey;
        const bool writeQK = (head % headsPerKey) == 0;
        const int tid = threadIdx.x;
        const int warp = tid >> 5;
        const int lane = tid & 31;
        const size_t channels = size_t(2 * keyHeads + valueHeads) * 128;
        const size_t rowBase = size_t(chunk) * 64;
        const size_t chunkIdx = size_t(head) * numChunks + chunk;
        const size_t khChunkIdx = size_t(keyHead) * numChunks + chunk;

        __shared__ __align__(32) half shK[64][136];       // 17,408 B
        __shared__ __align__(32) union {
            struct {
                half q[64][136];                          // 17,408 B
                half m[64][64];                           //  8,192 B
            } qm;
            struct {
                float a[64][64];                          // 16,384 B
                half l[64][72];                           //  9,216 B
            } wy;
        } sh1;
        __shared__ float shG[64], shBeta[64], shExpG[64];

        const GdnAccumulatorLayout layout(&sh1.wy.a[0][0]);

        if (tid < 64) {
            // Pad the last WY tile with identity updates, including the log decay.
            if (rowBase + tid >= sequence) {
                shG[tid] = shBeta[tid] = 0.0f;
            } else {
                const size_t gi = (rowBase + tid) * valueHeads + head;
                const float x = Qwen4GdnGateToFloat(alpha[gi]) + dtBias[head];
                const float sp = x > 20.0f ? x : log1pf(__expf(x));
                shG[tid] = -expf(aLog[head]) * sp;
                const float bv = Qwen4GdnGateToFloat(beta[gi]);
                shBeta[tid] = betaIsProb ? bv : (1.0f / (1.0f + __expf(-bv)));
            }
        }
        __syncthreads();
        if (tid < 64) {
            float val = shG[tid];
            #pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const float up = __shfl_up_sync(0xffffffffu, val, off);
                if (lane >= off) val += up;
            }
            shG[tid] = val;
        }
        __syncthreads();
        if (tid >= 32 && tid < 64) shG[tid] += shG[31];
        __syncthreads();
        if (tid < 64) {
            outG[chunkIdx * 64 + tid] = shG[tid];
            shExpG[tid] = __expf(shG[tid]);
        }

        const float inv2 = inv * inv;
        for (int r = warp; r < 64; r += 8) {
            const size_t tRow = rowBase + r;
            const half *qp = qkv + (tRow < sequence ? tRow : 0) * channels + keyHead * 128;
            const half *kp = qp + keyHeads * 128;
            float4 q = tRow < sequence ? Qwen4GdnLoad4(qp, lane) : make_float4(0, 0, 0, 0);
            float4 k = tRow < sequence ? Qwen4GdnLoad4(kp, lane) : make_float4(0, 0, 0, 0);
            float qs = q.x*q.x + q.y*q.y + q.z*q.z + q.w*q.w;
            float ks = k.x*k.x + k.y*k.y + k.z*k.z + k.w*k.w;
            #pragma unroll
            for (int sh = 16; sh > 0; sh >>= 1) {
                qs += __shfl_xor_sync(0xffffffffu, qs, sh);
                ks += __shfl_xor_sync(0xffffffffu, ks, sh);
            }
            const float qn = rsqrtf(qs * (1.0f / 128.0f) + eps) * inv2;
            const float kn = rsqrtf(ks * (1.0f / 128.0f) + eps) * inv;
            const half2 qh0 = __floats2half2_rn(q.x * qn, q.y * qn);
            const half2 qh1 = __floats2half2_rn(q.z * qn, q.w * qn);
            const half2 kh0 = __floats2half2_rn(k.x * kn, k.y * kn);
            const half2 kh1 = __floats2half2_rn(k.z * kn, k.w * kn);
            const int c4 = lane << 2;
            *reinterpret_cast<half2 *>(&sh1.qm.q[r][c4 + 0]) = qh0;
            *reinterpret_cast<half2 *>(&sh1.qm.q[r][c4 + 2]) = qh1;
            *reinterpret_cast<half2 *>(&shK[r][c4 + 0]) = kh0;
            *reinterpret_cast<half2 *>(&shK[r][c4 + 2]) = kh1;
            if (writeQK) {
                const size_t dstOff = khChunkIdx * (64 * 128) + r * 128 + c4;
                union { half2 h2[2]; uint2 u2; } qpck, kpck;
                qpck.h2[0] = qh0; qpck.h2[1] = qh1;
                kpck.h2[0] = kh0; kpck.h2[1] = kh1;
                *reinterpret_cast<uint2 *>(outQ + dstOff) = qpck.u2;
                *reinterpret_cast<uint2 *>(outK + dstOff) = kpck.u2;
            }
        }
        __syncthreads();

        auto getTri = [](int t, int &br, int &bc) {
            if (t == 0) { br = 0; bc = 0; }
            else if (t < 3) { br = 1; bc = t - 1; }
            else if (t < 6) { br = 2; bc = t - 3; }
            else { br = 3; bc = t - 6; }
        };

        // Causal M = tril((Q @ K^T) * exp(G_i - G_j)) -> sh1.qm.m -> coalesced outM.
        for (int tIdx = warp; tIdx < 10; tIdx += 8) {
            int br, bc; getTri(tIdx, br, bc);
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> fq;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> fk;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> fm;
            wmma::fill_fragment(fm, 0.0f);
            #pragma unroll
            for (int d = 0; d < 128; d += 16) {
                wmma::load_matrix_sync(fq, &sh1.qm.q[br * 16][d], 136);
                wmma::load_matrix_sync(fk, &shK[bc * 16][d], 136);
                wmma::mma_sync(fm, fq, fk, fm);
            }
            layout.Visit(fm, [&](int r, int c, float value) {
                const int row = br * 16 + r, col = bc * 16 + c;
                sh1.qm.m[row][col] = __float2half_rn(row >= col ? value * __expf(shG[row] - shG[col]) : 0.0f);
            });
        }
        __syncthreads();
        half *dstM = outM + chunkIdx * 4096;
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            const int i = tid + s * 256;
            const int r = i >> 3, c8 = (i & 7) << 3;
            *reinterpret_cast<uint4 *>(dstM + r * 64 + c8) =
                ((r >> 4) >= (c8 >> 4)) ? *reinterpret_cast<const uint4 *>(&sh1.qm.m[r][c8]) : make_uint4(0, 0, 0, 0);
        }
        __syncthreads();

        // Strictly lower-triangular A_ij -> sh1.wy.a (diag) & sh1.wy.l (off-diag half directly).
        for (int tIdx = warp; tIdx < 10; tIdx += 8) {
            int br, bc; getTri(tIdx, br, bc);
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> fa;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> fb;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> fc;
            wmma::fill_fragment(fc, 0.0f);
            #pragma unroll
            for (int d = 0; d < 128; d += 16) {
                wmma::load_matrix_sync(fa, &shK[br * 16][d], 136);
                wmma::load_matrix_sync(fb, &shK[bc * 16][d], 136);
                wmma::mma_sync(fc, fa, fb, fc);
            }
            layout.Visit(fc, [&](int r, int c, float value) {
                const int row = br * 16 + r, col = bc * 16 + c;
                const float a = row > col ? shBeta[row] * __expf(shG[row] - shG[col]) * value : 0.0f;
                if (br == bc) sh1.wy.a[row][col] = a;
                else sh1.wy.l[bc * 16 + r][br * 16 + c] = __float2half_rn(a);
            });
        }
        __syncthreads();

        // Warps 0..3 invert four 16x16 diagonal blocks || Warps 4..7 scale shK by beta * exp(G).
        if (warp < 4) {
            const int b = warp * 16;
#if __CUDA_ARCH__ == 750
            // Solve a column in registers. sh1.wy.a remains the original A
            // throughout, so no inter-lane synchronization is necessary.
            if (lane < 16) {
                float column[16];
#pragma unroll
                for (int i = 0; i < 16; ++i)
                    column[i] = -sh1.wy.a[b + i][b + lane];
#pragma unroll
                for (int m = 1; m < 15; ++m) {
#pragma unroll
                    for (int i = m + 1; i < 16; ++i)
                        if (lane < m) column[i] = fmaf(-sh1.wy.a[b + i][b + m], column[m], column[i]);
                }
#pragma unroll
                for (int i = 0; i < 16; ++i)
                    sh1.wy.l[b + i][b + lane] = __float2half_rn(i > lane ? column[i] : float(i == lane));
            }
#else
            for (int i = 1; i < 16; ++i) {
                float s = 0.0f;
                if (lane < i) {
                    s = -sh1.wy.a[b + i][b + lane];
                    for (int m = lane + 1; m < i; ++m)
                        s = fmaf(-sh1.wy.a[b + i][b + m], sh1.wy.a[b + m][b + lane], s);
                }
                __syncwarp();
                if (lane < i) sh1.wy.a[b + i][b + lane] = s;
                __syncwarp();
            }
            if (lane < 16) sh1.wy.a[b + lane][b + lane] = 1.0f;
            __syncwarp();
            for (int idx = lane; idx < 256; idx += 32) {
                const int r = idx >> 4, c = idx & 15;
                sh1.wy.l[b + r][b + c] = __float2half_rn(sh1.wy.a[b + r][b + c]);
            }
#endif
        } else {
            const int w4 = warp - 4;
            for (int r = w4; r < 64; r += 4) {
                const half2 sc2 = __float2half2_rn(shBeta[r] * shExpG[r]);
                half2 *p = reinterpret_cast<half2 *>(&shK[r][lane << 2]);
                p[0] = __hmul2(p[0], sc2); p[1] = __hmul2(p[1], sc2);
            }
        }
        __syncthreads();

        // Register-direct 3-phase WMMA solve for 6 off-diagonal blocks of L = (I + A)^-1.
        auto solveOff = [&](int br, int bc) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> fa;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> fb;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> fc;
            wmma::fill_fragment(fc, 0.0f);
            for (int k = bc; k < br; ++k) {
                wmma::load_matrix_sync(fa, &sh1.wy.l[k * 16][br * 16], 72);
                wmma::load_matrix_sync(fb, &sh1.wy.l[k * 16][bc * 16], 72);
                wmma::mma_sync(fc, fa, fb, fc);
            }
            const int r0 = br * 16, c0 = bc * 16;
            layout.Visit(fc, [&](int r, int c, float value) {
                sh1.wy.l[r0 + r][c0 + c] = __float2half_rn(-value);
            });
            __syncwarp();
            wmma::fill_fragment(fc, 0.0f);
            wmma::load_matrix_sync(fa, &sh1.wy.l[r0][r0], 72);
            wmma::load_matrix_sync(fb, &sh1.wy.l[r0][c0], 72);
            wmma::mma_sync(fc, fa, fb, fc);
            layout.StoreHalf(fc, &sh1.wy.l[r0][c0], 72);
        };
        if (warp == 0) solveOff(1, 0);
        else if (warp == 1) solveOff(2, 1);
        else if (warp == 2) solveOff(3, 2);
        __syncthreads();
        if (warp == 0) solveOff(2, 0);
        else if (warp == 1) solveOff(3, 1);
        __syncthreads();
        if (warp == 0) solveOff(3, 0);
        __syncthreads();

        half *shOutHalf = reinterpret_cast<half *>(&sh1.wy.a[0][0]);
        const int wr = warp >> 1, wc = warp & 1;
        const int dMax = (wr + 1) * 16;
        {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> fl;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> fk;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> fw[4];
            #pragma unroll
            for (int n = 0; n < 4; ++n) wmma::fill_fragment(fw[n], 0.0f);
            for (int d = 0; d < dMax; d += 16) {
                wmma::load_matrix_sync(fl, &sh1.wy.l[wr * 16][d], 72);
                #pragma unroll
                for (int n = 0; n < 4; ++n) {
                    wmma::load_matrix_sync(fk, &shK[d][wc * 64 + n * 16], 136);
                    wmma::mma_sync(fw[n], fl, fk, fw[n]);
                }
            }
            #pragma unroll
            for (int n = 0; n < 4; ++n)
                layout.StoreHalf(fw[n], shOutHalf + wr * 16 * 128 + wc * 64 + n * 16, 128);
        }
        __syncthreads();
        half *dstW = outW + chunkIdx * (64 * 128);
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int i = tid + s * 256;
            const int r = i >> 4, c8 = (i & 15) << 3;
            *reinterpret_cast<uint4 *>(dstW + r * 128 + c8) = *reinterpret_cast<const uint4 *>(shOutHalf + r * 128 + c8);
        }

        const size_t vOff = size_t(2 * keyHeads + head) * 128;
        for (int r = warp; r < 64; r += 8) {
            const float b = shBeta[r];
            const float4 vv = rowBase + r < sequence
                ? Qwen4GdnLoad4(qkv + (rowBase + r) * channels + vOff, lane)
                : make_float4(0, 0, 0, 0);
            const int c4 = lane << 2;
            *reinterpret_cast<half2 *>(&shK[r][c4 + 0]) = __floats2half2_rn(vv.x * b, vv.y * b);
            *reinterpret_cast<half2 *>(&shK[r][c4 + 2]) = __floats2half2_rn(vv.z * b, vv.w * b);
        }
        __syncthreads();

        {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> fl;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> fv;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> fu[4];
            #pragma unroll
            for (int n = 0; n < 4; ++n) wmma::fill_fragment(fu[n], 0.0f);
            for (int d = 0; d < dMax; d += 16) {
                wmma::load_matrix_sync(fl, &sh1.wy.l[wr * 16][d], 72);
                #pragma unroll
                for (int n = 0; n < 4; ++n) {
                    wmma::load_matrix_sync(fv, &shK[d][wc * 64 + n * 16], 136);
                    wmma::mma_sync(fu[n], fl, fv, fu[n]);
                }
            }
            #pragma unroll
            for (int n = 0; n < 4; ++n)
                layout.StoreHalf(fu[n], shOutHalf + wr * 16 * 128 + wc * 64 + n * 16, 128);
        }
        __syncthreads();
        half *dstU = outU + chunkIdx * (64 * 128);
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int i = tid + s * 256;
            const int r = i >> 4, c8 = (i & 15) << 3;
            *reinterpret_cast<uint4 *>(dstU + r * 128 + c8) = *reinterpret_cast<const uint4 *>(shOutHalf + r * 128 + c8);
        }
#endif
    }

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    __device__ __forceinline__ void StoreGdnValueResidual8(const half *input, const float *predicted, half *output) {
        union { uint4 packed; half2 pairs[4]; } values;
        values.packed = __ldg(reinterpret_cast<const uint4 *>(input));
        const float4 *corrections = reinterpret_cast<const float4 *>(predicted);
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const float4 t = corrections[i];
            const float2 lo = __half22float2(values.pairs[2 * i]);
            const float2 hi = __half22float2(values.pairs[2 * i + 1]);
            values.pairs[2 * i] = __floats2half2_rn(lo.x - t.x, lo.y - t.y);
            values.pairs[2 * i + 1] = __floats2half2_rn(hi.x - t.z, hi.y - t.w);
        }
        *reinterpret_cast<uint4 *>(output) = values.packed;
    }

    // Four warps stage a 64-row tile. Q and K are scaled per row before WMMA.
    template <int Columns, bool Scale>
    __device__ __forceinline__ void LoadGdnRecurrentTile(
            const half *src, half (&dst)[64][Columns + 8], const float *rowScale = nullptr) {
        constexpr int vectorsPerRow = Columns / 8;
        #pragma unroll
        for (int step = 0; step < 64 * vectorsPerRow / 128; ++step) {
            const int i = threadIdx.x + step * 128;
            const int row = i / vectorsPerRow;
            const int col = (i % vectorsPerRow) * 8;
            union { uint4 packed; half2 pairs[4]; } values;
            values.packed = __ldg(reinterpret_cast<const uint4 *>(src + row * Columns + col));
            if constexpr (Scale) {
                const half2 scale = __float2half2_rn(rowScale[row]);
                #pragma unroll
                for (int pair = 0; pair < 4; ++pair) values.pairs[pair] = __hmul2(values.pairs[pair], scale);
            }
            *reinterpret_cast<uint4 *>(&dst[row][col]) = values.packed;
        }
    }
#endif

    // Keep the recurrent state in WMMA fragments across chunks.
    __global__ __launch_bounds__(128, 2)
    void Qwen4GdnChunkRecurrentWU_4W(
            const half * __restrict__ inW, const half * __restrict__ inU,
            const half * __restrict__ inM,
            const half * __restrict__ inQ, const half * __restrict__ inK,
            const float * __restrict__ inG,
            const float * __restrict__ stateIn, float * __restrict__ stateOut,
            float * __restrict__ output,
            int keyHeads, int valueHeads, int sequence, int numChunks) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        using namespace nvcuda;
        const int head = blockIdx.x;
        const int vTile = blockIdx.y;
        const int vBase = vTile * 32;
        const int keyHead = head / (valueHeads / keyHeads);
        const int tid = threadIdx.x;
        const int warp = tid >> 5;
        const int rBase = warp * 16;
        const int mBase = warp * 32;

        wmma::fragment<wmma::accumulator, 16, 16, 16, float> s00, s01, s10, s11;
        const size_t stateBase = size_t(head) * 128 * 128 + vBase;
        wmma::load_matrix_sync(s00, stateIn + stateBase + (mBase + 0) * 128 + 0, 128, wmma::mem_row_major);
        wmma::load_matrix_sync(s01, stateIn + stateBase + (mBase + 0) * 128 + 16, 128, wmma::mem_row_major);
        wmma::load_matrix_sync(s10, stateIn + stateBase + (mBase + 16) * 128 + 0, 128, wmma::mem_row_major);
        wmma::load_matrix_sync(s11, stateIn + stateBase + (mBase + 16) * 128 + 16, 128, wmma::mem_row_major);

        __shared__ __align__(32) half shS[128][40];
        __shared__ __align__(32) half shX[64][136];
        __shared__ __align__(32) half shV[64][40];
        __shared__ __align__(32) union {
            float tmp[64][36];
            half m[64][72];
        } shTmp;
        __shared__ float shExpG[64], shExpDecay[64];

        const GdnAccumulatorLayout layout(&shTmp.tmp[0][0]);
        const size_t headChunkBase = size_t(head) * numChunks;
        const size_t khChunkBase = size_t(keyHead) * numChunks;

        for (int c = 0; c < numChunks; ++c) {
            const size_t cid = headChunkBase + c;
            const size_t khCid = khChunkBase + c;
            const size_t rowBase = size_t(c) * 64;

            if (tid < 64) {
                const float g = inG[cid * 64 + tid];
                const float gLast = inG[cid * 64 + 63];
                shExpG[tid] = __expf(g);
                shExpDecay[tid] = __expf(gLast - g);
            }
            layout.StoreHalf(s00, &shS[mBase][0], 40);
            layout.StoreHalf(s01, &shS[mBase][16], 40);
            layout.StoreHalf(s10, &shS[mBase + 16][0], 40);
            layout.StoreHalf(s11, &shS[mBase + 16][16], 40);
            LoadGdnRecurrentTile<128, false>(inW + cid * (64 * 128), shX);
            __syncthreads();
            const float decay = shExpG[63];

            {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> fa;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> fb0, fb1;
                wmma::fragment<wmma::accumulator, 16, 16, 16, float> fc0, fc1;
                wmma::fill_fragment(fc0, 0.0f); wmma::fill_fragment(fc1, 0.0f);
                #pragma unroll
                for (int d = 0; d < 128; d += 16) {
                    wmma::load_matrix_sync(fa, &shX[rBase][d], 136);
                    wmma::load_matrix_sync(fb0, &shS[d][0], 40);
                    wmma::load_matrix_sync(fb1, &shS[d][16], 40);
                    wmma::mma_sync(fc0, fa, fb0, fc0);
                    wmma::mma_sync(fc1, fa, fb1, fc1);
                }
                wmma::store_matrix_sync(&shTmp.tmp[rBase][0], fc0, 36, wmma::mem_row_major);
                wmma::store_matrix_sync(&shTmp.tmp[rBase][16], fc1, 36, wmma::mem_row_major);
            }
            __syncthreads();

            const half *uPtr = inU + cid * (64 * 128) + vBase;
            {
                const int uRow0 = tid >> 2;
                const int uCol8 = (tid & 3) << 3;
                #pragma unroll
                for (int s = 0; s < 2; ++s) {
                    const int r = uRow0 + s * 32;
                    StoreGdnValueResidual8(uPtr + r * 128 + uCol8, &shTmp.tmp[r][uCol8], &shV[r][uCol8]);
                }
            }
            __syncthreads();
            LoadGdnRecurrentTile<128, true>(inQ + khCid * (64 * 128), shX, shExpG);
            LoadGdnRecurrentTile<64, false>(inM + cid * (64 * 64), shTmp.m);
            __syncthreads();

            {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> fa;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> fb0, fb1;
                wmma::fragment<wmma::accumulator, 16, 16, 16, float> fo0, fo1;
                wmma::fill_fragment(fo0, 0.0f); wmma::fill_fragment(fo1, 0.0f);
                #pragma unroll
                for (int d = 0; d < 128; d += 16) {
                    wmma::load_matrix_sync(fa, &shX[rBase][d], 136);
                    wmma::load_matrix_sync(fb0, &shS[d][0], 40);
                    wmma::load_matrix_sync(fb1, &shS[d][16], 40);
                    wmma::mma_sync(fo0, fa, fb0, fo0);
                    wmma::mma_sync(fo1, fa, fb1, fo1);
                }
                const int dMax = rBase + 16;
                for (int d = 0; d < dMax; d += 16) {
                    wmma::load_matrix_sync(fa, &shTmp.m[rBase][d], 72);
                    wmma::load_matrix_sync(fb0, &shV[d][0], 40);
                    wmma::load_matrix_sync(fb1, &shV[d][16], 40);
                    wmma::mma_sync(fo0, fa, fb0, fo0);
                    wmma::mma_sync(fo1, fa, fb1, fo1);
                }
                __syncthreads();
                wmma::store_matrix_sync(&shTmp.tmp[rBase][0], fo0, 36, wmma::mem_row_major);
                wmma::store_matrix_sync(&shTmp.tmp[rBase][16], fo1, 36, wmma::mem_row_major);
            }
            LoadGdnRecurrentTile<128, true>(inK + khCid * (64 * 128), shX, shExpDecay);
            __syncthreads();

            {
                const int oRow0 = tid >> 3;
                const int oCol4 = (tid & 7) << 2;
                #pragma unroll
                for (int s = 0; s < 4; ++s) {
                    const int r = oRow0 + s * 16;
                    if (rowBase + r >= sequence) continue;
                    *reinterpret_cast<float4 *>(&output[((rowBase + r) * valueHeads + head) * 128 + vBase + oCol4]) =
                        *reinterpret_cast<const float4 *>(&shTmp.tmp[r][oCol4]);
                }
            }
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                s00.x[e] *= decay; s01.x[e] *= decay;
                s10.x[e] *= decay; s11.x[e] *= decay;
            }
            {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::col_major> fk0, fk1;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> fv0, fv1;
                #pragma unroll
                for (int ks = 0; ks < 64; ks += 16) {
                    wmma::load_matrix_sync(fk0, &shX[ks][mBase], 136);
                    wmma::load_matrix_sync(fk1, &shX[ks][mBase + 16], 136);
                    wmma::load_matrix_sync(fv0, &shV[ks][0], 40);
                    wmma::load_matrix_sync(fv1, &shV[ks][16], 40);
                    wmma::mma_sync(s00, fk0, fv0, s00);
                    wmma::mma_sync(s01, fk0, fv1, s01);
                    wmma::mma_sync(s10, fk1, fv0, s10);
                    wmma::mma_sync(s11, fk1, fv1, s11);
                }
            }
            __syncthreads();
        }

        wmma::store_matrix_sync(stateOut + stateBase + (mBase + 0) * 128 + 0, s00, 128, wmma::mem_row_major);
        wmma::store_matrix_sync(stateOut + stateBase + (mBase + 0) * 128 + 16, s01, 128, wmma::mem_row_major);
        wmma::store_matrix_sync(stateOut + stateBase + (mBase + 16) * 128 + 0, s10, 128, wmma::mem_row_major);
        wmma::store_matrix_sync(stateOut + stateBase + (mBase + 16) * 128 + 16, s11, 128, wmma::mem_row_major);
#endif
    }

    // Bit-exact V16 specialization (8 CTAs per value head) to saturate SM70 when valueHeads <= 16 (e.g. TP2).
    __global__ __launch_bounds__(128, 2)
    void Qwen4GdnChunkRecurrentWU_V16_4W(
            const half * __restrict__ inW, const half * __restrict__ inU,
            const half * __restrict__ inM,
            const half * __restrict__ inQ, const half * __restrict__ inK,
            const float * __restrict__ inG,
            const float * __restrict__ stateIn, float * __restrict__ stateOut,
            float * __restrict__ output,
            int keyHeads, int valueHeads, int sequence, int numChunks) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        using namespace nvcuda;
        const int head = blockIdx.x;
        const int vTile = blockIdx.y;
        const int vBase = vTile * 16;
        const int keyHead = head / (valueHeads / keyHeads);
        const int tid = threadIdx.x;
        const int warp = tid >> 5;
        const int rBase = warp * 16;
        const int mBase = warp * 32;

        wmma::fragment<wmma::accumulator, 16, 16, 16, float> s0, s1;
        const size_t stateBase = size_t(head) * 128 * 128 + vBase;
        wmma::load_matrix_sync(s0, stateIn + stateBase + (mBase + 0) * 128, 128, wmma::mem_row_major);
        wmma::load_matrix_sync(s1, stateIn + stateBase + (mBase + 16) * 128, 128, wmma::mem_row_major);

        __shared__ __align__(32) half shS[128][24];
        __shared__ __align__(32) half shX[64][136];
        __shared__ __align__(32) half shV[64][24];
        __shared__ __align__(32) union {
            float tmp[64][20];
            half m[64][72];
        } shTmp;
        __shared__ float shExpG[64], shExpDecay[64];

        const GdnAccumulatorLayout layout(&shTmp.tmp[0][0]);
        const size_t headChunkBase = size_t(head) * numChunks;
        const size_t khChunkBase = size_t(keyHead) * numChunks;

        for (int c = 0; c < numChunks; ++c) {
            const size_t cid = headChunkBase + c;
            const size_t khCid = khChunkBase + c;
            const size_t rowBase = size_t(c) * 64;

            if (tid < 64) {
                const float g = inG[cid * 64 + tid];
                const float gLast = inG[cid * 64 + 63];
                shExpG[tid] = __expf(g);
                shExpDecay[tid] = __expf(gLast - g);
            }
            layout.StoreHalf(s0, &shS[mBase][0], 24);
            layout.StoreHalf(s1, &shS[mBase + 16][0], 24);
            LoadGdnRecurrentTile<128, false>(inW + cid * (64 * 128), shX);
            __syncthreads();
            const float decay = shExpG[63];

            {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> fa;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> fb;
                wmma::fragment<wmma::accumulator, 16, 16, 16, float> fc;
                wmma::fill_fragment(fc, 0.0f);
                #pragma unroll
                for (int d = 0; d < 128; d += 16) {
                    wmma::load_matrix_sync(fa, &shX[rBase][d], 136);
                    wmma::load_matrix_sync(fb, &shS[d][0], 24);
                    wmma::mma_sync(fc, fa, fb, fc);
                }
                wmma::store_matrix_sync(&shTmp.tmp[rBase][0], fc, 20, wmma::mem_row_major);
            }
            __syncthreads();

            const half *uPtr = inU + cid * (64 * 128) + vBase;
            {
                const int r = tid >> 1;
                const int uCol8 = (tid & 1) << 3;
                StoreGdnValueResidual8(uPtr + r * 128 + uCol8, &shTmp.tmp[r][uCol8], &shV[r][uCol8]);
            }
            __syncthreads();
            LoadGdnRecurrentTile<128, true>(inQ + khCid * (64 * 128), shX, shExpG);
            LoadGdnRecurrentTile<64, false>(inM + cid * (64 * 64), shTmp.m);
            __syncthreads();

            {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> fa;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> fb;
                wmma::fragment<wmma::accumulator, 16, 16, 16, float> fo;
                wmma::fill_fragment(fo, 0.0f);
                #pragma unroll
                for (int d = 0; d < 128; d += 16) {
                    wmma::load_matrix_sync(fa, &shX[rBase][d], 136);
                    wmma::load_matrix_sync(fb, &shS[d][0], 24);
                    wmma::mma_sync(fo, fa, fb, fo);
                }
                const int dMax = rBase + 16;
                for (int d = 0; d < dMax; d += 16) {
                    wmma::load_matrix_sync(fa, &shTmp.m[rBase][d], 72);
                    wmma::load_matrix_sync(fb, &shV[d][0], 24);
                    wmma::mma_sync(fo, fa, fb, fo);
                }
                __syncthreads();
                wmma::store_matrix_sync(&shTmp.tmp[rBase][0], fo, 20, wmma::mem_row_major);
            }
            LoadGdnRecurrentTile<128, true>(inK + khCid * (64 * 128), shX, shExpDecay);
            __syncthreads();

            {
                const int oRow0 = tid >> 2;
                const int oCol4 = (tid & 3) << 2;
                #pragma unroll
                for (int s = 0; s < 2; ++s) {
                    const int r = oRow0 + s * 32;
                    if (rowBase + r >= sequence) continue;
                    *reinterpret_cast<float4 *>(&output[((rowBase + r) * valueHeads + head) * 128 + vBase + oCol4]) =
                        *reinterpret_cast<const float4 *>(&shTmp.tmp[r][oCol4]);
                }
            }
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                s0.x[e] *= decay;
                s1.x[e] *= decay;
            }
            {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::col_major> fk0, fk1;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> fv;
                #pragma unroll
                for (int ks = 0; ks < 64; ks += 16) {
                    wmma::load_matrix_sync(fk0, &shX[ks][mBase], 136);
                    wmma::load_matrix_sync(fk1, &shX[ks][mBase + 16], 136);
                    wmma::load_matrix_sync(fv, &shV[ks][0], 24);
                    wmma::mma_sync(s0, fk0, fv, s0);
                    wmma::mma_sync(s1, fk1, fv, s1);
                }
            }
            __syncthreads();
        }

        wmma::store_matrix_sync(stateOut + stateBase + (mBase + 0) * 128, s0, 128, wmma::mem_row_major);
        wmma::store_matrix_sync(stateOut + stateBase + (mBase + 16) * 128, s1, 128, wmma::mem_row_major);
#endif
    }

    __global__ __launch_bounds__(128)
    void Qwen4PrefillRecurrentKernel(const float * __restrict__ qkv, const float * __restrict__ qk,
            const float2 * __restrict__ gates, const float * __restrict__ initial,
            float * __restrict__ state, float * __restrict__ output,
            int keyHeads, int valueHeads, int sequence) {
        // SPLIT=8 blocks per valueHead (16 V-cols/block, 8 K-groups x 16 K-elems/thread):
        // doubles SM occupancy vs SPLIT=4 and cuts barriers from 3 to 2 per token via double-buffered q/k.
        constexpr int SPLIT = 8;
        constexpr int V_COLS = 16;
        constexpr int K_PER_T = 16;
        const int head = (blockIdx.x / SPLIT) % valueHeads;
        const int batch = blockIdx.x / (SPLIT * valueHeads);
        const int first = (blockIdx.x % SPLIT) * V_COLS;
        const int tid = threadIdx.x;
        const int col = tid & (V_COLS - 1);
        const int group = tid >> 4;
        const int warp = tid >> 5;
        const int keyHead = head / (valueHeads / keyHeads);
        const size_t channels = size_t(2 * keyHeads + valueHeads) * 128;
        const size_t stateBase = (size_t(batch) * valueHeads + head) * 128 * 128;
        __shared__ float query[2][128], key[2][128], memoryPart[4][V_COLS], outputPart[4][V_COLS];
        float values[K_PER_T];
        #pragma unroll
        for (int i = 0; i < K_PER_T; ++i)
            values[i] = initial[stateBase + (group * K_PER_T + i) * 128 + first + col];
        size_t row = size_t(batch) * sequence;
        const float *norm = qk + (row * keyHeads + keyHead) * 256;
        query[0][tid] = norm[tid];
        key[0][tid] = norm[128 + tid];
        float nextV = qkv[row * channels + (2 * keyHeads + head) * 128 + first + col];
        float2 nextGate = gates[row * valueHeads + head];
        __syncthreads();
        for (int t = 0; t < sequence; ++t, ++row) {
            const int cur = t & 1, nxt = cur ^ 1;
            const float v = nextV, decay = nextGate.x, beta = nextGate.y;
            float nQ = 0.f, nK = 0.f;
            if (t + 1 < sequence) {
                norm = qk + ((row + 1) * keyHeads + keyHead) * 256;
                nQ = norm[tid]; nK = norm[128 + tid];
                nextV = qkv[(row + 1) * channels + (2 * keyHeads + head) * 128 + first + col];
                nextGate = gates[(row + 1) * valueHeads + head];
            }
            float memory = 0.f;
            #pragma unroll
            for (int i = 0; i < K_PER_T; ++i) {
                values[i] *= decay;
                memory = fmaf(values[i], key[cur][group * K_PER_T + i], memory);
            }
            memory += __shfl_xor_sync(0xffffffff, memory, V_COLS);
            if ((tid & 31) < V_COLS) memoryPart[warp][col] = memory;
            __syncthreads();
            const float sum = ((memoryPart[0][col] + memoryPart[1][col]) +
                               memoryPart[2][col]) + memoryPart[3][col];
            const float delta = (v - sum) * beta;
            float result = 0.f;
            #pragma unroll
            for (int i = 0; i < K_PER_T; ++i) {
                values[i] = fmaf(key[cur][group * K_PER_T + i], delta, values[i]);
                result = fmaf(values[i], query[cur][group * K_PER_T + i], result);
            }
            result += __shfl_xor_sync(0xffffffff, result, V_COLS);
            if ((tid & 31) < V_COLS) outputPart[warp][col] = result;
            if (t + 1 < sequence) {
                query[nxt][tid] = nQ;
                key[nxt][tid] = nK;
            }
            __syncthreads();
            if (tid < V_COLS)
                output[(row * valueHeads + head) * 128 + first + col] =
                    ((outputPart[0][col] + outputPart[1][col]) + outputPart[2][col]) + outputPart[3][col];
        }
        #pragma unroll
        for (int i = 0; i < K_PER_T; ++i)
            state[stateBase + (group * K_PER_T + i) * 128 + first + col] = values[i];
    }

    template<bool DeviceTop>
    __global__ void Qwen4TopProbabilityKernel(
            const float *logits, float *output, int vocabulary, float maximum,
            const float *top) {
        if constexpr (DeviceTop) maximum = top[1];
        __shared__ float partial[32];
        float sum = 0.0f;
        float correction = 0.0f;
        // A large vocabulary can put hundreds of tiny terms after the
        // maximum's exp(0). Compensate the per-thread sum so its rounding
        // does not decide whether a draft passes the confidence threshold.
        for (int i = threadIdx.x; i < vocabulary; i += blockDim.x) {
            const float value = expf(logits[i] - maximum) - correction;
            const float next = sum + value;
            correction = (next - sum) - value;
            sum = next;
        }
        for (int offset = 16; offset > 0; offset >>= 1)
            sum += __shfl_down_sync(0xffffffff, sum, offset);
        if ((threadIdx.x & 31) == 0) partial[threadIdx.x >> 5] = sum;
        __syncthreads();
        if (threadIdx.x < 32) {
            sum = partial[threadIdx.x];
            for (int offset = 16; offset > 0; offset >>= 1)
                sum += __shfl_down_sync(0xffffffff, sum, offset);
            if (threadIdx.x == 0) {
                const float probability = 1.0f / sum;
                if constexpr (DeviceTop) output[0] = top[0];
                output[DeviceTop ? 1 : 0] =
                    isfinite(maximum) && isfinite(probability) ? probability : 0.0f;
            }
        }
    }

    template<bool Shifted = false, bool HighPair = false>
    __device__ __forceinline__ unsigned Qwen4Fp8Pair(unsigned word) {
#if !defined(__CUDA_ARCH__) || defined(USE_ROCM) || __CUDA_ARCH__ < 530 || __CUDA_ARCH__ >= 890
        const __half2_raw pair = __nv_cvt_fp8x2_to_halfraw2(
            static_cast<unsigned short>(HighPair ? word >> 16 : word), __NV_E4M3);
        return unsigned(pair.x) | (unsigned(pair.y) << 16);
#else
        // Widen two E4M3 bytes to FP16 at 1/256 scale. Preserve the sign and
        // map the reserved E4M3 NaN codes to FP16 NaNs before restoring scale.
        const unsigned lanes = __byte_perm(word, 0u, HighPair ? 0x3424u : 0x1404u);
        const unsigned magnitude = (lanes >> 1) & 0x3f803f80u;
        const unsigned nan = (magnitude + 0x00800080u) & 0x40004000u;
        const unsigned bits = (lanes & 0x80008000u) | magnitude | nan;
        if constexpr (Shifted) return bits;
        const half2 v = __halves2half2(__ushort_as_half(bits), __ushort_as_half(bits >> 16));
        const __half2_raw pair = __hmul2(v, __float2half2_rn(256.0f));
        return unsigned(pair.x) | (unsigned(pair.y) << 16);
#endif
    }

    template<bool Shifted = false>
    __device__ __forceinline__ uint4 Qwen4Fp8Unpack8(uint2 bits) {
        return make_uint4(Qwen4Fp8Pair<Shifted>(bits.x), Qwen4Fp8Pair<Shifted, true>(bits.x),
                          Qwen4Fp8Pair<Shifted>(bits.y), Qwen4Fp8Pair<Shifted, true>(bits.y));
    }

    __device__ __forceinline__ uint4 Qwen4Fp8Load8(const void *base, uint64_t offset) {
        return Qwen4Fp8Unpack8(*reinterpret_cast<const uint2 *>(static_cast<const uint8_t *>(base) + offset));
    }

    inline bool Qwen4IsQuantizedKV(fastllm::DataType type) {
        return type == fastllm::FP8_E4M3 || type == fastllm::FP4_E2M1;
    }

    struct Qwen4CacheAddress {
        const int32_t *keyPages = nullptr;
        const int32_t *valuePages = nullptr;
        int pageLen = 0, heads = 0, headDim = 0;
        bool fp8 = false, contiguousTokenMajor = false;
        __device__ __forceinline__ bool TokenMajorRows() const { return pageLen > 0 || contiguousTokenMajor; }
        // Number of 16-element quantization blocks in one physical FP4 page.
        unsigned fp4Blocks = 0;
        const int *residentSlots = nullptr;
        void *hostKey = nullptr, *hostValue = nullptr;

        struct PackedRow {
            const uint8_t *data, *scales;
            __device__ __forceinline__ float Load(int col) const {
                __nv_fp8_e4m3 scale;
                scale.__x = __ldg(scales + col / 16);
                return FastllmFP4KVDecode(__ldg(data + col / 2) >> ((col & 1) * 4)) * float(scale);
            }
            __device__ __forceinline__ uint4 Load8(int col) const {
                return FastllmReadFP4KVHalf8(data + col / 2, scales + col / 16);
            }
        };
        __device__ __forceinline__ PackedRow Fp4Row(const void *base, uint64_t offset) const {
            const uint64_t block = offset >> 4;
            const unsigned inPage = (fp4Blocks & (fp4Blocks - 1)) == 0
                ? unsigned(block) & (fp4Blocks - 1) : unsigned(block % fp4Blocks);
            const auto *page = static_cast<const uint8_t *>(base) + (block - inPage) * 9;
            return {page + inPage * 8 + ((offset & 15) >> 1), page + fp4Blocks * 8 + inPage};
        }
        template<bool Quantized>
        __device__ __forceinline__ uint4 LoadVector8(const void *base, uint64_t offset) const {
            if constexpr (Quantized) {
                if (fp4Blocks) return Fp4Row(base, offset).Load8(0);
                return Qwen4Fp8Load8(base, offset);
            } else {
                return *reinterpret_cast<const uint4 *>(static_cast<const half *>(base) + offset);
            }
        }
        __device__ __forceinline__ PackedRow Fp4TokenRow(const void *base, int head, uint64_t token) const {
            const auto *data = static_cast<const uint8_t *>(base) + (token * heads + head) * (fp4Blocks * 9u);
            return {data, data + fp4Blocks * 8};
        }
        // The page table already gives the physical page. Build both row pointers
        // directly so the attention tile does not divide the physical offset a second time.
        __device__ __forceinline__ PackedRow ReadFp4Row(bool value, const void *base, int head,
                                                         int token, uint64_t stride) const {
            if (residentSlots) {
                const int slot = residentSlots[token / 4];
                const uint64_t row = slot < 0 ? token : uint64_t(slot) * 4 + token % 4;
                return Fp4TokenRow(slot < 0 ? (value ? hostValue : hostKey) : base, head, row);
            }
            if (contiguousTokenMajor) return Fp4TokenRow(base, head, token);
            if (!pageLen) return Fp4Row(base, uint64_t(head) * stride + uint64_t(token) * headDim);
            const unsigned logical = unsigned(token) / unsigned(pageLen);
            const unsigned local = unsigned(token) - logical * unsigned(pageLen);
            const unsigned physical = (value ? valuePages : keyPages)[logical];
            const auto *page = static_cast<const uint8_t *>(base) + uint64_t(physical) * fp4Blocks * 9;
            const unsigned block = (local * heads + head) * (headDim / 16);
            return {page + block * 8, page + fp4Blocks * 8 + block};
        }
        // Lanes in a warp own adjacent pairs (decode) or eight values (prefill).
        // Cooperatively choose the same rounded block16 scale as the scalar writer.
        template<int N>
        __device__ __forceinline__ void StoreFp4Vector(void *base, uint64_t offset, const half *values) const {
            static_assert(N == 2 || N == 8);
            float amax = 0.0f;
#pragma unroll
            for (int i = 0; i < N; ++i) amax = fmaxf(amax, fabsf(__half2float(values[i])));
#pragma unroll
            for (int d = 1; d < 16 / N; d *= 2)
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, d));
            const __nv_fp8_e4m3 scale(amax / 6.0f);
            const float s = float(scale), inv = s > 0 ? 1.0f / s : 0.0f;
            const auto row = Fp4Row(base, offset);
            if (!(offset & 15)) *const_cast<uint8_t *>(row.scales) = scale.__x;
            unsigned codes = 0;
#pragma unroll
            for (int i = 0; i < N; i += 2) {
                const float lo = __half2float(values[i]) * inv, hi = __half2float(values[i + 1]) * inv;
                unsigned pair;
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || (defined(__CUDA_ARCH_FAMILY_SPECIFIC__) && __CUDA_ARCH_FAMILY_SPECIFIC__ == 1200)
                asm("{ .reg .b8 q; cvt.rn.satfinite.e2m1x2.f32 q,%2,%1; cvt.u32.u8 %0,q; }"
                    : "=r"(pair) : "f"(lo), "f"(hi));
#else
                pair = FastllmFP4KVEncode(lo) | (unsigned(FastllmFP4KVEncode(hi)) << 4);
#endif
                codes |= pair << (4 * i);
            }
            if constexpr (N == 8) *reinterpret_cast<unsigned *>(const_cast<uint8_t *>(row.data)) = codes;
            else *const_cast<uint8_t *>(row.data) = codes;
        }

        template<typename T>
        __device__ __forceinline__ void StoreBlock(bool value, void *base, int head, int token,
                                                   uint64_t stride, int col, const T *input) const {
            if (residentSlots) {
                // Each token/head row stores its codes followed by its block scales.
                // Keep the host authoritative even for recently restored hot slots.
                const size_t rowBytes = size_t(fp4Blocks) * 9;
                const int slot = residentSlots[token / 4];
                uint8_t *mirror = slot < 0 ? nullptr : static_cast<uint8_t *>(base) +
                    ((uint64_t(slot) * 4 + token % 4) * heads + head) * rowBytes;
                auto *host = static_cast<uint8_t *>(value ? hostValue : hostKey) +
                    (uint64_t(token) * heads + head) * rowBytes;
                FastllmWriteFP4KVBlock(host, input, col, headDim, mirror);
                return;
            }
            FastllmWriteFP4KVBlock(static_cast<uint8_t *>(base), input,
                Offset(value, head, token, stride) + col, uint64_t(fp4Blocks) * 16);
        }

        template <typename T>
        __device__ __forceinline__ const T *Read(
                bool value, const T *base, int head, int token, uint64_t stride) const {
            if (!residentSlots) return base + Offset(value, head, token, stride);
            const int slot = residentSlots[token / 4];
            const uint64_t row = slot < 0 ? token : slot * 4 + token % 4;
            const T *data = slot < 0 ? (const T *)(value ? hostValue : hostKey) : base;
            return data + (row * heads + head) * headDim;
        }

        template <typename T>
        __device__ __forceinline__ float LoadFloat(const T *base, uint64_t offset) const {
            if (fp4Blocks) return Fp4Row(base, offset).Load(offset & 1);
            return fp8 ? float(reinterpret_cast<const __nv_fp8_e4m3 *>(base)[offset])
                       : FastllmAttentionValueToFloat(base[offset]);
        }

        template <typename T>
        __device__ __forceinline__ T Load(bool value, const T *base, int head, int token,
                                          uint64_t stride, int col) const {
            if (fp4Blocks) {
                return FastllmAttentionFloatToValue<T>(ReadFp4Row(value, base, head, token, stride).Load(col));
            }
            if (fp8) {
                const auto *row = Read(value, reinterpret_cast<const __nv_fp8_e4m3 *>(base), head, token, stride);
                return FastllmAttentionFloatToValue<T>(float(row[col]));
            }
            return Read(value, base, head, token, stride)[col];
        }

        template <typename T>
        __device__ __forceinline__ void StoreEncoded(
                bool value, T *base, int head, int token, uint64_t stride, int col, T v) const {
            if (!residentSlots) {
                base[Offset(value, head, token, stride) + col] = v;
                return;
            }
            ((T *)(value ? hostValue : hostKey))[(uint64_t(token) * heads + head) * headDim + col] = v;
            const int slot = residentSlots[token / 4];
            if (slot >= 0)
                base[((uint64_t(slot) * 4 + token % 4) * heads + head) * headDim + col] = v;
        }

        template <typename T>
        __device__ __forceinline__ void Store(
                bool value, T *base, int head, int token, uint64_t stride, int col, T v) const {
            if (fp8) StoreEncoded(value, reinterpret_cast<__nv_fp8_e4m3 *>(base), head, token, stride, col,
                                  __nv_fp8_e4m3(FastllmAttentionValueToFloat(v)));
            else StoreEncoded(value, base, head, token, stride, col, v);
        }

        template<class Element, class Pack>
        __device__ __forceinline__ void StorePrefillPack(bool value, void *base, int head,
                int token, uint64_t stride, int col, Pack packed) const {
            if (!residentSlots) {
                const uint64_t offset = Offset(value, head, token, stride) + col;
                *reinterpret_cast<Pack *>(static_cast<Element *>(base) + offset) = packed;
                return;
            }
            const uint64_t row = (uint64_t(token) * heads + head) * headDim;
            auto *host = static_cast<Element *>(value ? hostValue : hostKey);
            *reinterpret_cast<Pack *>(host + row + col) = packed;
            const int slot = residentSlots[token / 4];
            if (slot >= 0) {
                const uint64_t hot = ((uint64_t(slot) * 4 + token % 4) * heads + head) * headDim;
                *reinterpret_cast<Pack *>(static_cast<Element *>(base) + hot + col) = packed;
            }
        }

        // Staged and physically resolved rows are token-major. Logical rows may
        // reside in a paged pool, a hot slot, or directly in mapped host memory.
        template<bool TokenMajor = false>
        __device__ __forceinline__ uint4 LoadHalf8(bool value, const void *base, int head,
                                                   int token, uint64_t stride, int col) const {
            const uint64_t offset = (uint64_t(token) * heads + head) * headDim + col;
            if (fp4Blocks) {
                if constexpr (TokenMajor) return Fp4TokenRow(base, head, token).Load8(col);
                return ReadFp4Row(value, base, head, token, stride).Load8(col);
            }
            if (fp8) {
                const auto *bytes = static_cast<const uint8_t *>(base);
                if constexpr (TokenMajor) return Qwen4Fp8Load8(bytes, offset);
                return Qwen4Fp8Load8(Read(value, bytes, head, token, stride), col);
            }
            const auto *data = static_cast<const half *>(base);
            const half *ptr = TokenMajor ? data + offset : Read(value, data, head, token, stride) + col;
            return *reinterpret_cast<const uint4 *>(ptr);
        }

        __device__ __forceinline__ uint64_t Offset(
                bool value, int head, int token, uint64_t stride) const {
            if (pageLen == 0) {
                if (contiguousTokenMajor) return (uint64_t(token) * heads + head) * headDim;
                return uint64_t(head) * stride + uint64_t(token) * headDim;
            }
            const int page = (value ? valuePages : keyPages)[token / pageLen];
            return (((uint64_t)page * pageLen + token % pageLen) * heads + head) * headDim;
        }

        __device__ __forceinline__ uint64_t OffsetFast256(
                bool value, int head, int token, uint64_t stride,
                int pageShift, int pageMask) const {
            if (pageLen == 0) return (uint64_t)head * stride + (uint64_t)token * 256ULL;
            const int page = __ldg((value ? valuePages : keyPages) + (token >> pageShift));
            return (((uint64_t)page << pageShift) + uint64_t(token & pageMask)) *
                       uint64_t(heads) * 256ULL + uint64_t(head) * 256ULL;
        }
    };

    void *Qwen4CachePayload(const fastllm::Data &cache) {
        return cache.isPagedKVCache ? cache.pagedKVCacheData->cudaData : cache.cudaData;
    }

    static void *Qwen4BorrowSparsePlan(const fastllm::Data &value, size_t bytes, bool &own) {
        size_t available = 0;
        void *plan = FastllmBorrowCudaTempBuffer(bytes, &available, &own);
        if (plan && (available < bytes || !fastllm::qwen4::QsaPlanFits(plan, bytes, Qwen4CachePayload(value)))) {
            FastllmReleaseCudaTempBuffer(plan, own);
            return nullptr;
        }
        return plan;
    }

    Qwen4CacheAddress Qwen4GetCacheAddress(const fastllm::Data &key,
                                           const fastllm::Data &value) {
        Qwen4CacheAddress address;
        address.fp8 = key.dataType == fastllm::FP8_E4M3;
        address.heads = key.dims.empty() ? key.expansionDims[0] : key.dims[0];
        address.headDim = key.dims.empty() ? key.expansionDims.back() : key.dims.back();
        if (auto *cache = fastllm::Qwen4GetKvMem(key)) {
            fastllm::AssertInFastLLM(key.kvMemCache == value.kvMemCache,
                                   "Qwen4 KVMem key/value owners differ.");
            address.residentSlots = cache->pageSlots;
            address.hostKey = cache->mappedKey;
            address.hostValue = cache->mappedValue;
        } else if (key.isPagedKVCache || value.isPagedKVCache) {
            fastllm::AssertInFastLLM(
                key.isPagedKVCache && value.isPagedKVCache &&
                key.pagedKVCacheData && value.pagedKVCacheData &&
                key.pageLen > 0 && key.pageLen == value.pageLen &&
                key.cudaData && value.cudaData,
                "Qwen4 paged CUDA kernels require prepared device page tables.\n");
            address.keyPages = (const int32_t*)key.cudaData;
            address.valuePages = (const int32_t*)value.cudaData;
            address.pageLen = key.pageLen;
        }
        if (key.dataType == fastllm::FP4_E2M1) {
            const unsigned elements = address.pageLen ? address.pageLen * address.heads * address.headDim : address.headDim;
            address.fp4Blocks = elements / 16;
        }
        return address;
    }
    __global__ void Qwen4MergeTpGreedyKernel(
            const float *candidates, int *output, float *floatOutput,
            int vocabulary, int ranks) {
        int bestId = 0;
        float bestScore = candidates[1];
        for (int rank = 0; rank < ranks; ++rank) {
            const int offset = (int)((int64_t)(vocabulary / 256) * rank / ranks) * 256;
            const int id = (int)(candidates[rank * 2] + 1e-3f) + offset;
            const float score = candidates[rank * 2 + 1];
            const unsigned order = __brev((unsigned)id & 255);
            const unsigned bestOrder = __brev((unsigned)bestId & 255);
            // CUDA TopK keeps the left side of equal-score reductions:
            // bit-reversed lane order, then the first row in that lane.
            if (rank == 0 || score > bestScore ||
                (score == bestScore &&
                 (order < bestOrder || (order == bestOrder && id < bestId)))) {
                bestId = id;
                bestScore = score;
            }
        }
        *output = bestId;
        *floatOutput = (float)bestId;
    }

    template <typename T>
    __device__ __forceinline__ float Qwen4CudaToFloat(T value) {
        return (float)value;
    }

    template <>
    __device__ __forceinline__ float Qwen4CudaToFloat<half>(half value) {
        return __half2float(value);
    }

    template <>
    __device__ __forceinline__ float Qwen4CudaToFloat<__nv_bfloat16>(
            __nv_bfloat16 value) {
        return __bfloat162float(value);
    }

    template <typename T>
    __device__ __forceinline__ T Qwen4CudaFromFloat(float value);

    template <>
    __device__ __forceinline__ float Qwen4CudaFromFloat<float>(float value) {
        return value;
    }

    template <>
    __device__ __forceinline__ half Qwen4CudaFromFloat<half>(float value) {
        return __float2half_rn(value);
    }

    template <>
    __device__ __forceinline__ __nv_bfloat16
    Qwen4CudaFromFloat<__nv_bfloat16>(float value) {
        return __float2bfloat16_rn(value);
    }

    // Match the public ToDataType conversion kernels. In particular,
    // FastllmCudaFloat2HalfKernel uses round-toward-zero, which is observable
    // when the converted activation feeds the recurrent GDN.
    template <typename T>
    __device__ __forceinline__ T Qwen4CudaCastFromFloat(float value);

    template <>
    __device__ __forceinline__ float Qwen4CudaCastFromFloat<float>(
            float value) {
        return value;
    }

    template <>
    __device__ __forceinline__ half Qwen4CudaCastFromFloat<half>(float value) {
        return __float2half_rz(value);
    }

    template <>
    __device__ __forceinline__ __nv_bfloat16
    Qwen4CudaCastFromFloat<__nv_bfloat16>(float value) {
        return __float2bfloat16_rn(value);
    }

    __device__ __forceinline__ void Qwen4CudaStoreCast(
            void *data, int type, uint64_t index, float value) {
        if (type == (int)fastllm::DataType::FLOAT32) {
            ((float*)data)[index] = value;
        } else if (type == (int)fastllm::DataType::FLOAT16) {
            ((half*)data)[index] =
                Qwen4CudaCastFromFloat<half>(value);
        } else {
            ((__nv_bfloat16*)data)[index] =
                Qwen4CudaCastFromFloat<__nv_bfloat16>(value);
        }
    }

    template <typename T>
    __device__ __forceinline__ float Qwen4CudaRound(float value) {
        return Qwen4CudaToFloat(Qwen4CudaFromFloat<T>(value));
    }

    __device__ __forceinline__ float Qwen4CudaSigmoid(float value) {
        return 1.0f / (1.0f + expf(-value));
    }

    template <typename T>
    __device__ __forceinline__ float Qwen4CudaSigmoidRounded(T value) {
        return Qwen4CudaRound<T>(Qwen4CudaSigmoid(
            Qwen4CudaToFloat(value)));
    }

    template <>
    __device__ __forceinline__ float Qwen4CudaSigmoidRounded<float>(
            float value) {
        return 1.0 / (1.0 + expf(-value));
    }

    template <>
    __device__ __forceinline__ float Qwen4CudaSigmoidRounded<half>(
            half value) {
#ifdef CUDA_NO_TENSOR_CORE
        return __half2float(__float2half_rn(
            1.0f / (1.0f + expf(-__half2float(value)))));
#else
        return __half2float(__hdiv(
            __float2half_rn(1.0f),
            __hadd(__float2half_rn(1.0f), hexp(-value))));
#endif
    }

    template <typename T, int THREADS>
    __global__ void Qwen4GroupedRMSNormKernel(
            const T *input, const float *weight, T *output,
            int rows, int groups, int groupChannels, float eps) {
        const int item = blockIdx.x;
        if (item >= rows * groups) {
            return;
        }
        const int group = item % groups;
        const int row = item / groups;
        const int channels = groups * groupChannels;
        const uint64_t base = (uint64_t)row * channels +
                              (uint64_t)group * groupChannels;

        const T *groupInput = input + base;
        T *groupOutput = output + base;
        const float *groupWeight = weight +
                                   (uint64_t)group * groupChannels;

        // Match the vector mapping used by FastllmCudaRMSNorm.  Besides being
        // faster than scalar loads, keeping the same reduction tree preserves
        // the legacy path's floating-point result when the per-stream width is
        // vector aligned (as it is for Qwen4-Exp).
        float sum = 0.0f;
        if constexpr (std::is_same_v<T, float>) {
            if ((groupChannels & 3) == 0) {
                const int packedChannels = groupChannels / 4;
                const float4 *packedInput =
                    reinterpret_cast<const float4 *>(groupInput);
                for (int index = threadIdx.x; index < packedChannels;
                     index += THREADS) {
                    const float4 value = packedInput[index];
                    sum += value.x * value.x + value.y * value.y +
                           value.z * value.z + value.w * value.w;
                }
            } else {
                for (int channel = threadIdx.x; channel < groupChannels;
                     channel += THREADS) {
                    const float value = groupInput[channel];
                    sum += value * value;
                }
            }
        } else if constexpr (std::is_same_v<T, half>) {
            if ((groupChannels & 1) == 0) {
                const int packedChannels = groupChannels / 2;
                const half2 *packedInput =
                    reinterpret_cast<const half2 *>(groupInput);
                for (int index = threadIdx.x; index < packedChannels;
                     index += THREADS) {
                    const float2 value = __half22float2(packedInput[index]);
                    sum += value.x * value.x + value.y * value.y;
                }
            } else {
                for (int channel = threadIdx.x; channel < groupChannels;
                     channel += THREADS) {
                    const float value = __half2float(groupInput[channel]);
                    sum += value * value;
                }
            }
        } else {
            if ((groupChannels & 1) == 0) {
                const int packedChannels = groupChannels / 2;
                const __nv_bfloat162 *packedInput =
                    reinterpret_cast<const __nv_bfloat162 *>(groupInput);
                for (int index = threadIdx.x; index < packedChannels;
                     index += THREADS) {
                    const __nv_bfloat162 value = packedInput[index];
                    const float low = __bfloat162float(value.x);
                    const float high = __bfloat162float(value.y);
                    sum += low * low + high * high;
                }
            } else {
                for (int channel = threadIdx.x; channel < groupChannels;
                     channel += THREADS) {
                    const float value =
                        __bfloat162float(groupInput[channel]);
                    sum += value * value;
                }
            }
        }
        for (int offset = 16; offset > 0; offset >>= 1) {
            sum += __shfl_down_sync(0xffffffff, sum, offset);
        }
        __shared__ float warpSums[THREADS / 32];
        __shared__ float scale;
        const int lane = threadIdx.x & 31;
        const int warp = threadIdx.x >> 5;
        if (lane == 0) {
            warpSums[warp] = sum;
        }
        __syncthreads();
        if (warp == 0) {
            float total = lane < THREADS / 32 ? warpSums[lane] : 0.0f;
            for (int offset = 16; offset > 0; offset >>= 1) {
                total += __shfl_down_sync(0xffffffff, total, offset);
            }
            if (lane == 0) {
                scale = rsqrtf(total / groupChannels + eps);
            }
        }
        __syncthreads();

        if constexpr (std::is_same_v<T, float>) {
            if ((groupChannels & 3) == 0) {
                const int packedChannels = groupChannels / 4;
                const float4 *packedInput =
                    reinterpret_cast<const float4 *>(groupInput);
                float4 *packedOutput =
                    reinterpret_cast<float4 *>(groupOutput);
                const float4 *packedWeight =
                    reinterpret_cast<const float4 *>(groupWeight);
                for (int index = threadIdx.x; index < packedChannels;
                     index += THREADS) {
                    const float4 value = packedInput[index];
                    const float4 currentWeight = packedWeight[index];
                    packedOutput[index] = {
                        value.x * scale * currentWeight.x,
                        value.y * scale * currentWeight.y,
                        value.z * scale * currentWeight.z,
                        value.w * scale * currentWeight.w};
                }
            } else {
                for (int channel = threadIdx.x; channel < groupChannels;
                     channel += THREADS) {
                    groupOutput[channel] = groupInput[channel] * scale *
                                           groupWeight[channel];
                }
            }
        } else if constexpr (std::is_same_v<T, half>) {
            if ((groupChannels & 1) == 0) {
                const int packedChannels = groupChannels / 2;
                const half2 *packedInput =
                    reinterpret_cast<const half2 *>(groupInput);
                half2 *packedOutput = reinterpret_cast<half2 *>(groupOutput);
                for (int index = threadIdx.x; index < packedChannels;
                     index += THREADS) {
                    const float2 value = __half22float2(packedInput[index]);
                    packedOutput[index] = __floats2half2_rn(
                        value.x * scale * groupWeight[index * 2],
                        value.y * scale * groupWeight[index * 2 + 1]);
                }
            } else {
                for (int channel = threadIdx.x; channel < groupChannels;
                     channel += THREADS) {
                    groupOutput[channel] = __float2half_rn(
                        __half2float(groupInput[channel]) * scale *
                        groupWeight[channel]);
                }
            }
        } else {
            if ((groupChannels & 1) == 0) {
                const int packedChannels = groupChannels / 2;
                const __nv_bfloat162 *packedInput =
                    reinterpret_cast<const __nv_bfloat162 *>(groupInput);
                __nv_bfloat162 *packedOutput =
                    reinterpret_cast<__nv_bfloat162 *>(groupOutput);
                for (int index = threadIdx.x; index < packedChannels;
                     index += THREADS) {
                    const __nv_bfloat162 value = packedInput[index];
                    __nv_bfloat162 result;
                    result.x = __float2bfloat16_rn(
                        __bfloat162float(value.x) * scale *
                        groupWeight[index * 2]);
                    result.y = __float2bfloat16_rn(
                        __bfloat162float(value.y) * scale *
                        groupWeight[index * 2 + 1]);
                    packedOutput[index] = result;
                }
            } else {
                for (int channel = threadIdx.x; channel < groupChannels;
                     channel += THREADS) {
                    groupOutput[channel] = __float2bfloat16_rn(
                        __bfloat162float(groupInput[channel]) * scale *
                        groupWeight[channel]);
                }
            }
        }
    }

    template <typename T, typename LogitT>
    __global__ void Qwen4HyperMixKernel(
            const T *normalized, const LogitT *mixLogits, T *output,
            uint64_t count, int groups, int outputChannels) {
        const uint64_t outputIndex = (uint64_t)blockIdx.x * blockDim.x +
                                     threadIdx.x;
        if (outputIndex >= count) {
            return;
        }
        const uint64_t row = outputIndex / outputChannels;
        const int channel = (int)(outputIndex % outputChannels);
        const uint64_t inputBase = row * groups * outputChannels;
        float sum = 0.0f;
        for (int group = 0; group < groups; group++) {
            const uint64_t inputIndex = inputBase +
                (uint64_t)group * outputChannels + channel;
            const float nativeGate = Qwen4CudaSigmoidRounded<LogitT>(
                mixLogits[inputIndex]);
            const float gate = Qwen4CudaRound<T>(nativeGate);
            const float product = Qwen4CudaRound<T>(
                Qwen4CudaToFloat(normalized[inputIndex]) * gate);
            sum = group == 0 ? product : Qwen4CudaRound<T>(sum + product);
        }
        output[outputIndex] = Qwen4CudaFromFloat<T>(
            Qwen4CudaRound<T>(sum / groups));
    }

    __global__ void Qwen4HyperMixFourGroupFloatKernel(
            const float *normalized, const float *mixLogits, float *output,
            uint64_t count, int outputChannels) {
        constexpr int groups = 4;
        const int group = threadIdx.x & (groups - 1);
        const int itemInBlock = threadIdx.x / groups;
        const int itemsPerBlock = blockDim.x / groups;
        const uint64_t outputIndex =
            (uint64_t)blockIdx.x * itemsPerBlock + itemInBlock;
        float inputValue = 0.0f;
        float gate = 0.0f;
        if (outputIndex < count) {
            const uint64_t row = outputIndex / outputChannels;
            const int channel = (int)(outputIndex % outputChannels);
            const uint64_t inputIndex =
                row * groups * outputChannels +
                (uint64_t)group * outputChannels + channel;
            inputValue = normalized[inputIndex];
            gate = Qwen4CudaSigmoidRounded<float>(mixLogits[inputIndex]);
        }

        // Evaluate the expensive sigmoid for all four groups in parallel.
        // The first lane performs the products and additions in the original
        // expression order, allowing the compiler to retain the reference
        // kernel's multiply-add contraction instead of introducing a new
        // float rounding boundary before the shuffle.
        const unsigned int mask = __activemask();
        const float input0 = __shfl_sync(mask, inputValue, 0, groups);
        const float input1 = __shfl_sync(mask, inputValue, 1, groups);
        const float input2 = __shfl_sync(mask, inputValue, 2, groups);
        const float input3 = __shfl_sync(mask, inputValue, 3, groups);
        const float gate0 = __shfl_sync(mask, gate, 0, groups);
        const float gate1 = __shfl_sync(mask, gate, 1, groups);
        const float gate2 = __shfl_sync(mask, gate, 2, groups);
        const float gate3 = __shfl_sync(mask, gate, 3, groups);
        if (group == 0 && outputIndex < count) {
            // The generic float kernel contracts groups 1..3 into the
            // running sum. Spell that sequence explicitly so nvcc cannot
            // swap which group's product receives the standalone round.
            float sum = __fmul_rn(input0, gate0);
            sum = __fmaf_rn(input1, gate1, sum);
            sum = __fmaf_rn(input2, gate2, sum);
            sum = __fmaf_rn(input3, gate3, sum);
            output[outputIndex] = sum / groups;
        }
    }

    template <typename Out>
    __device__ __forceinline__ Out Qwen4StoreMixed(float value) {
        if constexpr (std::is_same_v<Out, half>) return __float2half_rz(value);
        else return value;
    }

    template <typename LogitT, typename Out>
    __global__ void Qwen4HyperMixPromotedFloatKernel(
            const float *normalized, const LogitT *mixLogits, Out *output,
            uint64_t count, int groups, int outputChannels) {
        const uint64_t outputIndex = (uint64_t)blockIdx.x * blockDim.x +
                                     threadIdx.x;
        if (outputIndex >= count) {
            return;
        }
        const uint64_t row = outputIndex / outputChannels;
        const int channel = (int)(outputIndex % outputChannels);
        const uint64_t inputBase = row * groups * outputChannels;
        float sum = 0.0f;
        for (int group = 0; group < groups; group++) {
            const uint64_t inputIndex = inputBase +
                (uint64_t)group * outputChannels + channel;
            const float gate = Qwen4CudaSigmoidRounded<float>(
                Qwen4CudaToFloat(mixLogits[inputIndex]));
            const float product = normalized[inputIndex] * gate;
            sum = group == 0 ? product : sum + product;
        }
        output[outputIndex] = Qwen4StoreMixed<Out>(sum / groups);
    }

    template <typename LogitT, typename Out>
    __global__ void Qwen4HyperMixFourGroupPromotedFloatKernel(
            const float *normalized, const LogitT *mixLogits, Out *output,
            uint64_t count, int outputChannels) {
        constexpr int groups = 4;
        const int group = threadIdx.x & (groups - 1);
        const int itemInBlock = threadIdx.x / groups;
        const int itemsPerBlock = blockDim.x / groups;
        const uint64_t outputIndex =
            (uint64_t)blockIdx.x * itemsPerBlock + itemInBlock;
        float inputValue = 0.0f;
        float gate = 0.0f;
        if (outputIndex < count) {
            const uint64_t row = outputIndex / outputChannels;
            const int channel = (int)(outputIndex % outputChannels);
            const uint64_t inputIndex =
                row * groups * outputChannels +
                (uint64_t)group * outputChannels + channel;
            inputValue = normalized[inputIndex];
            gate = Qwen4CudaSigmoidRounded<float>(
                Qwen4CudaToFloat(mixLogits[inputIndex]));
        }
        const unsigned int mask = __activemask();
        const float input0 = __shfl_sync(mask, inputValue, 0, groups);
        const float input1 = __shfl_sync(mask, inputValue, 1, groups);
        const float input2 = __shfl_sync(mask, inputValue, 2, groups);
        const float input3 = __shfl_sync(mask, inputValue, 3, groups);
        const float gate0 = __shfl_sync(mask, gate, 0, groups);
        const float gate1 = __shfl_sync(mask, gate, 1, groups);
        const float gate2 = __shfl_sync(mask, gate, 2, groups);
        const float gate3 = __shfl_sync(mask, gate, 3, groups);
        if (group == 0 && outputIndex < count) {
            float sum = __fmul_rn(input0, gate0);
            sum = __fmaf_rn(input1, gate1, sum);
            sum = __fmaf_rn(input2, gate2, sum);
            sum = __fmaf_rn(input3, gate3, sum);
            output[outputIndex] = Qwen4StoreMixed<Out>(sum / groups);
        }
    }

#ifndef USE_ROCM
    // FastTwoSum retains the low part of 1 + exp(-x). Correct the
    // approximate reciprocal using both parts before rounding to float.
    __device__ __forceinline__ float Qwen4FastGate(float x) {
        const float e = expf(-x), d = __fadd_rn(1.f, e);
        const float low = e >= 1.f ? __fsub_rn(1.f, __fsub_rn(d, e))
                                  : __fsub_rn(e, __fsub_rn(d, 1.f));
        float y;
        asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(d));
        const float error = __fmaf_rn(-y, low, __fmaf_rn(-y, d, 1.f));
        return __fmaf_rn(y, error, y);
    }

    __global__ void Qwen4InitPromotedSigmoid(float *table, unsigned *mismatch) {
        const unsigned bits = blockIdx.x * blockDim.x + threadIdx.x;
        const float x = __half2float(__ushort_as_half(bits)), reference = Qwen4CudaSigmoidRounded<float>(x);
        table[bits] = reference;
        if (fabsf(x) <= 16.f && __float_as_uint(Qwen4FastGate(x)) != __float_as_uint(reference))
            atomicOr(mismatch, 1U);
    }

    const float *Qwen4PromotedSigmoidTable(bool *exactFastGate = nullptr) {
        struct Entry { float *table; bool exact; };
        static std::mutex mutex;
        static std::map<int, Entry> tables;
        std::lock_guard<std::mutex> lock(mutex);
        const int device = FastllmCudaGetDevice();
        if (exactFastGate) *exactFastGate = false;
        const auto it = tables.find(device);
        if (it != tables.end()) {
            if (exactFastGate) *exactFastGate = it->second.exact;
            return it->second.table;
        }
        // On first use the caller can be inside an externally captured graph.
        if (FastllmCudaGraphIsCapturing()) return nullptr;
        float *table = nullptr;
        if ((cudaMalloc)((void **)&table, 65536 * sizeof(float) + sizeof(unsigned)) != cudaSuccess) {
            cudaGetLastError();
            return nullptr;
        }
        unsigned *mismatch = reinterpret_cast<unsigned *>(table + 65536), hostMismatch = 1;
        const auto stream = cudaStreamPerThread;
        auto status = cudaMemsetAsync(mismatch, 0, sizeof(unsigned), stream);
        if (status == cudaSuccess) {
            Qwen4InitPromotedSigmoid<<<256, 256, 0, stream>>>(table, mismatch);
            status = cudaGetLastError();
        }
        if (status == cudaSuccess)
            status = cudaMemcpyAsync(&hostMismatch, mismatch, sizeof(unsigned), cudaMemcpyDeviceToHost, stream);
        if (status != cudaSuccess || cudaStreamSynchronize(stream) != cudaSuccess) {
            cudaFree(table);
            return nullptr;
        }
        tables.emplace(device, Entry{table, hostMismatch == 0});
        if (exactFastGate) *exactFastGate = hostMismatch == 0;
        return table;
    }

    enum class Qwen4Gate { Table, Arithmetic, Promoted };

    template<Qwen4Gate Mode>
    __device__ __forceinline__ float Qwen4GateValue(const float *table, unsigned short bits) {
        if constexpr (Mode == Qwen4Gate::Promoted)
            return Qwen4CudaSigmoidRounded<float>(__half2float(__ushort_as_half(bits)));
        if constexpr (Mode == Qwen4Gate::Arithmetic) {
            const float x = __half2float(__ushort_as_half(bits));
            if (fabsf(x) <= 16.f) return Qwen4FastGate(x);
        }
        return __ldg(table + bits);
    }

    template <typename Out>
    __global__ void Qwen4HyperMixTable(const float *normalized, const half *mixLogits,
                                       Out *output, const float *table, uint64_t count,
                                       int channels) {
        const uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
        if (i >= count)
            return;
        const uint64_t at = (i / channels) * 4 * channels + i % channels;
        float sum = __fmul_rn(normalized[at], __ldg(table + __half_as_ushort(mixLogits[at])));
#pragma unroll
        for (int g = 1; g < 4; ++g) {
            const uint64_t k = at + uint64_t(g) * channels;
            sum = __fmaf_rn(normalized[k], __ldg(table + __half_as_ushort(mixLogits[k])), sum);
        }
        output[i] = Qwen4StoreMixed<Out>(sum / 4);
    }

    // Assign a warp contiguous channels in one row. Four-wide loads reuse the
    // row address without changing either the sigmoid table or the FMA order.
    template <bool Factored>
    __device__ __forceinline__ float4 Qwen4ReadMixInput(const float4 *input, uint64_t at, const float *scales,
            const float4 *weight, uint64_t item, int channel) {
        float4 x = input[at];
        if constexpr (Factored) {
            const float s = scales[item];
            const float4 w = weight[channel];
            x = {x.x * s * w.x, x.y * s * w.y, x.z * s * w.z, x.w * s * w.w};
        }
        return x;
    }

    template <class Out, bool Factored = false, Qwen4Gate Gate = Qwen4Gate::Table>
    __global__ void Qwen4HyperMixVector(const float4 *normalized, const ushort4 *logits,
            Out *output, const float *table, int vectors, uint64_t rows,
            const float *scales = nullptr, const float4 *weight = nullptr) {
        const int col = int(blockIdx.x) * blockDim.x + threadIdx.x;
        if (col >= vectors) return;
        for (uint64_t row = blockIdx.y; row < rows; row += gridDim.y) {
            const uint64_t item = row * 4 * vectors + col;
            const float4 x = Qwen4ReadMixInput<Factored>(normalized, item, scales, weight, row * 4, col);
            const ushort4 g = logits[item];
            float4 sum = make_float4(__fmul_rn(x.x, Qwen4GateValue<Gate>(table, g.x)), __fmul_rn(x.y, Qwen4GateValue<Gate>(table, g.y)),
                                     __fmul_rn(x.z, Qwen4GateValue<Gate>(table, g.z)), __fmul_rn(x.w, Qwen4GateValue<Gate>(table, g.w)));
#pragma unroll
            for (int group = 1; group < 4; ++group) {
                const uint64_t next = item + uint64_t(group) * vectors;
                const float4 v = Qwen4ReadMixInput<Factored>(normalized, next, scales, weight, row * 4 + group, group * vectors + col);
                const ushort4 gate = logits[next];
                sum.x = __fmaf_rn(v.x, Qwen4GateValue<Gate>(table, gate.x), sum.x);
                sum.y = __fmaf_rn(v.y, Qwen4GateValue<Gate>(table, gate.y), sum.y);
                sum.z = __fmaf_rn(v.z, Qwen4GateValue<Gate>(table, gate.z), sum.z);
                sum.w = __fmaf_rn(v.w, Qwen4GateValue<Gate>(table, gate.w), sum.w);
            }
            const uint64_t dst = row * vectors + col;
            if constexpr (std::is_same_v<Out, float>) {
                reinterpret_cast<float4 *>(output)[dst] =
                    make_float4(sum.x / 4, sum.y / 4, sum.z / 4, sum.w / 4);
            } else {
                reinterpret_cast<ushort4 *>(output)[dst] = make_ushort4(
                    __half_as_ushort(Qwen4StoreMixed<Out>(sum.x / 4)), __half_as_ushort(Qwen4StoreMixed<Out>(sum.y / 4)),
                    __half_as_ushort(Qwen4StoreMixed<Out>(sum.z / 4)), __half_as_ushort(Qwen4StoreMixed<Out>(sum.w / 4)));
            }
        }
    }

#endif

    template <typename T, typename LogitT>
    void Qwen4LaunchHyperMix(const void *normalized, const void *mixLogits,
                             void *output, int blocks, int threads,
                             uint64_t count, int groups,
                             int outputChannels) {
        if constexpr (std::is_same_v<T, float> &&
                      std::is_same_v<LogitT, float>) {
            if (groups == 4) {
                const int itemsPerBlock = threads / groups;
                const int fourGroupBlocks = (int)(
                    (count + itemsPerBlock - 1) / itemsPerBlock);
                Qwen4HyperMixFourGroupFloatKernel<<<
                    fourGroupBlocks, threads, 0, cudaStreamPerThread>>>(
                    (const float*)normalized, (const float*)mixLogits,
                    (float*)output, count, outputChannels);
                return;
            }
        }
        Qwen4HyperMixKernel<T, LogitT><<<
            blocks, threads, 0, cudaStreamPerThread>>>(
            (const T*)normalized, (const LogitT*)mixLogits, (T*)output,
            count, groups, outputChannels);
    }

    template <typename T>
    __global__ void Qwen4HyperInjectKernel(
            const T *input, T *output, uint64_t count, int groups) {
        const uint64_t index = (uint64_t)blockIdx.x * blockDim.x +
                               threadIdx.x;
        if (index >= count) {
            return;
        }
        const float scaled = Qwen4CudaRound<T>(
            Qwen4CudaToFloat(input[index]) / groups);
        const float gate = Qwen4CudaSigmoidRounded<T>(
            Qwen4CudaFromFloat<T>(scaled));
        output[index] = Qwen4CudaFromFloat<T>(
            Qwen4CudaRound<T>(gate * 2.0f));
    }

    template <typename T>
    __device__ __forceinline__ T Qwen4HyperActivatedValue(
            T input, int groups) {
        const T scale = Qwen4CudaFromFloat<T>(1.0f / groups);
        const float scaled = Qwen4CudaRound<T>(
            Qwen4CudaToFloat(input) * Qwen4CudaToFloat(scale));
        if constexpr (std::is_same_v<T, float>) {
            return scaled / (1.0 + expf(-scaled));
        } else {
            return Qwen4CudaFromFloat<T>(
                scaled / (1.0f + expf(-scaled)));
        }
    }

    template <>
    __device__ __forceinline__ half Qwen4HyperActivatedValue<half>(
            half input, int groups) {
#ifdef CUDA_NO_TENSOR_CORE
        const half scale = __float2half_rn(1.0f / groups);
        const half rounded = __float2half_rn(
            __half2float(input) * __half2float(scale));
        const float value = __half2float(rounded);
        return __float2half_rn(value / (1.0 + expf(-value)));
#else
        const half scaled = __hmul(input, __float2half_rn(1.0f / groups));
        return __hdiv(
            scaled, __hadd(__float2half_rn(1.0f), hexp(-scaled)));
#endif
    }

    template <typename T>
    __global__ void Qwen4HyperPrepareKernel(
            const T *input, T *activated,
            uint64_t count, int groups) {
        const uint64_t index = (uint64_t)blockIdx.x * blockDim.x +
                               threadIdx.x;
        if (index >= count) {
            return;
        }
        activated[index] = Qwen4HyperActivatedValue(input[index], groups);
    }

    template <typename T, int THREADS, bool PARALLEL = false, bool Norm2048 = false>
    __global__ void Qwen4PLEGateKernel(
            const T *key, const T *query, const T *value,
            float *output, int rows, int groups, int groupChannels,
            const float *normWeight = nullptr, float *normalized = nullptr, float eps = 0.f) {
        const int item = blockIdx.x;
        if (item >= rows * groups) {
            return;
        }
        const int row = item / groups;
        const int group = item % groups;
        const int channels = groups * groupChannels;
        const uint64_t base = (uint64_t)row * channels +
                              (uint64_t)group * groupChannels;

        __shared__ float probability;
        float dot = 0.0f;
        if constexpr (PARALLEL) {
            for (int channel = threadIdx.x; channel < groupChannels; channel += THREADS)
                dot += Qwen4CudaToFloat(key[base + channel]) * Qwen4CudaToFloat(query[base + channel]);
            for (int shift = 16; shift; shift >>= 1)
                dot += __shfl_down_sync(0xffffffffu, dot, shift);
            __shared__ float sums[THREADS / 32];
            const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
            if (!lane) sums[warp] = dot;
            __syncthreads();
            if (!warp) {
                dot = lane < THREADS / 32 ? sums[lane] : 0.0f;
                for (int shift = 16; shift; shift >>= 1)
                    dot += __shfl_down_sync(0xffffffffu, dot, shift);
            }
        } else if (threadIdx.x == 0) {
            // The original left-to-right reduction remains selectable when
            // exact legacy routing/rounding is required.
            for (int channel = 0; channel < groupChannels; ++channel)
                dot += Qwen4CudaToFloat(key[base + channel]) * Qwen4CudaToFloat(query[base + channel]);
        }
        if (threadIdx.x == 0) {
            // Match RunPLE's host expression exactly.  rsqrtf differs by one
            // ULP on this model and that is enough to perturb a later MoE tie.
            const float inverseSqrt = 1.0f / sqrtf((float)groupChannels);
            float gate = dot * inverseSqrt;
            if (gate != 0.0f) {
                gate = copysignf(
                    sqrtf(fmaxf(fabsf(gate), 1e-6f)), gate);
            }
            probability = Qwen4CudaSigmoid(gate);
        }
        __syncthreads();

        const uint64_t valueBase = (uint64_t)row * groupChannels;
        if constexpr (Norm2048) {
            // Map two float4 vectors per thread to the same 512 virtual lanes as
            // GroupedRMSNorm. The convolution consumes both the gated and normalized values.
            static_assert(THREADS == 256 && std::is_same_v<T, float>);
            __shared__ float warpSquares[16], normScale;
            float4 gated[2];
#pragma unroll
            for (int part = 0; part < 2; ++part) {
                const int i = threadIdx.x + part * THREADS;
                const float4 v = reinterpret_cast<const float4 *>(value + valueBase)[i];
                const float4 g = {probability * v.x, probability * v.y, probability * v.z, probability * v.w};
                gated[part] = g;
                reinterpret_cast<float4 *>(output + base)[i] = g;
                float sum = g.x * g.x + g.y * g.y + g.z * g.z + g.w * g.w;
                for (int offset = 16; offset; offset >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, offset);
                if (!(threadIdx.x & 31)) warpSquares[i >> 5] = sum;
            }
            __syncthreads();
            if (threadIdx.x < 32) {
                float sum = threadIdx.x < 16 ? warpSquares[threadIdx.x] : 0.f;
                for (int offset = 16; offset; offset >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, offset);
                if (!threadIdx.x) normScale = rsqrtf(sum / 2048.f + eps);
            }
            __syncthreads();
#pragma unroll
            for (int part = 0; part < 2; ++part) {
                const int i = threadIdx.x + part * THREADS;
                const float4 w = reinterpret_cast<const float4 *>(normWeight + group * 2048)[i];
                const float4 g = gated[part];
                reinterpret_cast<float4 *>(normalized + base)[i] = {
                    g.x * normScale * w.x, g.y * normScale * w.y,
                    g.z * normScale * w.z, g.w * normScale * w.w};
            }
            return;
        }
        for (int channel = threadIdx.x; channel < groupChannels;
             channel += THREADS) {
            output[base + channel] = probability *
                Qwen4CudaToFloat(value[valueBase + channel]);
        }
    }

    struct PLEHistoryRows { float *row[128]; };
    __global__ void Qwen4PLEDecodeBatchKernel(const float *input, const float *gated, const float *weight,
            PLEHistoryRows histories, float *residual, int channels, int taps, int dilation) {
        const int channel = blockIdx.x * blockDim.x + threadIdx.x;
        if (channel >= channels) return;
        const size_t item = size_t(blockIdx.y) * channels + channel;
        float *history = histories.row[blockIdx.y] + channel;
        const int length = (taps - 1) * dilation;
        float sum = 0.0f;
        for (int tap = 0; tap < taps; ++tap) {
            const float sample = tap == taps - 1 ? input[item] : history[size_t(tap) * dilation * channels];
            sum += sample * weight[size_t(channel) * taps + tap];
        }
        residual[item] += gated[item] + sum / (1.0f + expf(-sum));
        // One lane owns this request/channel across all taps, including the shift.
        for (int row = 1; row < length; ++row) history[size_t(row-1)*channels] = history[size_t(row)*channels];
        history[size_t(length-1)*channels] = input[item];
    }

    // Reuse each normalized sample across four taps in a dilated time chain.
    // Keep the reference tap order and emit the PLE delta for TP broadcast.
    __global__ void Qwen4PLEPrefillConv4Kernel(const float *input, const float *gated,
            const float4 *weight, const float *history, float *output, int rows, int channels, int dilation) {
        const int c = blockIdx.x * blockDim.x + threadIdx.x;
        const int first = (blockIdx.y / dilation) * 8 * dilation + blockIdx.y % dilation;
        if (c >= channels || first >= rows) return;
        const float4 w = weight[c];
        auto sample = [&](int r) {
            return r < 0 ? history[size_t(r + 3 * dilation) * channels + c] : input[size_t(r) * channels + c];
        };
        float a = sample(first - 3 * dilation), b = sample(first - 2 * dilation), d = sample(first - dilation);
        for (int i = 0, row = first; i < 8 && row < rows; ++i, row += dilation) {
            const size_t offset = size_t(row) * channels + c;
            const float e = input[offset];
            const float sum = fmaf(e, w.w, fmaf(d, w.z, fmaf(b, w.y, a * w.x)));
            output[offset] = gated[offset] + sum / (1.f + expf(-sum));
            a = b; b = d; d = e;
        }
    }

    __global__ void Qwen4PLECausalConvKernel(
            const float *input, const float *gated, const float *weight,
            const float *history, float *output, uint64_t total,
            int sequence, int channels, int kernel, int dilation,
            int historyLength) {
        for (uint64_t item = (uint64_t)blockIdx.x * blockDim.x +
                             threadIdx.x;
             item < total; item += (uint64_t)blockDim.x * gridDim.x) {
            const int token = (int)(item / channels);
            const int channel = (int)(item % channels);
            float sum = 0.0f;
            for (int tap = 0; tap < kernel; tap++) {
                const int relative =
                    token - historyLength + tap * dilation;
                const float sample = relative >= 0
                    ? input[(uint64_t)relative * channels + channel]
                    : history[(uint64_t)(historyLength + relative) *
                                  channels + channel];
                sum += sample * weight[(uint64_t)channel * kernel + tap];
            }
            output[item] = gated[item] + sum / (1.0f + expf(-sum));
        }
    }

    __global__ void Qwen4PLEUpdateHistoryKernel(
            const float *input, const float *history, float *newHistory,
            uint64_t total, int sequence, int channels,
            int historyLength) {
        for (uint64_t item = (uint64_t)blockIdx.x * blockDim.x +
                             threadIdx.x;
             item < total; item += (uint64_t)blockDim.x * gridDim.x) {
            const int historyIndex = (int)(item / channels);
            const int channel = (int)(item % channels);
            const int sourceToken =
                sequence - historyLength + historyIndex;
            newHistory[item] = sourceToken >= 0
                ? input[(uint64_t)sourceToken * channels + channel]
                : history[(uint64_t)(historyLength + sourceToken) *
                              channels + channel];
        }
    }

    __device__ __forceinline__ float Qwen4CudaLoadActivation(
            const void *data, int type, uint64_t index) {
        if (type == (int)fastllm::DataType::FLOAT32) {
            return ((const float*)data)[index];
        }
        if (type == (int)fastllm::DataType::FLOAT16) {
            return __half2float(((const half*)data)[index]);
        }
        return __bfloat162float(((const __nv_bfloat16*)data)[index]);
    }

    template <typename T>
    __device__ __forceinline__ T Qwen4HyperCombinedValue(
            const T *hyperInput, const void *blockOutput, int blockType,
            const void *injection, int injectionType,
            uint64_t hyperIndex, uint64_t blockIndex,
            uint64_t injectionIndex) {
        const float blockValue = Qwen4CudaRound<T>(
            Qwen4CudaLoadActivation(blockOutput, blockType, blockIndex));
        const float injectionScale = Qwen4CudaRound<T>(
            Qwen4CudaLoadActivation(
                injection, injectionType, injectionIndex));
        const float injected = Qwen4CudaRound<T>(
            blockValue * injectionScale);
        return Qwen4CudaFromFloat<T>(Qwen4CudaRound<T>(
            Qwen4CudaToFloat(hyperInput[hyperIndex]) + injected));
    }

    template <typename T>
    __global__ void Qwen4HyperCombineKernel(
            const T *hyperInput, const void *blockOutput, int blockType,
            const void *injection, int injectionType,
            T *output, uint64_t count, int groups, int blockChannels) {
        const uint64_t index = (uint64_t)blockIdx.x * blockDim.x +
                               threadIdx.x;
        if (index >= count) {
            return;
        }
        const int channels = groups * blockChannels;
        const uint64_t row = index / channels;
        const int withinRow = (int)(index % channels);
        const int group = withinRow / blockChannels;
        const int channel = withinRow % blockChannels;
        output[index] = Qwen4HyperCombinedValue(
            hyperInput, blockOutput, blockType, injection, injectionType,
            index, row * blockChannels + channel, row * groups + group);
    }

#if !defined(USE_ROCM) && CUDART_VERSION >= 11030
    __global__ void Qwen4MoeHyperCombineKernel(fastllm_moe_soa_sm75::SliceInput input,
            const float *hyper, const float *injection, float *output) {
        const int row = blockIdx.y, route = threadIdx.y, lane = threadIdx.x;
        const int col = blockIdx.x * 32 + lane;
        __shared__ float sums[8][32];
        sums[route][lane] = input.routeSum(row * 8 + route, col);
        __syncthreads();
        if (!route) {
            const float block = input.finish(row * 2048 + col, sums, lane);
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                const int idx = (row * 4 + g) * 2048 + col;
                output[idx] = hyper[idx] + block * injection[row * 4 + g];
            }
        }
    }
#endif

    __global__ void Qwen4HyperCombineFp32Vec4Kernel(
            const float4 * __restrict__ hyperInput,
            const void * __restrict__ blockOutput, int blockType,
            const float * __restrict__ injection,
            float4 * __restrict__ output,
            uint64_t rows, int groups, int blockChannels4) {
        const uint64_t totalVecs = rows * uint64_t(blockChannels4);
        const uint64_t idx = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
        if (idx >= totalVecs) return;
        const uint64_t row = idx / uint64_t(blockChannels4);
        const int ch4 = int(idx - row * uint64_t(blockChannels4));
        float4 b;
        if (blockType == (int)fastllm::DataType::FLOAT32) {
            b = reinterpret_cast<const float4 *>(blockOutput)[idx];
        } else {
            const uint2 raw = reinterpret_cast<const uint2 *>(blockOutput)[idx];
            const float2 b01 = __half22float2(*reinterpret_cast<const half2 *>(&raw.x));
            const float2 b23 = __half22float2(*reinterpret_cast<const half2 *>(&raw.y));
            b = make_float4(b01.x, b01.y, b23.x, b23.y);
        }
        const float *injRow = injection + row * uint64_t(groups);
        const uint64_t rowBase = row * uint64_t(groups) * uint64_t(blockChannels4) + uint64_t(ch4);
        for (int g = 0; g < groups; ++g) {
            const float s = injRow[g];
            const uint64_t off = rowBase + uint64_t(g) * uint64_t(blockChannels4);
            const float4 h = hyperInput[off];
            output[off] = make_float4(h.x + b.x * s, h.y + b.y * s, h.z + b.z * s, h.w + b.w * s);
        }
    }

    template<class Block>
    __device__ __forceinline__ float4 Qwen4LoadBlock4(const Block *block, uint64_t index) {
        if constexpr (std::is_same_v<Block, float>) {
            return reinterpret_cast<const float4 *>(block)[index];
        } else {
            const ushort4 v = reinterpret_cast<const ushort4 *>(block)[index];
            if constexpr (std::is_same_v<Block, half>)
                return {__half2float(__ushort_as_half(v.x)), __half2float(__ushort_as_half(v.y)),
                        __half2float(__ushort_as_half(v.z)), __half2float(__ushort_as_half(v.w))};
            else
                return {__uint_as_float(unsigned(v.x) << 16), __uint_as_float(unsigned(v.y) << 16),
                        __uint_as_float(unsigned(v.z) << 16), __uint_as_float(unsigned(v.w) << 16)};
        }
    }

#ifndef USE_ROCM
    // Match the ordinary 512-thread RMS reduction. Retain the combined residual
    // until its scale is known, then write the already-rounded projection input.
    // The grouped gate reads the FP32 residual again after the HC projections.
    __device__ __forceinline__ void Qwen4StorePrefillResidual(float4 *dst, float4 v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1200
        unsigned long long policy;
        asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(policy));
        asm volatile("st.global.L2::cache_hint.v4.f32 [%0], {%1,%2,%3,%4}, %5;"
                     :: "l"(dst), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "l"(policy) : "memory");
#else
        *dst = v;
#endif
    }
    template<int Threads, int Tiles, class Block>
    __global__ void Qwen4FactoredPrefillNorm(const float4 *input, const Block *block,
            const void *injection, int injectionType, const float4 *weight, float4 *residual,
            float *scales, ushort4 *projection, int vectors, int groups, float eps) {
        const int item = blockIdx.x, group = item % groups;
        const uint64_t base = uint64_t(item) * vectors, blockBase = uint64_t(item / groups) * vectors;
        const float gate = Qwen4CudaLoadActivation(injection, injectionType, item);
        float4 retained[Tiles];
        float sum = 0;
#pragma unroll
        for (int tile = 0; tile < Tiles; ++tile) {
            const int i = threadIdx.x + tile * Threads;
            if (i >= vectors) continue;
            const float4 old = input[base + i], b = Qwen4LoadBlock4(block, blockBase + i);
            const float4 y = {old.x + b.x * gate, old.y + b.y * gate,
                              old.z + b.z * gate, old.w + b.w * gate};
            retained[tile] = y;
            Qwen4StorePrefillResidual(residual + base + i, y);
            sum += y.x * y.x + y.y * y.y + y.z * y.z + y.w * y.w;
        }
        __shared__ float warps[Threads / 32], scale;
        const int lane = threadIdx.x % 32;
#pragma unroll
        for (int offset = 16; offset > 0; offset /= 2) sum += __shfl_down_sync(0xffffffff, sum, offset);
        if (lane == 0) warps[threadIdx.x / 32] = sum;
        __syncthreads();
        if (threadIdx.x < 32) {
            sum = lane < Threads / 32 ? warps[lane] : 0.f;
#pragma unroll
            for (int offset = 16; offset > 0; offset /= 2) sum += __shfl_down_sync(0xffffffff, sum, offset);
            if (lane == 0) scales[item] = scale = rsqrtf(sum / (vectors * 4) + eps);
        }
        __syncthreads();
#pragma unroll
        for (int tile = 0; tile < Tiles; ++tile) {
            const int i = threadIdx.x + tile * Threads;
            if (i >= vectors) continue;
            const float4 x = retained[tile], w = weight[group * vectors + i];
            projection[base + i] = make_ushort4(
                __half_as_ushort(__float2half_rz(x.x * scale * w.x)), __half_as_ushort(__float2half_rz(x.y * scale * w.y)),
                __half_as_ushort(__float2half_rz(x.z * scale * w.z)), __half_as_ushort(__float2half_rz(x.w * scale * w.w)));
        }
    }
#endif

    template <typename T, int THREADS, int RegisterTiles = 0, bool PDL = false>
    __global__ void Qwen4HyperCombineRMSNormKernel(
            const T *hyperInput, const void *blockOutput, int blockType,
            const void *injection, int injectionType,
            const float *weight, T *residual, T *normalized,
            void *normalizedStorage, int normalizedStorageType,
            int rows, int groups, int groupChannels, float eps) {
        const int item = blockIdx.x;
        if (item >= rows * groups) {
            return;
        }
        const int group = item % groups;
        const int row = item / groups;
        const int channels = groups * groupChannels;
        const uint64_t hyperBase = (uint64_t)row * channels +
                                   (uint64_t)group * groupChannels;
        const uint64_t blockBase = (uint64_t)row * groupChannels;
        const uint64_t injectionIndex = (uint64_t)row * groups + group;
        T *groupResidual = residual + hyperBase;
        T *groupNormalized = normalized + hyperBase;
        const float *groupWeight = weight +
                                   (uint64_t)group * groupChannels;

        // Keep the same packed channel-to-thread mapping and reduction tree
        // as Qwen4GroupedRMSNormKernel.  The residual is rounded before it
        // contributes to the square sum, matching the unfused operation pair.
        float4 retained[RegisterTiles ? RegisterTiles : 1];
        float4 retainedWeight[RegisterTiles ? RegisterTiles : 1];
        float sum = 0.0f;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
        if constexpr (PDL) cudaGridDependencySynchronize();
        // Trigger downstream HyperProject immediately so idle SMs begin cp.async
        // weight DRAM fetches while CombineRMSNorm finishes on 4/32 SMs.
        if constexpr (RegisterTiles > 0) {
            if (rows >= 1 && rows <= 32) {
                cudaTriggerProgrammaticLaunchCompletion();
            }
        }
#endif
        if constexpr (std::is_same_v<T, float>) {
            if ((groupChannels & 3) == 0) {
                const int packedChannels = groupChannels / 4;
                const float injScale = Qwen4CudaLoadActivation(injection, injectionType, injectionIndex);
                const float4 *packedHyper = reinterpret_cast<const float4 *>(hyperInput + hyperBase);
                auto stepCombine = [&](int index, int tileIdx) {
                    const float4 h = packedHyper[index];
                    float4 b;
                    if (blockType == (int)fastllm::DataType::FLOAT32) {
                        b = reinterpret_cast<const float4 *>(static_cast<const float *>(blockOutput) + blockBase)[index];
                    } else if (blockType == (int)fastllm::DataType::FLOAT16) {
                        const ushort4 raw = reinterpret_cast<const ushort4 *>(static_cast<const half *>(blockOutput) + blockBase)[index];
                        b = make_float4(__half2float(__ushort_as_half(raw.x)), __half2float(__ushort_as_half(raw.y)),
                                        __half2float(__ushort_as_half(raw.z)), __half2float(__ushort_as_half(raw.w)));
                    } else {
                        const ushort4 raw = reinterpret_cast<const ushort4 *>(static_cast<const __nv_bfloat16 *>(blockOutput) + blockBase)[index];
                        b = make_float4(__bfloat162float(__ushort_as_bfloat16(raw.x)), __bfloat162float(__ushort_as_bfloat16(raw.y)),
                                        __bfloat162float(__ushort_as_bfloat16(raw.z)), __bfloat162float(__ushort_as_bfloat16(raw.w)));
                    }
                    float4 value;
                    value.x = h.x + b.x * injScale;
                    value.y = h.y + b.y * injScale;
                    value.z = h.z + b.z * injScale;
                    value.w = h.w + b.w * injScale;
                    if constexpr (RegisterTiles > 0) {
                        retained[tileIdx] = value;
                        retainedWeight[tileIdx] = reinterpret_cast<const float4*>(groupWeight)[index];
                    }
                    reinterpret_cast<float4*>(groupResidual)[index] = value;
                    sum += value.x * value.x + value.y * value.y +
                           value.z * value.z + value.w * value.w;
                };
                if constexpr (RegisterTiles > 0) {
#pragma unroll
                    for (int tile = 0; tile < RegisterTiles; ++tile) {
                        const int index = threadIdx.x + tile * THREADS;
                        if (index < packedChannels) stepCombine(index, tile);
                    }
                } else {
                    for (int index = threadIdx.x; index < packedChannels; index += THREADS) {
                        stepCombine(index, 0);
                    }
                }
            } else {
                for (int channel = threadIdx.x; channel < groupChannels;
                     channel += THREADS) {
                    const float value = Qwen4HyperCombinedValue(
                        hyperInput, blockOutput, blockType, injection,
                        injectionType, hyperBase + channel,
                        blockBase + channel, injectionIndex);
                    groupResidual[channel] = value;
                    sum += value * value;
                }
            }
        } else if constexpr (std::is_same_v<T, half>) {
            if ((groupChannels & 1) == 0) {
                const int packedChannels = groupChannels / 2;
                for (int index = threadIdx.x; index < packedChannels;
                     index += THREADS) {
                    const int channel = index * 2;
                    const half low = Qwen4HyperCombinedValue(
                        hyperInput, blockOutput, blockType, injection,
                        injectionType, hyperBase + channel,
                        blockBase + channel, injectionIndex);
                    const half high = Qwen4HyperCombinedValue(
                        hyperInput, blockOutput, blockType, injection,
                        injectionType, hyperBase + channel + 1,
                        blockBase + channel + 1, injectionIndex);
                    reinterpret_cast<half2*>(groupResidual)[index] =
                        __halves2half2(low, high);
                    const float lowValue = __half2float(low);
                    const float highValue = __half2float(high);
                    sum += lowValue * lowValue + highValue * highValue;
                }
            } else {
                for (int channel = threadIdx.x; channel < groupChannels;
                     channel += THREADS) {
                    const half value = Qwen4HyperCombinedValue(
                        hyperInput, blockOutput, blockType, injection,
                        injectionType, hyperBase + channel,
                        blockBase + channel, injectionIndex);
                    groupResidual[channel] = value;
                    const float floatValue = __half2float(value);
                    sum += floatValue * floatValue;
                }
            }
        } else {
            if ((groupChannels & 1) == 0) {
                const int packedChannels = groupChannels / 2;
                for (int index = threadIdx.x; index < packedChannels;
                     index += THREADS) {
                    const int channel = index * 2;
                    __nv_bfloat162 value;
                    value.x = Qwen4HyperCombinedValue(
                        hyperInput, blockOutput, blockType, injection,
                        injectionType, hyperBase + channel,
                        blockBase + channel, injectionIndex);
                    value.y = Qwen4HyperCombinedValue(
                        hyperInput, blockOutput, blockType, injection,
                        injectionType, hyperBase + channel + 1,
                        blockBase + channel + 1, injectionIndex);
                    reinterpret_cast<__nv_bfloat162*>(
                        groupResidual)[index] = value;
                    const float lowValue = __bfloat162float(value.x);
                    const float highValue = __bfloat162float(value.y);
                    sum += lowValue * lowValue + highValue * highValue;
                }
            } else {
                for (int channel = threadIdx.x; channel < groupChannels;
                     channel += THREADS) {
                    const __nv_bfloat16 value = Qwen4HyperCombinedValue(
                        hyperInput, blockOutput, blockType, injection,
                        injectionType, hyperBase + channel,
                        blockBase + channel, injectionIndex);
                    groupResidual[channel] = value;
                    const float floatValue = __bfloat162float(value);
                    sum += floatValue * floatValue;
                }
            }
        }

        for (int offset = 16; offset > 0; offset >>= 1) {
            sum += __shfl_down_sync(0xffffffff, sum, offset);
        }
        __shared__ float warpSums[THREADS / 32];
        __shared__ float normScale;
        const int lane = threadIdx.x & 31;
        const int warp = threadIdx.x >> 5;
        if (lane == 0) {
            warpSums[warp] = sum;
        }
        __syncthreads();
        if (warp == 0) {
            float total = lane < THREADS / 32 ? warpSums[lane] : 0.0f;
            for (int offset = 16; offset > 0; offset >>= 1) {
                total += __shfl_down_sync(0xffffffff, total, offset);
            }
            if (lane == 0) {
                normScale = rsqrtf(total / groupChannels + eps);
            }
        }
        __syncthreads();

        if constexpr (std::is_same_v<T, float>) {
            if ((groupChannels & 3) == 0) {
                const int packedChannels = groupChannels / 4;
                const float4 *packedResidual =
                    reinterpret_cast<const float4*>(groupResidual);
                float4 *packedNormalized =
                    reinterpret_cast<float4*>(groupNormalized);
                const float4 *packedWeight =
                    reinterpret_cast<const float4*>(groupWeight);
                auto stepNorm = [&](int index, int tileIdx) {
                    float4 value, currentWeight;
                    if constexpr (RegisterTiles > 0) {
                        value = retained[tileIdx];
                        currentWeight = retainedWeight[tileIdx];
                    } else {
                        value = packedResidual[index];
                        currentWeight = packedWeight[index];
                    }
                    const float4 norm = {
                        value.x * normScale * currentWeight.x,
                        value.y * normScale * currentWeight.y,
                        value.z * normScale * currentWeight.z,
                        value.w * normScale * currentWeight.w};
                    packedNormalized[index] = norm;
                    if constexpr (RegisterTiles) {
                        if (normalizedStorage) {
                            auto *packed = reinterpret_cast<ushort4*>(static_cast<half*>(normalizedStorage) + hyperBase);
                            packed[index] = make_ushort4(__half_as_ushort(__float2half_rz(norm.x)),
                                __half_as_ushort(__float2half_rz(norm.y)), __half_as_ushort(__float2half_rz(norm.z)),
                                __half_as_ushort(__float2half_rz(norm.w)));
                        }
                    }
                };
                if constexpr (RegisterTiles > 0) {
#pragma unroll
                    for (int tile = 0; tile < RegisterTiles; ++tile) {
                        const int index = threadIdx.x + tile * THREADS;
                        if (index < packedChannels) stepNorm(index, tile);
                    }
                } else {
                    for (int index = threadIdx.x; index < packedChannels; index += THREADS) {
                        stepNorm(index, 0);
                    }
                }
            } else {
                for (int channel = threadIdx.x; channel < groupChannels;
                     channel += THREADS) {
                    groupNormalized[channel] = groupResidual[channel] *
                        normScale * groupWeight[channel];
                }
            }
        } else if constexpr (std::is_same_v<T, half>) {
            if ((groupChannels & 1) == 0) {
                const int packedChannels = groupChannels / 2;
                const half2 *packedResidual =
                    reinterpret_cast<const half2*>(groupResidual);
                half2 *packedNormalized =
                    reinterpret_cast<half2*>(groupNormalized);
                for (int index = threadIdx.x; index < packedChannels;
                     index += THREADS) {
                    const float2 value =
                        __half22float2(packedResidual[index]);
                    packedNormalized[index] = __floats2half2_rn(
                        value.x * normScale * groupWeight[index * 2],
                        value.y * normScale * groupWeight[index * 2 + 1]);
                }
            } else {
                for (int channel = threadIdx.x; channel < groupChannels;
                     channel += THREADS) {
                    groupNormalized[channel] = __float2half_rn(
                        __half2float(groupResidual[channel]) * normScale *
                        groupWeight[channel]);
                }
            }
        } else {
            if ((groupChannels & 1) == 0) {
                const int packedChannels = groupChannels / 2;
                const __nv_bfloat162 *packedResidual =
                    reinterpret_cast<const __nv_bfloat162*>(groupResidual);
                __nv_bfloat162 *packedNormalized =
                    reinterpret_cast<__nv_bfloat162*>(groupNormalized);
                for (int index = threadIdx.x; index < packedChannels;
                     index += THREADS) {
                    const __nv_bfloat162 value = packedResidual[index];
                    __nv_bfloat162 result;
                    result.x = __float2bfloat16_rn(
                        __bfloat162float(value.x) * normScale *
                        groupWeight[index * 2]);
                    result.y = __float2bfloat16_rn(
                        __bfloat162float(value.y) * normScale *
                        groupWeight[index * 2 + 1]);
                    packedNormalized[index] = result;
                }
            } else {
                for (int channel = threadIdx.x; channel < groupChannels;
                     channel += THREADS) {
                    groupNormalized[channel] = __float2bfloat16_rn(
                        __bfloat162float(groupResidual[channel]) *
                        normScale * groupWeight[channel]);
                }
            }
        }

        if (!RegisterTiles && normalizedStorage != nullptr) {
            __syncthreads();
            for (int channel = threadIdx.x; channel < groupChannels;
                 channel += THREADS) {
                const uint64_t index = hyperBase + channel;
                Qwen4CudaStoreCast(
                    normalizedStorage, normalizedStorageType, index,
                    Qwen4CudaToFloat(groupNormalized[channel]));
            }
        }
    }

    template<bool OUT_OF_PLACE_STATE>
    __global__ void CausalDepthwiseConv1DDecodeKernel(
            const void *input, int inputType, const float *weight,
            float *state, float *output, int total, int channels,
            int kernel, bool silu, float *nextState) {
        const int item = blockIdx.x * blockDim.x + threadIdx.x;
        if (item >= total) {
            return;
        }
        const int channel = item % channels;
        const float *previous = state + (uint64_t)item * kernel;
        float *stateRow = (OUT_OF_PLACE_STATE ? nextState : state) + (uint64_t)item * kernel;
        for (int tap = 0; tap + 1 < kernel; tap++) {
            stateRow[tap] = previous[tap + 1];
        }
        stateRow[kernel - 1] =
            Qwen4CudaLoadActivation(input, inputType, item);
        const float *weightRow = weight + (uint64_t)channel * kernel;
        float value = fastllm::cuda_conv::Dot<float, float, false>(stateRow, weightRow, kernel);
        if (silu) {
            value = value / (1.0 + expf(-value));
        }
        output[item] = value;
    }

    template <typename T, typename OutputT>
    __global__ void CausalDepthwiseConv1DPrefillKernel(
            const T *input, const float *weight, const float *state,
            OutputT *output, uint64_t total, int sequence, int channels,
            int kernel, bool silu) {
        for (uint64_t item = (uint64_t)blockIdx.x * blockDim.x +
                             threadIdx.x;
             item < total; item += (uint64_t)blockDim.x * gridDim.x) {
            const int channel = (int)(item % channels);
            const uint64_t row = item / channels;
            const int token = (int)(row % sequence);
            const int batch = (int)(row / sequence);
            const float *weightRow = weight + (uint64_t)channel * kernel;
            const float *stateRow = state +
                ((uint64_t)batch * channels + channel) * kernel;
            float value = fastllm::cuda_conv::At<T, float, float, false>(
                input + (uint64_t)batch * sequence * channels + channel,
                stateRow, weightRow, token, channels, kernel, kernel);
            if (silu) {
                // Keep bitwise parity with FastllmSiluKernel(float).
                value = value / (1.0 + expf(-value));
            }
            output[item] = Qwen4CudaCastFromFloat<OutputT>(value);
        }
    }

    template <typename T>
    __device__ __forceinline__ void StoreConvHistory(
            const T *input, float *history, int sequence, int channels, int kernel) {
        for (int slot = 0; slot < kernel; ++slot) {
            const int token = sequence - kernel + slot;
            history[slot] = token < 0 ? history[slot + sequence]
                                      : Qwen4CudaToFloat(input[uint64_t(token) * channels]);
        }
    }

    // Only the first tile reads history. It snapshots those three samples
    // before writing the final four, with one owner per batch/channel.
    // Arithmetic order and FP32 history match the general convolution kernel.
    template <typename InputT, typename OutputT, int Tile, bool PDL = false>
    __global__ void CausalDepthwiseConv1DPrefillTileKernel(
            const InputT *input, const float *weight, float *state,
            OutputT *output, int sequence, int channels, int tiles) {
        static_assert(Tile >= 4, "Only the first tile may read the incoming four-tap history");
        const int channel = blockIdx.x * blockDim.x + threadIdx.x;
        if (channel >= channels) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
            if constexpr (PDL) cudaTriggerProgrammaticLaunchCompletion();
#endif
            return;
        }
        const int batch = blockIdx.y / tiles, begin = (blockIdx.y % tiles) * Tile;
        const InputT *x = input + uint64_t(batch) * sequence * channels + channel;
        float *history = state + (uint64_t(batch) * channels + channel) * 4;
        const float *w = weight + uint64_t(channel) * 4;
        const float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
        if constexpr (PDL) {
            cudaGridDependencySynchronize();
            cudaTriggerProgrammaticLaunchCompletion();
        }
#endif
        float a = begin < 3 ? history[begin + 1] : Qwen4CudaToFloat(x[uint64_t(begin - 3) * channels]);
        float b = begin < 2 ? history[begin + 2] : Qwen4CudaToFloat(x[uint64_t(begin - 2) * channels]);
        float c = begin < 1 ? history[begin + 3] : Qwen4CudaToFloat(x[uint64_t(begin - 1) * channels]);
        if (!begin) StoreConvHistory(x, history, sequence, channels, 4);
#pragma unroll
        for (int offset = 0; offset < Tile; ++offset) {
            const int token = begin + offset;
            if (token >= sequence) break;
            const float d = Qwen4CudaToFloat(x[uint64_t(token) * channels]);
            float value = fastllm::cuda_conv::Accumulate<InputT, false>(0.f, a, w0);
            value = fastllm::cuda_conv::Accumulate<InputT, false>(value, b, w1);
            value = fastllm::cuda_conv::Accumulate<InputT, false>(value, c, w2);
            value = fastllm::cuda_conv::Accumulate<InputT, false>(value, d, w3);
            const auto index = (uint64_t(batch) * sequence + token) * channels + channel;
            if constexpr (std::is_same_v<OutputT, half>)
                output[index] = fastllm::cuda_conv::SiluHalfRZ(value);
            else
                output[index] = Qwen4CudaCastFromFloat<OutputT>(fastllm::cuda_conv::SiluPromoted(value));
            a = b; b = c; c = d;
        }
    }

    template<int Tile, typename OutputT = half>
    __global__ void CausalDepthwiseConv1DPrefillHalfVec4Kernel(
            const half * __restrict__ input, const float * __restrict__ weight,
            float * __restrict__ state, OutputT * __restrict__ output,
            int sequence, int channels, int tiles) {
        static_assert(Tile >= 4, "Tile must cover 4-tap history");
        static_assert(std::is_same_v<OutputT, half> || std::is_same_v<OutputT, float>);
        const int vecIdx = blockIdx.x * blockDim.x + threadIdx.x;
        const int chBase = vecIdx * 4;
        if (chBase >= channels) return;
        const int vecCols = channels >> 2;
        const int batch = blockIdx.y / tiles;
        const int begin = (blockIdx.y % tiles) * Tile;

        const uint2 *x4 = reinterpret_cast<const uint2 *>(input + uint64_t(batch) * sequence * channels);
        using OutVec4 = std::conditional_t<std::is_same_v<OutputT, half>, ushort4, float4>;
        OutVec4 *y4 = reinterpret_cast<OutVec4 *>(output + uint64_t(batch) * sequence * channels);
        float *histBase = state + (uint64_t(batch) * channels + chBase) * 4;
        const float4 *w4 = reinterpret_cast<const float4 *>(weight + uint64_t(chBase) * 4);
        const float4 wc0 = __ldg(w4 + 0), wc1 = __ldg(w4 + 1), wc2 = __ldg(w4 + 2), wc3 = __ldg(w4 + 3);

        auto loadToken4 = [&](int tok) -> float4 {
            const uint2 u = __ldg(x4 + uint64_t(tok) * vecCols + vecIdx);
            const float2 f0 = __half22float2(*reinterpret_cast<const half2 *>(&u.x));
            const float2 f1 = __half22float2(*reinterpret_cast<const half2 *>(&u.y));
            return make_float4(f0.x, f0.y, f1.x, f1.y);
        };
        auto loadHist = [&](int tap) -> float4 {
            return make_float4(
                histBase[0 * 4 + tap],
                histBase[1 * 4 + tap],
                histBase[2 * 4 + tap],
                histBase[3 * 4 + tap]);
        };

        float4 a = (begin < 3) ? loadHist(begin + 1) : loadToken4(begin - 3);
        float4 b = (begin < 2) ? loadHist(begin + 2) : loadToken4(begin - 2);
        float4 c = (begin < 1) ? loadHist(begin + 3) : loadToken4(begin - 1);

        if (begin == 0) {
            const int take = min(sequence, 4);
            float4 h[4];
            for (int k = 0; k < 4; ++k) h[k] = make_float4(0.f, 0.f, 0.f, 0.f);
            for (int i = 0; i < take; ++i) {
                h[4 - take + i] = loadToken4(sequence - take + i);
            }
            if (take < 4) {
                for (int i = 0; i < 4 - take; ++i) {
                    h[i] = loadHist(i + take);
                }
            }
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                histBase[0 * 4 + i] = h[i].x;
                histBase[1 * 4 + i] = h[i].y;
                histBase[2 * 4 + i] = h[i].z;
                histBase[3 * 4 + i] = h[i].w;
            }
        }

        const int limit = min(Tile, sequence - begin);
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ != 700 && __CUDA_ARCH__ != 1200)
        #pragma unroll 4
#endif
        for (int offset = 0; offset < limit; ++offset) {
            const int tok = begin + offset;
            const float4 d = loadToken4(tok);
            const float v0 = fmaf(d.x, wc0.w, fmaf(c.x, wc0.z, fmaf(b.x, wc0.y, a.x * wc0.x)));
            const float v1 = fmaf(d.y, wc1.w, fmaf(c.y, wc1.z, fmaf(b.y, wc1.y, a.y * wc1.x)));
            const float v2 = fmaf(d.z, wc2.w, fmaf(c.z, wc2.z, fmaf(b.z, wc2.y, a.z * wc2.x)));
            const float v3 = fmaf(d.w, wc3.w, fmaf(c.w, wc3.z, fmaf(b.w, wc3.y, a.w * wc3.x)));
            if constexpr (std::is_same_v<OutputT, half>) {
                y4[uint64_t(tok) * vecCols + vecIdx] = make_ushort4(
                    __half_as_ushort(fastllm::cuda_conv::SiluHalfRZ(v0)),
                    __half_as_ushort(fastllm::cuda_conv::SiluHalfRZ(v1)),
                    __half_as_ushort(fastllm::cuda_conv::SiluHalfRZ(v2)),
                    __half_as_ushort(fastllm::cuda_conv::SiluHalfRZ(v3)));
            } else {
                y4[uint64_t(tok) * vecCols + vecIdx] = make_float4(
                    fastllm::cuda_conv::SiluPromoted(v0),
                    fastllm::cuda_conv::SiluPromoted(v1),
                    fastllm::cuda_conv::SiluPromoted(v2),
                    fastllm::cuda_conv::SiluPromoted(v3));
            }
            a = b; b = c; c = d;
        }
    }

    static constexpr int kQwen4BatchGdnMaxReqs = 32;

    struct Qwen4BatchConv1DSpec {
        float *states[kQwen4BatchGdnMaxReqs];
        half *captureOut[kQwen4BatchGdnMaxReqs];
        int startRow[kQwen4BatchGdnMaxReqs];
        int seqLen[kQwen4BatchGdnMaxReqs];
        int count;
    };

    struct Qwen4BatchConv1DItem {
        float *state;
        half *captureOut;
        int startRow;
        int seqLen;
    };
    static_assert(sizeof(Qwen4BatchConv1DItem) == sizeof(FastllmCudaGdnSeqConvItem),
                  "Qwen4BatchConv1DItem must match FastllmCudaGdnSeqConvItem");

    struct Qwen4BatchConv1DSpecVal {
        Qwen4BatchConv1DSpec val;
        __device__ __forceinline__ int Count() const { return val.count; }
        __device__ __forceinline__ float *State(int i) const { return val.states[i]; }
        __device__ __forceinline__ half *CaptureOut(int i) const { return val.captureOut[i]; }
        __device__ __forceinline__ int StartRow(int i) const { return val.startRow[i]; }
        __device__ __forceinline__ int SeqLen(int i) const { return val.seqLen[i]; }
    };
    struct Qwen4BatchConv1DSpecPtr {
        const Qwen4BatchConv1DItem *items;
        int count;
        __device__ __forceinline__ int Count() const { return count; }
        __device__ __forceinline__ float *State(int i) const { return items[i].state; }
        __device__ __forceinline__ half *CaptureOut(int i) const { return items[i].captureOut; }
        __device__ __forceinline__ int StartRow(int i) const { return items[i].startRow; }
        __device__ __forceinline__ int SeqLen(int i) const { return items[i].seqLen; }
    };

    template <int Tile, bool PDL = false, class SpecArg = Qwen4BatchConv1DSpecVal>
    __global__ void CausalDepthwiseConv1DPrefillBatchKernel(
            const half * __restrict__ input, const float * __restrict__ weight,
            SpecArg specArg, float * __restrict__ output,
            int channels, int tiles) {
        static_assert(Tile >= 4, "Only the first tile may read the incoming four-tap history");
        const int channel = blockIdx.x * blockDim.x + threadIdx.x;
        const int req = blockIdx.y / tiles;
        const int begin = (blockIdx.y % tiles) * Tile;
        if (channel >= channels || req >= specArg.Count()) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
            if constexpr (PDL) cudaTriggerProgrammaticLaunchCompletion();
#endif
            return;
        }
        const int sequence = specArg.SeqLen(req);
        if (begin >= sequence) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
            if constexpr (PDL) cudaTriggerProgrammaticLaunchCompletion();
#endif
            return;
        }
        const int rowBase = specArg.StartRow(req);
        const half *x = input + uint64_t(rowBase) * channels + channel;
        float *history = specArg.State(req) + uint64_t(channel) * 4;
        half *capBase = specArg.CaptureOut(req);
        half *cap = capBase ? (capBase + channel) : nullptr;
        const float *w = weight + uint64_t(channel) * 4;
        const float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
        if constexpr (PDL) {
            cudaGridDependencySynchronize();
            cudaTriggerProgrammaticLaunchCompletion();
        }
#endif
        float a = begin < 3 ? history[begin + 1] : Qwen4CudaToFloat(x[uint64_t(begin - 3) * channels]);
        float b = begin < 2 ? history[begin + 2] : Qwen4CudaToFloat(x[uint64_t(begin - 2) * channels]);
        float c = begin < 1 ? history[begin + 3] : Qwen4CudaToFloat(x[uint64_t(begin - 1) * channels]);
        if (!begin) StoreConvHistory(x, history, sequence, channels, 4);
#pragma unroll
        for (int offset = 0; offset < Tile; ++offset) {
            const int token = begin + offset;
            if (token >= sequence) break;
            const half raw = x[uint64_t(token) * channels];
            if (cap) cap[uint64_t(token) * channels] = raw;
            const float d = Qwen4CudaToFloat(raw);
            float value = fastllm::cuda_conv::Accumulate<half, false>(0.f, a, w0);
            value = fastllm::cuda_conv::Accumulate<half, false>(value, b, w1);
            value = fastllm::cuda_conv::Accumulate<half, false>(value, c, w2);
            value = fastllm::cuda_conv::Accumulate<half, false>(value, d, w3);
            const auto index = uint64_t(rowBase + token) * channels + channel;
            output[index] = fastllm::cuda_conv::SiluPromoted(value);
            a = b; b = c; c = d;
        }
    }

    template <bool PDL = false, class SpecArg = Qwen4BatchConv1DSpecVal, typename T = half>
    __global__ void CausalDepthwiseConv1DPrefillBatchSingleTileKernel(
            const T * __restrict__ input, const float * __restrict__ weight,
            SpecArg specArg, float * __restrict__ output, int channels) {
        const int channel = blockIdx.x * blockDim.x + threadIdx.x;
        const int req = blockIdx.y;
        if (channel >= channels || req >= specArg.Count()) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
            if constexpr (PDL) cudaTriggerProgrammaticLaunchCompletion();
#endif
            return;
        }
        const int sequence = specArg.SeqLen(req);
        if (sequence <= 0) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
            if constexpr (PDL) cudaTriggerProgrammaticLaunchCompletion();
#endif
            return;
        }
        const int rowBase = specArg.StartRow(req);
        const T *x = input + uint64_t(rowBase) * channels + channel;
        float4 *history4 = reinterpret_cast<float4 *>(specArg.State(req)) + channel;
        T *capBase = reinterpret_cast<T *>(specArg.CaptureOut(req));
        T *cap = capBase ? (capBase + channel) : nullptr;
        const float4 wv = reinterpret_cast<const float4 *>(weight)[channel];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
        if constexpr (PDL) {
            cudaGridDependencySynchronize();
            cudaTriggerProgrammaticLaunchCompletion();
        }
#endif
        const float4 hv = *history4;
        float s0 = hv.x, s1 = hv.y, s2 = hv.z, s3 = hv.w;
        float *outBase = output + uint64_t(rowBase) * channels + channel;
        auto apply = [&](int token, T raw) {
            if (cap) cap[uint64_t(token) * channels] = raw;
            const float d = Qwen4CudaToFloat(raw);
            float value = fastllm::cuda_conv::Accumulate<T, false>(0.f, s1, wv.x);
            value = fastllm::cuda_conv::Accumulate<T, false>(value, s2, wv.y);
            value = fastllm::cuda_conv::Accumulate<T, false>(value, s3, wv.z);
            value = fastllm::cuda_conv::Accumulate<T, false>(value, d, wv.w);
            outBase[uint64_t(token) * channels] = fastllm::cuda_conv::SiluPromoted(value);
            s0 = s1; s1 = s2; s2 = s3; s3 = d;
        };
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 750
        // Issue the independent input loads before the serial four-tap update.
        if (sequence <= 8) {
            T values[8];
#pragma unroll
            for (int i = 0; i < 8; ++i)
                if (i < sequence) values[i] = x[uint64_t(i) * channels];
#pragma unroll
            for (int i = 0; i < 8; ++i)
                if (i < sequence) apply(i, values[i]);
        } else
#endif
        {
            for (int token = 0; token < sequence; ++token)
                apply(token, x[uint64_t(token) * channels]);
        }
        *history4 = make_float4(s0, s1, s2, s3);
    }


    struct Qwen4BatchGdnSeqSpec {
        float *states[kQwen4BatchGdnMaxReqs];
        float *nextStates[kQwen4BatchGdnMaxReqs];
        float *updates[kQwen4BatchGdnMaxReqs];
        void *alphaCap[kQwen4BatchGdnMaxReqs];
        void *betaCap[kQwen4BatchGdnMaxReqs];
        const float *pendingUpdates[kQwen4BatchGdnMaxReqs];
        int startRow[kQwen4BatchGdnMaxReqs];
        int seqLen[kQwen4BatchGdnMaxReqs];
        int pendingCommitted[kQwen4BatchGdnMaxReqs];
        int count;
    };

    struct Qwen4BatchGdnSeqItem {
        float *state;
        float *nextState;
        float *updates;
        void *alphaCap;
        void *betaCap;
        const float *pendingUpdates;
        int startRow;
        int seqLen;
        int pendingCommitted;
    };

    struct Qwen4BatchGdnSeqSpecVal {
        Qwen4BatchGdnSeqSpec val;
        __device__ __forceinline__ int Count() const { return val.count; }
        __device__ __forceinline__ float *State(int i) const { return val.states[i]; }
        __device__ __forceinline__ float *NextState(int i) const { return val.nextStates[i]; }
        __device__ __forceinline__ float *Updates(int i) const { return val.updates[i]; }
        __device__ __forceinline__ void *AlphaCap(int i) const { return val.alphaCap[i]; }
        __device__ __forceinline__ void *BetaCap(int i) const { return val.betaCap[i]; }
        __device__ __forceinline__ const float *PendingUpdates(int i) const { return val.pendingUpdates[i]; }
        __device__ __forceinline__ int StartRow(int i) const { return val.startRow[i]; }
        __device__ __forceinline__ int SeqLen(int i) const { return val.seqLen[i]; }
        __device__ __forceinline__ int PendingCommitted(int i) const { return val.pendingCommitted[i]; }
    };
    struct Qwen4BatchGdnSeqSpecPtr {
        const Qwen4BatchGdnSeqItem *items;
        int count;
        __device__ __forceinline__ int Count() const { return count; }
        __device__ __forceinline__ float *State(int i) const { return items[i].state; }
        __device__ __forceinline__ float *NextState(int i) const { return items[i].nextState; }
        __device__ __forceinline__ float *Updates(int i) const { return items[i].updates; }
        __device__ __forceinline__ void *AlphaCap(int i) const { return items[i].alphaCap; }
        __device__ __forceinline__ void *BetaCap(int i) const { return items[i].betaCap; }
        __device__ __forceinline__ const float *PendingUpdates(int i) const { return items[i].pendingUpdates; }
        __device__ __forceinline__ int StartRow(int i) const { return items[i].startRow; }
        __device__ __forceinline__ int SeqLen(int i) const { return items[i].seqLen; }
        __device__ __forceinline__ int PendingCommitted(int i) const { return items[i].pendingCommitted; }
    };

    template <typename T, int VTILE = 16, int KGROUPS = 8, bool PDL = false, class SpecArg = Qwen4BatchGdnSeqSpecVal, bool FUSE_GATE = false>
    __global__ __launch_bounds__(VTILE * KGROUPS)
    void Qwen4GatedDeltaRuleSequenceRegBatchKernel(
            const float * __restrict__ qkv, const T * __restrict__ alpha, const T * __restrict__ beta,
            const float * __restrict__ aLog, const float * __restrict__ dtBias,
            SpecArg specArg, float * __restrict__ output,
            int keyHeads, int valueHeads, float recurrentEps, float inverseHead,
            const half * __restrict__ zGate = nullptr, const float * __restrict__ normWeight = nullptr,
            half * __restrict__ gatedOutput = nullptr, float normEps = 0.0f,
            bool tiledOutput = false, int * __restrict__ arriveCount = nullptr) {
        constexpr int KEY_DIM = 128;
        constexpr int VALUE_DIM = 128;
        constexpr int KPER = KEY_DIM / KGROUPS;
        constexpr int TILES = VALUE_DIM / VTILE;
        static_assert(VTILE * KGROUPS == 128, "RegBatchKernel requires 128 threads per CTA");

        const int req = blockIdx.y;
        if (req >= specArg.Count()) return;
        const int valueHead = blockIdx.x / TILES;
        const int tile = blockIdx.x - valueHead * TILES;
        const int repeat = valueHeads / keyHeads;
        const int keyHead = valueHead / repeat;
        const int qkvChannels = (2 * keyHeads + valueHeads) * KEY_DIM;
        const int tx = threadIdx.x;
        const int ty = threadIdx.y;
        const int tid = ty * VTILE + tx;
        const int lane = tid & 31;
        const int warp = tid >> 5;
        const int valueChannel = tile * VTILE + tx;
        const int kBase = ty * KPER;

        float *headState = specArg.State(req) + (uint64_t)valueHead * KEY_DIM * VALUE_DIM;
        float *rawNextState = specArg.NextState(req);
        float *headNextState = rawNextState ? (rawNextState + (uint64_t)valueHead * KEY_DIM * VALUE_DIM) : nullptr;
        float *reqUpdates = specArg.Updates(req);
        T *reqAlphaCap = static_cast<T *>(specArg.AlphaCap(req));
        T *reqBetaCap = static_cast<T *>(specArg.BetaCap(req));
        const float *pendingUpdates = specArg.PendingUpdates(req);
        const int pendingCommitted = specArg.PendingCommitted(req);
        const int rowBase = specArg.StartRow(req);
        const int sequence = specArg.SeqLen(req);

        constexpr int WARPS = VTILE * KGROUPS / 32;
        __shared__ __align__(16) float sQ[8][KEY_DIM];
        __shared__ __align__(16) float sK[8][KEY_DIM];
        __shared__ float sG[8];
        float s[KPER];
#pragma unroll
        for (int r = 0; r < KPER; ++r) {
            s[r] = headState[(uint64_t)(kBase + r) * VALUE_DIM + valueChannel];
        }
        if (pendingCommitted > 0 && pendingUpdates) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 750
            // The commit and the new verifier use the same scratch in
            // disjoint phases. Read each accepted update once per CTA.
            const bool staged = VTILE == 32 && pendingCommitted <= 8;
            if (staged) {
                for (int pt = warp; pt < pendingCommitted; pt += WARPS) {
                    const float *u = pendingUpdates + ((uint64_t)pt * valueHeads + valueHead) * (KEY_DIM + VALUE_DIM + 1);
                    for (int j = lane; j < KEY_DIM; j += 32) sK[pt][j] = __ldg(u + j);
                    sQ[pt][lane] = __ldg(u + KEY_DIM + tile * VTILE + lane);
                    if (!lane) sG[pt] = __ldg(u + KEY_DIM + VALUE_DIM);
                }
                __syncthreads();
            }
#else
            constexpr bool staged = false;
#endif
            auto commit = [&](auto buffered) {
                constexpr bool useScratch = decltype(buffered)::value;
                for (int pt = 0; pt < pendingCommitted; ++pt) {
                    const float *u = pendingUpdates + ((uint64_t)pt * valueHeads + valueHead) * (KEY_DIM + VALUE_DIM + 1);
                    const float decay = useScratch ? sG[pt] : __ldg(&u[KEY_DIM + VALUE_DIM]);
                    const float delta = useScratch ? sQ[pt][tx] : __ldg(&u[KEY_DIM + valueChannel]);
#pragma unroll
                    for (int r = 0; r < KPER; ++r) {
                        const float k = useScratch ? sK[pt][kBase + r] : __ldg(&u[kBase + r]);
                        // Same rounded decay and rank-one FMA as the verifier.
                        s[r] = fmaf(k, delta, __fmul_rn(s[r], decay));
                    }
                }
            };
            if (staged) commit(std::true_type{});
            else commit(std::false_type{});
#pragma unroll
            for (int r = 0; r < KPER; ++r) {
                headState[(uint64_t)(kBase + r) * VALUE_DIM + valueChannel] = s[r];
            }
            if (staged) __syncthreads();
        }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
        if constexpr (PDL) cudaGridDependencySynchronize();
#endif

        constexpr int reductionRows = VTILE == 16 ? WARPS : KGROUPS;
        constexpr int RED_STRIDE = (VTILE == 32) ? 32 : (VTILE + 1);
        __shared__ float sB[8];
        __shared__ float warpQ[4];
        __shared__ float warpK[4];
        __shared__ float red1[reductionRows][RED_STRIDE];
        __shared__ float red2[reductionRows][RED_STRIDE];
        __shared__ int sIsLast;

        const float aLogNegExp = -expf((double)aLog[valueHead]);
        const float dtBiasVal = dtBias[valueHead];

        if (sequence <= 8 && ((uintptr_t(qkv) & 15) == 0)) {
            // Precompute all <=8 token Q/K RMSNorm and alpha/beta gates in parallel across the 4 warps
            // with a single block barrier instead of 2 barriers + serial tid==0 expf per token.
            for (int token = warp; token < sequence; token += 4) {
                const uint64_t row = (uint64_t)(rowBase + token);
                const uint64_t qkvBase = row * qkvChannels;
                const float4 qv = reinterpret_cast<const float4 *>(qkv + qkvBase + keyHead * KEY_DIM)[lane];
                const float4 kv = reinterpret_cast<const float4 *>(qkv + qkvBase + (keyHeads + keyHead) * KEY_DIM)[lane];
                float qs = qv.x * qv.x + qv.y * qv.y + qv.z * qv.z + qv.w * qv.w;
                float ks = kv.x * kv.x + kv.y * kv.y + kv.z * kv.z + kv.w * kv.w;
#pragma unroll
                for (int offset = 16; offset > 0; offset >>= 1) {
                    qs += __shfl_xor_sync(0xffffffffu, qs, offset);
                    ks += __shfl_xor_sync(0xffffffffu, ks, offset);
                }
                const float qScale = rsqrtf(qs / KEY_DIM + recurrentEps);
                const float kScale = rsqrtf(ks / KEY_DIM + recurrentEps);
                const float4 qn = make_float4(
                    (qv.x * qScale * inverseHead) * inverseHead,
                    (qv.y * qScale * inverseHead) * inverseHead,
                    (qv.z * qScale * inverseHead) * inverseHead,
                    (qv.w * qScale * inverseHead) * inverseHead);
                const float4 kn = make_float4(
                    kv.x * kScale * inverseHead,
                    kv.y * kScale * inverseHead,
                    kv.z * kScale * inverseHead,
                    kv.w * kScale * inverseHead);
                reinterpret_cast<float4 *>(sQ[token])[lane] = qn;
                reinterpret_cast<float4 *>(sK[token])[lane] = kn;

                float gVal = 0.0f;
                if (lane == 0) {
                    const uint64_t gateIndex = row * valueHeads + valueHead;
                    const T rawA = alpha[gateIndex];
                    const T rawB = beta[gateIndex];
                    if (tile == 0) {
                        if (reqAlphaCap) reqAlphaCap[(uint64_t)token * valueHeads + valueHead] = rawA;
                        if (reqBetaCap) reqBetaCap[(uint64_t)token * valueHeads + valueHead] = rawB;
                    }
                    const float biasedAlpha = Qwen4CudaToFloat(rawA) + dtBiasVal;
                    const float softplus = biasedAlpha > 20.0f ? biasedAlpha : log1p(expf(biasedAlpha));
                    const float betaValue = Qwen4CudaToFloat(rawB);
                    sB[token] = 1.0f / (1.0f + expf(-betaValue));
                    gVal = expf(aLogNegExp * softplus);
                    sG[token] = gVal;
                }
                if (reqUpdates && tile == 0) {
                    float *record = reqUpdates + ((uint64_t)token * valueHeads + valueHead) * (KEY_DIM + VALUE_DIM + 1);
                    record[lane * 4 + 0] = kn.x;
                    record[lane * 4 + 1] = kn.y;
                    record[lane * 4 + 2] = kn.z;
                    record[lane * 4 + 3] = kn.w;
                    if (lane == 0) record[KEY_DIM + VALUE_DIM] = gVal;
                }
            }
            __syncthreads();

            for (int token = 0; token < sequence; ++token) {
                const uint64_t row = (uint64_t)(rowBase + token);
                const float val = __ldg(qkv + row * qkvChannels + (2 * keyHeads + valueHead) * KEY_DIM + valueChannel);
                const float bVal = sB[token];
                const float gVal = sG[token];
                const float *knRow = sK[token] + kBase;
                const float *qnRow = sQ[token] + kBase;

                float partMem = 0.0f;
#pragma unroll
                for (int r = 0; r < KPER; ++r) {
                    s[r] *= gVal;
                    partMem = fmaf(s[r], knRow[r], partMem);
                }
                if constexpr (VTILE == 16) {
                    partMem += __shfl_xor_sync(0xffffffffu, partMem, 16);
                    if (lane < 16) red1[warp][tx] = partMem;
                } else {
                    red1[ty][tx] = partMem;
                }
                __syncthreads();

                float memory = 0.0f;
#pragma unroll
                for (int w = 0; w < reductionRows; ++w) {
                    memory += red1[w][tx];
                }
                const float delta = (val - memory) * bVal;

                if (reqUpdates && ty == 0) {
                    float *record = reqUpdates + ((uint64_t)token * valueHeads + valueHead) * (KEY_DIM + VALUE_DIM + 1);
                    record[KEY_DIM + valueChannel] = delta;
                }

                float partCore = 0.0f;
#pragma unroll
                for (int r = 0; r < KPER; ++r) {
                    s[r] = fmaf(knRow[r], delta, s[r]);
                    partCore = fmaf(s[r], qnRow[r], partCore);
                }
                if constexpr (VTILE == 16) {
                    partCore += __shfl_xor_sync(0xffffffffu, partCore, 16);
                    if (lane < 16) red2[warp][tx] = partCore;
                } else {
                    red2[ty][tx] = partCore;
                }
                __syncthreads();
                if (ty == 0) {
                    float core = 0.0f;
#pragma unroll
                    for (int w = 0; w < reductionRows; ++w) {
                        core += red2[w][tx];
                    }
                    float *outPtr = output + (row * valueHeads + valueHead) * VALUE_DIM + valueChannel;
                    if constexpr (FUSE_GATE) {
                        __stcg(outPtr, core);
                    } else {
                        *outPtr = core;
                    }
                }
            }
        } else {
            for (int token = 0; token < sequence; ++token) {
                const uint64_t row = (uint64_t)(rowBase + token);
                const uint64_t qkvBase = row * qkvChannels;
                const float *queryRaw = qkv + qkvBase + keyHead * KEY_DIM;
                const float *keyRaw = qkv + qkvBase + (keyHeads + keyHead) * KEY_DIM;
                const float *value = qkv + qkvBase + (2 * keyHeads + valueHead) * KEY_DIM;

                const float qr = queryRaw[tid];
                const float kr = keyRaw[tid];
                float qs = qr * qr;
                float ks = kr * kr;
#pragma unroll
                for (int offset = 16; offset > 0; offset >>= 1) {
                    qs += __shfl_down_sync(0xffffffffu, qs, offset);
                    ks += __shfl_down_sync(0xffffffffu, ks, offset);
                }
                if (lane == 0) {
                    warpQ[warp] = qs;
                    warpK[warp] = ks;
                }
                if (tid == 0) {
                    const uint64_t gateIndex = row * valueHeads + valueHead;
                    const T rawA = alpha[gateIndex];
                    const T rawB = beta[gateIndex];
                    if (tile == 0) {
                        if (reqAlphaCap) reqAlphaCap[(uint64_t)token * valueHeads + valueHead] = rawA;
                        if (reqBetaCap) reqBetaCap[(uint64_t)token * valueHeads + valueHead] = rawB;
                    }
                    const float biasedAlpha = Qwen4CudaToFloat(rawA) + dtBiasVal;
                    const float softplus = biasedAlpha > 20.0f ? biasedAlpha : log1p(expf(biasedAlpha));
                    const float betaValue = Qwen4CudaToFloat(rawB);
                    sB[0] = 1.0f / (1.0f + expf(-betaValue));
                    sG[0] = expf(aLogNegExp * softplus);
                }
                __syncthreads();

                const float qScale = rsqrtf((warpQ[0] + warpQ[1] + warpQ[2] + warpQ[3]) / KEY_DIM + recurrentEps);
                const float kScale = rsqrtf((warpK[0] + warpK[1] + warpK[2] + warpK[3]) / KEY_DIM + recurrentEps);
                const float qn = (qr * qScale * inverseHead) * inverseHead;
                const float kn = kr * kScale * inverseHead;
                sQ[0][tid] = qn;
                sK[0][tid] = kn;
                __syncthreads();

                const float bVal = sB[0];
                const float gVal = sG[0];
                float partMem = 0.0f;
#pragma unroll
                for (int r = 0; r < KPER; ++r) {
                    s[r] *= gVal;
                    partMem += s[r] * sK[0][kBase + r];
                }
                if constexpr (VTILE == 16) {
                    partMem += __shfl_xor_sync(0xffffffffu, partMem, 16);
                    if (lane < 16) red1[warp][tx] = partMem;
                } else {
                    red1[ty][tx] = partMem;
                }
                __syncthreads();

                float memory = 0.0f;
#pragma unroll
                for (int w = 0; w < reductionRows; ++w) {
                    memory += red1[w][tx];
                }
                const float delta = (value[valueChannel] - memory) * bVal;

                if (reqUpdates) {
                    float *record = reqUpdates + ((uint64_t)token * valueHeads + valueHead) * (KEY_DIM + VALUE_DIM + 1);
                    if (ty == 0) record[KEY_DIM + valueChannel] = delta;
                    if (tile == 0) {
                        record[tid] = kn;
                        if (tid == 0) record[KEY_DIM + VALUE_DIM] = gVal;
                    }
                }

                float partCore = 0.0f;
#pragma unroll
                for (int r = 0; r < KPER; ++r) {
                    s[r] += sK[0][kBase + r] * delta;
                    partCore += s[r] * sQ[0][kBase + r];
                }
                if constexpr (VTILE == 16) {
                    partCore += __shfl_xor_sync(0xffffffffu, partCore, 16);
                    if (lane < 16) red2[warp][tx] = partCore;
                } else {
                    red2[ty][tx] = partCore;
                }
                __syncthreads();
                if (ty == 0) {
                    float core = 0.0f;
#pragma unroll
                    for (int w = 0; w < reductionRows; ++w) {
                        core += red2[w][tx];
                    }
                    float *outPtr = output + (row * valueHeads + valueHead) * VALUE_DIM + valueChannel;
                    if constexpr (FUSE_GATE) {
                        __stcg(outPtr, core);
                    } else {
                        *outPtr = core;
                    }
                }
            }
        }

        if (headNextState) {
#pragma unroll
            for (int r = 0; r < KPER; ++r) {
                headNextState[(uint64_t)(kBase + r) * VALUE_DIM + valueChannel] = s[r];
            }
        }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
        // Recurrence is complete for all CTAs; allow PDL-enabled out_proj to launch
        // and prefetch static weights while the single last CTA per head finishes FUSE_GATE.
        if constexpr (PDL) cudaTriggerProgrammaticLaunchCompletion();
#endif
        if constexpr (FUSE_GATE) {
            if (ty == 0) __threadfence();
            __syncthreads();
            const int headSlot = req * valueHeads + valueHead;
            if (tid == 0) {
                const int arr = atomicAdd(arriveCount + headSlot, 1) + 1;
                sIsLast = (arr == TILES) ? 1 : 0;
                if (sIsLast) atomicExch(arriveCount + headSlot, 0);
            }
            __syncthreads();
            if (sIsLast) {
                __threadfence();
                const float4 w = __ldg(reinterpret_cast<const float4 *>(normWeight) + lane);
                const int perKey = valueHeads / keyHeads;
                const int kh = valueHead / perKey;
                const int pk = valueHead - kh * perKey;
                const int outVh = tiledOutput ? (pk * keyHeads + kh) : valueHead;
                for (int tok = warp; tok < sequence; tok += WARPS) {
                    const uint64_t row = (uint64_t)(rowBase + tok);
                    const uint64_t inOff = (row * valueHeads + valueHead) * VALUE_DIM;
                    const uint64_t outOff = (row * valueHeads + outVh) * VALUE_DIM;
                    const float4 f = __ldcg(reinterpret_cast<const float4 *>(output + inOff) + lane);
                    const half2 r0 = __floats2half2_rn(f.x, f.y);
                    const half2 r1 = __floats2half2_rn(f.z, f.w);
                    const float2 v0 = __half22float2(r0);
                    const float2 v1 = __half22float2(r1);
                    float sum = v0.x * v0.x + v0.y * v0.y + v1.x * v1.x + v1.y * v1.y;
#pragma unroll
                    for (int sh = 16; sh > 0; sh >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, sh);
                    const float scale = rsqrtf(sum * (1.0f / 128.0f) + normEps);
                    const uint2 graw = *reinterpret_cast<const uint2 *>(zGate + inOff + lane * 4);
                    const float2 g0 = __half22float2(*reinterpret_cast<const half2 *>(&graw.x));
                    const float2 g1 = __half22float2(*reinterpret_cast<const half2 *>(&graw.y));
                    const float sig0 = 1.0f / (1.0f + __expf(-g0.x));
                    const float sig1 = 1.0f / (1.0f + __expf(-g0.y));
                    const float sig2 = 1.0f / (1.0f + __expf(-g1.x));
                    const float sig3 = 1.0f / (1.0f + __expf(-g1.y));
                    const half2 o0 = __floats2half2_rn(v0.x * scale * w.x * sig0, v0.y * scale * w.y * sig1);
                    const half2 o1 = __floats2half2_rn(v1.x * scale * w.z * sig2, v1.y * scale * w.w * sig3);
                    *reinterpret_cast<uint2 *>(gatedOutput + outOff + lane * 4) = make_uint2(
                        *reinterpret_cast<const uint32_t *>(&o0), *reinterpret_cast<const uint32_t *>(&o1));
                }
            }
        }
    }

    template <typename T>
    __global__ void CausalDepthwiseConv1DPrefillStateKernel(
            const T *input, float *state, int total, int sequence,
            int channels, int kernel) {
        const int item = blockIdx.x * blockDim.x + threadIdx.x;
        if (item >= total) {
            return;
        }
        const int batch = item / channels;
        const int channel = item % channels;
        StoreConvHistory(input + uint64_t(batch) * sequence * channels + channel,
                         state + uint64_t(item) * kernel, sequence, channels, kernel);
    }

    template <typename InputT, typename OutputT>
    void Qwen4LaunchCausalDepthwiseConv1DPrefill(
            const fastllm::Data &input, const fastllm::Data &weight,
            fastllm::Data &state, fastllm::Data &output,
            uint64_t outputCount, int outputBlocks,
            int stateItems, int stateBlocks,
            int sequence, int channels, int kernel, bool silu) {
        constexpr int threads = 256;
        // Short sequences need more independent channel blocks to fill the GPU.
        // Longer inputs already expose parallelism across time tiles.
        const bool shortSequence = sequence < 64;
        const int tile = shortSequence ? 4 : 8;
        const int tiles = (sequence - 1) / tile + 1;
        if (kernel == 4 && silu && input.cudaData != output.cudaData &&
            uint64_t(input.dims[0]) * tiles <= 65535) {
            const int block = shortSequence ? 32 : threads;
            const dim3 grid((channels - 1) / block + 1, input.dims[0] * tiles);
            const auto *x = static_cast<const InputT *>(input.cudaData);
            const auto *w = static_cast<const float *>(weight.cudaData);
            auto *history = static_cast<float *>(state.cudaData);
            auto *y = static_cast<OutputT *>(output.cudaData);
            if (shortSequence) {
#if !defined(USE_ROCM) && CUDART_VERSION >= 12000
                if (sequence <= 16 && FastllmCudaRuntimeArch() >= 90) {
                    cudaLaunchAttribute attr{};
                    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
                    attr.val.programmaticStreamSerializationAllowed = 1;
                    cudaLaunchConfig_t cfg{};
                    cfg.gridDim = grid; cfg.blockDim = dim3(block); cfg.dynamicSmemBytes = 0;
                    cfg.stream = cudaStreamPerThread; cfg.attrs = &attr; cfg.numAttrs = 1;
                    if (cudaLaunchKernelEx(&cfg, CausalDepthwiseConv1DPrefillTileKernel<InputT, OutputT, 4, true>,
                            x, w, history, y, sequence, channels, tiles) == cudaSuccess) return;
                }
#endif
                CausalDepthwiseConv1DPrefillTileKernel<InputT, OutputT, 4, false>
                    <<<grid, block, 0, cudaStreamPerThread>>>(x, w, history, y, sequence, channels, tiles);
            } else {
                if constexpr (std::is_same_v<InputT, half> &&
                              (std::is_same_v<OutputT, half> || std::is_same_v<OutputT, float>)) {
                    const uintptr_t yAlignMask = std::is_same_v<OutputT, float> ? 15u : 7u;
                    if ((channels & 3) == 0 &&
                        (uintptr_t(x) & 7u) == 0u &&
                        (uintptr_t(y) & yAlignMask) == 0u &&
                        (uintptr_t(w) & 15u) == 0u) {
                        const int vecCols = channels >> 2;
                        // A 64-token tile only launches 16 CTAs on a typical
                        // short append. Expose time parallelism on Turing.
                        if (FastllmCudaRuntimeArch() == 75) {
                            constexpr int vecThreads = 64;
                            const int vecTiles = (sequence - 1) / 4 + 1;
                            if (uint64_t(input.dims[0]) * vecTiles <= 65535) {
                                const dim3 vgrid((vecCols - 1) / vecThreads + 1, input.dims[0] * vecTiles);
                                CausalDepthwiseConv1DPrefillHalfVec4Kernel<4, OutputT>
                                    <<<vgrid, vecThreads, 0, cudaStreamPerThread>>>(x, w, history, y, sequence, channels, vecTiles);
                                return;
                            }
                        }
                        const bool voltaHalf = std::is_same_v<OutputT, half> && (FastllmCudaRuntimeArch() == 70 || FastllmCudaRuntimeArch() == 120);
                        if (voltaHalf && channels <= 4096 && sequence >= 1024) {
                            constexpr int vecTile32 = 32;
                            const int vecTiles32 = (sequence + vecTile32 - 1) / vecTile32;
                            if (uint64_t(input.dims[0]) * vecTiles32 <= 65535) {
                                constexpr int vecThreads64 = 64;
                                const dim3 vgrid((vecCols + vecThreads64 - 1) / vecThreads64, input.dims[0] * vecTiles32);
                                CausalDepthwiseConv1DPrefillHalfVec4Kernel<vecTile32, OutputT>
                                    <<<vgrid, vecThreads64, 0, cudaStreamPerThread>>>(x, w, history, y, sequence, channels, vecTiles32);
                                return;
                            }
                        }
                        constexpr int vecTile = 64;
                        const int vecTiles = (sequence + vecTile - 1) / vecTile;
                        if (uint64_t(input.dims[0]) * vecTiles <= 65535) {
                            const int vecThreads = voltaHalf && channels > 4096 ? 128 : threads;
                            const dim3 vgrid((vecCols + vecThreads - 1) / vecThreads, input.dims[0] * vecTiles);
                            CausalDepthwiseConv1DPrefillHalfVec4Kernel<vecTile, OutputT>
                                <<<vgrid, vecThreads, 0, cudaStreamPerThread>>>(x, w, history, y, sequence, channels, vecTiles);
                            return;
                        }
                    }
                }
                CausalDepthwiseConv1DPrefillTileKernel<InputT, OutputT, 8>
                    <<<grid, block, 0, cudaStreamPerThread>>>(x, w, history, y, sequence, channels, tiles);
            }
            return;
        }
        CausalDepthwiseConv1DPrefillKernel<InputT, OutputT><<<
            outputBlocks, threads, 0, cudaStreamPerThread>>>(
                (const InputT*)input.cudaData,
                (const float*)weight.cudaData,
                (const float*)state.cudaData, (OutputT*)output.cudaData,
                outputCount, sequence, channels, kernel, silu);
        CausalDepthwiseConv1DPrefillStateKernel<<<
            stateBlocks, threads, 0, cudaStreamPerThread>>>(
                (const InputT*)input.cudaData, (float*)state.cudaData,
                stateItems, sequence, channels, kernel);
    }

    template <typename InputT>
    void Qwen4DispatchCausalDepthwiseConv1DPrefillOutput(
            const fastllm::Data &input, const fastllm::Data &weight,
            fastllm::Data &state, fastllm::Data &output,
            uint64_t outputCount, int outputBlocks,
            int stateItems, int stateBlocks,
            int sequence, int channels, int kernel, bool silu) {
        if (output.dataType == fastllm::DataType::FLOAT32) {
            Qwen4LaunchCausalDepthwiseConv1DPrefill<InputT, float>(
                input, weight, state, output, outputCount, outputBlocks,
                stateItems, stateBlocks, sequence, channels, kernel, silu);
        } else if (output.dataType == fastllm::DataType::FLOAT16) {
            Qwen4LaunchCausalDepthwiseConv1DPrefill<InputT, half>(
                input, weight, state, output, outputCount, outputBlocks,
                stateItems, stateBlocks, sequence, channels, kernel, silu);
        } else {
            Qwen4LaunchCausalDepthwiseConv1DPrefill<
                InputT, __nv_bfloat16>(
                    input, weight, state, output, outputCount,
                    outputBlocks, stateItems, stateBlocks,
                    sequence, channels, kernel, silu);
        }
    }

    __device__ __forceinline__ void Qwen4GdnOutputGateExactDevice(
            const float *input, const float *weight, const half *gate,
            half *output, float eps);
    __device__ __forceinline__ void Qwen4GdnOutputGateExactDevice(
            const float *input, const float *weight, const __nv_bfloat16 *gate,
            __nv_bfloat16 *output, float eps);

    struct Qwen4LinearReplayPointers {
        const void *convInput;
        const float *convWeight;
        const float *convCheckpoint;
        float *convState;
        float *convolved;
        const void *alpha;
        const void *beta;
        const float *aLog;
        const float *dtBias;
        const float *recurrentCheckpoint;
        float *recurrentState;
        float *coreOutput;
    };

    static_assert(sizeof(Qwen4LinearReplayPointers) == 12 * sizeof(void*),
                  "Qwen4 replay pointer table must not contain padding");

    struct Qwen4GdnDecodePointers {
        const float *qkv;
        const half *alpha, *beta, *gate;
        float *state, *nextState;
        half *output;
    };
    struct Qwen4GdnDecodeBatch {
        // A launch argument tile, not a limit on requests. Fits the 4 KiB
        // parameter space on older CUDA devices without device allocations.
        static constexpr int CAPACITY = (4096 - 256) / sizeof(Qwen4GdnDecodePointers);
        Qwen4GdnDecodePointers requests[CAPACITY];
    };
    struct Qwen4NoGdnDecodeBatch {};
    struct GdnStateRows {
        static constexpr int capacity = 32;
        float *state[capacity];
        int requestStride, gatePitch;
    };

    template <typename T, bool OUT_OF_PLACE_STATE, bool FUSE_OUTPUT = false, bool BATCHED = false,
              bool SEPARATE_STATES = false>
    __global__ __launch_bounds__(128) void Qwen4GatedDeltaRuleDecodeKernel(
            const float *qkv, const T *alpha, const T *beta,
            const float *aLog, const float *dtBias, float *state,
            float *stateOutput, float *output,
            int keyHeads, int valueHeads,
            int sequence, float recurrentEps, float inverseHead,
            bool betaIsProbability = false, const float *normWeight = nullptr, const half *outputGate = nullptr,
            float outputNormEps = 0.0f, bool tiledOutput = false,
            typename std::conditional<BATCHED, Qwen4GdnDecodeBatch, Qwen4NoGdnDecodeBatch>::type requests = {},
            typename std::conditional<SEPARATE_STATES, GdnStateRows, Qwen4NoGdnDecodeBatch>::type states = {}) {
        if constexpr (BATCHED) {
            static_assert(FUSE_OUTPUT && std::is_same<T,half>::value);
            const auto &request = requests.requests[blockIdx.y];
            qkv = request.qkv; alpha = request.alpha; beta = request.beta;
            state = request.state; stateOutput = request.nextState;
            output = reinterpret_cast<float *>(request.output);
            outputGate = request.gate;
        }
        constexpr int KEY_DIM = 128;
        constexpr int VALUE_DIM = 128;
        const int item = blockIdx.x;
        const int batchIndex = item / valueHeads;
        const int valueHead = item - batchIndex * valueHeads;
        const int repeat = valueHeads / keyHeads;
        const int keyHead = valueHead / repeat;
        const int qkvChannels = (2 * keyHeads + valueHeads) * KEY_DIM;
        float *headState;
        if constexpr (SEPARATE_STATES) {
            headState = states.state[batchIndex] + (uint64_t)valueHead * KEY_DIM * VALUE_DIM;
        } else {
            headState = state + (uint64_t)item * KEY_DIM * VALUE_DIM;
        }
        float *headNextState = headState;
        if constexpr (OUT_OF_PLACE_STATE) {
            headNextState = stateOutput +
                (uint64_t)item * KEY_DIM * VALUE_DIM;
        }

        __shared__ __align__(8) float fusedCore[FUSE_OUTPUT ? VALUE_DIM : 1];
        __shared__ float queryNorm[KEY_DIM];
        __shared__ float keyNorm[KEY_DIM];
        __shared__ float normScales[2];
        __shared__ float gateValues[2];

        const int tid = threadIdx.x;
        for (int token = 0; token < sequence; token++) {
            uint64_t row = (uint64_t)batchIndex * sequence + token;
            if constexpr (SEPARATE_STATES) row = (uint64_t)batchIndex * states.requestStride;
            const uint64_t qkvBase = row * qkvChannels;
            const float *queryRaw =
                qkv + qkvBase + keyHead * KEY_DIM;
            const float *keyRaw = qkv + qkvBase +
                (keyHeads + keyHead) * KEY_DIM;
            const float *value = qkv + qkvBase +
                (2 * keyHeads + valueHead) * KEY_DIM;

            if (tid < 32) {
                const float4 queryValue = ((const float4*)queryRaw)[tid];
                const float4 keyValue = ((const float4*)keyRaw)[tid];
                float querySquares = queryValue.x * queryValue.x +
                                     queryValue.y * queryValue.y +
                                     queryValue.z * queryValue.z +
                                     queryValue.w * queryValue.w;
                float keySquares = keyValue.x * keyValue.x +
                                   keyValue.y * keyValue.y +
                                   keyValue.z * keyValue.z +
                                   keyValue.w * keyValue.w;
#pragma unroll
                for (int offset = 16; offset > 0; offset >>= 1) {
                    querySquares += __shfl_down_sync(
                        0xffffffffu, querySquares, offset);
                    keySquares += __shfl_down_sync(
                        0xffffffffu, keySquares, offset);
                }
                if (tid == 0) {
                    normScales[0] = rsqrtf(
                        querySquares / KEY_DIM + recurrentEps);
                    normScales[1] = rsqrtf(
                        keySquares / KEY_DIM + recurrentEps);
                }
            }
            if (tid == 0) {
                uint64_t gateIndex = row * valueHeads + valueHead;
                if constexpr (SEPARATE_STATES) gateIndex = row * states.gatePitch + valueHead;
                const float alphaValue =
                    Qwen4CudaToFloat(alpha[gateIndex]);
                const float biasedAlpha =
                    alphaValue + dtBias[valueHead];
                const float softplus = biasedAlpha > 20.0f
                    ? biasedAlpha : log1p(expf(biasedAlpha));
                const float betaValue =
                    Qwen4CudaToFloat(beta[gateIndex]);
                // Preserve the established single-token expressions exactly.
                gateValues[0] = betaIsProbability ? betaValue : 1.0 / (1.0 + expf(-betaValue));
                gateValues[1] = expf(
                    -expf((double)aLog[valueHead]) * softplus);
            }
            __syncthreads();

            // Preserve the float32 write/read boundary between normalization
            // and the additional query scale used by the decode operation.
            queryNorm[tid] =
                queryRaw[tid] * normScales[0] * inverseHead;
            keyNorm[tid] = keyRaw[tid] * normScales[1] * inverseHead;
            __syncthreads();
            queryNorm[tid] *= inverseHead;
            __syncthreads();

            float memory = 0.0f;
            const float *headPreviousState = headState;
            if constexpr (OUT_OF_PLACE_STATE) {
                if (token > 0) {
                    headPreviousState = headNextState;
                }
            }
#pragma unroll
            for (int keyChannel = 0; keyChannel < KEY_DIM; keyChannel++) {
                const uint64_t stateIndex =
                    (uint64_t)keyChannel * VALUE_DIM + tid;
                const float previous = headPreviousState[stateIndex];
                const float scaled = previous * gateValues[1];
                memory += scaled * keyNorm[keyChannel];
            }
            const float delta =
                (value[tid] - memory) * gateValues[0];
            float core = 0.0f;
#pragma unroll
            for (int keyChannel = 0; keyChannel < KEY_DIM; keyChannel++) {
                const uint64_t stateIndex =
                    (uint64_t)keyChannel * VALUE_DIM + tid;
                // Recompute the rounded float32 decay product instead of
                // writing it to global memory in the first pass and loading
                // it here.  Every thread owns one value column, so the state
                // remains unchanged until this pass without introducing a
                // dependency.  This preserves the established arithmetic
                // while reducing recurrent-state traffic from four to three
                // float words per element.
                const float scaled =
                    headPreviousState[stateIndex] * gateValues[1];
                const float updated = scaled +
                                      keyNorm[keyChannel] * delta;
                headNextState[stateIndex] = updated;
                core += updated * queryNorm[keyChannel];
            }
            if constexpr (FUSE_OUTPUT) {
                // Keep the FP32 core on chip, then apply the same FP16
                // rounding boundaries as the standalone output-gate kernel.
                fusedCore[tid] = core;
                __syncthreads();
                if (tid < 32) {
                    const int outputHead = tiledOutput
                        ? (valueHead % repeat) * keyHeads + keyHead
                        : valueHead;
                    Qwen4GdnOutputGateExactDevice(
                        fusedCore, normWeight,
                        outputGate + (row * valueHeads + valueHead) * VALUE_DIM,
                        (half*)output + (row * valueHeads + outputHead) * VALUE_DIM,
                        outputNormEps);
                }
            } else {
                output[(row * valueHeads + valueHead) * VALUE_DIM + tid] = core;
            }
            __syncthreads();
        }
    }

    #include "strata-gdn.cuh"

    struct Qwen4LinearReplaySequenceBatch {
        static constexpr int MAX_LAYERS = 32;
        Qwen4LinearReplayPointers layers[MAX_LAYERS];
    };
    struct Qwen4NoLinearReplayBatch {};

    // Sequence state tiling. A warp owns 32 adjacent value
    // channels, so each lane retains the generic kernel's strictly increasing
    // K reduction order.  Four independent blocks per value head expose the
    // same 128 lanes to four times as many SMs while caching each state tile
    // across all speculative tokens.
    template <typename T, bool OUT_OF_PLACE_STATE, bool BATCHED_REPLAY = false, bool CAPTURE_UPDATES = false>
    __global__ __launch_bounds__(32)
    void Qwen4GatedDeltaRuleSequenceValueTileKernel(
            const float *qkv, const T *alpha, const T *beta,
            const float *aLog, const float *dtBias, float *state,
            float *stateOutput, float *output,
            int keyHeads, int valueHeads,
            int sequence, float recurrentEps, float inverseHead,
            bool betaIsProbability = false, typename std::conditional<BATCHED_REPLAY,
                Qwen4LinearReplaySequenceBatch, Qwen4NoLinearReplayBatch>::type
                layers = {}, float *updates = nullptr) {
        static_assert(!BATCHED_REPLAY || !OUT_OF_PLACE_STATE);
        if constexpr (BATCHED_REPLAY) {
            const auto &layer = layers.layers[blockIdx.y];
            qkv = layer.convolved;
            alpha = static_cast<const T *>(layer.alpha);
            beta = static_cast<const T *>(layer.beta);
            aLog = layer.aLog;
            dtBias = layer.dtBias;
            state = layer.recurrentState;
            output = layer.coreOutput;
        }
        constexpr int KEY_DIM = 128;
        constexpr int VALUE_DIM = 128;
        constexpr int VALUE_TILE = 32;
        constexpr int TILES = VALUE_DIM / VALUE_TILE;

        const int item = blockIdx.x / TILES;
        const int tile = blockIdx.x - item * TILES;
        const int batchIndex = item / valueHeads;
        const int valueHead = item - batchIndex * valueHeads;
        const int repeat = valueHeads / keyHeads;
        const int keyHead = valueHead / repeat;
        const int qkvChannels = (2 * keyHeads + valueHeads) * KEY_DIM;
        const int lane = threadIdx.x;
        const int valueChannel = tile * VALUE_TILE + lane;
        float *headState = state +
            (uint64_t)item * KEY_DIM * VALUE_DIM;
        float *headNextState = headState;
        if constexpr (OUT_OF_PLACE_STATE) {
            headNextState = stateOutput +
                (uint64_t)item * KEY_DIM * VALUE_DIM;
        }

        __shared__ float stateTile[KEY_DIM * VALUE_TILE];
        __shared__ float queryNorm[KEY_DIM];
        __shared__ float keyNorm[KEY_DIM];
        __shared__ float normScales[2];
        __shared__ float gateValues[2];

#pragma unroll
        for (int keyChannel = 0; keyChannel < KEY_DIM; keyChannel++) {
            const uint64_t stateIndex =
                (uint64_t)keyChannel * VALUE_DIM + valueChannel;
            const float previous = headState[stateIndex];
            stateTile[keyChannel * VALUE_TILE + lane] = previous;
        }
        __syncwarp();

        for (int token = 0; token < sequence; token++) {
            const uint64_t row =
                (uint64_t)batchIndex * sequence + token;
            const uint64_t qkvBase = row * qkvChannels;
            const float *queryRaw =
                qkv + qkvBase + keyHead * KEY_DIM;
            const float *keyRaw = qkv + qkvBase +
                (keyHeads + keyHead) * KEY_DIM;
            const float *value = qkv + qkvBase +
                (2 * keyHeads + valueHead) * KEY_DIM;

            const float4 queryValue =
                reinterpret_cast<const float4 *>(queryRaw)[lane];
            const float4 keyValue =
                reinterpret_cast<const float4 *>(keyRaw)[lane];
            float querySquares = queryValue.x * queryValue.x +
                                 queryValue.y * queryValue.y +
                                 queryValue.z * queryValue.z +
                                 queryValue.w * queryValue.w;
            float keySquares = keyValue.x * keyValue.x +
                               keyValue.y * keyValue.y +
                               keyValue.z * keyValue.z +
                               keyValue.w * keyValue.w;
#pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                querySquares += __shfl_down_sync(
                    0xffffffffu, querySquares, offset);
                keySquares += __shfl_down_sync(
                    0xffffffffu, keySquares, offset);
            }
            if (lane == 0) {
                normScales[0] = rsqrtf(
                    querySquares / KEY_DIM + recurrentEps);
                normScales[1] = rsqrtf(
                    keySquares / KEY_DIM + recurrentEps);
                const uint64_t gateIndex = row * valueHeads + valueHead;
                const float alphaValue =
                    Qwen4CudaToFloat(alpha[gateIndex]);
                const float biasedAlpha =
                    alphaValue + dtBias[valueHead];
                const float softplus = biasedAlpha > 20.0f
                    ? biasedAlpha : log1p(expf(biasedAlpha));
                const float betaValue =
                    Qwen4CudaToFloat(beta[gateIndex]);
                gateValues[0] = betaIsProbability ? betaValue : 1.0 / (1.0 + expf(-betaValue));
                gateValues[1] = expf(
                    -expf((double)aLog[valueHead]) * softplus);
            }
            __syncwarp();

#pragma unroll
            for (int part = 0; part < 4; part++) {
                const int channel = lane + part * 32;
                queryNorm[channel] =
                    queryRaw[channel] * normScales[0] * inverseHead;
                keyNorm[channel] =
                    keyRaw[channel] * normScales[1] * inverseHead;
            }
            __syncwarp();
#pragma unroll
            for (int part = 0; part < 4; part++) {
                const int channel = lane + part * 32;
                queryNorm[channel] *= inverseHead;
            }
            __syncwarp();

            float memory = 0.0f;
#pragma unroll
            for (int keyChannel = 0; keyChannel < KEY_DIM; keyChannel++) {
                const float scaled =
                    stateTile[keyChannel * VALUE_TILE + lane] *
                    gateValues[1];
                memory += scaled * keyNorm[keyChannel];
            }
            const float delta =
                (value[valueChannel] - memory) * gateValues[0];
            if constexpr (CAPTURE_UPDATES) {
                float *record = updates + (row * valueHeads + valueHead) * (KEY_DIM + VALUE_DIM + 1);
                record[KEY_DIM + valueChannel] = delta;
                if (tile == 0) {
                    for (int channel = lane; channel < KEY_DIM; channel += 32)
                        record[channel] = keyNorm[channel];
                    if (lane == 0) record[KEY_DIM + VALUE_DIM] = gateValues[1];
                }
            }
            float core = 0.0f;
#pragma unroll
            for (int keyChannel = 0; keyChannel < KEY_DIM; keyChannel++) {
                const int stateIndex =
                    keyChannel * VALUE_TILE + lane;
                const float scaled =
                    stateTile[stateIndex] * gateValues[1];
                const float updated = scaled +
                    keyNorm[keyChannel] * delta;
                stateTile[stateIndex] = updated;
                core += updated * queryNorm[keyChannel];
            }
            output[(row * valueHeads + valueHead) * VALUE_DIM +
                   valueChannel] = core;
            __syncwarp();
        }

#pragma unroll
        for (int keyChannel = 0; keyChannel < KEY_DIM; keyChannel++) {
            headNextState[
                (uint64_t)keyChannel * VALUE_DIM + valueChannel] =
                stateTile[keyChannel * VALUE_TILE + lane];
        }
    }

    // Register-resident multi-warp GDN sequence recurrence (SM80+ general path).
    // Grid: batch * valueHeads * (VALUE_DIM / VTILE) CTAs; Block: dim3(VTILE, KGROUPS) = 128 threads.
    // Keeps each (key, value) state tile in per-thread registers across all sequence tokens,
    // eliminating the 16KB shared-memory state tile and exposing 8x more warps per head.
    template <typename T, bool OUT_OF_PLACE_STATE, bool CAPTURE_UPDATES = false,
              int VTILE = 16, int KGROUPS = 8, bool PDL = false>
    __global__ __launch_bounds__(VTILE * KGROUPS)
    void Qwen4GatedDeltaRuleSequenceRegKernel(
            const float * __restrict__ qkv, const T * __restrict__ alpha, const T * __restrict__ beta,
            const float * __restrict__ aLog, const float * __restrict__ dtBias,
            float * __restrict__ state, float * __restrict__ stateOutput, float * __restrict__ output,
            int keyHeads, int valueHeads, int sequence, float recurrentEps, float inverseHead,
            bool betaIsProbability = false, float * __restrict__ updates = nullptr) {
        constexpr int KEY_DIM = 128;
        constexpr int VALUE_DIM = 128;
        constexpr int KPER = KEY_DIM / KGROUPS;
        constexpr int TILES = VALUE_DIM / VTILE;
        static_assert(VTILE * KGROUPS == 128, "RegKernel requires 128 threads per CTA");

        const int item = blockIdx.x / TILES;
        const int tile = blockIdx.x - item * TILES;
        const int batchIndex = item / valueHeads;
        const int valueHead = item - batchIndex * valueHeads;
        const int repeat = valueHeads / keyHeads;
        const int keyHead = valueHead / repeat;
        const int qkvChannels = (2 * keyHeads + valueHeads) * KEY_DIM;
        const int tx = threadIdx.x;
        const int ty = threadIdx.y;
        const int tid = ty * VTILE + tx;
        const int lane = tid & 31;
        const int warp = tid >> 5;
        const int valueChannel = tile * VTILE + tx;
        const int kBase = ty * KPER;

        float *headState = state + (uint64_t)item * KEY_DIM * VALUE_DIM;
        float *headNextState = headState;
        if constexpr (OUT_OF_PLACE_STATE) {
            headNextState = stateOutput + (uint64_t)item * KEY_DIM * VALUE_DIM;
        }

        float s[KPER];
#pragma unroll
        for (int r = 0; r < KPER; ++r) {
            s[r] = headState[(uint64_t)(kBase + r) * VALUE_DIM + valueChannel];
        }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
        if constexpr (PDL) cudaGridDependencySynchronize();
#endif

        __shared__ float queryNorm[KEY_DIM];
        __shared__ float keyNorm[KEY_DIM];
        __shared__ float warpQ[4];
        __shared__ float warpK[4];
        __shared__ float gateValues[2];
        __shared__ float red1[KGROUPS][VTILE];
        __shared__ float red2[KGROUPS][VTILE];

        const float aLogNegExp = -expf((double)aLog[valueHead]);
        const float dtBiasVal = dtBias[valueHead];

        for (int token = 0; token < sequence; ++token) {
            const uint64_t row = (uint64_t)batchIndex * sequence + token;
            const uint64_t qkvBase = row * qkvChannels;
            const float *queryRaw = qkv + qkvBase + keyHead * KEY_DIM;
            const float *keyRaw = qkv + qkvBase + (keyHeads + keyHead) * KEY_DIM;
            const float *value = qkv + qkvBase + (2 * keyHeads + valueHead) * KEY_DIM;

            const float qr = queryRaw[tid];
            const float kr = keyRaw[tid];
            float qs = qr * qr;
            float ks = kr * kr;
#pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                qs += __shfl_down_sync(0xffffffffu, qs, offset);
                ks += __shfl_down_sync(0xffffffffu, ks, offset);
            }
            if (lane == 0) {
                warpQ[warp] = qs;
                warpK[warp] = ks;
            }
            if (tid == 0) {
                const uint64_t gateIndex = row * valueHeads + valueHead;
                const float biasedAlpha = Qwen4CudaToFloat(alpha[gateIndex]) + dtBiasVal;
                const float softplus = biasedAlpha > 20.0f ? biasedAlpha : log1p(expf(biasedAlpha));
                const float betaValue = Qwen4CudaToFloat(beta[gateIndex]);
                gateValues[0] = betaIsProbability ? betaValue : 1.0 / (1.0 + expf(-betaValue));
                gateValues[1] = expf(aLogNegExp * softplus);
            }
            __syncthreads();

            const float qScale = rsqrtf((warpQ[0] + warpQ[1] + warpQ[2] + warpQ[3]) / KEY_DIM + recurrentEps);
            const float kScale = rsqrtf((warpK[0] + warpK[1] + warpK[2] + warpK[3]) / KEY_DIM + recurrentEps);
            const float qn = (qr * qScale * inverseHead) * inverseHead;
            const float kn = kr * kScale * inverseHead;
            queryNorm[tid] = qn;
            keyNorm[tid] = kn;
            __syncthreads();

            const float bVal = gateValues[0];
            const float gVal = gateValues[1];
            float partMem = 0.0f;
#pragma unroll
            for (int r = 0; r < KPER; ++r) {
                s[r] *= gVal;
                partMem += s[r] * keyNorm[kBase + r];
            }
            red1[ty][tx] = partMem;
            __syncthreads();

            float memory = 0.0f;
#pragma unroll
            for (int g = 0; g < KGROUPS; ++g) {
                memory += red1[g][tx];
            }
            const float delta = (value[valueChannel] - memory) * bVal;

            if constexpr (CAPTURE_UPDATES) {
                float *record = updates + (row * valueHeads + valueHead) * (KEY_DIM + VALUE_DIM + 1);
                if (ty == 0) record[KEY_DIM + valueChannel] = delta;
                if (tile == 0) {
                    record[tid] = kn;
                    if (tid == 0) record[KEY_DIM + VALUE_DIM] = gVal;
                }
            }

            float partCore = 0.0f;
#pragma unroll
            for (int r = 0; r < KPER; ++r) {
                s[r] += keyNorm[kBase + r] * delta;
                partCore += s[r] * queryNorm[kBase + r];
            }
            red2[ty][tx] = partCore;
            __syncthreads();
            if (ty == 0) {
                float core = 0.0f;
#pragma unroll
                for (int g = 0; g < KGROUPS; ++g) {
                    core += red2[g][tx];
                }
                output[(row * valueHeads + valueHead) * VALUE_DIM + valueChannel] = core;
            }
        }

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
        cudaTriggerProgrammaticLaunchCompletion();
#endif
#pragma unroll
        for (int r = 0; r < KPER; ++r) {
            headNextState[(uint64_t)(kBase + r) * VALUE_DIM + valueChannel] = s[r];
        }
    }

    __device__ __forceinline__ half2 Qwen4GdnRoundedPair(const half *input) {
        return *reinterpret_cast<const half2 *>(input);
    }
    __device__ __forceinline__ half2 Qwen4GdnRoundedPair(const float *input) {
        const float2 raw = *reinterpret_cast<const float2 *>(input);
        return __halves2half2(__float2half_rz(raw.x), __float2half_rz(raw.y));
    }

    // The verifier starts from FP32, chunk prefill from FP16. Both use the
    // reduction order and intermediate half rounding of the separate operations.
    template <typename T>
    __device__ __forceinline__ void Qwen4GdnNormGate(
            const T *input, const float *weight, const half *gate, half *output, float eps) {
        constexpr int CHANNELS = 128;
        const int lane = threadIdx.x & 31;
        const half2 rounded0 = Qwen4GdnRoundedPair(input + lane * 2);
        const half2 rounded1 = Qwen4GdnRoundedPair(input + (lane + 32) * 2);
        const float2 value0 = __half22float2(rounded0);
        const float2 value1 = __half22float2(rounded1);
        float sum0 = value0.x * value0.x + value0.y * value0.y;
        float sum1 = value1.x * value1.x + value1.y * value1.y;
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            sum0 += __shfl_down_sync(0xffffffffu, sum0, offset);
            sum1 += __shfl_down_sync(0xffffffffu, sum1, offset);
        }
        float scale = 0.0f;
        if (lane == 0) {
            scale = rsqrtf((sum0 + sum1) / CHANNELS + eps);
        }
        scale = __shfl_sync(0xffffffffu, scale, 0);

        const half2 gate0 = reinterpret_cast<const half2 *>(gate)[lane];
        const half2 gate1 =
            reinterpret_cast<const half2 *>(gate)[lane + 32];
        half2 *output2 = reinterpret_cast<half2 *>(output);
        const float2 values[2] = {value0, value1};
        const half2 gates[2] = {gate0, gate1};
#pragma unroll
        for (int part = 0; part < 2; part++) {
            const int index = lane + part * 32;
            const half rms0 = __float2half_rn(
                values[part].x * scale * __ldg(weight + index * 2));
            const half rms1 = __float2half_rn(
                values[part].y * scale * __ldg(weight + index * 2 + 1));
            const half gateInput0 = __low2half(gates[part]);
            const half gateInput1 = __high2half(gates[part]);
#ifdef CUDA_NO_TENSOR_CORE
            const half sigmoid0 = __float2half_rn(
                1.0f / (1.0f + expf(-__half2float(gateInput0))));
            const half sigmoid1 = __float2half_rn(
                1.0f / (1.0f + expf(-__half2float(gateInput1))));
            const half result0 = __float2half_rn(
                __half2float(sigmoid0) * __half2float(rms0));
            const half result1 = __float2half_rn(
                __half2float(sigmoid1) * __half2float(rms1));
#else
            const half one = __float2half_rn(1.0f);
            const half sigmoid0 = __hdiv(
                one, __hadd(one, hexp(-gateInput0)));
            const half sigmoid1 = __hdiv(
                one, __hadd(one, hexp(-gateInput1)));
            const half result0 = __hmul(rms0, sigmoid0);
            const half result1 = __hmul(rms1, sigmoid1);
#endif
            output2[index] = __halves2half2(result0, result1);
        }
    }

    // Aligned FP16 decode and the standalone multi-warp epilogue must
    // reduce the same pairs and round only after the sigmoid product.
    template <typename OutT>
    __device__ __forceinline__ void Qwen4GdnAlignedGate(
            float4 f, const float *weight, const OutT *gateRow, OutT *outRow, float eps) {
        const int lane = threadIdx.x & 31;
        float2 v0, v1;
        if constexpr (std::is_same<OutT, __nv_bfloat16>::value) {
            v0 = __bfloat1622float2(__floats2bfloat162_rn(f.x, f.y));
            v1 = __bfloat1622float2(__floats2bfloat162_rn(f.z, f.w));
        } else {
            v0 = __half22float2(__floats2half2_rn(f.x, f.y));
            v1 = __half22float2(__floats2half2_rn(f.z, f.w));
        }
        float sum = v0.x * v0.x + v0.y * v0.y + v1.x * v1.x + v1.y * v1.y;
#pragma unroll
        for (int s = 16; s > 0; s >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, s);
        const float scale = rsqrtf(sum * (1.0f / 128.0f) + eps);

        const float4 w = __ldg(reinterpret_cast<const float4 *>(weight) + lane);
        const uint2 graw = *reinterpret_cast<const uint2 *>(gateRow + lane * 4);
        float2 g0, g1;
        if constexpr (std::is_same<OutT, __nv_bfloat16>::value) {
            g0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&graw.x));
            g1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&graw.y));
        } else {
            g0 = __half22float2(*reinterpret_cast<const half2 *>(&graw.x));
            g1 = __half22float2(*reinterpret_cast<const half2 *>(&graw.y));
        }
        const float sig0 = 1.0f / (1.0f + __expf(-g0.x));
        const float sig1 = 1.0f / (1.0f + __expf(-g0.y));
        const float sig2 = 1.0f / (1.0f + __expf(-g1.x));
        const float sig3 = 1.0f / (1.0f + __expf(-g1.y));
        if constexpr (std::is_same<OutT, __nv_bfloat16>::value) {
            const __nv_bfloat162 o0 = __floats2bfloat162_rn(v0.x * scale * w.x * sig0, v0.y * scale * w.y * sig1);
            const __nv_bfloat162 o1 = __floats2bfloat162_rn(v1.x * scale * w.z * sig2, v1.y * scale * w.w * sig3);
            *reinterpret_cast<uint2 *>(outRow + lane * 4) = make_uint2(
                *reinterpret_cast<const uint32_t *>(&o0), *reinterpret_cast<const uint32_t *>(&o1));
        } else {
            const half2 o0 = __floats2half2_rn(v0.x * scale * w.x * sig0, v0.y * scale * w.y * sig1);
            const half2 o1 = __floats2half2_rn(v1.x * scale * w.z * sig2, v1.y * scale * w.w * sig3);
            *reinterpret_cast<uint2 *>(outRow + lane * 4) = make_uint2(
                *reinterpret_cast<const uint32_t *>(&o0), *reinterpret_cast<const uint32_t *>(&o1));
        }
    }

    __device__ __forceinline__ void Qwen4GdnOutputGateExactDevice(
            const float *input, const float *weight, const half *gate, half *output, float eps) {
#if __CUDA_ARCH__ >= 800
        if (!((uintptr_t)weight & 15) && !(((uintptr_t)gate | (uintptr_t)output) & 7)) {
            const float *p = input + (threadIdx.x & 31) * 4;
            Qwen4GdnAlignedGate(make_float4(p[0], p[1], p[2], p[3]), weight, gate, output, eps);
            return;
        }
#endif
        Qwen4GdnNormGate(input, weight, gate, output, eps);
    }

    __device__ __forceinline__ void Qwen4GdnOutputGateExactDevice(
            const float *input, const float *weight, const __nv_bfloat16 *gate, __nv_bfloat16 *output, float eps) {
        constexpr int CHANNELS = 128;
        const int lane = threadIdx.x & 31;
        const __nv_bfloat162 r0 = __floats2bfloat162_rn(input[lane * 2], input[lane * 2 + 1]);
        const __nv_bfloat162 r1 = __floats2bfloat162_rn(input[(lane + 32) * 2], input[(lane + 32) * 2 + 1]);
        const float2 v0 = __bfloat1622float2(r0);
        const float2 v1 = __bfloat1622float2(r1);
        float sum0 = v0.x * v0.x + v0.y * v0.y;
        float sum1 = v1.x * v1.x + v1.y * v1.y;
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            sum0 += __shfl_down_sync(0xffffffffu, sum0, offset);
            sum1 += __shfl_down_sync(0xffffffffu, sum1, offset);
        }
        float scale = 0.0f;
        if (lane == 0) scale = rsqrtf((sum0 + sum1) / CHANNELS + eps);
        scale = __shfl_sync(0xffffffffu, scale, 0);
        const __nv_bfloat162 g0 = reinterpret_cast<const __nv_bfloat162 *>(gate)[lane];
        const __nv_bfloat162 g1 = reinterpret_cast<const __nv_bfloat162 *>(gate)[lane + 32];
        __nv_bfloat162 *out2 = reinterpret_cast<__nv_bfloat162 *>(output);
        const float2 vals[2] = {v0, v1};
        const float2 gs[2] = {__bfloat1622float2(g0), __bfloat1622float2(g1)};
#pragma unroll
        for (int part = 0; part < 2; ++part) {
            const int idx = lane + part * 32;
            const float rms0 = __bfloat162float(__float2bfloat16_rn(vals[part].x * scale * __ldg(weight + idx * 2)));
            const float rms1 = __bfloat162float(__float2bfloat16_rn(vals[part].y * scale * __ldg(weight + idx * 2 + 1)));
            const float sig0 = 1.0f / (1.0f + __expf(-gs[part].x));
            const float sig1 = 1.0f / (1.0f + __expf(-gs[part].y));
            out2[idx] = __floats2bfloat162_rn(rms0 * sig0, rms1 * sig1);
        }
    }

    __global__ void Qwen4GdnChunkOutputGate(const half *core, const half *gate, const float *weight,
            half *output, int sequence, int padded, int heads, int totalRows, float eps) {
        const int row = blockIdx.x * 4 + threadIdx.x / 32;
        if (row >= totalRows) return;
        const int head = row % heads, token = (row / heads) % sequence;
        const size_t source = (size_t(row / heads / sequence) * heads + head) * padded + token;
        const size_t dest = size_t(row) * 128;
        Qwen4GdnNormGate(core + source * 128, weight, gate + dest, output + dest, eps);
    }

    template <bool PDL = false>
    __global__ __launch_bounds__(32) void Qwen4GdnOutputGateExactKernel(
            const float *input, const float *weight, const half *gate,
            half *output, float eps) {
        const uint64_t offset = (uint64_t)blockIdx.x * 128;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
        if constexpr (PDL) cudaGridDependencySynchronize();
#endif
        Qwen4GdnOutputGateExactDevice(input + offset, weight, gate + offset,
                                    output + offset, eps);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
        if constexpr (PDL) cudaTriggerProgrammaticLaunchCompletion();
#endif
    }

    template <bool Tiled = false, bool PDL = false, typename OutT = half>
    __global__ __launch_bounds__(128) void Qwen4GdnOutputGateExact4WKernel(
            const float * __restrict__ input, const float * __restrict__ weight,
            const OutT * __restrict__ gate, OutT * __restrict__ output,
            int totalRows, float eps, int keyHeads, int valueHeads) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
        if constexpr (PDL) cudaGridDependencySynchronize();
#endif
        const int row = blockIdx.x * 4 + (threadIdx.x >> 5);
        if (row >= totalRows) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
            if constexpr (PDL) cudaTriggerProgrammaticLaunchCompletion();
#endif
            return;
        }
        const int lane = threadIdx.x & 31;
        const uint64_t offset = (uint64_t)row * 128;
        const float *inRow = input + offset;
        const OutT *gateRow = gate + offset;
        int destRow = row;
        if constexpr (Tiled) {
            const int tok = row / valueHeads;
            const int vh = row - tok * valueHeads;
            const int perKey = valueHeads / keyHeads;
            const int kh = vh / perKey;
            const int pk = vh - kh * perKey;
            destRow = tok * valueHeads + pk * keyHeads + kh;
        }
        OutT *outRow = output + (uint64_t)destRow * 128;

        const float4 f = *reinterpret_cast<const float4 *>(inRow + lane * 4);
        Qwen4GdnAlignedGate(f, weight, gateRow, outRow, eps);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
        if constexpr (PDL) cudaTriggerProgrammaticLaunchCompletion();
#endif
    }

    __global__ void Qwen4LinearReplayRestoreKernel(
            const Qwen4LinearReplayPointers *layers,
            uint64_t totalVectors, int vectorsPerLayer,
            int convVectors) {
        for (uint64_t item =
                 (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
             item < totalVectors;
             item += (uint64_t)blockDim.x * gridDim.x) {
            const int layer = item / vectorsPerLayer;
            const int local = item - (uint64_t)layer * vectorsPerLayer;
            const Qwen4LinearReplayPointers &pointers = layers[layer];
            if (local < convVectors) {
                ((float4*)pointers.convState)[local] =
                    ((const float4*)pointers.convCheckpoint)[local];
            } else {
                const int recurrentLocal = local - convVectors;
                ((float4*)pointers.recurrentState)[recurrentLocal] =
                    ((const float4*)pointers.recurrentCheckpoint)[
                        recurrentLocal];
            }
        }
    }

    template <typename T>
    __global__ void Qwen4LinearReplayConvOutputKernel(
            const Qwen4LinearReplayPointers *layers,
            uint64_t total, int sequence, int channels,
            int kernel, bool silu) {
        for (uint64_t item =
                 (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
             item < total;
             item += (uint64_t)blockDim.x * gridDim.x) {
            const uint64_t layerStride =
                (uint64_t)sequence * channels;
            const int layer = item / layerStride;
            const uint64_t local = item - (uint64_t)layer * layerStride;
            const int token = local / channels;
            const int channel = local - (uint64_t)token * channels;
            const Qwen4LinearReplayPointers &pointers = layers[layer];
            const T *input = (const T*)pointers.convInput;
            const float *weightRow = pointers.convWeight +
                (uint64_t)channel * kernel;
            const float *stateRow = pointers.convState +
                (uint64_t)channel * kernel;
            float value = 0.0f;
            for (int tap = 0; tap < kernel; tap++) {
                const int sourceToken = token - kernel + 1 + tap;
                const float sample = sourceToken >= 0
                    ? Qwen4CudaToFloat(input[
                          (uint64_t)sourceToken * channels + channel])
                    : stateRow[kernel + sourceToken];
                value += sample * weightRow[tap];
            }
            if (silu) {
                value = value / (1.0 + expf(-value));
            }
            pointers.convolved[local] = value;
        }
    }

    template <typename T>
    __global__ void Qwen4LinearReplayConvStateKernel(
            const Qwen4LinearReplayPointers *layers,
            int total, int sequence, int channels, int kernel) {
        const int item = blockIdx.x * blockDim.x + threadIdx.x;
        if (item >= total) {
            return;
        }
        const int layer = item / channels;
        const int channel = item - layer * channels;
        const Qwen4LinearReplayPointers &pointers = layers[layer];
        const T *input = (const T*)pointers.convInput;
        float *stateRow = pointers.convState +
            (uint64_t)channel * kernel;
        if (sequence >= kernel) {
            for (int slot = 0; slot < kernel; slot++) {
                stateRow[slot] = Qwen4CudaToFloat(input[
                    ((uint64_t)sequence - kernel + slot) * channels +
                        channel]);
            }
        } else {
            for (int slot = 0; slot < kernel - sequence; slot++) {
                stateRow[slot] = stateRow[slot + sequence];
            }
            for (int token = 0; token < sequence; token++) {
                stateRow[kernel - sequence + token] =
                    Qwen4CudaToFloat(input[
                        (uint64_t)token * channels + channel]);
            }
        }
    }

    template <typename T>
    __global__ __launch_bounds__(128)
    void Qwen4LinearReplayGatedDeltaStateKernel(
            const Qwen4LinearReplayPointers *layers,
            int valueHeads, int keyHeads, int sequence,
            float recurrentEps, float inverseHead) {
        constexpr int KEY_DIM = 128;
        constexpr int VALUE_DIM = 128;
        const int item = blockIdx.x;
        const int layer = item / valueHeads;
        const int valueHead = item - layer * valueHeads;
        const int repeat = valueHeads / keyHeads;
        const int keyHead = valueHead / repeat;
        const int qkvChannels =
            (2 * keyHeads + valueHeads) * KEY_DIM;
        const Qwen4LinearReplayPointers &pointers = layers[layer];
        const float *qkv = pointers.convolved;
        const T *alpha = (const T*)pointers.alpha;
        const T *beta = (const T*)pointers.beta;
        float *headState = pointers.recurrentState +
            (uint64_t)valueHead * KEY_DIM * VALUE_DIM;
        float *output = pointers.coreOutput;

        __shared__ float queryNorm[KEY_DIM];
        __shared__ float keyNorm[KEY_DIM];
        __shared__ float normScales[2];
        __shared__ float gateValues[2];
        const int tid = threadIdx.x;

        for (int token = 0; token < sequence; token++) {
            const uint64_t qkvBase = (uint64_t)token * qkvChannels;
            const float *queryRaw = qkv + qkvBase +
                keyHead * KEY_DIM;
            const float *keyRaw = qkv + qkvBase +
                (keyHeads + keyHead) * KEY_DIM;
            const float *value = qkv + qkvBase +
                (2 * keyHeads + valueHead) * KEY_DIM;
            if (tid < 32) {
                const float4 queryValue = ((const float4*)queryRaw)[tid];
                const float4 keyValue = ((const float4*)keyRaw)[tid];
                float querySquares = queryValue.x * queryValue.x +
                                     queryValue.y * queryValue.y +
                                     queryValue.z * queryValue.z +
                                     queryValue.w * queryValue.w;
                float keySquares = keyValue.x * keyValue.x +
                                   keyValue.y * keyValue.y +
                                   keyValue.z * keyValue.z +
                                   keyValue.w * keyValue.w;
#pragma unroll
                for (int offset = 16; offset > 0; offset >>= 1) {
                    querySquares += __shfl_down_sync(
                        0xffffffffu, querySquares, offset);
                    keySquares += __shfl_down_sync(
                        0xffffffffu, keySquares, offset);
                }
                if (tid == 0) {
                    normScales[0] = rsqrtf(
                        querySquares / KEY_DIM + recurrentEps);
                    normScales[1] = rsqrtf(
                        keySquares / KEY_DIM + recurrentEps);
                }
            }
            if (tid == 0) {
                const uint64_t gateIndex =
                    (uint64_t)token * valueHeads + valueHead;
                const float alphaValue =
                    Qwen4CudaToFloat(alpha[gateIndex]);
                const float biasedAlpha =
                    alphaValue + pointers.dtBias[valueHead];
                const float softplus = biasedAlpha > 20.0f
                    ? biasedAlpha : log1p(expf(biasedAlpha));
                const float betaValue =
                    Qwen4CudaToFloat(beta[gateIndex]);
                gateValues[0] = 1.0 / (1.0 + expf(-betaValue));
                gateValues[1] = expf(
                    -expf((double)pointers.aLog[valueHead]) * softplus);
            }
            __syncthreads();

            queryNorm[tid] =
                queryRaw[tid] * normScales[0] * inverseHead;
            keyNorm[tid] =
                keyRaw[tid] * normScales[1] * inverseHead;
            __syncthreads();
            queryNorm[tid] *= inverseHead;
            __syncthreads();

            float memory = 0.0f;
#pragma unroll
            for (int keyChannel = 0;
                 keyChannel < KEY_DIM; keyChannel++) {
                const uint64_t stateIndex =
                    (uint64_t)keyChannel * VALUE_DIM + tid;
                const float scaled =
                    headState[stateIndex] * gateValues[1];
                memory += scaled * keyNorm[keyChannel];
            }
            const float delta =
                (value[tid] - memory) * gateValues[0];
            float core = 0.0f;
#pragma unroll
            for (int keyChannel = 0;
                 keyChannel < KEY_DIM; keyChannel++) {
                const uint64_t stateIndex =
                    (uint64_t)keyChannel * VALUE_DIM + tid;
                const float scaled =
                    headState[stateIndex] * gateValues[1];
                const float updated = scaled +
                    keyNorm[keyChannel] * delta;
                headState[stateIndex] = updated;
                core += updated * queryNorm[keyChannel];
            }
            output[((uint64_t)token * valueHeads + valueHead) *
                       VALUE_DIM + tid] = core;
            __syncthreads();
        }
    }

    struct Qwen4IndexPages {
        const int *table = nullptr;
        int rowsPerPage = 0;

        __device__ __forceinline__ int Row(int logical) const {
            return table ? table[logical / rowsPerPage] * rowsPerPage + logical % rowsPerPage : logical;
        }
    };

    static bool Qwen4HasIndexPages(const fastllm::Data &index) {
        return index.isFake && !index.isPagedKVCache && index.pagedKVCacheData && index.pagedKVCacheData->auxiliaryPages;
    }

    static Qwen4IndexPages Qwen4IndexMapping(const fastllm::Data &index) {
        if (!Qwen4HasIndexPages(index)) return {};
        return {(const int*)index.cudaData, index.pageLen};
    }

    static float *Qwen4IndexPayload(const fastllm::Data &index) {
        return static_cast<float*>(Qwen4HasIndexPages(index)
            ? index.pagedKVCacheData->auxiliaryPages->cudaData : index.cudaData);
    }

    template <typename T>
    __global__ void Qwen4QSAScoreKernel(
            const T *query, const float *compressedKeys, Qwen4IndexPages pages, float *scores,
            int rows, int blocks, int heads, int headDim,
            float inverseSqrt, int queryStart, int compressRatio,
            const int32_t *decodeMeta) {
        const int lane = threadIdx.x & 31;
        const int warpInBlock = threadIdx.x >> 5;
        const int warpsPerBlock = blockDim.x >> 5;
        const uint64_t total = (uint64_t)rows * blocks;
        const int dynamicQueryStart =
            queryStart == -2 && decodeMeta != nullptr
                ? decodeMeta[0] : queryStart;
        const int actualBlocks = decodeMeta == nullptr
            ? blocks : (decodeMeta[0] + 1) / compressRatio;
        for (uint64_t item =
                 (uint64_t)blockIdx.x * warpsPerBlock + warpInBlock;
             item < total;
             item += (uint64_t)warpsPerBlock * gridDim.x) {
            const int row = item / blocks;
            const int block = item - (uint64_t)row * blocks;
            const int rowBlocks = dynamicQueryStart >= 0
                ? (dynamicQueryStart + row + 1) / compressRatio
                : actualBlocks;
            if (block >= rowBlocks) {
                continue;
            }
            const float *blockKey = compressedKeys +
                                    (uint64_t)pages.Row(block) * headDim;
            float dot = 0.0f;
            if (lane < heads) {
                const T *headQuery = query +
                    ((uint64_t)row * heads + lane) * headDim;
                // One lane owns one indexer head and retains the reference's
                // serial column accumulation order. The warp only parallelizes
                // independent heads, so score values and TopK ties stay stable.
                for (int column = 0; column < headDim; column++) {
                    dot += Qwen4CudaToFloat(headQuery[column]) *
                           blockKey[column];
                }
            }
            float score = 0.0f;
            for (int head = 0; head < heads; head++) {
                score += fmaxf(__shfl_sync(0xffffffffu, dot, head), 0.0f);
            }
            if (lane == 0) {
                scores[item] = score * inverseSqrt;
            }
        }
    }

    template <typename T>
    __global__ void Qwen4QSAScoreSerialKernel(
            const T *query, const float *compressedKeys, Qwen4IndexPages pages, float *scores,
            int rows, int blocks, int heads, int headDim,
            float inverseSqrt, int queryStart, int compressRatio,
            const int32_t *decodeMeta) {
        const uint64_t total = (uint64_t)rows * blocks;
        const int dynamicQueryStart =
            queryStart == -2 && decodeMeta != nullptr
                ? decodeMeta[0] : queryStart;
        const int actualBlocks = decodeMeta == nullptr
            ? blocks : (decodeMeta[0] + 1) / compressRatio;
        for (uint64_t item = (uint64_t)blockIdx.x * blockDim.x +
                             threadIdx.x;
             item < total; item += (uint64_t)blockDim.x * gridDim.x) {
            const int row = item / blocks;
            const int block = item - (uint64_t)row * blocks;
            const int rowBlocks = dynamicQueryStart >= 0
                ? (dynamicQueryStart + row + 1) / compressRatio
                : actualBlocks;
            if (block >= rowBlocks) {
                continue;
            }
            const float *blockKey = compressedKeys +
                                    (uint64_t)pages.Row(block) * headDim;
            float score = 0.0f;
            for (int head = 0; head < heads; head++) {
                const T *headQuery = query +
                    ((uint64_t)row * heads + head) * headDim;
                float dot = 0.0f;
                // Match the reference and warp kernel's per-head serial
                // accumulation order exactly. A thread owns the independent
                // score item, avoiding a mostly idle warp when heads is four.
                for (int column = 0; column < headDim; column++) {
                    dot += Qwen4CudaToFloat(headQuery[column]) *
                           blockKey[column];
                }
                score += fmaxf(dot, 0.0f);
            }
            scores[item] = score * inverseSqrt;
        }
    }

    template <typename T>
    __global__ void Qwen4QSAScoreFourHeadKernel(
            const T *query, const float *compressedKeys, Qwen4IndexPages pages, float *scores,
            int rows, int blocks, int heads, int headDim,
            float inverseSqrt, int queryStart, int compressRatio,
            const int32_t *decodeMeta) {
        constexpr int lanesPerItem = 4;
        const int lane = threadIdx.x & (lanesPerItem - 1);
        const int itemInBlock = threadIdx.x / lanesPerItem;
        const int itemsPerBlock = blockDim.x / lanesPerItem;
        const uint64_t total = (uint64_t)rows * blocks;
        const int dynamicQueryStart =
            queryStart == -2 && decodeMeta != nullptr
                ? decodeMeta[0] : queryStart;
        const int actualBlocks = decodeMeta == nullptr
            ? blocks : (decodeMeta[0] + 1) / compressRatio;
        for (uint64_t item =
                 (uint64_t)blockIdx.x * itemsPerBlock + itemInBlock;
             item < total;
             item += (uint64_t)itemsPerBlock * gridDim.x) {
            const int row = item / blocks;
            const int block = item - (uint64_t)row * blocks;
            const int rowBlocks = dynamicQueryStart >= 0
                ? (dynamicQueryStart + row + 1) / compressRatio
                : actualBlocks;
            if (block >= rowBlocks) {
                continue;
            }
            const float *blockKey = compressedKeys +
                                    (uint64_t)pages.Row(block) * headDim;
            float dot = 0.0f;
            if (lane < heads) {
                const T *headQuery = query +
                    ((uint64_t)row * heads + lane) * headDim;
                if (headDim == 128) {
#pragma unroll
                    for (int column = 0; column < 128; column++) {
                        dot += Qwen4CudaToFloat(headQuery[column]) *
                               blockKey[column];
                    }
                } else {
                    for (int column = 0; column < headDim; column++) {
                        dot += Qwen4CudaToFloat(headQuery[column]) *
                               blockKey[column];
                    }
                }
            }
            float score = 0.0f;
            for (int head = 0; head < heads; head++) {
                score += fmaxf(__shfl_sync(
                    0xffffffffu, dot, head, lanesPerItem), 0.0f);
            }
            if (lane == 0) {
                scores[item] = score * inverseSqrt;
            }
        }
    }

    // Coalesced key loads for one decode query. Shared-memory transposition
    // retains the original serial FP32 dot order and ordered head reduction,
    // including exact score ties, while avoiding strided global loads.
    template <typename T>
    __global__ void Qwen4QSAScoreDecodeKernel(
            const T *query, const float *compressedKeys, Qwen4IndexPages pages, float *scores,
            int blocks, float inverseSqrt, int queryStart, int compressRatio,
            const int32_t *decodeMeta) {
        constexpr int tileKeys = 32, heads = 4, dim = 128;
        __shared__ float keys[dim][tileKeys + 1];
        __shared__ float queries[dim][heads + 1];
        const int position = queryStart == -2 && decodeMeta ? decodeMeta[0] : queryStart;
        const int actual = position >= 0 ? (position + 1) / compressRatio :
            (decodeMeta ? (decodeMeta[0] + 1) / compressRatio : blocks);
        const int valid = min(blocks, actual);
        const int firstKey = blockIdx.x * tileKeys;
        if (firstKey >= valid) return;
        #pragma unroll
        for (int i = threadIdx.x; i < tileKeys * dim; i += tileKeys * heads) {
            const int key = i / dim, column = i % dim;
            keys[column][key] = firstKey + key < valid
                ? compressedKeys[(uint64_t)pages.Row(firstKey + key) * dim + column] : 0.0f;
        }
        #pragma unroll
        for (int i = threadIdx.x; i < heads * dim; i += tileKeys * heads)
            queries[i % dim][i / dim] = Qwen4CudaToFloat(query[i]);
        __syncthreads();
        const int head = threadIdx.x % heads;
        const int key = threadIdx.x / heads;
        float dot = 0.0f;
#pragma unroll
        for (int column = 0; column < dim; ++column)
            dot += queries[column][head] * keys[column][key];
        float score = 0.0f;
#pragma unroll
        for (int h = 0; h < heads; ++h)
            score += fmaxf(__shfl_sync(0xffffffffu, dot, h, heads), 0.0f);
        if (head == 0 && firstKey + key < valid)
            scores[firstKey + key] = score * inverseSqrt;
    }

    // Reuse keys across queries while preserving the FP32 FMA and head order.
    template <typename T, bool PackedLoads = false>
    __global__ void Qwen4QSAScorePrefillKernel(
            const T *query, const float *compressedKeys, Qwen4IndexPages pages, float *scores,
            int rows, int blocks, int queryStart, int compressRatio) {
        static_assert(!PackedLoads || std::is_same_v<T, half>);
        constexpr int rowsPerThread = PackedLoads ? 4 : 2, keysPerThread = 4;
        constexpr int tileRows = 4 * rowsPerThread, tileKeys = 128, heads = 4, dim = 128, depth = 16;
        __shared__ float keys[depth][tileKeys + 1];
        __shared__ float queries[depth][tileRows * heads + 1];
        const int firstRow = blockIdx.y * tileRows, firstKey = blockIdx.x * tileKeys;
        if (queryStart >= 0 && firstKey >= (queryStart + min(rows, firstRow + tileRows)) / compressRatio)
            return;
        const int keyLane = threadIdx.x % 32;
        const int rowLane = threadIdx.x / 32 * rowsPerThread;
        float dots[rowsPerThread * heads][keysPerThread] = {};
        for (int d = 0; d < dim; d += depth) {
            if constexpr (PackedLoads) {
                // SM75: resolve one physical row per float4 and reuse this key tile for 16 queries.
                for (int i = threadIdx.x; i < tileKeys * depth / 4; i += blockDim.x) {
                    const int key = i / (depth / 4), c = (i % (depth / 4)) * 4;
                    const float4 v = firstKey + key < blocks
                        ? Qwen4LoadBlock4(compressedKeys + uint64_t(pages.Row(firstKey + key)) * dim + d, c / 4)
                        : make_float4(0.f, 0.f, 0.f, 0.f);
                    keys[c][key] = v.x;
                    keys[c + 1][key] = v.y;
                    keys[c + 2][key] = v.z;
                    keys[c + 3][key] = v.w;
                }
                for (int i = threadIdx.x; i < tileRows * heads * depth / 4; i += blockDim.x) {
                    const int q = i / (depth / 4), c = (i % (depth / 4)) * 4;
                    const float4 v = firstRow + q / heads < rows
                        ? Qwen4LoadBlock4(query + (uint64_t(firstRow) * heads + q) * dim + d, c / 4)
                        : make_float4(0.f, 0.f, 0.f, 0.f);
                    queries[c][q] = v.x;
                    queries[c + 1][q] = v.y;
                    queries[c + 2][q] = v.z;
                    queries[c + 3][q] = v.w;
                }
            } else {
                for (int i = threadIdx.x; i < tileKeys * depth; i += blockDim.x) {
                    const int key = i / depth, c = i % depth;
                    keys[c][key] = firstKey + key < blocks
                        ? compressedKeys[uint64_t(pages.Row(firstKey + key)) * dim + d + c] : 0.f;
                }
                for (int i = threadIdx.x; i < tileRows * heads * depth; i += blockDim.x) {
                    const int q = i / depth, c = i % depth;
                    queries[c][q] = firstRow + q / heads < rows
                        ? Qwen4CudaToFloat(query[(uint64_t(firstRow) * heads + q) * dim + d + c]) : 0.f;
                }
            }
            __syncthreads();
#pragma unroll
            for (int c = 0; c < depth; ++c) {
                float k[keysPerThread];
#pragma unroll
                for (int t = 0; t < keysPerThread; ++t) k[t] = keys[c][keyLane + t * 32];
#pragma unroll
                for (int q = 0; q < rowsPerThread * heads; ++q) {
                    const float v = queries[c][rowLane * heads + q];
#pragma unroll
                    for (int t = 0; t < keysPerThread; ++t)
                        dots[q][t] = __fmaf_rn(v, k[t], dots[q][t]);
                }
            }
            __syncthreads();
        }
#pragma unroll
        for (int r = 0; r < rowsPerThread; ++r) {
            const int row = firstRow + rowLane + r;
            const int valid = queryStart < 0 ? blocks : min(blocks, (queryStart + row + 1) / compressRatio);
#pragma unroll
            for (int t = 0; t < keysPerThread; ++t) {
                const int key = firstKey + keyLane + t * 32;
                if (row < rows && key < valid) {
                    float score = 0.f;
#pragma unroll
                    for (int h = 0; h < heads; ++h) score += fmaxf(dots[r * heads + h][t], 0.f);
                    scores[uint64_t(row) * blocks + key] = score * (1.f / sqrtf(float(dim)));
                }
            }
        }
    }

    // SM70 WMMA FP16 QSA score prefill: 16 queries (64 head-rows) x 64 keys, 4 warps.
    // Uses SM70 WMMA FP32 accumulator layout where even/odd lane pairs hold all 4 heads of the same query.
    __global__ __launch_bounds__(128, 4) void Qwen4QSAScorePrefillSm70Kernel(
            const half * __restrict__ query, const float * __restrict__ compressedKeys,
            Qwen4IndexPages pages, float * __restrict__ scores,
            int rows, int blocks, int queryStart, int compressRatio) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        using namespace nvcuda;
        constexpr int BQ = 16;
        constexpr int BK = 64;
        constexpr int HEADS = 4;
        constexpr int DIM = 128;
        constexpr int KD = 32;
        constexpr int STR = KD + 8;

        const int firstRow = blockIdx.y * BQ;
        const int firstKey = blockIdx.x * BK;
        if (queryStart >= 0 && firstKey >= (queryStart + min(rows, firstRow + BQ)) / compressRatio)
            return;

        __shared__ __align__(32) half shQ[BQ * HEADS][STR];
        __shared__ __align__(32) half shK[BK][STR];
        __shared__ int shPageRow[BK];

        const int tid = threadIdx.x;
        const int warp = tid >> 5;
        const int lane = tid & 31;

        if (tid < BK) {
            const int gkey = firstKey + tid;
            shPageRow[tid] = gkey < blocks ? pages.Row(gkey) : -1;
        }
        __syncthreads();

        wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) wmma::fill_fragment(acc[j], 0.0f);

        const int qRow0 = tid >> 2;
        const int qCol = (tid & 3) << 3;
        const int kRow0 = tid >> 3;
        const int kCol = (tid & 7) << 2;

        for (int d = 0; d < DIM; d += KD) {
#pragma unroll
            for (int s = 0; s < 2; ++s) {
                const int qr = qRow0 + s * 32;
                const int grow = firstRow + (qr >> 2);
                if (grow < rows) {
                    *reinterpret_cast<uint4 *>(&shQ[qr][qCol]) =
                        *reinterpret_cast<const uint4 *>(query + (uint64_t(firstRow) * HEADS + qr) * DIM + d + qCol);
                } else {
                    *reinterpret_cast<uint4 *>(&shQ[qr][qCol]) = make_uint4(0, 0, 0, 0);
                }
            }
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int kr = kRow0 + s * 16;
                const int prow = shPageRow[kr];
                if (prow >= 0) {
                    const float4 fv = *reinterpret_cast<const float4 *>(compressedKeys + uint64_t(prow) * DIM + d + kCol);
                    half2 h0 = __floats2half2_rn(fv.x, fv.y);
                    half2 h1 = __floats2half2_rn(fv.z, fv.w);
                    *reinterpret_cast<uint2 *>(&shK[kr][kCol]) = make_uint2(
                        *reinterpret_cast<uint32_t *>(&h0), *reinterpret_cast<uint32_t *>(&h1));
                } else {
                    *reinterpret_cast<uint2 *>(&shK[kr][kCol]) = make_uint2(0, 0);
                }
            }
            __syncthreads();

#pragma unroll
            for (int kk = 0; kk < KD; kk += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> qa;
                wmma::load_matrix_sync(qa, &shQ[warp * 16][kk], STR);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> kb;
                    wmma::load_matrix_sync(kb, &shK[j * 16][kk], STR);
                    wmma::mma_sync(acc[j], qa, kb, acc[j]);
                }
            }
            __syncthreads();
        }

        const int lr0 = (lane & 1) + ((lane & 4) << 1) + ((lane & 16) >> 2);
        const int lc0 = (lane & 2) + (lane & 8);
        const int qLocal = (warp << 2) + (lr0 >> 2);
        const int grow = firstRow + qLocal;
        if (grow >= rows) return;
        const int valid = queryStart < 0 ? blocks : min(blocks, (queryStart + grow + 1) / compressRatio);
        constexpr float invSqrtDim = 0.08838834764831845f;

#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float s0 = fmaxf(acc[j].x[0], 0.f) + fmaxf(acc[j].x[2], 0.f);
            float s1 = fmaxf(acc[j].x[1], 0.f) + fmaxf(acc[j].x[3], 0.f);
            float s4 = fmaxf(acc[j].x[4], 0.f) + fmaxf(acc[j].x[6], 0.f);
            float s5 = fmaxf(acc[j].x[5], 0.f) + fmaxf(acc[j].x[7], 0.f);
            s0 += __shfl_xor_sync(0xffffffffu, s0, 1);
            s1 += __shfl_xor_sync(0xffffffffu, s1, 1);
            s4 += __shfl_xor_sync(0xffffffffu, s4, 1);
            s5 += __shfl_xor_sync(0xffffffffu, s5, 1);
            if ((lane & 1) == 0) {
                const int baseKey = firstKey + j * 16 + lc0;
                float *out = scores + uint64_t(grow) * blocks;
                if (baseKey + 0 < valid) out[baseKey + 0] = s0 * invSqrtDim;
                if (baseKey + 1 < valid) out[baseKey + 1] = s1 * invSqrtDim;
                if (baseKey + 4 < valid) out[baseKey + 4] = s4 * invSqrtDim;
                if (baseKey + 5 < valid) out[baseKey + 5] = s5 * invSqrtDim;
            }
        }
#endif
    }

    // SM80+ Tensor-Core FP16->FP32 QSA score prefill: 32 queries (128 head-rows) x 64 keys, 8 warps.
    // Uses mma.sync.m16n8k16.f32.f16.f16.f32 with register-only 2-shuffle 4-head ReLU reduction.
    template <typename T>
    __global__ __launch_bounds__(256, 4) void Qwen4QSAScorePrefillSm80Kernel(
            const T * __restrict__ query, const float * __restrict__ compressedKeys,
            Qwen4IndexPages pages, float * __restrict__ scores,
            int rows, int blocks, int queryStart, int compressRatio) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        constexpr int BQ = 32;
        constexpr int BK = 64;
        constexpr int HEADS = 4;
        constexpr int DIM = 128;
        constexpr int KD = 32;
        constexpr int STR = KD + 8;

        const int firstRow = blockIdx.y * BQ;
        const int firstKey = blockIdx.x * BK;
        if (queryStart >= 0 && firstKey >= (queryStart + min(rows, firstRow + BQ)) / compressRatio)
            return;

        __shared__ __align__(16) half shQ[BQ * HEADS][STR];
        __shared__ __align__(16) half shK[BK][STR];
        __shared__ int shPageRow[BK];

        const int tid = threadIdx.x;
        const int warp = tid >> 5;
        const int lane = tid & 31;

        if (tid < BK) {
            const int gkey = firstKey + tid;
            shPageRow[tid] = gkey < blocks ? pages.Row(gkey) : -1;
        }
        __syncthreads();

        float acc[8][4];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            acc[j][0] = 0.0f; acc[j][1] = 0.0f; acc[j][2] = 0.0f; acc[j][3] = 0.0f;
        }

        const int qaRow = warp * 16 + (lane & 15);
        const int qaColOff = (lane >> 4) * 8;
        const int kbRow = lane & 7;
        const int kbColOff = ((lane >> 3) & 1) * 8;
        const int kRow0 = tid >> 3;         // 0..31
        const int kCol = (tid & 7) << 2;    // 0, 4, ..., 28

        for (int d = 0; d < DIM; d += KD) {
            if constexpr (std::is_same_v<T, half>) {
                const int qRow0 = tid >> 2;       // 0..63
                const int qCol = (tid & 3) << 3;  // 0, 8, 16, 24
#pragma unroll
                for (int s = 0; s < 2; ++s) {
                    const int qr = qRow0 + s * 64;
                    const int grow = firstRow + (qr >> 2);
                    *reinterpret_cast<uint4 *>(&shQ[qr][qCol]) = (grow < rows)
                        ? *reinterpret_cast<const uint4 *>(query + (uint64_t(firstRow) * HEADS + qr) * DIM + d + qCol)
                        : make_uint4(0, 0, 0, 0);
                }
            } else {
                const int qRow0 = tid >> 3;       // 0..31
                const int qCol = (tid & 7) << 2;  // 0, 4, ..., 28
#pragma unroll
                for (int s = 0; s < 4; ++s) {
                    const int qr = qRow0 + s * 32;
                    const int grow = firstRow + (qr >> 2);
                    if (grow < rows) {
                        const float4 fv = *reinterpret_cast<const float4 *>(query + (uint64_t(firstRow) * HEADS + qr) * DIM + d + qCol);
                        half2 h0 = __floats2half2_rn(fv.x, fv.y);
                        half2 h1 = __floats2half2_rn(fv.z, fv.w);
                        *reinterpret_cast<uint2 *>(&shQ[qr][qCol]) = make_uint2(
                            *reinterpret_cast<uint32_t *>(&h0), *reinterpret_cast<uint32_t *>(&h1));
                    } else {
                        *reinterpret_cast<uint2 *>(&shQ[qr][qCol]) = make_uint2(0, 0);
                    }
                }
            }
#pragma unroll
            for (int s = 0; s < 2; ++s) {
                const int kr = kRow0 + s * 32;
                const int prow = shPageRow[kr];
                if (prow >= 0) {
                    const float4 fv = *reinterpret_cast<const float4 *>(compressedKeys + uint64_t(prow) * DIM + d + kCol);
                    half2 h0 = __floats2half2_rn(fv.x, fv.y);
                    half2 h1 = __floats2half2_rn(fv.z, fv.w);
                    *reinterpret_cast<uint2 *>(&shK[kr][kCol]) = make_uint2(
                        *reinterpret_cast<uint32_t *>(&h0), *reinterpret_cast<uint32_t *>(&h1));
                } else {
                    *reinterpret_cast<uint2 *>(&shK[kr][kCol]) = make_uint2(0, 0);
                }
            }
            __syncthreads();

#pragma unroll
            for (int kk = 0; kk < KD; kk += 16) {
                unsigned qa[4];
                const uint32_t qaAddr = static_cast<uint32_t>(__cvta_generic_to_shared(&shQ[qaRow][kk + qaColOff]));
                asm volatile(
                    "ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(qa[0]), "=r"(qa[1]), "=r"(qa[2]), "=r"(qa[3])
                    : "r"(qaAddr));
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    unsigned kb[2];
                    const uint32_t kbAddr = static_cast<uint32_t>(__cvta_generic_to_shared(&shK[j * 8 + kbRow][kk + kbColOff]));
                    asm volatile(
                        "ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0, %1}, [%2];\n"
                        : "=r"(kb[0]), "=r"(kb[1])
                        : "r"(kbAddr));
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(acc[j][0]), "+f"(acc[j][1]), "+f"(acc[j][2]), "+f"(acc[j][3])
                        : "r"(qa[0]), "r"(qa[1]), "r"(qa[2]), "r"(qa[3]), "r"(kb[0]), "r"(kb[1]));
                }
            }
            __syncthreads();
        }

        const int group = lane >> 2;     // 0..7: 0..3 -> q0,q2 heads 0..3; 4..7 -> q1,q3 heads 0..3
        const int pair = (lane & 3) * 2; // 0, 2, 4, 6
        const int q0Local = warp * 4 + (group >> 2);
        const int q2Local = q0Local + 2;
        const int grow0 = firstRow + q0Local;
        const int grow2 = firstRow + q2Local;
        const int valid0 = grow0 < rows ? (queryStart < 0 ? blocks : min(blocks, (queryStart + grow0 + 1) / compressRatio)) : 0;
        const int valid2 = grow2 < rows ? (queryStart < 0 ? blocks : min(blocks, (queryStart + grow2 + 1) / compressRatio)) : 0;
        constexpr float invSqrtDim = 0.08838834764831845f;

#pragma unroll
        for (int j = 0; j < 8; ++j) {
            float s0 = fmaxf(acc[j][0], 0.0f);
            float s1 = fmaxf(acc[j][1], 0.0f);
            float s2 = fmaxf(acc[j][2], 0.0f);
            float s3 = fmaxf(acc[j][3], 0.0f);
            s0 += __shfl_xor_sync(0xffffffffu, s0, 4);
            s1 += __shfl_xor_sync(0xffffffffu, s1, 4);
            s2 += __shfl_xor_sync(0xffffffffu, s2, 4);
            s3 += __shfl_xor_sync(0xffffffffu, s3, 4);
            s0 += __shfl_xor_sync(0xffffffffu, s0, 8);
            s1 += __shfl_xor_sync(0xffffffffu, s1, 8);
            s2 += __shfl_xor_sync(0xffffffffu, s2, 8);
            s3 += __shfl_xor_sync(0xffffffffu, s3, 8);
            if ((group & 3) == 0) {
                const int key = firstKey + j * 8 + pair;
                if (grow0 < rows) {
                    float *out0 = scores + uint64_t(grow0) * blocks;
                    if (key < valid0) out0[key] = s0 * invSqrtDim;
                    if (key + 1 < valid0) out0[key + 1] = s1 * invSqrtDim;
                }
                if (grow2 < rows) {
                    float *out2 = scores + uint64_t(grow2) * blocks;
                    if (key < valid2) out2[key] = s2 * invSqrtDim;
                    if (key + 1 < valid2) out2[key + 1] = s3 * invSqrtDim;
                }
            }
        }
#endif
    }

    // Multi-SM (SM75+) Tensor Core HMMA QSA score prefill:
    // Four query heads per row, 8 warps (256 threads).
    // Uses m16n8k8 on SM75 and m16n8k16 on SM80+ with FP32 accumulation and
    // warp-shuffle 4-head ReLU reduction (zero SMEM reduction traffic).
    // Split each FP32 compressed key into a leading half and a half residual.
    template<int BQ, int BK>
    __global__ __launch_bounds__(256, 2) void Qwen4QSAScorePrefillHmmaKernel(
            const half * __restrict__ query, const float * __restrict__ compressedKeys,
            Qwen4IndexPages pages, float * __restrict__ scores,
            int rows, int blocks, int queryStart, int compressRatio) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
        static_assert(BQ % 16 == 0 && BK % 32 == 0 && BK <= 256);
        constexpr int HEADS = 4;
        constexpr int BM = BQ * HEADS;
        constexpr int DIM = 128;
        constexpr int KD = 32;
        constexpr int WARPS_M = 4;
        constexpr int WARPS_N = 2;
        constexpr int WM_TILES = (BM / WARPS_M) / 16;
        constexpr int WN_TILES = (BK / WARPS_N) / 8;

        const int firstRow = blockIdx.x * BQ;
        const int firstKey = blockIdx.y * BK;
        if (firstRow >= rows || firstKey >= blocks)
            return;
        if (queryStart >= 0 && firstKey >= (queryStart + min(rows, firstRow + BQ)) / compressRatio)
            return;

        __shared__ __align__(16) half shQ[BM][KD];
        __shared__ __align__(16) half shKHi[BK][KD];
        __shared__ __align__(16) half shKLo[BK][KD];
        __shared__ int shPageRow[BK];

        const int tid = threadIdx.x;
        const int warp = tid >> 5;
        const int lane = tid & 31;
        const int warpM = warp >> 1;
        const int warpN = warp & 1;

        if (tid < BK) {
            const int gkey = firstKey + tid;
            shPageRow[tid] = gkey < blocks ? pages.Row(gkey) : -1;
        }
        __syncthreads();

        float acc[WM_TILES][WN_TILES][4];
#pragma unroll
        for (int m = 0; m < WM_TILES; ++m)
#pragma unroll
            for (int n = 0; n < WN_TILES; ++n)
                acc[m][n][0] = acc[m][n][1] = acc[m][n][2] = acc[m][n][3] = 0.0f;

        const int rA_off = lane & 15;
        const int cA_bit = lane >> 4;
        const int rB_off = lane & 7;
        const int cB_bit = (lane >> 3) & 1;

        constexpr int Q_ITERS = (BM * (KD / 8)) / 256;
        constexpr int K_ITERS = (BK * (KD / 4)) / 256;
        uint4 qReg[Q_ITERS];
        float4 kReg[K_ITERS];

        auto loadQReg = [&](int d) {
#pragma unroll
            for (int it = 0; it < Q_ITERS; ++it) {
                const int i = tid + it * 256;
                const int r = i >> 2;
                const int chunk = i & 3;
                const int grow = firstRow + (r >> 2);
                qReg[it] = (grow < rows)
                    ? *reinterpret_cast<const uint4 *>(query + (uint64_t(firstRow) * HEADS + r) * DIM + d + chunk * 8)
                    : make_uint4(0, 0, 0, 0);
            }
        };
        auto loadKReg = [&](int d) {
#pragma unroll
            for (int it = 0; it < K_ITERS; ++it) {
                const int i = tid + it * 256;
                const int r = i >> 3;
                const int f4 = i & 7;
                const int prow = shPageRow[r];
                kReg[it] = (prow >= 0)
                    ? *reinterpret_cast<const float4 *>(compressedKeys + uint64_t(prow) * DIM + d + f4 * 4)
                    : make_float4(0.f, 0.f, 0.f, 0.f);
            }
        };
        auto storeQK = [&]() {
#pragma unroll
            for (int it = 0; it < Q_ITERS; ++it) {
                const int i = tid + it * 256;
                const int r = i >> 2;
                const int chunk = i & 3;
                *reinterpret_cast<uint4 *>(&shQ[r][(chunk ^ (r & 3)) * 8]) = qReg[it];
            }
#pragma unroll
            for (int it = 0; it < K_ITERS; ++it) {
                const int i = tid + it * 256;
                const int r = i >> 3;
                const int f4 = i & 7;
                const int chunk = f4 >> 1;
                const int sub = f4 & 1;
                const int dstChunk = chunk ^ (r & 3);
                const float4 fv = kReg[it];
                const half2 h0 = __floats2half2_rn(fv.x, fv.y);
                const half2 h1 = __floats2half2_rn(fv.z, fv.w);
                *reinterpret_cast<uint2 *>(&shKHi[r][dstChunk * 8 + sub * 4]) = make_uint2(
                    *reinterpret_cast<const uint32_t *>(&h0), *reinterpret_cast<const uint32_t *>(&h1));
                const float2 f0 = __half22float2(h0);
                const float2 f1 = __half22float2(h1);
                const half2 l0 = __floats2half2_rn(fv.x - f0.x, fv.y - f0.y);
                const half2 l1 = __floats2half2_rn(fv.z - f1.x, fv.w - f1.y);
                *reinterpret_cast<uint2 *>(&shKLo[r][dstChunk * 8 + sub * 4]) = make_uint2(
                    *reinterpret_cast<const uint32_t *>(&l0), *reinterpret_cast<const uint32_t *>(&l1));
            }
        };

        loadQReg(0);
        loadKReg(0);
        storeQK();
        __syncthreads();

        for (int d = 0; d < DIM; d += KD) {
            if (d + KD < DIM) {
                loadQReg(d + KD);
                loadKReg(d + KD);
            }
#pragma unroll
            for (int kk = 0; kk < KD; kk += 16) {
                const int kc = kk >> 3;
                unsigned aFrag[WM_TILES][4];
#pragma unroll
                for (int m = 0; m < WM_TILES; ++m) {
                    const int rA = warpM * (WM_TILES * 16) + m * 16 + rA_off;
                    const int cA = (kc + cA_bit) ^ (rA & 3);
                    const uint32_t addrA = static_cast<uint32_t>(__cvta_generic_to_shared(&shQ[rA][cA * 8]));
                    asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                 : "=r"(aFrag[m][0]), "=r"(aFrag[m][1]), "=r"(aFrag[m][2]), "=r"(aFrag[m][3])
                                 : "r"(addrA));
                }
#pragma unroll
                for (int n = 0; n < WN_TILES; n += 2) {
                    const int rB = warpN * (WN_TILES * 8) + n * 8 + rB_off + ((lane >> 4) * 8);
                    const int cB = (kc + cB_bit) ^ (rB & 3);
                    const uint32_t addrB = static_cast<uint32_t>(__cvta_generic_to_shared(&shKHi[rB][cB * 8]));
                    unsigned b0, b1, b2, b3;
                    asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                 : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3) : "r"(addrB));
#pragma unroll
                    for (int m = 0; m < WM_TILES; ++m) {
#if __CUDA_ARCH__ >= 800
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                                     "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                                     : "+f"(acc[m][n][0]), "+f"(acc[m][n][1]), "+f"(acc[m][n][2]), "+f"(acc[m][n][3])
                                     : "r"(aFrag[m][0]), "r"(aFrag[m][1]), "r"(aFrag[m][2]), "r"(aFrag[m][3]), "r"(b0), "r"(b1));
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                                     "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                                     : "+f"(acc[m][n+1][0]), "+f"(acc[m][n+1][1]), "+f"(acc[m][n+1][2]), "+f"(acc[m][n+1][3])
                                     : "r"(aFrag[m][0]), "r"(aFrag[m][1]), "r"(aFrag[m][2]), "r"(aFrag[m][3]), "r"(b2), "r"(b3));
#else
                        asm volatile(
                            "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                            "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%7,%8}, {%9}, {%0,%1,%2,%3};\n"
                            : "+f"(acc[m][n][0]), "+f"(acc[m][n][1]), "+f"(acc[m][n][2]), "+f"(acc[m][n][3])
                            : "r"(aFrag[m][0]), "r"(aFrag[m][1]), "r"(b0), "r"(aFrag[m][2]), "r"(aFrag[m][3]), "r"(b1));
                        asm volatile(
                            "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                            "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%7,%8}, {%9}, {%0,%1,%2,%3};\n"
                            : "+f"(acc[m][n+1][0]), "+f"(acc[m][n+1][1]), "+f"(acc[m][n+1][2]), "+f"(acc[m][n+1][3])
                            : "r"(aFrag[m][0]), "r"(aFrag[m][1]), "r"(b2), "r"(aFrag[m][2]), "r"(aFrag[m][3]), "r"(b3));
#endif
                    }
                    const uint32_t addrBL = static_cast<uint32_t>(__cvta_generic_to_shared(&shKLo[rB][cB * 8]));
                    asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                 : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3) : "r"(addrBL));
#pragma unroll
                    for (int m = 0; m < WM_TILES; ++m) {
#if __CUDA_ARCH__ >= 800
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                                     "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                                     : "+f"(acc[m][n][0]), "+f"(acc[m][n][1]), "+f"(acc[m][n][2]), "+f"(acc[m][n][3])
                                     : "r"(aFrag[m][0]), "r"(aFrag[m][1]), "r"(aFrag[m][2]), "r"(aFrag[m][3]), "r"(b0), "r"(b1));
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                                     "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                                     : "+f"(acc[m][n+1][0]), "+f"(acc[m][n+1][1]), "+f"(acc[m][n+1][2]), "+f"(acc[m][n+1][3])
                                     : "r"(aFrag[m][0]), "r"(aFrag[m][1]), "r"(aFrag[m][2]), "r"(aFrag[m][3]), "r"(b2), "r"(b3));
#else
                        asm volatile(
                            "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                            "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%7,%8}, {%9}, {%0,%1,%2,%3};\n"
                            : "+f"(acc[m][n][0]), "+f"(acc[m][n][1]), "+f"(acc[m][n][2]), "+f"(acc[m][n][3])
                            : "r"(aFrag[m][0]), "r"(aFrag[m][1]), "r"(b0), "r"(aFrag[m][2]), "r"(aFrag[m][3]), "r"(b1));
                        asm volatile(
                            "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                            "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%7,%8}, {%9}, {%0,%1,%2,%3};\n"
                            : "+f"(acc[m][n+1][0]), "+f"(acc[m][n+1][1]), "+f"(acc[m][n+1][2]), "+f"(acc[m][n+1][3])
                            : "r"(aFrag[m][0]), "r"(aFrag[m][1]), "r"(b2), "r"(aFrag[m][2]), "r"(aFrag[m][3]), "r"(b3));
#endif
                    }
                }
            }
            if (d + KD < DIM) {
                __syncthreads();
                storeQK();
                __syncthreads();
            }
        }

        const int groupID = lane >> 2;
        const int tidInGroup = lane & 3;
        const int headSub = groupID & 3;
        const int qHalf = groupID >> 2;
        constexpr float invSqrtDim = 0.08838834764831845f;

#pragma unroll
        for (int m = 0; m < WM_TILES; ++m) {
            const int qBase = firstRow + (warpM * WM_TILES + m) * 4;
            const int row0 = qBase + qHalf;
            const int row2 = qBase + qHalf + 2;
            const int valid0 = (row0 < rows) ? (queryStart < 0 ? blocks : min(blocks, (queryStart + row0 + 1) / compressRatio)) : 0;
            const int valid2 = (row2 < rows) ? (queryStart < 0 ? blocks : min(blocks, (queryStart + row2 + 1) / compressRatio)) : 0;
#pragma unroll
            for (int n = 0; n < WN_TILES; ++n) {
                float v0 = fmaxf(acc[m][n][0], 0.f);
                float v1 = fmaxf(acc[m][n][1], 0.f);
                float v2 = fmaxf(acc[m][n][2], 0.f);
                float v3 = fmaxf(acc[m][n][3], 0.f);
                v0 += __shfl_xor_sync(0xffffffffu, v0, 4);
                v1 += __shfl_xor_sync(0xffffffffu, v1, 4);
                v2 += __shfl_xor_sync(0xffffffffu, v2, 4);
                v3 += __shfl_xor_sync(0xffffffffu, v3, 4);
                v0 += __shfl_xor_sync(0xffffffffu, v0, 8);
                v1 += __shfl_xor_sync(0xffffffffu, v1, 8);
                v2 += __shfl_xor_sync(0xffffffffu, v2, 8);
                v3 += __shfl_xor_sync(0xffffffffu, v3, 8);
                if (headSub == 0) {
                    const int key0 = firstKey + warpN * (WN_TILES * 8) + n * 8 + tidInGroup * 2;
                    if constexpr (BQ != 64) {
                        // Keep the small Turing tiles within the register budget
                        // even when the score pitch is an odd number of floats.
                        if (key0 < valid0) scores[uint64_t(row0) * blocks + key0] = v0 * invSqrtDim;
                        if (key0 + 1 < valid0) scores[uint64_t(row0) * blocks + key0 + 1] = v1 * invSqrtDim;
                        if (key0 < valid2) scores[uint64_t(row2) * blocks + key0] = v2 * invSqrtDim;
                        if (key0 + 1 < valid2) scores[uint64_t(row2) * blocks + key0 + 1] = v3 * invSqrtDim;
                        continue;
                    }
                    if (key0 + 1 < valid0) {
                        float *dst0 = scores + uint64_t(row0) * blocks + key0;
                        if ((reinterpret_cast<uintptr_t>(dst0) & 7u) == 0u) {
                            *reinterpret_cast<float2 *>(dst0) = make_float2(v0 * invSqrtDim, v1 * invSqrtDim);
                        } else {
                            dst0[0] = v0 * invSqrtDim;
                            dst0[1] = v1 * invSqrtDim;
                        }
                    } else if (key0 < valid0) {
                        scores[uint64_t(row0) * blocks + key0] = v0 * invSqrtDim;
                    }
                    if (key0 + 1 < valid2) {
                        float *dst2 = scores + uint64_t(row2) * blocks + key0;
                        if ((reinterpret_cast<uintptr_t>(dst2) & 7u) == 0u) {
                            *reinterpret_cast<float2 *>(dst2) = make_float2(v2 * invSqrtDim, v3 * invSqrtDim);
                        } else {
                            dst2[0] = v2 * invSqrtDim;
                            dst2[1] = v3 * invSqrtDim;
                        }
                    } else if (key0 < valid2) {
                        scores[uint64_t(row2) * blocks + key0] = v2 * invSqrtDim;
                    }
                }
            }
        }
#endif
    }

    // Pre-split FP32 compressed keys into contiguous FP16 hi+lo halves once per layer.
    // Preserves the exact FP32 hi+lo arithmetic of Qwen4QSAScorePrefillHmmaKernel
    // while removing per-tile page lookups and redundant FP32->FP16 conversions.
    __global__ void Qwen4SplitCompressedKeysKernel(
            const float * __restrict__ compressedKeys, Qwen4IndexPages pages,
            half * __restrict__ kHi, half * __restrict__ kLo, int blocks) {
        const int idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx >= blocks * 32) return;
        const int block = idx >> 5;
        const int vecInBlock = idx & 31;
        const int physRow = pages.Row(block);
        const float4 fv = reinterpret_cast<const float4 *>(
            compressedKeys + uint64_t(physRow) * 128)[vecInBlock];
        const half2 h0 = __floats2half2_rn(fv.x, fv.y);
        const half2 h1 = __floats2half2_rn(fv.z, fv.w);
        const float2 f0 = __half22float2(h0);
        const float2 f1 = __half22float2(h1);
        const half2 l0 = __floats2half2_rn(fv.x - f0.x, fv.y - f0.y);
        const half2 l1 = __floats2half2_rn(fv.z - f1.x, fv.w - f1.y);
        reinterpret_cast<uint2 *>(kHi)[idx] = {
            *reinterpret_cast<const uint32_t *>(&h0),
            *reinterpret_cast<const uint32_t *>(&h1)};
        reinterpret_cast<uint2 *>(kLo)[idx] = {
            *reinterpret_cast<const uint32_t *>(&l0),
            *reinterpret_cast<const uint32_t *>(&l1)};
    }

    // SM80+ 2-stage cp.async HMMA QSA score prefill operating on pre-split KHi/KLo.
    // Keeps full FP32 compressed-key precision (hi + lo) with 0 register spills
    // and 2 CTAs/SM (48 KB dynamic shared memory).
    __global__ __launch_bounds__(256, 2) void Qwen4QSAScorePrefillSplitCpAsyncKernel(
            const half * __restrict__ query,
            const half * __restrict__ kHi, const half * __restrict__ kLo,
            float * __restrict__ scores, int rows, int blocks,
            int queryStart, int compressRatio, int skipRowBlocks) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        constexpr int BQ = 64, BK = 64, HEADS = 4, BM = 256, DIM = 128, KD = 32;
        constexpr int WM = 4, WN = 4;

        const int firstRow = blockIdx.x * BQ;
        const int firstKey = blockIdx.y * BK;
        if (firstRow >= rows || firstKey >= blocks) return;
        const int maxValid = (queryStart < 0)
            ? blocks : min(blocks, (queryStart + min(rows, firstRow + BQ)) / compressRatio);
        if (firstKey >= maxValid) return;
        if (skipRowBlocks > 0 && maxValid <= skipRowBlocks) return;

        extern __shared__ __align__(16) uint8_t smemRaw[];
        half (*shQ)[BM][KD] = reinterpret_cast<half (*)[BM][KD]>(smemRaw);
        half (*shKHi)[BK][KD] = reinterpret_cast<half (*)[BK][KD]>(smemRaw + 32768);
        half (*shKLo)[BK][KD] = reinterpret_cast<half (*)[BK][KD]>(smemRaw + 40960);

        const int tid = threadIdx.x;
        const int warp = tid >> 5;
        const int lane = tid & 31;
        const int warpM = warp >> 1;
        const int warpN = warp & 1;

        auto cpAsync16 = [](void *smemPtr, const void *globPtr, bool pred) {
            const uint32_t smemAddr = static_cast<uint32_t>(__cvta_generic_to_shared(smemPtr));
            if (pred) {
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                             :: "r"(smemAddr), "l"(globPtr));
            } else {
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 0;\n"
                             :: "r"(smemAddr), "l"(globPtr));
            }
        };

        auto issueStage = [&](int st, int d) {
#pragma unroll
            for (int it = 0; it < 4; ++it) {
                const int i = tid + it * 256;
                const int r = i >> 2;
                const int c = i & 3;
                cpAsync16(&shQ[st][r][(c ^ (r & 3)) * 8],
                          query + (uint64_t(firstRow) * HEADS + r) * DIM + d + c * 8,
                          firstRow + (r >> 2) < rows);
            }
            const int kr = tid >> 2;
            const int kc = tid & 3;
            const int kDstC = kc ^ (kr & 3);
            const bool kOk = (firstKey + kr) < blocks;
            const uint64_t kOff = uint64_t(firstKey + kr) * DIM + d + kc * 8;
            cpAsync16(&shKHi[st][kr][kDstC * 8], kHi + kOff, kOk);
            cpAsync16(&shKLo[st][kr][kDstC * 8], kLo + kOff, kOk);
            asm volatile("cp.async.commit_group;\n");
        };

        issueStage(0, 0);
        issueStage(1, KD);

        float acc[WM][WN][4];
#pragma unroll
        for (int m = 0; m < WM; ++m)
#pragma unroll
            for (int n = 0; n < WN; ++n)
                acc[m][n][0] = acc[m][n][1] = acc[m][n][2] = acc[m][n][3] = 0.0f;

        const int rA_off = lane & 15;
        const int cA_bit = lane >> 4;
        const int rB_off = (lane & 7) + ((lane >> 4) * 8);
        const int cB_bit = (lane >> 3) & 1;

#pragma unroll 1
        for (int step = 0; step < 4; ++step) {
            const int st = step & 1;
            if (step < 3) asm volatile("cp.async.wait_group 1;\n");
            else asm volatile("cp.async.wait_group 0;\n");
            __syncthreads();

#pragma unroll
            for (int k = 0; k < KD; k += 16) {
                unsigned a0[WM], a1[WM], a2[WM], a3[WM];
#pragma unroll
                for (int m = 0; m < WM; ++m) {
                    const int rA = warpM * 64 + m * 16 + rA_off;
                    const int cA = ((k >> 3) + cA_bit) ^ (rA & 3);
                    const uint32_t addrA = static_cast<uint32_t>(__cvta_generic_to_shared(&shQ[st][rA][cA * 8]));
                    asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                 : "=r"(a0[m]), "=r"(a1[m]), "=r"(a2[m]), "=r"(a3[m]) : "r"(addrA));
                }
#pragma unroll
                for (int n = 0; n < WN; n += 2) {
                    const int rB = warpN * 32 + n * 8 + rB_off;
                    const int cB = ((k >> 3) + cB_bit) ^ (rB & 3);
                    unsigned b0, b1, b2, b3;
                    const uint32_t addrBH = static_cast<uint32_t>(__cvta_generic_to_shared(&shKHi[st][rB][cB * 8]));
                    asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                 : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3) : "r"(addrBH));
#pragma unroll
                    for (int m = 0; m < WM; ++m) {
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                                     : "+f"(acc[m][n][0]), "+f"(acc[m][n][1]), "+f"(acc[m][n][2]), "+f"(acc[m][n][3])
                                     : "r"(a0[m]), "r"(a1[m]), "r"(a2[m]), "r"(a3[m]), "r"(b0), "r"(b1));
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                                     : "+f"(acc[m][n+1][0]), "+f"(acc[m][n+1][1]), "+f"(acc[m][n+1][2]), "+f"(acc[m][n+1][3])
                                     : "r"(a0[m]), "r"(a1[m]), "r"(a2[m]), "r"(a3[m]), "r"(b2), "r"(b3));
                    }
                    const uint32_t addrBL = static_cast<uint32_t>(__cvta_generic_to_shared(&shKLo[st][rB][cB * 8]));
                    asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                 : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3) : "r"(addrBL));
#pragma unroll
                    for (int m = 0; m < WM; ++m) {
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                                     : "+f"(acc[m][n][0]), "+f"(acc[m][n][1]), "+f"(acc[m][n][2]), "+f"(acc[m][n][3])
                                     : "r"(a0[m]), "r"(a1[m]), "r"(a2[m]), "r"(a3[m]), "r"(b0), "r"(b1));
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                                     : "+f"(acc[m][n+1][0]), "+f"(acc[m][n+1][1]), "+f"(acc[m][n+1][2]), "+f"(acc[m][n+1][3])
                                     : "r"(a0[m]), "r"(a1[m]), "r"(a2[m]), "r"(a3[m]), "r"(b2), "r"(b3));
                    }
                }
            }
            if (step + 2 < 4) {
                __syncthreads();
                issueStage(st, (step + 2) * KD);
            }
        }

        const int groupID = lane >> 2;
        const int tidInGroup = lane & 3;
        const int headSub = groupID & 3;
        const int qHalf = groupID >> 2;
        constexpr float invSqrtDim = 0.08838834764831845f;

#pragma unroll
        for (int m = 0; m < WM; ++m) {
            const int qBase = firstRow + (warpM * WM + m) * 4;
            const int row0 = qBase + qHalf;
            const int row2 = qBase + qHalf + 2;
            const int valid0 = (row0 < rows) ? (queryStart < 0 ? blocks : min(blocks, (queryStart + row0 + 1) / compressRatio)) : 0;
            const int valid2 = (row2 < rows) ? (queryStart < 0 ? blocks : min(blocks, (queryStart + row2 + 1) / compressRatio)) : 0;
#pragma unroll
            for (int n = 0; n < WN; ++n) {
                float v0 = fmaxf(acc[m][n][0], 0.f);
                float v1 = fmaxf(acc[m][n][1], 0.f);
                float v2 = fmaxf(acc[m][n][2], 0.f);
                float v3 = fmaxf(acc[m][n][3], 0.f);
                v0 += __shfl_xor_sync(0xffffffffu, v0, 4);
                v1 += __shfl_xor_sync(0xffffffffu, v1, 4);
                v2 += __shfl_xor_sync(0xffffffffu, v2, 4);
                v3 += __shfl_xor_sync(0xffffffffu, v3, 4);
                v0 += __shfl_xor_sync(0xffffffffu, v0, 8);
                v1 += __shfl_xor_sync(0xffffffffu, v1, 8);
                v2 += __shfl_xor_sync(0xffffffffu, v2, 8);
                v3 += __shfl_xor_sync(0xffffffffu, v3, 8);
                if (headSub == 0) {
                    const int key0 = firstKey + warpN * 32 + n * 8 + tidInGroup * 2;
                    if (key0 + 1 < valid0) {
                        float *dst0 = scores + uint64_t(row0) * blocks + key0;
                        if ((reinterpret_cast<uintptr_t>(dst0) & 7u) == 0u) {
                            *reinterpret_cast<float2 *>(dst0) = make_float2(v0 * invSqrtDim, v1 * invSqrtDim);
                        } else {
                            dst0[0] = v0 * invSqrtDim;
                            dst0[1] = v1 * invSqrtDim;
                        }
                    } else if (key0 < valid0) {
                        scores[uint64_t(row0) * blocks + key0] = v0 * invSqrtDim;
                    }
                    if (key0 + 1 < valid2) {
                        float *dst2 = scores + uint64_t(row2) * blocks + key0;
                        if ((reinterpret_cast<uintptr_t>(dst2) & 7u) == 0u) {
                            *reinterpret_cast<float2 *>(dst2) = make_float2(v2 * invSqrtDim, v3 * invSqrtDim);
                        } else {
                            dst2[0] = v2 * invSqrtDim;
                            dst2[1] = v3 * invSqrtDim;
                        }
                    } else if (key0 < valid2) {
                        scores[uint64_t(row2) * blocks + key0] = v2 * invSqrtDim;
                    }
                }
            }
        }
#endif
    }

    __device__ __forceinline__ uint32_t Qwen4QSAOrderedFloatBits(
            float value) {
        uint32_t bits = __float_as_uint(value);
        return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
    }

    // Cache a decode row in registers across the four radix passes and
    // compaction. Each warp owns a contiguous block range and reads adjacent
    // scores in each iteration. cachedItems == 0 handles arbitrary row sizes.
    template <int cachedItems, int threads = 256>
    __device__ __forceinline__ void Qwen4QSARadixSelectRow(
            const float *row, int32_t *output, int rowBlocks, int selectedK) {
        constexpr int warps = threads / 32;
        const int lane = threadIdx.x % 32;
        const int warp = threadIdx.x / 32;
        if (rowBlocks <= selectedK) {
            for (int block = threadIdx.x; block < selectedK;
                 block += blockDim.x) {
                output[block] = block < rowBlocks ? block : -1;
            }
            return;
        }

        const int items = cachedItems > 0
            ? cachedItems : (rowBlocks + blockDim.x - 1) / blockDim.x;
        const int begin = warp * items * 32 + lane;
        uint32_t keys[cachedItems > 0 ? cachedItems : 1];
#pragma unroll
        for (int item = 0; item < cachedItems; item++) {
            const int block = begin + item * 32;
            keys[item] = block < rowBlocks
                ? Qwen4QSAOrderedFloatBits(row[block]) : 0u;
        }
        auto keyAt = [&](int item) {
            const int block = begin + item * 32;
            return cachedItems > 0 ? keys[item] : (block < rowBlocks
                ? Qwen4QSAOrderedFloatBits(row[block]) : 0u);
        };
        // Private warp histograms avoid inter-warp atomic contention.
        __shared__ uint32_t histogram[warps][256];
        __shared__ uint32_t prefix;
        __shared__ uint32_t remaining;
        __shared__ uint32_t foundUnique;
        __shared__ typename cub::BlockScan<uint32_t, threads>::TempStorage scan;
        __shared__ uint32_t warpHigher[warps];
        __shared__ uint32_t warpEqual[warps];
        __shared__ uint32_t warpPivotChosen[warps];
        __shared__ uint32_t warpOutputOffset[warps];
        if (threadIdx.x == 0) {
            prefix = 0;
            remaining = selectedK;
            foundUnique = 0;
        }
        __syncthreads();
        // Expanding all radix passes also keeps their derived keys live and
        // causes large register spills at long-context capacities.
#pragma unroll 1
        for (int round = 0; round < 4; round++) {
#pragma unroll
            for (int i = threadIdx.x; i < warps * 256; i += threads) {
                histogram[i / 256][i % 256] = 0;
            }
            __syncthreads();
            const int shift = 24 - round * 8;
            const uint32_t mask = round == 0
                ? 0u : (~0u << (32 - round * 8));
            const uint32_t currentPrefix = prefix;
#pragma unroll
            for (int item = 0; item < items; item++) {
                const int block = begin + item * 32;
                const uint32_t ordered = keyAt(item);
                if (block < rowBlocks &&
                    (ordered & mask) == currentPrefix) {
                    atomicAdd(
                        &histogram[warp][(ordered >> shift) & 0xffu], 1u);
                }
            }
            __syncthreads();
            const int bucket = 255 - threadIdx.x;
            const uint32_t currentRemaining = remaining;
            uint32_t count = 0;
            if (threadIdx.x < 256) {
#pragma unroll
                for (int w = 0; w < warps; w++) {
                    count += histogram[w][bucket];
                }
            }
            uint32_t higher;
            cub::BlockScan<uint32_t, threads>(scan).ExclusiveSum(count, higher);
            if (higher < currentRemaining &&
                higher + count >= currentRemaining) {
                prefix = currentPrefix | ((uint32_t)bucket << shift);
                remaining = currentRemaining - higher;
                if (count == 1 && round < 3) foundUnique = 1;
            }
            __syncthreads();
            if (foundUnique) {
                const uint32_t nextMask = ~0u << shift;
                const uint32_t target = prefix;
                __syncthreads(); // All warps read the same prefix before publishing the full key.
#pragma unroll
                for (int item = 0; item < items; item++) {
                    const int block = begin + item * 32;
                    if (block < rowBlocks) {
                        const uint32_t ordered = keyAt(item);
                        if ((ordered & nextMask) == target) {
                            prefix = ordered;
                        }
                    }
                }
                __syncthreads();
                break;
            }
        }

        const uint32_t pivot = prefix;
        uint32_t higher = 0;
        uint32_t equal = 0;
#pragma unroll
        for (int item = 0; item < items; item++) {
            const int block = begin + item * 32;
            const uint32_t ordered = keyAt(item);
            higher += block < rowBlocks && ordered > pivot;
            equal += block < rowBlocks && ordered == pivot;
        }
#pragma unroll
        for (int offset = 16; offset > 0; offset /= 2) {
            higher += __shfl_down_sync(0xffffffffu, higher, offset);
            equal += __shfl_down_sync(0xffffffffu, equal, offset);
        }
        if (lane == 0) {
            warpHigher[warp] = higher;
            warpEqual[warp] = equal;
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            uint32_t higherTotal = 0;
#pragma unroll
            for (int w = 0; w < warps; w++) {
                higherTotal += warpHigher[w];
            }
            uint32_t pivotRemaining = selectedK - higherTotal;
            uint32_t outputOffset = 0;
#pragma unroll
            for (int w = 0; w < warps; w++) {
                const uint32_t chosen = min(warpEqual[w], pivotRemaining);
                warpPivotChosen[w] = chosen;
                warpOutputOffset[w] = outputOffset;
                outputOffset += warpHigher[w] + chosen;
                pivotRemaining -= chosen;
            }
        }
        __syncthreads();

        // Compact in physical cache order. Earlier block ids win pivot ties,
        // both across warps and across successive ballots within a warp.
        uint32_t outputOffset = warpOutputOffset[warp];
        uint32_t pivotRemaining = warpPivotChosen[warp];
        const uint32_t lowerLanes = (1u << lane) - 1u;
#pragma unroll
        for (int item = 0; item < items; item++) {
            const int block = begin + item * 32;
            const uint32_t ordered = keyAt(item);
            const uint32_t equalMask = __ballot_sync(
                0xffffffffu, block < rowBlocks && ordered == pivot);
            const bool chosen = block < rowBlocks &&
                (ordered > pivot ||
                 (ordered == pivot &&
                  __popc(equalMask & lowerLanes) < pivotRemaining));
            const uint32_t chosenMask = __ballot_sync(0xffffffffu, chosen);
            if (chosen) {
                output[outputOffset + __popc(chosenMask & lowerLanes)] = block;
            }
            outputOffset += __popc(chosenMask);
            pivotRemaining -= min(pivotRemaining, (uint32_t)__popc(equalMask));
        }
    }

    template <int cachedItems, int threads = 256>
    __global__ __launch_bounds__(threads) void Qwen4QSARadixSelectKernel(
            const float *scores, int32_t *selectedBlocks,
            int rows, int blocks, int selectedK,
            int queryStart, int compressRatio,
            const int32_t *decodeMeta) {
        const int rowIndex = blockIdx.x;
        if (rowIndex >= rows) {
            return;
        }
        const float *row = scores + (uint64_t)rowIndex * blocks;
        int32_t *output = selectedBlocks +
                          (uint64_t)rowIndex * selectedK;
        const int dynamicQueryStart =
            queryStart == -2 && decodeMeta != nullptr
                ? decodeMeta[0] : queryStart;
        const int rowBlocks = dynamicQueryStart >= 0
            ? (dynamicQueryStart + rowIndex + 1) / compressRatio
            : (decodeMeta == nullptr
                ? blocks : (decodeMeta[0] + 1) / compressRatio);
        Qwen4QSARadixSelectRow<cachedItems, threads>(row, output, rowBlocks, selectedK);
    }

    // Two-pass 12-bit radix Top-K for multi-row prefill (SM70+).
    // Pass 1 builds a 4096-bin SMEM histogram over bits [31..20] using vectorized
    // float4 loads and warp-coalesced atomics on uniform runs. When the pivot bin
    // has <= MAX_CAND entries (the common case), Pass 2 collects strictly-higher
    // indices and pivot-bin candidates in a single global pass, resolves exact
    // 32-bit pivot & ascending-block-ID ties in SMEM, and bitonic-sorts the final
    // selectedK <= 512 indices. Skewed/constant rows fall back to exact 32-bit
    // multi-pass radix with identical tie-breaking and physical-order output.
    template <int THREADS = 512, int MAX_CAND = 2048>
    __device__ __forceinline__ void Qwen4QSARadixSelectFast2PassRow(
            const float * __restrict__ row, int32_t * __restrict__ output,
            int rowBlocks, int selectedK) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        if (rowBlocks <= selectedK) {
            for (int b = threadIdx.x; b < selectedK; b += THREADS) {
                output[b] = b < rowBlocks ? b : -1;
            }
            return;
        }

        constexpr int BINS = 4096;
        constexpr int WARPS = THREADS / 32;
        const int tid = threadIdx.x;
        const int warp = tid >> 5;
        const int lane = tid & 31;

        union SharedMem {
            uint32_t hist[BINS];
            struct {
                uint32_t candKey[MAX_CAND];
                int32_t  candIdx[MAX_CAND];
            } cand;
        };
        __shared__ SharedMem sm;
        __shared__ uint32_t subHist[256];
        __shared__ int32_t  outBuf[512];
        __shared__ typename cub::BlockScan<uint32_t, THREADS>::TempStorage scan;
        __shared__ uint32_t shPivotBin, shStrictHigher, shBucketCount, shZeroCount;
        __shared__ uint32_t shHiCount, shCandCount, shPrefix, shRem, shTiesTaken;
        __shared__ uint32_t shMinOrd, shMaxOrd;
        __shared__ uint32_t shWarpHigher[WARPS], shWarpEqual[WARPS];
        __shared__ uint32_t shWarpChosen[WARPS], shWarpOff[WARPS];

#pragma unroll
        for (int i = tid; i < BINS; i += THREADS) sm.hist[i] = 0;
        if (tid == 0) shZeroCount = 0;
        __syncthreads();

        const int vecCount = rowBlocks >> 2;
        const float4 *row4 = reinterpret_cast<const float4 *>(row);
        const bool aligned16 = (reinterpret_cast<uintptr_t>(row) & 15u) == 0u;
        uint32_t localZero = 0;
        if (aligned16) {
            for (int i = tid; i < vecCount; i += THREADS) {
                const float4 v = row4[i];
                const uint32_t o0 = Qwen4QSAOrderedFloatBits(v.x);
                const uint32_t o1 = Qwen4QSAOrderedFloatBits(v.y);
                const uint32_t o2 = Qwen4QSAOrderedFloatBits(v.z);
                const uint32_t o3 = Qwen4QSAOrderedFloatBits(v.w);
                localZero += (o0 == 0x80000000u) + (o1 == 0x80000000u) +
                             (o2 == 0x80000000u) + (o3 == 0x80000000u);
                const uint32_t b0 = o0 >> 20;
                const uint32_t b1 = o1 >> 20;
                const uint32_t b2 = o2 >> 20;
                const uint32_t b3 = o3 >> 20;
                if (b0 == b1 && b1 == b2 && b2 == b3) {
                    const unsigned m = __match_any_sync(__activemask(), b0);
                    if (lane == (__ffs(m) - 1)) atomicAdd(&sm.hist[b0], 4u * __popc(m));
                } else {
                    atomicAdd(&sm.hist[b0], 1u);
                    atomicAdd(&sm.hist[b1], 1u);
                    atomicAdd(&sm.hist[b2], 1u);
                    atomicAdd(&sm.hist[b3], 1u);
                }
            }
            const int tailBase = vecCount << 2;
            if (tailBase + tid < rowBlocks) {
                const uint32_t o = Qwen4QSAOrderedFloatBits(row[tailBase + tid]);
                localZero += (o == 0x80000000u);
                atomicAdd(&sm.hist[o >> 20], 1u);
            }
        } else {
            for (int i = tid; i < rowBlocks; i += THREADS) {
                const uint32_t o = Qwen4QSAOrderedFloatBits(row[i]);
                localZero += (o == 0x80000000u);
                atomicAdd(&sm.hist[o >> 20], 1u);
            }
        }
        for (int off = 16; off > 0; off >>= 1) localZero += __shfl_down_sync(0xffffffffu, localZero, off);
        if (lane == 0 && localZero) atomicAdd(&shZeroCount, localZero);
        __syncthreads();

        constexpr int BPT = BINS / THREADS;
        const int baseBin = (BINS - 1) - tid * BPT;
        uint32_t localSum = 0;
        uint32_t vals[BPT];
#pragma unroll
        for (int j = 0; j < BPT; ++j) {
            vals[j] = sm.hist[baseBin - j];
            localSum += vals[j];
        }
        uint32_t prefixHigher = 0;
        cub::BlockScan<uint32_t, THREADS>(scan).ExclusiveSum(localSum, prefixHigher);
        if (prefixHigher < (uint32_t)selectedK && prefixHigher + localSum >= (uint32_t)selectedK) {
            uint32_t acc = prefixHigher;
#pragma unroll
            for (int j = 0; j < BPT; ++j) {
                const uint32_t c = vals[j];
                if (acc < (uint32_t)selectedK && acc + c >= (uint32_t)selectedK) {
                    shPivotBin = baseBin - j;
                    shStrictHigher = acc;
                    shBucketCount = c;
                    break;
                }
                acc += c;
            }
        }
        if (tid == 0) { shHiCount = 0; shCandCount = 0; }
        __syncthreads();

        const uint32_t pivotBin = shPivotBin;
        const uint32_t bucketCount = shBucketCount;

        if (bucketCount <= (uint32_t)MAX_CAND && selectedK <= 512) {
            auto emitItem = [&](uint32_t ord, int32_t idx) {
                const uint32_t bin = ord >> 20;
                if (bin > pivotBin) {
                    const uint32_t pos = atomicAdd(&shHiCount, 1u);
                    outBuf[pos] = idx;
                } else if (bin == pivotBin) {
                    const uint32_t pos = atomicAdd(&shCandCount, 1u);
                    sm.cand.candKey[pos] = ord;
                    sm.cand.candIdx[pos] = idx;
                }
            };
            if (aligned16) {
                for (int i = tid; i < vecCount; i += THREADS) {
                    const float4 v = row4[i];
                    const int base = i << 2;
                    emitItem(Qwen4QSAOrderedFloatBits(v.x), base + 0);
                    emitItem(Qwen4QSAOrderedFloatBits(v.y), base + 1);
                    emitItem(Qwen4QSAOrderedFloatBits(v.z), base + 2);
                    emitItem(Qwen4QSAOrderedFloatBits(v.w), base + 3);
                }
                const int tailBase = vecCount << 2;
                if (tailBase + tid < rowBlocks) {
                    emitItem(Qwen4QSAOrderedFloatBits(row[tailBase + tid]), tailBase + tid);
                }
            } else {
                for (int i = tid; i < rowBlocks; i += THREADS) {
                    emitItem(Qwen4QSAOrderedFloatBits(row[i]), i);
                }
            }
            __syncthreads();

            const uint32_t candN = shCandCount;
            const uint32_t need = (uint32_t)selectedK - shHiCount;

            if (need == candN) {
                for (uint32_t i = tid; i < candN; i += THREADS) {
                    outBuf[shHiCount + i] = sm.cand.candIdx[i];
                }
            } else {
                if (tid == 0) { shPrefix = pivotBin << 20; shRem = need; }
                __syncthreads();
                constexpr int shifts[3] = {16, 8, 0};
                constexpr uint32_t masks[3] = {0xfff00000u, 0xffff0000u, 0xffffff00u};
                constexpr uint32_t bitMask[3] = {0x0fu, 0xffu, 0xffu};
#pragma unroll
                for (int r = 0; r < 3; ++r) {
                    const int nb = (r == 0) ? 16 : 256;
                    if (tid < nb) subHist[tid] = 0;
                    __syncthreads();
                    const uint32_t curP = shPrefix;
                    const uint32_t curRem = shRem;
                    for (uint32_t i = tid; i < candN; i += THREADS) {
                        const uint32_t k = sm.cand.candKey[i];
                        if ((k & masks[r]) == curP) atomicAdd(&subHist[(k >> shifts[r]) & bitMask[r]], 1u);
                    }
                    __syncthreads();
                    const int b = (nb - 1) - tid;
                    const uint32_t c = (tid < nb) ? subHist[b] : 0u;
                    uint32_t hi = 0;
                    cub::BlockScan<uint32_t, THREADS>(scan).ExclusiveSum(c, hi);
                    if (tid < nb && hi < curRem && hi + c >= curRem) {
                        shPrefix = curP | ((uint32_t)b << shifts[r]);
                        shRem = curRem - hi;
                    }
                    __syncthreads();
                }
                const uint32_t pivot = shPrefix;
                if (tid == 0) shBucketCount = 0;
                __syncthreads();
                for (uint32_t i = tid; i < candN; i += THREADS) {
                    const uint32_t k = sm.cand.candKey[i];
                    if (k > pivot) {
                        const uint32_t pos = atomicAdd(&shHiCount, 1u);
                        outBuf[pos] = sm.cand.candIdx[i];
                    } else if (k == pivot) {
                        atomicAdd(&shBucketCount, 1u);
                    }
                }
                __syncthreads();
                const uint32_t tiesNeeded = (uint32_t)selectedK - shHiCount;
                const uint32_t eqCount = shBucketCount;
                if (tiesNeeded > 0) {
                    if (tiesNeeded == eqCount) {
                        for (uint32_t i = tid; i < candN; i += THREADS) {
                            if (sm.cand.candKey[i] == pivot) {
                                const uint32_t pos = atomicAdd(&shHiCount, 1u);
                                outBuf[pos] = sm.cand.candIdx[i];
                            }
                        }
                    } else {
                        for (uint32_t i = tid; i < candN; i += THREADS) {
                            sm.cand.candKey[i] = (sm.cand.candKey[i] == pivot)
                                ? (uint32_t)sm.cand.candIdx[i] : 0xffffffffu;
                        }
                        __syncthreads();
                        if (tid == 0) { shPrefix = 0; shRem = tiesNeeded; }
                        __syncthreads();
                        for (int r = 0; r < 4; ++r) {
                            const int shift = 24 - r * 8;
                            const uint32_t mask = (r == 0) ? 0u : (~0u << (32 - r * 8));
                            if (tid < 256) subHist[tid] = 0;
                            __syncthreads();
                            const uint32_t curP = shPrefix;
                            const uint32_t curRem = shRem;
                            for (uint32_t i = tid; i < candN; i += THREADS) {
                                const uint32_t idx = sm.cand.candKey[i];
                                if (idx != 0xffffffffu && (idx & mask) == curP) {
                                    atomicAdd(&subHist[(idx >> shift) & 0xffu], 1u);
                                }
                            }
                            __syncthreads();
                            const uint32_t c = (tid < 256) ? subHist[tid] : 0u;
                            uint32_t lo = 0;
                            cub::BlockScan<uint32_t, THREADS>(scan).ExclusiveSum(c, lo);
                            if (tid < 256 && lo < curRem && lo + c >= curRem) {
                                shPrefix = curP | ((uint32_t)tid << shift);
                                shRem = curRem - lo;
                            }
                            __syncthreads();
                        }
                        const uint32_t cutoffIdx = shPrefix;
                        for (uint32_t i = tid; i < candN; i += THREADS) {
                            const uint32_t idx = sm.cand.candKey[i];
                            if (idx <= cutoffIdx) {
                                const uint32_t pos = atomicAdd(&shHiCount, 1u);
                                outBuf[pos] = (int32_t)idx;
                            }
                        }
                    }
                }
            }
            __syncthreads();
            if (tid >= selectedK) outBuf[tid] = 0x7fffffff;
            __syncthreads();
            for (int k = 2; k <= 512; k <<= 1) {
                for (int j = k >> 1; j > 0; j >>= 1) {
                    const int ixj = tid ^ j;
                    if (ixj > tid) {
                        const int32_t a = outBuf[tid];
                        const int32_t b = outBuf[ixj];
                        const bool asc = ((tid & k) == 0);
                        if ((a > b) == asc) { outBuf[tid] = b; outBuf[ixj] = a; }
                    }
                    __syncthreads();
                }
            }
            if (tid < selectedK) output[tid] = outBuf[tid];
            return;
        }

        // Fast vectorized fallback when pivot bin exceeds MAX_CAND (e.g. ReLU=0 or tied rows).
        if (tid == 0) {
            shPrefix = pivotBin << 20;
            shRem = (uint32_t)selectedK - shStrictHigher;
            shMinOrd = 0xffffffffu;
            shMaxOrd = 0u;
        }
        __syncthreads();
        const bool allExactZero = (pivotBin == 0x800u && shZeroCount == bucketCount);
        if (allExactZero) {
            if (tid == 0) shPrefix = 0x80000000u;
            __syncthreads();
        } else {
            // Pass 2a: 12-bit histogram on bits [19..8] using sm.hist[4096] + min/max check.
#pragma unroll
            for (int i = tid; i < BINS; i += THREADS) sm.hist[i] = 0;
            __syncthreads();
            const uint32_t curP12 = shPrefix;
            const uint32_t curRem12 = shRem;
            uint32_t lMin = 0xffffffffu, lMax = 0u;
            auto acc12 = [&](uint32_t ord) {
                if ((ord & 0xfff00000u) == curP12) {
                    lMin = min(lMin, ord);
                    lMax = max(lMax, ord);
                    atomicAdd(&sm.hist[(ord >> 8) & 0xfffu], 1u);
                }
            };
            if (aligned16) {
                for (int i = tid; i < vecCount; i += THREADS) {
                    const float4 v = row4[i];
                    const uint32_t o0 = Qwen4QSAOrderedFloatBits(v.x);
                    const uint32_t o1 = Qwen4QSAOrderedFloatBits(v.y);
                    const uint32_t o2 = Qwen4QSAOrderedFloatBits(v.z);
                    const uint32_t o3 = Qwen4QSAOrderedFloatBits(v.w);
                    if (o0 == o1 && o1 == o2 && o2 == o3) {
                        if ((o0 & 0xfff00000u) == curP12) {
                            lMin = min(lMin, o0);
                            lMax = max(lMax, o0);
                            const uint32_t b = (o0 >> 8) & 0xfffu;
                            const unsigned m = __match_any_sync(__activemask(), b);
                            if (lane == (__ffs(m) - 1)) atomicAdd(&sm.hist[b], 4u * __popc(m));
                        }
                    } else {
                        acc12(o0); acc12(o1); acc12(o2); acc12(o3);
                    }
                }
                const int tailBase = vecCount << 2;
                if (tailBase + tid < rowBlocks) acc12(Qwen4QSAOrderedFloatBits(row[tailBase + tid]));
            } else {
                for (int i = tid; i < rowBlocks; i += THREADS) acc12(Qwen4QSAOrderedFloatBits(row[i]));
            }
            for (int off = 16; off > 0; off >>= 1) {
                lMin = min(lMin, __shfl_down_sync(0xffffffffu, lMin, off));
                lMax = max(lMax, __shfl_down_sync(0xffffffffu, lMax, off));
            }
            if (lane == 0) {
                if (lMin != 0xffffffffu) atomicMin(&shMinOrd, lMin);
                if (lMax != 0u) atomicMax(&shMaxOrd, lMax);
            }
            __syncthreads();
            if (shMinOrd == shMaxOrd) {
                if (tid == 0) shPrefix = shMinOrd;
                __syncthreads();
            } else {
                uint32_t lSum = 0;
#pragma unroll
                for (int j = 0; j < BPT; ++j) {
                    vals[j] = sm.hist[baseBin - j];
                    lSum += vals[j];
                }
                uint32_t pref = 0;
                cub::BlockScan<uint32_t, THREADS>(scan).ExclusiveSum(lSum, pref);
                if (pref < curRem12 && pref + lSum >= curRem12) {
                    uint32_t acc = pref;
#pragma unroll
                    for (int j = 0; j < BPT; ++j) {
                        const uint32_t c = vals[j];
                        if (acc < curRem12 && acc + c >= curRem12) {
                            shPrefix = curP12 | ((uint32_t)(baseBin - j) << 8);
                            shStrictHigher += acc;
                            shRem = curRem12 - acc;
                            break;
                        }
                        acc += c;
                    }
                }
                __syncthreads();
                // Pass 2b: 8-bit histogram on bits [7..0] using subHist[256].
                if (tid < 256) subHist[tid] = 0;
                __syncthreads();
                const uint32_t curP8 = shPrefix;
                const uint32_t curRem8 = shRem;
                auto acc8 = [&](uint32_t ord) {
                    if ((ord & 0xffffff00u) == curP8) {
                        const uint32_t b = ord & 0xffu;
                        const unsigned m = __match_any_sync(__activemask(), b);
                        if (lane == (__ffs(m) - 1)) atomicAdd(&subHist[b], __popc(m));
                    }
                };
                if (aligned16) {
                    for (int i = tid; i < vecCount; i += THREADS) {
                        const float4 v = row4[i];
                        acc8(Qwen4QSAOrderedFloatBits(v.x));
                        acc8(Qwen4QSAOrderedFloatBits(v.y));
                        acc8(Qwen4QSAOrderedFloatBits(v.z));
                        acc8(Qwen4QSAOrderedFloatBits(v.w));
                    }
                    const int tailBase = vecCount << 2;
                    if (tailBase + tid < rowBlocks) acc8(Qwen4QSAOrderedFloatBits(row[tailBase + tid]));
                } else {
                    for (int i = tid; i < rowBlocks; i += THREADS) acc8(Qwen4QSAOrderedFloatBits(row[i]));
                }
                __syncthreads();
                const int b8 = 255 - tid;
                const uint32_t c8 = (tid < 256) ? subHist[b8] : 0u;
                uint32_t hi8 = 0;
                cub::BlockScan<uint32_t, THREADS>(scan).ExclusiveSum(c8, hi8);
                if (tid < 256 && hi8 < curRem8 && hi8 + c8 >= curRem8) {
                    shPrefix = curP8 | (uint32_t)b8;
                    shStrictHigher += hi8;
                    shRem = curRem8 - hi8;
                }
                __syncthreads();
            }
        }
        const uint32_t pivot = shPrefix;
        if (selectedK <= 512) {
            const uint32_t tiesNeeded = (uint32_t)selectedK - shStrictHigher;
            if (tid == 0) { shHiCount = 0; shTiesTaken = 0; }
            __syncthreads();
            for (int base = 0; base < rowBlocks; base += THREADS) {
                const int b = base + tid;
                const bool valid = (b < rowBlocks);
                const uint32_t ord = valid ? Qwen4QSAOrderedFloatBits(row[b]) : 0u;
                if (valid && ord > pivot) {
                    const uint32_t pos = atomicAdd(&shHiCount, 1u);
                    outBuf[pos] = b;
                }
                const uint32_t taken = shTiesTaken;
                if (taken < tiesNeeded) {
                    const uint32_t needTies = tiesNeeded - taken;
                    const bool isEq = valid && (ord == pivot);
                    const uint32_t m = __ballot_sync(0xffffffffu, isEq);
                    if (lane == 0) shWarpEqual[warp] = __popc(m);
                    __syncthreads();
                    if (warp == 0) {
                        uint32_t c = (lane < WARPS) ? shWarpEqual[lane] : 0u;
                        uint32_t sum = c;
#pragma unroll
                        for (int s = 1; s < WARPS; s <<= 1) {
                            uint32_t v = __shfl_up_sync(0xffffffffu, sum, s);
                            if (lane >= s) sum += v;
                        }
                        if (lane < WARPS) shWarpOff[lane] = sum - c;
                        if (lane == WARPS - 1) shWarpChosen[0] = sum;
                    }
                    __syncthreads();
                    if (isEq) {
                        const uint32_t rk = shWarpOff[warp] + __popc(m & ((1u << lane) - 1u));
                        if (rk < needTies) {
                            const uint32_t pos = atomicAdd(&shHiCount, 1u);
                            outBuf[pos] = b;
                        }
                    }
                    if (tid == 0) shTiesTaken = taken + min(shWarpChosen[0], needTies);
                    __syncthreads();
                    if (shHiCount >= (uint32_t)selectedK) break;
                }
            }
            __syncthreads();
            if (tid >= selectedK) outBuf[tid] = 0x7fffffff;
            __syncthreads();
            for (int k = 2; k <= 512; k <<= 1) {
                for (int j = k >> 1; j > 0; j >>= 1) {
                    const int ixj = tid ^ j;
                    if (ixj > tid) {
                        const int32_t a = outBuf[tid];
                        const int32_t b = outBuf[ixj];
                        const bool asc = ((tid & k) == 0);
                        if ((a > b) == asc) { outBuf[tid] = b; outBuf[ixj] = a; }
                    }
                    __syncthreads();
                }
            }
            if (tid < selectedK) output[tid] = outBuf[tid];
            return;
        }
        const int items = (rowBlocks + THREADS - 1) / THREADS;
        const int begin = warp * items * 32 + lane;
        uint32_t higher = 0, equal = 0;
        for (int item = 0; item < items; ++item) {
            const int b = begin + item * 32;
            if (b < rowBlocks) {
                const uint32_t ord = Qwen4QSAOrderedFloatBits(row[b]);
                higher += (ord > pivot);
                equal += (ord == pivot);
            }
        }
        for (int offset = 16; offset > 0; offset /= 2) {
            higher += __shfl_down_sync(0xffffffffu, higher, offset);
            equal += __shfl_down_sync(0xffffffffu, equal, offset);
        }
        if (lane == 0) { shWarpHigher[warp] = higher; shWarpEqual[warp] = equal; }
        __syncthreads();
        if (tid == 0) {
            uint32_t ht = 0;
            for (int w = 0; w < WARPS; ++w) ht += shWarpHigher[w];
            uint32_t prem = (uint32_t)selectedK - ht, off = 0;
            for (int w = 0; w < WARPS; ++w) {
                const uint32_t ch = min(shWarpEqual[w], prem);
                shWarpChosen[w] = ch;
                shWarpOff[w] = off;
                off += shWarpHigher[w] + ch;
                prem -= ch;
            }
        }
        __syncthreads();
        uint32_t off = shWarpOff[warp], prem = shWarpChosen[warp];
        const uint32_t lowerLanes = (1u << lane) - 1u;
        for (int item = 0; item < items; ++item) {
            const int b = begin + item * 32;
            const uint32_t ord = b < rowBlocks ? Qwen4QSAOrderedFloatBits(row[b]) : 0u;
            const uint32_t eqMask = __ballot_sync(0xffffffffu, b < rowBlocks && ord == pivot);
            const bool chosen = b < rowBlocks &&
                (ord > pivot || (ord == pivot && __popc(eqMask & lowerLanes) < prem));
            const uint32_t chMask = __ballot_sync(0xffffffffu, chosen);
            if (chosen) output[off + __popc(chMask & lowerLanes)] = b;
            off += __popc(chMask);
            prem -= min(prem, (uint32_t)__popc(eqMask));
        }
#else
        Qwen4QSARadixSelectRow<0, THREADS>(row, output, rowBlocks, selectedK);
#endif
    }

    template <int THREADS = 512, int MAX_CAND = 2048>
    __global__ __launch_bounds__(THREADS, 2) void Qwen4QSARadixSelectFast2PassKernel(
            const float * __restrict__ scores, int32_t * __restrict__ selectedBlocks,
            int rows, int blocks, int selectedK,
            int queryStart, int compressRatio,
            const int32_t *decodeMeta) {
        const int rowIndex = blockIdx.x;
        if (rowIndex >= rows) return;
        const float *row = scores + (uint64_t)rowIndex * blocks;
        int32_t *output = selectedBlocks + (uint64_t)rowIndex * selectedK;
        const int dynamicQueryStart =
            queryStart == -2 && decodeMeta != nullptr ? decodeMeta[0] : queryStart;
        const int rowBlocks = dynamicQueryStart >= 0
            ? (dynamicQueryStart + rowIndex + 1) / compressRatio
            : (decodeMeta == nullptr ? blocks : (decodeMeta[0] + 1) / compressRatio);
        Qwen4QSARadixSelectFast2PassRow<THREADS, MAX_CAND>(row, output, rowBlocks, selectedK);
    }

    template <int THREADS>
    __device__ __forceinline__ uint32_t Qwen4QsaBlockScanExcl(
            uint32_t val, uint32_t *warpTotals, int tid) {
        const int lane = tid & 31;
        const int warp = tid >> 5;
        uint32_t x = val;
#pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            uint32_t y = __shfl_up_sync(0xffffffffu, x, d);
            if (lane >= d) x += y;
        }
        if (lane == 31) warpTotals[warp] = x;
        __syncthreads();
        if (warp == 0) {
            constexpr int NW = THREADS / 32;
            uint32_t w = (lane < NW) ? warpTotals[lane] : 0u;
#pragma unroll
            for (int d = 1; d < NW; d <<= 1) {
                uint32_t y = __shfl_up_sync(0xffffffffu, w, d);
                if (lane >= d) w += y;
            }
            if (lane < NW) warpTotals[lane] = w;
        }
        __syncthreads();
        return ((warp > 0) ? warpTotals[warp - 1] : 0u) + x - val;
    }

    // Warp-bitonic sort of 512 int32s using 256 threads (2 elems/thread, 6 SMEM stages).
    __device__ __forceinline__ void Qwen4QsaSort512Block256(
            int32_t *buf, int32_t *tmp, int tid) {
        int32_t v0 = buf[tid * 2];
        int32_t v1 = buf[tid * 2 + 1];
        const int lane = tid & 31;
        auto cmpSwap = [](int32_t &a, int32_t &b, bool asc) {
            if ((a > b) == asc) { int32_t t = a; a = b; b = t; }
        };
        cmpSwap(v0, v1, ((tid * 2) & 2) == 0);
#pragma unroll
        for (int k = 4; k <= 64; k <<= 1) {
            const bool asc = ((tid * 2) & k) == 0;
            for (int j = k >> 1; j >= 2; j >>= 1) {
                const int d = j >> 1;
                const bool keepMin = (asc != ((lane & d) != 0));
                int32_t o0 = __shfl_xor_sync(0xffffffffu, v0, d);
                int32_t o1 = __shfl_xor_sync(0xffffffffu, v1, d);
                v0 = keepMin ? min(v0, o0) : max(v0, o0);
                v1 = keepMin ? min(v1, o1) : max(v1, o1);
            }
            cmpSwap(v0, v1, asc);
        }
        int32_t *cur = buf, *nxt = tmp;
        cur[tid * 2] = v0;
        cur[tid * 2 + 1] = v1;
        __syncthreads();
        for (int k = 128; k <= 512; k <<= 1) {
            const bool asc = ((tid * 2) & k) == 0;
            for (int j = k >> 1; j >= 64; j >>= 1) {
                const int p0 = tid * 2;
                const int q0 = p0 ^ j;
                const bool keepMin = (asc != (p0 > q0));
                v0 = keepMin ? min(cur[p0], cur[q0]) : max(cur[p0], cur[q0]);
                v1 = keepMin ? min(cur[p0 + 1], cur[q0 + 1]) : max(cur[p0 + 1], cur[q0 + 1]);
                if (j > 64) {
                    nxt[p0] = v0;
                    nxt[p0 + 1] = v1;
                    __syncthreads();
                    int32_t *s = cur; cur = nxt; nxt = s;
                }
            }
#pragma unroll
            for (int d = 16; d >= 1; d >>= 1) {
                const bool keepMin = (asc != ((lane & d) != 0));
                int32_t o0 = __shfl_xor_sync(0xffffffffu, v0, d);
                int32_t o1 = __shfl_xor_sync(0xffffffffu, v1, d);
                v0 = keepMin ? min(v0, o0) : max(v0, o0);
                v1 = keepMin ? min(v1, o1) : max(v1, o1);
            }
            cmpSwap(v0, v1, asc);
            if (k < 512) {
                nxt[tid * 2] = v0;
                nxt[tid * 2 + 1] = v1;
                __syncthreads();
                int32_t *s = cur; cur = nxt; nxt = s;
            } else {
                buf[tid * 2] = v0;
                buf[tid * 2 + 1] = v1;
            }
        }
        __syncthreads();
    }

    // Warp-bitonic sort of 512 int32s using 512 threads (1 elem/thread, 10 SMEM stages).
    __device__ __forceinline__ void Qwen4QsaSort512Block512(
            int32_t *buf, int32_t *tmp, int tid, int selectedK) {
        const int lane = tid & 31;
        int32_t v = (tid < selectedK) ? buf[tid] : 0x7fffffff;
#pragma unroll
        for (int k = 2; k <= 32; k <<= 1) {
            const bool asc = (tid & k) == 0;
            for (int j = k >> 1; j > 0; j >>= 1) {
                const bool keepMin = (asc != ((lane & j) != 0));
                int32_t o = __shfl_xor_sync(0xffffffffu, v, j);
                v = keepMin ? min(v, o) : max(v, o);
            }
        }
        int32_t *cur = buf, *nxt = tmp;
        cur[tid] = v;
        __syncthreads();
        for (int k = 64; k <= 512; k <<= 1) {
            const bool asc = (tid & k) == 0;
            for (int j = k >> 1; j >= 32; j >>= 1) {
                const int ixj = tid ^ j;
                const bool keepMin = (asc != (tid > ixj));
                v = keepMin ? min(cur[tid], cur[ixj]) : max(cur[tid], cur[ixj]);
                if (j > 32) {
                    nxt[tid] = v;
                    __syncthreads();
                    int32_t *s = cur; cur = nxt; nxt = s;
                }
            }
#pragma unroll
            for (int j = 16; j > 0; j >>= 1) {
                const bool keepMin = (asc != ((lane & j) != 0));
                int32_t o = __shfl_xor_sync(0xffffffffu, v, j);
                v = keepMin ? min(v, o) : max(v, o);
            }
            if (k < 512) {
                nxt[tid] = v;
                __syncthreads();
                int32_t *s = cur; cur = nxt; nxt = s;
            } else {
                buf[tid] = v;
            }
        }
        __syncthreads();
    }

    // 1-pass register-resident radix select + fused index expansion (compressRatio==4,
    // selectedK<=512, rowBlocks<=THREADS*16). Uses ~6 KB SMEM (high occupancy),
    // exact smallest-index tie-breaking, and eliminates selectedBlocks + ExpandIndices.
    template <int THREADS, int ITEMS = 16>
    __global__ __launch_bounds__(THREADS, 2) void Qwen4QSARadixSelectCompactRegFusedKernel(
            const float * __restrict__ scores, int32_t * __restrict__ indices,
            int rows, int scoreCapacity, int selectedK, int outputWidth,
            int queryStart, int keyLength) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        const int rowIdx = blockIdx.x;
        if (rowIdx >= rows) return;
        const int tid = threadIdx.x;
        const int lane = tid & 31;

        const int visibleLength = queryStart >= 0 ? (queryStart + rowIdx + 1) : keyLength;
        const int rowBlocks = visibleLength >> 2;
        int32_t *dst = indices + uint64_t(rowIdx) * outputWidth;

        if (rowBlocks <= selectedK) {
            for (int col = tid; col < outputWidth; col += THREADS) {
                dst[col] = (col < visibleLength) ? col : -1;
            }
            return;
        }

        __shared__ uint32_t hist[1024];
        __shared__ int32_t outBuf[512];
        __shared__ uint32_t warpTotals[THREADS / 32];
        __shared__ uint32_t shPrefix, shRem, shBucket, shHiCount, shHasNeg;

        for (int i = tid; i < 1024; i += THREADS) hist[i] = 0;
        if (tid == 0) { shHasNeg = 0; shHiCount = 0; }
        __syncthreads();

        const float *row = scores + uint64_t(rowIdx) * scoreCapacity;
        const int vecCount = rowBlocks >> 2;
        const float4 *row4 = reinterpret_cast<const float4 *>(row);
        const bool aligned16 = (reinterpret_cast<uintptr_t>(row) & 15u) == 0u;
        const int tailBase = vecCount << 2;
        const bool hasTail = aligned16 && (tailBase < rowBlocks);

        uint32_t regOrd[ITEMS];
        uint32_t tailOrd = 0u;
        uint32_t localNeg = 0u;

        auto bin10 = [&](uint32_t o) -> uint32_t {
            if (o < 0x80000000u) { localNeg = 1u; return 0u; }
            return (o >> 21) & 0x3FFu;
        };

        if (aligned16) {
#pragma unroll
            for (int g = 0; g < ITEMS / 4; ++g) {
                const int vi = tid + g * THREADS;
                if (vi < vecCount) {
                    const float4 v = row4[vi];
                    const uint32_t o0 = Qwen4QSAOrderedFloatBits(v.x);
                    const uint32_t o1 = Qwen4QSAOrderedFloatBits(v.y);
                    const uint32_t o2 = Qwen4QSAOrderedFloatBits(v.z);
                    const uint32_t o3 = Qwen4QSAOrderedFloatBits(v.w);
                    regOrd[g * 4 + 0] = o0;
                    regOrd[g * 4 + 1] = o1;
                    regOrd[g * 4 + 2] = o2;
                    regOrd[g * 4 + 3] = o3;
                    const uint32_t b0 = bin10(o0), b1 = bin10(o1), b2 = bin10(o2), b3 = bin10(o3);
                    if (b0 == b1 && b1 == b2 && b2 == b3) {
                        const unsigned m = __match_any_sync(__activemask(), b0);
                        if (lane == (__ffs(m) - 1)) atomicAdd(&hist[b0], 4u * __popc(m));
                    } else {
                        atomicAdd(&hist[b0], 1u);
                        atomicAdd(&hist[b1], 1u);
                        atomicAdd(&hist[b2], 1u);
                        atomicAdd(&hist[b3], 1u);
                    }
                } else {
                    regOrd[g * 4 + 0] = regOrd[g * 4 + 1] = regOrd[g * 4 + 2] = regOrd[g * 4 + 3] = 0u;
                }
            }
            if (hasTail && tailBase + tid < rowBlocks) {
                tailOrd = Qwen4QSAOrderedFloatBits(row[tailBase + tid]);
                atomicAdd(&hist[bin10(tailOrd)], 1u);
            }
        } else {
            for (int g = 0; g < ITEMS; ++g) {
                const int idx = tid + g * THREADS;
                if (idx < rowBlocks) {
                    const uint32_t o = Qwen4QSAOrderedFloatBits(row[idx]);
                    regOrd[g] = o;
                    atomicAdd(&hist[bin10(o)], 1u);
                } else {
                    regOrd[g] = 0u;
                }
            }
        }
        if (localNeg) atomicOr(&shHasNeg, 1u);
        __syncthreads();

        constexpr int BPT = 1024 / THREADS;
        const int baseBin = 1023 - tid * BPT;
        uint32_t lSum = 0, bv[BPT];
#pragma unroll
        for (int j = 0; j < BPT; ++j) {
            bv[j] = hist[baseBin - j];
            lSum += bv[j];
        }
        const uint32_t pfx = Qwen4QsaBlockScanExcl<THREADS>(lSum, warpTotals, tid);
        if (pfx < (uint32_t)selectedK && pfx + lSum >= (uint32_t)selectedK) {
            uint32_t acc = pfx;
#pragma unroll
            for (int j = 0; j < BPT; ++j) {
                if (acc < (uint32_t)selectedK && acc + bv[j] >= (uint32_t)selectedK) {
                    const uint32_t pb = baseBin - j;
                    shPrefix = (0x400u | pb) << 21;
                    shRem = (uint32_t)selectedK - acc;
                    shBucket = bv[j];
                    break;
                }
                acc += bv[j];
            }
        }
        __syncthreads();

        if (shHasNeg && shPrefix == 0x80000000u) {
            if (tid == 0) { shPrefix = 0; shRem = (uint32_t)selectedK; shBucket = (uint32_t)rowBlocks; }
            __syncthreads();
            for (int r = 0; r < 4; ++r) {
                if (shBucket <= 1u || shRem == shBucket) break;
                const int sh = 24 - r * 8;
                const uint32_t msk = (r == 0) ? 0u : (~0u << (32 - r * 8));
                if (tid < 256) hist[tid] = 0;
                __syncthreads();
                const uint32_t cp = shPrefix, cr = shRem;
                if (aligned16) {
#pragma unroll
                    for (int g = 0; g < ITEMS / 4; ++g) {
                        if (tid + g * THREADS < vecCount) {
#pragma unroll
                            for (int c = 0; c < 4; ++c) {
                                const uint32_t o = regOrd[g * 4 + c];
                                if ((o & msk) == cp) atomicAdd(&hist[(o >> sh) & 0xFFu], 1u);
                            }
                        }
                    }
                    if (hasTail && tailBase + tid < rowBlocks && (tailOrd & msk) == cp)
                        atomicAdd(&hist[(tailOrd >> sh) & 0xFFu], 1u);
                } else {
                    for (int g = 0; g < ITEMS; ++g)
                        if (tid + g * THREADS < rowBlocks && (regOrd[g] & msk) == cp)
                            atomicAdd(&hist[(regOrd[g] >> sh) & 0xFFu], 1u);
                }
                __syncthreads();
                const int b = 255 - tid;
                const uint32_t cv = (tid < 256) ? hist[b] : 0u;
                const uint32_t hi = Qwen4QsaBlockScanExcl<THREADS>(cv, warpTotals, tid);
                if (tid < 256 && hi < cr && hi + cv >= cr) {
                    shPrefix = cp | (uint32_t(b) << sh);
                    shRem = cr - hi;
                    shBucket = cv;
                }
                __syncthreads();
            }
        } else {
            constexpr int shifts[3] = {14, 7, 0};
            constexpr uint32_t masks[3] = {0xFFE00000u, 0xFFFFC000u, 0xFFFFFF80u};
#pragma unroll
            for (int r = 0; r < 3; ++r) {
                if (shBucket <= 1u || shRem == shBucket) break;
                if (tid < 128) hist[tid] = 0;
                __syncthreads();
                const uint32_t cp = shPrefix, cr = shRem;
                if (aligned16) {
#pragma unroll
                    for (int g = 0; g < ITEMS / 4; ++g) {
                        if (tid + g * THREADS < vecCount) {
#pragma unroll
                            for (int c = 0; c < 4; ++c) {
                                const uint32_t o = regOrd[g * 4 + c];
                                if ((o & masks[r]) == cp) atomicAdd(&hist[(o >> shifts[r]) & 0x7Fu], 1u);
                            }
                        }
                    }
                    if (hasTail && tailBase + tid < rowBlocks && (tailOrd & masks[r]) == cp)
                        atomicAdd(&hist[(tailOrd >> shifts[r]) & 0x7Fu], 1u);
                } else {
                    for (int g = 0; g < ITEMS; ++g)
                        if (tid + g * THREADS < rowBlocks && (regOrd[g] & masks[r]) == cp)
                            atomicAdd(&hist[(regOrd[g] >> shifts[r]) & 0x7Fu], 1u);
                }
                __syncthreads();
                const int b = 127 - tid;
                const uint32_t cv = (tid < 128) ? hist[b] : 0u;
                const uint32_t hi = Qwen4QsaBlockScanExcl<THREADS>(cv, warpTotals, tid);
                if (tid < 128 && hi < cr && hi + cv >= cr) {
                    shPrefix = cp | (uint32_t(b) << shifts[r]);
                    shRem = cr - hi;
                    shBucket = cv;
                }
                __syncthreads();
            }
        }

        const uint32_t pivot = shPrefix;
        const bool takeAllGe = (shRem == shBucket);
        const uint32_t tiesNeeded = takeAllGe ? 0u : shRem;
        const uint32_t laneMaskLt = (1u << lane) - 1u;

        auto emitHi = [&](bool take, int32_t idx) {
            const unsigned m = __ballot_sync(0xffffffffu, take);
            if (m) {
                uint32_t base = 0;
                if (lane == 0) base = atomicAdd(&shHiCount, __popc(m));
                base = __shfl_sync(0xffffffffu, base, 0);
                if (take) outBuf[base + __popc(m & laneMaskLt)] = idx;
            }
        };

        if (aligned16) {
#pragma unroll
            for (int g = 0; g < ITEMS / 4; ++g) {
                const int vi = tid + g * THREADS;
                const bool vOk = vi < vecCount;
                const int base = vi << 2;
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const uint32_t o = regOrd[g * 4 + c];
                    emitHi(vOk && (takeAllGe ? (o >= pivot) : (o > pivot)), base + c);
                }
            }
            if (hasTail) {
                const bool vOk = tailBase + tid < rowBlocks;
                emitHi(vOk && (takeAllGe ? (tailOrd >= pivot) : (tailOrd > pivot)), tailBase + tid);
            }
        } else {
            for (int g = 0; g < ITEMS; ++g) {
                const int idx = tid + g * THREADS;
                const uint32_t o = regOrd[g];
                emitHi((idx < rowBlocks) && (takeAllGe ? (o >= pivot) : (o > pivot)), idx);
            }
        }
        __syncthreads();

        if (tiesNeeded > 0) {
            if (tid == 0) { shPrefix = 0; shRem = tiesNeeded; }
            __syncthreads();
            for (int r = 0; r < 2; ++r) {
                const int sh = 7 - r * 7;
                const uint32_t msk = (r == 0) ? 0u : 0xFFFFFF80u;
                if (tid < 128) hist[tid] = 0;
                __syncthreads();
                const uint32_t cp = shPrefix, cr = shRem;
                if (aligned16) {
#pragma unroll
                    for (int g = 0; g < ITEMS / 4; ++g) {
                        const int vi = tid + g * THREADS;
                        if (vi < vecCount) {
                            const int base = vi << 2;
#pragma unroll
                            for (int c = 0; c < 4; ++c)
                                if (regOrd[g * 4 + c] == pivot && (((uint32_t)(base + c)) & msk) == cp)
                                    atomicAdd(&hist[((base + c) >> sh) & 0x7Fu], 1u);
                        }
                    }
                    if (hasTail && tailBase + tid < rowBlocks && tailOrd == pivot && (((uint32_t)(tailBase + tid)) & msk) == cp)
                        atomicAdd(&hist[((tailBase + tid) >> sh) & 0x7Fu], 1u);
                } else {
                    for (int g = 0; g < ITEMS; ++g) {
                        const int idx = tid + g * THREADS;
                        if (idx < rowBlocks && regOrd[g] == pivot && (((uint32_t)idx) & msk) == cp)
                            atomicAdd(&hist[(idx >> sh) & 0x7Fu], 1u);
                    }
                }
                __syncthreads();
                const uint32_t cv = (tid < 128) ? hist[tid] : 0u;
                const uint32_t lo = Qwen4QsaBlockScanExcl<THREADS>(cv, warpTotals, tid);
                if (tid < 128 && lo < cr && lo + cv >= cr) {
                    shPrefix = cp | (uint32_t(tid) << sh);
                    shRem = cr - lo;
                }
                __syncthreads();
            }
            const int32_t cutoff = (int32_t)shPrefix;
            if (aligned16) {
#pragma unroll
                for (int g = 0; g < ITEMS / 4; ++g) {
                    const int vi = tid + g * THREADS;
                    const bool vOk = vi < vecCount;
                    const int base = vi << 2;
#pragma unroll
                    for (int c = 0; c < 4; ++c)
                        emitHi(vOk && regOrd[g * 4 + c] == pivot && (base + c) <= cutoff, base + c);
                }
                if (hasTail)
                    emitHi((tailBase + tid < rowBlocks) && tailOrd == pivot && (tailBase + tid) <= cutoff, tailBase + tid);
            } else {
                for (int g = 0; g < ITEMS; ++g) {
                    const int idx = tid + g * THREADS;
                    emitHi((idx < rowBlocks) && regOrd[g] == pivot && idx <= cutoff, idx);
                }
            }
            __syncthreads();
        }

        if constexpr (THREADS == 256) {
            if (tid * 2 >= selectedK) outBuf[tid * 2] = 0x7fffffff;
            if (tid * 2 + 1 >= selectedK) outBuf[tid * 2 + 1] = 0x7fffffff;
            __syncthreads();
            Qwen4QsaSort512Block256(outBuf, reinterpret_cast<int32_t *>(hist), tid);
        } else {
            Qwen4QsaSort512Block512(outBuf, reinterpret_cast<int32_t *>(hist), tid, selectedK);
        }

        const int selectedTokens = selectedK << 2;
        const int remainder = visibleLength - (rowBlocks << 2);
        for (int col = tid; col < selectedTokens; col += THREADS) {
            dst[col] = (outBuf[col >> 2] << 2) | (col & 3);
        }
        if (tid < outputWidth - selectedTokens) {
            dst[selectedTokens + tid] = (tid < remainder) ? ((rowBlocks << 2) + tid) : -1;
        }
#endif
    }

    // 2-pass streaming radix select + fused index expansion for long contexts
    // (rowBlocks > 8192, e.g. 64K/128K/200K, compressRatio==4, selectedK<=512).
    // Uses 2048-bin positive-fast histogram, warp-ballot scatter, 10-stage
    // warp-bitonic sort, and fused coalesced indices write.
    template <int THREADS = 512, int MAX_CAND = 2048>
    __global__ __launch_bounds__(THREADS, 2) void Qwen4QSARadixSelectStreamFusedKernel(
            const float * __restrict__ scores, int32_t * __restrict__ indices,
            int rows, int scoreCapacity, int selectedK, int outputWidth,
            int queryStart, int keyLength) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        const int rowIdx = blockIdx.x;
        if (rowIdx >= rows) return;
        const int tid = threadIdx.x;
        const int lane = tid & 31;

        const int visibleLength = queryStart >= 0 ? (queryStart + rowIdx + 1) : keyLength;
        const int rowBlocks = visibleLength >> 2;
        int32_t *dst = indices + uint64_t(rowIdx) * outputWidth;

        if (rowBlocks <= selectedK) {
            for (int col = tid; col < outputWidth; col += THREADS) {
                dst[col] = (col < visibleLength) ? col : -1;
            }
            return;
        }

        // On Turing keep two CTAs in 64 KiB. Use finer bins for ordinary
        // positive scores, then resolve the remaining bits exactly. Clamped
        // end bins always take the full 32-bit selection path.
        constexpr bool fine = __CUDA_ARCH__ == 750;
        constexpr int BINS = 2048, candidates = fine ? 3072 : MAX_CAND;
        constexpr int tagShift = fine ? 16 : 20;
        constexpr uint32_t tagBase = fine ? 0xbc00u : 0x800u;
        union SharedMem {
            uint32_t hist[BINS];
            struct {
                uint32_t candKey[candidates];
                int32_t  candIdx[candidates];
            } cand;
        };
        __shared__ SharedMem sm;
        __shared__ uint32_t subHist[256];
        __shared__ int32_t outBuf[512];
        __shared__ uint32_t warpTotals[THREADS / 32];
        __shared__ uint32_t shPivotBin, shStrictHigher, shBucketCount, shHiCount, shCandCount;
        __shared__ uint32_t shPrefix, shRem, shHasNeg;

        for (int i = tid; i < BINS; i += THREADS) sm.hist[i] = 0;
        if (tid == 0) { shHasNeg = 0; shHiCount = 0; shCandCount = 0; }
        __syncthreads();

        const float *row = scores + uint64_t(rowIdx) * scoreCapacity;
        const int vecCount = rowBlocks >> 2;
        const float4 *row4 = reinterpret_cast<const float4 *>(row);
        const bool aligned16 = (reinterpret_cast<uintptr_t>(row) & 15u) == 0u;
        const int tailBase = vecCount << 2;
        uint32_t localNeg = 0u;

        auto bin11 = [&](uint32_t o) -> uint32_t {
            if constexpr (fine) return min(BINS - 1, max(0, int(o >> tagShift) - int(tagBase)));
            if (o < 0x80000000u) { localNeg = 1u; return 0u; }
            return (o >> 20) & 0x7FFu;
        };

        if (aligned16) {
            for (int vi = tid; vi < vecCount; vi += THREADS) {
                const float4 v = row4[vi];
                const uint32_t b0 = bin11(Qwen4QSAOrderedFloatBits(v.x));
                const uint32_t b1 = bin11(Qwen4QSAOrderedFloatBits(v.y));
                const uint32_t b2 = bin11(Qwen4QSAOrderedFloatBits(v.z));
                const uint32_t b3 = bin11(Qwen4QSAOrderedFloatBits(v.w));
                if (b0 == b1 && b1 == b2 && b2 == b3) {
                    const unsigned m = __match_any_sync(__activemask(), b0);
                    if (lane == (__ffs(m) - 1)) atomicAdd(&sm.hist[b0], 4u * __popc(m));
                } else {
                    atomicAdd(&sm.hist[b0], 1u);
                    atomicAdd(&sm.hist[b1], 1u);
                    atomicAdd(&sm.hist[b2], 1u);
                    atomicAdd(&sm.hist[b3], 1u);
                }
            }
            if (tailBase + tid < rowBlocks) {
                atomicAdd(&sm.hist[bin11(Qwen4QSAOrderedFloatBits(row[tailBase + tid]))], 1u);
            }
        } else {
            for (int i = tid; i < rowBlocks; i += THREADS) {
                atomicAdd(&sm.hist[bin11(Qwen4QSAOrderedFloatBits(row[i]))], 1u);
            }
        }
        if (localNeg) atomicOr(&shHasNeg, 1u);
        __syncthreads();

        constexpr int BPT = BINS / THREADS;
        const int baseBin = (BINS - 1) - tid * BPT;
        uint32_t lSum = 0, bv[BPT];
#pragma unroll
        for (int j = 0; j < BPT; ++j) {
            bv[j] = sm.hist[baseBin - j];
            lSum += bv[j];
        }
        const uint32_t pfx = Qwen4QsaBlockScanExcl<THREADS>(lSum, warpTotals, tid);
        if (pfx < (uint32_t)selectedK && pfx + lSum >= (uint32_t)selectedK) {
            uint32_t acc = pfx;
#pragma unroll
            for (int j = 0; j < BPT; ++j) {
                if (acc < (uint32_t)selectedK && acc + bv[j] >= (uint32_t)selectedK) {
                    shPivotBin = baseBin - j;
                    shStrictHigher = acc;
                    shBucketCount = bv[j];
                    break;
                }
                acc += bv[j];
            }
        }
        __syncthreads();

        const uint32_t pivotBin = shPivotBin;
        const uint32_t bucketCount = shBucketCount;
        const uint32_t laneMaskLt = (1u << lane) - 1u;

        auto emitBallotHi = [&](bool isHi, int32_t idx) {
            const unsigned m = __ballot_sync(0xffffffffu, isHi);
            if (m) {
                uint32_t base = 0;
                if (lane == 0) base = atomicAdd(&shHiCount, __popc(m));
                base = __shfl_sync(0xffffffffu, base, 0);
                if (isHi) outBuf[base + __popc(m & laneMaskLt)] = idx;
            }
        };
        auto emitBallotCand = [&](bool isEq, uint32_t ord, int32_t idx) {
            const unsigned m = __ballot_sync(0xffffffffu, isEq);
            if (m) {
                uint32_t base = 0;
                if (lane == 0) base = atomicAdd(&shCandCount, __popc(m));
                base = __shfl_sync(0xffffffffu, base, 0);
                if (isEq) {
                    const uint32_t p = base + __popc(m & laneMaskLt);
                    sm.cand.candKey[p] = ord;
                    sm.cand.candIdx[p] = idx;
                }
            }
        };

        const bool exactBin = fine ? pivotBin > 0 && pivotBin < BINS - 1 : pivotBin > 0 || !shHasNeg;
        if (bucketCount <= candidates && exactBin) {
            const uint32_t pivTag = tagBase + pivotBin;
            if (aligned16) {
                const int fullIters = (vecCount + THREADS - 1) / THREADS;
                for (int it = 0; it < fullIters; ++it) {
                    const int vi = tid + it * THREADS;
                    const bool ok = vi < vecCount;
                    const int base = vi << 2;
                    float4 v = ok ? row4[vi] : make_float4(0.f, 0.f, 0.f, 0.f);
                    const uint32_t o[4] = {
                        Qwen4QSAOrderedFloatBits(v.x), Qwen4QSAOrderedFloatBits(v.y),
                        Qwen4QSAOrderedFloatBits(v.z), Qwen4QSAOrderedFloatBits(v.w)
                    };
                    const uint32_t t0 = o[0] >> tagShift;
                    const uint32_t t1 = o[1] >> tagShift;
                    const uint32_t t2 = o[2] >> tagShift;
                    const uint32_t t3 = o[3] >> tagShift;
                    const uint32_t tMax = max(max(t0, t1), max(t2, t3));
                    if (__any_sync(0xffffffffu, ok && (tMax >= pivTag))) {
                        const uint32_t t[4] = {t0, t1, t2, t3};
#pragma unroll
                        for (int c = 0; c < 4; ++c) {
                            emitBallotHi(ok && (t[c] > pivTag), base + c);
                            emitBallotCand(ok && (t[c] == pivTag), o[c], base + c);
                        }
                    }
                }
                if (tailBase < rowBlocks) {
                    const bool ok = tailBase + tid < rowBlocks;
                    const uint32_t o = ok ? Qwen4QSAOrderedFloatBits(row[tailBase + tid]) : 0u;
                    const uint32_t tg = o >> tagShift;
                    if (__any_sync(0xffffffffu, ok && (tg >= pivTag))) {
                        emitBallotHi(ok && (tg > pivTag), tailBase + tid);
                        emitBallotCand(ok && (tg == pivTag), o, tailBase + tid);
                    }
                }
            } else {
                const int fullIters = (rowBlocks + THREADS - 1) / THREADS;
                for (int it = 0; it < fullIters; ++it) {
                    const int idx = tid + it * THREADS;
                    const bool ok = idx < rowBlocks;
                    const uint32_t o = ok ? Qwen4QSAOrderedFloatBits(row[idx]) : 0u;
                    const uint32_t tg = o >> tagShift;
                    emitBallotHi(ok && (tg > pivTag), idx);
                    emitBallotCand(ok && (tg == pivTag), o, idx);
                }
            }
            __syncthreads();

            const uint32_t candN = shCandCount;
            const uint32_t need = (uint32_t)selectedK - shHiCount;
            if (need == candN) {
                for (uint32_t i = tid; i < candN; i += THREADS)
                    outBuf[shHiCount + i] = sm.cand.candIdx[i];
            } else {
                if (tid == 0) { shPrefix = pivTag << tagShift; shRem = need; }
                __syncthreads();
                constexpr int shifts[3] = {16, 8, 0};
                constexpr uint32_t masks[3] = {0xfff00000u, 0xffff0000u, 0xffffff00u};
                constexpr uint32_t bitMask[3] = {0x0fu, 0xffu, 0xffu};
#pragma unroll
                for (int r = fine ? 1 : 0; r < 3; ++r) {
                    const int nb = (r == 0) ? 16 : 256;
                    if (tid < nb) subHist[tid] = 0;
                    __syncthreads();
                    const uint32_t curP = shPrefix, curRem = shRem;
                    for (uint32_t i = tid; i < candN; i += THREADS) {
                        const uint32_t k = sm.cand.candKey[i];
                        if ((k & masks[r]) == curP)
                            atomicAdd(&subHist[(k >> shifts[r]) & bitMask[r]], 1u);
                    }
                    __syncthreads();
                    const int b = (nb - 1) - tid;
                    const uint32_t c = (tid < nb) ? subHist[b] : 0u;
                    const uint32_t hi = Qwen4QsaBlockScanExcl<THREADS>(c, warpTotals, tid);
                    if (tid < nb && hi < curRem && hi + c >= curRem) {
                        shPrefix = curP | (uint32_t(b) << shifts[r]);
                        shRem = curRem - hi;
                    }
                    __syncthreads();
                }
                const uint32_t pivot = shPrefix;
                if (tid == 0) shBucketCount = 0;
                __syncthreads();
                for (uint32_t i = tid; i < candN; i += THREADS) {
                    const uint32_t k = sm.cand.candKey[i];
                    if (k > pivot) {
                        const uint32_t pos = atomicAdd(&shHiCount, 1u);
                        outBuf[pos] = sm.cand.candIdx[i];
                    } else if (k == pivot) {
                        atomicAdd(&shBucketCount, 1u);
                    }
                }
                __syncthreads();
                const uint32_t tiesNeeded = (uint32_t)selectedK - shHiCount;
                const uint32_t eqCount = shBucketCount;
                if (tiesNeeded > 0) {
                    if (tiesNeeded == eqCount) {
                        for (uint32_t i = tid; i < candN; i += THREADS) {
                            if (sm.cand.candKey[i] == pivot) {
                                const uint32_t pos = atomicAdd(&shHiCount, 1u);
                                outBuf[pos] = sm.cand.candIdx[i];
                            }
                        }
                    } else {
                        for (uint32_t i = tid; i < candN; i += THREADS) {
                            sm.cand.candKey[i] = (sm.cand.candKey[i] == pivot)
                                ? (uint32_t)sm.cand.candIdx[i] : 0xffffffffu;
                        }
                        __syncthreads();
                        if (tid == 0) { shPrefix = 0; shRem = tiesNeeded; }
                        __syncthreads();
                        for (int r = 0; r < 4; ++r) {
                            const int sh = 24 - r * 8;
                            const uint32_t msk = (r == 0) ? 0u : (~0u << (32 - r * 8));
                            if (tid < 256) subHist[tid] = 0;
                            __syncthreads();
                            const uint32_t curP = shPrefix, curRem = shRem;
                            for (uint32_t i = tid; i < candN; i += THREADS) {
                                const uint32_t idx = sm.cand.candKey[i];
                                if (idx != 0xffffffffu && (idx & msk) == curP)
                                    atomicAdd(&subHist[(idx >> sh) & 0xffu], 1u);
                            }
                            __syncthreads();
                            const uint32_t c = (tid < 256) ? subHist[tid] : 0u;
                            const uint32_t lo = Qwen4QsaBlockScanExcl<THREADS>(c, warpTotals, tid);
                            if (tid < 256 && lo < curRem && lo + c >= curRem) {
                                shPrefix = curP | (uint32_t(tid) << sh);
                                shRem = curRem - lo;
                            }
                            __syncthreads();
                        }
                        const uint32_t cutoffIdx = shPrefix;
                        for (uint32_t i = tid; i < candN; i += THREADS) {
                            const uint32_t idx = sm.cand.candKey[i];
                            if (idx <= cutoffIdx) {
                                const uint32_t pos = atomicAdd(&shHiCount, 1u);
                                outBuf[pos] = (int32_t)idx;
                            }
                        }
                    }
                }
            }
        } else {
            // Streaming radix fallback for overflow and saturated bins.
            if (tid == 0) { shPrefix = 0; shRem = (uint32_t)selectedK; }
            __syncthreads();
            for (int r = 0; r < 4; ++r) {
                const int sh = 24 - r * 8;
                const uint32_t msk = (r == 0) ? 0u : (~0u << (32 - r * 8));
                if (tid < 256) subHist[tid] = 0;
                __syncthreads();
                const uint32_t cp = shPrefix, cr = shRem;
                for (int i = tid; i < rowBlocks; i += THREADS) {
                    const uint32_t o = Qwen4QSAOrderedFloatBits(row[i]);
                    if ((o & msk) == cp) {
                        const unsigned tag = (o >> sh) & 0xffu;
                        const unsigned match = __match_any_sync(__activemask(), tag);
                        if (lane == __ffs(match) - 1) atomicAdd(&subHist[tag], __popc(match));
                    }
                }
                __syncthreads();
                const int b = 255 - tid;
                const uint32_t c = (tid < 256) ? subHist[b] : 0u;
                const uint32_t hi = Qwen4QsaBlockScanExcl<THREADS>(c, warpTotals, tid);
                if (tid < 256 && hi < cr && hi + c >= cr) {
                    shPrefix = cp | (uint32_t(b) << sh);
                    shRem = cr - hi;
                }
                __syncthreads();
            }
            const uint32_t pivot = shPrefix;
            const int fullIters = (rowBlocks + THREADS - 1) / THREADS;
            for (int it = 0; it < fullIters; ++it) {
                const int idx = tid + it * THREADS;
                const bool ok = idx < rowBlocks;
                const uint32_t o = ok ? Qwen4QSAOrderedFloatBits(row[idx]) : 0u;
                emitBallotHi(ok && (o > pivot), idx);
            }
            __syncthreads();
            // Walk ties in ascending logical order. The exclusive scan
            // includes one count per warp; the last lane sees the total.
            for (int it = 0; it < fullIters; ++it) {
                const int idx = tid + it * THREADS;
                const bool eq = idx < rowBlocks && Qwen4QSAOrderedFloatBits(row[idx]) == pivot;
                const unsigned bits = __ballot_sync(0xffffffffu, eq);
                const unsigned less = Qwen4QsaBlockScanExcl<THREADS>(lane == 0 ? __popc(bits) : 0,
                                                                     warpTotals, tid);
                const unsigned rank = __shfl_sync(0xffffffffu, less, 0) + __popc(bits & laneMaskLt);
                const unsigned base = shHiCount;
                if (eq && base + rank < selectedK) outBuf[base + rank] = idx;
                __syncthreads();
                if (tid == THREADS - 1) shHiCount += less;
                __syncthreads();
                if (shHiCount >= selectedK) break;
            }
        }
        __syncthreads();

        Qwen4QsaSort512Block512(outBuf, reinterpret_cast<int32_t *>(sm.hist), tid, selectedK);

        const int selectedTokens = selectedK << 2;
        const int remainder = visibleLength - (rowBlocks << 2);
        for (int col = tid; col < selectedTokens; col += THREADS) {
            dst[col] = (outBuf[col >> 2] << 2) | (col & 3);
        }
        if (tid < outputWidth - selectedTokens) {
            dst[selectedTokens + tid] = (tid < remainder) ? ((rowBlocks << 2) + tid) : -1;
        }
#endif
    }

    __global__ void Qwen4QSAExpandIndicesKernel(
            const int32_t *selectedBlocks, int32_t *indices,
            int rows, int selectedK, int compressRatio,
            int completeBlocks, int keyLength, int outputWidth,
            int queryStart, const int32_t *decodeMeta,
            const int32_t *pageTable = nullptr, int pageLen = 0) {
        const int dynamicQueryStart =
            queryStart == -2 && decodeMeta != nullptr
                ? decodeMeta[0] : queryStart;
        if (decodeMeta != nullptr) {
            keyLength = decodeMeta[0] + 1;
            completeBlocks = keyLength / compressRatio;
        }
        const uint64_t total = (uint64_t)rows * outputWidth;
        for (uint64_t item = (uint64_t)blockIdx.x * blockDim.x +
                             threadIdx.x;
             item < total; item += (uint64_t)blockDim.x * gridDim.x) {
            const int row = item / outputWidth;
            const int column = item - (uint64_t)row * outputWidth;
            const int visibleLength = dynamicQueryStart >= 0
                ? dynamicQueryStart + row + 1 : keyLength;
            const int rowBlocks = dynamicQueryStart >= 0
                ? visibleLength / compressRatio : completeBlocks;
            const int selectedTokens = min(selectedK, rowBlocks) *
                                       compressRatio;
            if (column < selectedTokens) {
                const int block = selectedBlocks[
                    (uint64_t)row * selectedK + column / compressRatio];
                indices[item] = block * compressRatio +
                                column % compressRatio;
            } else {
                const int tail = column - selectedTokens;
                const int remainder = visibleLength -
                                      rowBlocks * compressRatio;
                indices[item] = tail < remainder
                    ? rowBlocks * compressRatio + tail : -1;
            }
            if (pageTable != nullptr && indices[item] >= 0) {
                const int token = indices[item];
                indices[item] = pageTable[token / pageLen] * pageLen + token % pageLen;
            }
        }
    }

    template <typename T>
    __global__ void Qwen4QSAFillMaskKernel(T *mask, uint64_t count) {
        for (uint64_t index = (uint64_t)blockIdx.x * blockDim.x +
                              threadIdx.x;
             index < count; index += (uint64_t)blockDim.x * gridDim.x) {
            mask[index] = Qwen4CudaFromFloat<T>(1.0f);
        }
    }

    template <typename T>
    __global__ void Qwen4QSAScatterMaskKernel(
            const int32_t *indices, T *mask, int rows,
            int width, int keyLength) {
        const int count = rows * width;
        for (int index = blockIdx.x * blockDim.x + threadIdx.x;
             index < count; index += blockDim.x * gridDim.x) {
            const int row = index / width;
            const int token = indices[index];
            if (token >= 0 && token < keyLength) {
                mask[(uint64_t)row * keyLength + token] =
                    Qwen4CudaFromFloat<T>(0.0f);
            }
        }
    }

    template <typename T>
    __global__ void Qwen4GatherKVKernel(
            const T *key, const T *value, const int32_t *indices,
            T *compactKey, T *compactValue, int keyHeads,
            int keyLength, int keyHeadStride, int valueHeadStride,
            int headDim, int width, const int32_t *decodeMeta, Qwen4CacheAddress address) {
        if (decodeMeta != nullptr) {
            keyLength = decodeMeta[0] + 1;
        }
        const uint64_t total =
            (uint64_t)keyHeads * width * headDim;
        for (uint64_t item = (uint64_t)blockIdx.x * blockDim.x +
                             threadIdx.x;
             item < total; item += (uint64_t)blockDim.x * gridDim.x) {
            const int column = item % headDim;
            const int selected = (item / headDim) % width;
            const int head = item / ((uint64_t)width * headDim);
            const int sourceToken = indices[selected];
            if (sourceToken >= 0 && sourceToken < keyLength) {
                compactKey[item] = address.Load(false, key, head, sourceToken, keyHeadStride, column);
                compactValue[item] = address.Load(true, value, head, sourceToken, valueHeadStride, column);
            } else {
                compactKey[item] = Qwen4CudaFromFloat<T>(0.0f);
                compactValue[item] = Qwen4CudaFromFloat<T>(0.0f);
            }
        }
    }

    __global__ void Qwen4QSAAppendGraphKernel(
            const float *rawKey, const float *position,
            const int32_t *decodeMeta, float *tailKeys,
            float *tailPositions, int headDim, int tokenOffset,
            int compressRatio, const int32_t *validRows) {
        if (validRows && tokenOffset >= *validRows) return;
        const int slot = (decodeMeta[0] + tokenOffset) % compressRatio;
        for (int column = threadIdx.x; column < headDim;
             column += blockDim.x) {
            tailKeys[(uint64_t)slot * headDim + column] =
                rawKey[column];
        }
        if (threadIdx.x == 0) {
            tailPositions[slot] = position[0];
        }
    }

    __global__ void Qwen4QSACommitGraphKernel(
            const float *compressedKey, const int32_t *decodeMeta,
            float *compressedKeys, Qwen4IndexPages pages, int headDim, int compressRatio,
            int tokenOffset, int compressedCapacity, const int32_t *validRows) {
        if (validRows && tokenOffset >= *validRows) return;
        const int keyLength = decodeMeta[0] + tokenOffset + 1;
        if (keyLength % compressRatio != 0) {
            return;
        }
        const int block = keyLength / compressRatio - 1;
        if (block < 0 || block >= compressedCapacity) {
            return;
        }
        for (int column = threadIdx.x; column < headDim;
             column += blockDim.x) {
            compressedKeys[(uint64_t)pages.Row(block) * headDim + column] =
                compressedKey[column];
        }
    }

    // Append up to one compression group's worth of rows. Both ordinary
    // decode and verification retain the separate operators' accumulation,
    // RMSNorm reduction and RoPE arithmetic when a group becomes complete.
    template<bool FullGroups = false>
    __global__ __launch_bounds__(64)
    void Qwen4QSAAppendCompress4ExactKernel(
            const float *rawKeys, const float *positions,
            const float *normWeight, float ropeTheta,
            const int32_t *decodeMeta, int previousLength,
            float *tailKeys,
            float *tailPositions, float *compressedKeys,
            int compressedCapacity, int sequence, float eps, const int32_t *validRows,
            Qwen4IndexPages pages = {}, int positionStride = 0, int axes = 1,
            int sectionH = 0, int sectionW = 0) {
        if constexpr (FullGroups) {
            if (blockIdx.x) {
                const int offset = int(blockIdx.x) * 4 - previousLength % 4;
                rawKeys += uint64_t(offset) * 128;
                positions += offset;
                previousLength += offset;
            }
        }
        if (validRows) sequence = min(sequence, *validRows);
        constexpr int kSequence = 4;
        constexpr int kHeadDim = 128;
        constexpr int kRotaryPart = 64;
        constexpr int kThreads = 64;
        const int tid = threadIdx.x;
        const int lane = tid & 31;
        const int warp = tid >> 5;
        const int baseLength = decodeMeta == nullptr
            ? previousLength : decodeMeta[0];
        const int oldTail = baseLength & (kSequence - 1);
        const int commitToken = kSequence - oldTail - 1;

        __shared__ __align__(16) float averaged[kHeadDim];
        __shared__ __align__(16) float normalized[kHeadDim];
        __shared__ float warpSums[2];
        __shared__ float scale;
        __shared__ int ropeIndex[3];
        __shared__ int commitBlock;

        if (oldTail + sequence >= kSequence) {
            // Reconstruct the tail exactly as it appears immediately after the
            // row that closes this compression group.  Slots before oldTail are
            // the persistent old tail; the rest come from the new token rows.
            for (int column = tid; column < kHeadDim;
                 column += kThreads) {
                float pooled = oldTail > 0
                    ? tailKeys[column]
                    : rawKeys[column];
#pragma unroll
                for (int slot = 1; slot < kSequence; slot++) {
                    const float member = slot < oldTail
                        ? tailKeys[(uint64_t)slot * kHeadDim + column]
                        : rawKeys[(uint64_t)(slot - oldTail) * kHeadDim +
                                  column];
                    pooled += member * 1.0f;
                }
                averaged[column] = pooled * (1.0f / (float)kSequence);
            }
            if (tid == 0) {
                for (int axis = 0; axis < axes; ++axis)
                    ropeIndex[axis] = int(oldTail ? tailPositions[axis] : positions[axis * positionStride]);
                commitBlock =
                    (baseLength + commitToken + 1) / kSequence - 1;
            }
            __syncthreads();

            // Match FastllmRMSNormKernelInner1<64>(float, channels=128):
            // lanes 0..31 each reduce one float4, the second warp contributes 0,
            // and warp 0 performs the same two-warp final reduction.
            float sum2 = 0.0f;
            if (tid < kHeadDim / 4) {
                const float4 value =
                    reinterpret_cast<const float4 *>(averaged)[tid];
                sum2 += value.x * value.x + value.y * value.y +
                        value.z * value.z + value.w * value.w;
            }
#pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                sum2 += __shfl_down_sync(0xffffffffu, sum2, offset);
            }
            if (lane == 0) {
                warpSums[warp] = sum2;
            }
            __syncthreads();
            if (warp == 0) {
                float value = lane < 2 ? warpSums[lane] : 0.0f;
#pragma unroll
                for (int offset = 16; offset > 0; offset >>= 1) {
                    value += __shfl_down_sync(
                        0xffffffffu, value, offset);
                }
                if (lane == 0) {
                    scale = rsqrtf(value / kHeadDim + eps);
                }
            }
            __syncthreads();

            if (tid < kHeadDim / 4) {
                const float4 value =
                    reinterpret_cast<const float4 *>(averaged)[tid];
                const float4 weight =
                    reinterpret_cast<const float4 *>(normWeight)[tid];
                float4 output;
                output.x = value.x * scale * weight.x;
                output.y = value.y * scale * weight.y;
                output.z = value.z * scale * weight.z;
                output.w = value.w * scale * weight.w;
                reinterpret_cast<float4 *>(normalized)[tid] = output;
            }
            __syncthreads();

            if (commitBlock >= 0 && commitBlock < compressedCapacity) {
                const int block = pages.Row(commitBlock);
                if (tid < kRotaryPart / 2) {
                    const float angle = FastllmPreciseRopeAngle(
                        (float)ropeIndex[axes == 3 && tid % 3 == 1 && tid < 3 * sectionH ? 1 :
                                            axes == 3 && tid % 3 == 2 && tid < 3 * sectionW ? 2 : 0],
                        tid, kRotaryPart, ropeTheta);
                    const float currentSin = sinf(angle);
                    const float currentCos = cosf(angle);
                    const float low = normalized[tid];
                    const float high = normalized[
                        tid + kRotaryPart / 2];
                    compressedKeys[(uint64_t)block * kHeadDim + tid] =
                        low * currentCos - high * currentSin;
                    compressedKeys[(uint64_t)block * kHeadDim + tid +
                                   kRotaryPart / 2] =
                        low * currentSin + high * currentCos;
                }
                compressedKeys[(uint64_t)block * kHeadDim +
                               kRotaryPart + tid] =
                    normalized[kRotaryPart + tid];
            }
            __syncthreads();
        }

        if constexpr (FullGroups) return;
        // Only the incoming rows overwrite tail slots. Delay these writes
        // until compression has consumed the old prefix, if any.
        for (int item = tid; item < sequence * kHeadDim;
             item += kThreads) {
            const int token = item / kHeadDim;
            const int column = item - token * kHeadDim;
            const int slot = (oldTail + token) & (kSequence - 1);
            tailKeys[(uint64_t)slot * kHeadDim + column] =
                rawKeys[(uint64_t)token * kHeadDim + column];
        }
        if (tid < sequence) {
            const int slot = (oldTail + tid) & (kSequence - 1);
            tailPositions[slot] = positions[tid];
        }
    }

    // All heads of the same token share the rotary angles. A warp owns one
    // head and reproduces the two 32-lane partial sums of the 64-thread kernel.
    struct Qwen4RopeFreqs32 {
        float inv[32];
    };

    static Qwen4RopeFreqs32 MakeQwen4RopeFreqs32(float theta) {
        Qwen4RopeFreqs32 f{};
        for (int j = 0; j < 32; ++j) {
            const float exponent = float(2 * j) / 64.0f;
            f.inv[j] = float(1.0 / std::pow(double(theta), double(exponent)));
        }
        return f;
    }

    template <bool Fp8KV = false, bool SkipGate = false>
    __global__ void Qwen4PreparePrefillHeads(const half *__restrict__ qGate, const half *__restrict__ key,
            const half *__restrict__ value, const float *__restrict__ qWeight, const float *__restrict__ kWeight,
            const float *__restrict__ positions, half *__restrict__ query, half *__restrict__ gate,
            void *__restrict__ keyCacheRaw, void *__restrict__ valueCacheRaw, int sequence, int qHeads, int kvHeads,
            int posStride, bool interleaved, int sectionH, int sectionW, float eps, float theta,
#if !defined(USE_ROCM) && CUDART_VERSION >= 12010 && (!defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700)
            __grid_constant__
#endif
            const Qwen4RopeFreqs32 freqs,
            int previous, uint64_t keyStride, uint64_t valueStride, Qwen4CacheAddress address) {
        const int row = blockIdx.x, token = row % sequence, batch = row / sequence;
        const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
        __shared__ float sine[32], cosine[32];
        if (!warp) {
            const int axis = lane % 3 == 1 && lane < sectionH * 3 ? 1 :
                             lane % 3 == 2 && lane < sectionW * 3 ? 2 : 0;
            const float angle = interleaved ? positions[axis * posStride + token] / powf(theta, float(lane) / 32) :
                __fmul_rn(float(int(positions[batch * posStride + token])), freqs.inv[lane]);
            sincosf(angle, &sine[lane], &cosine[lane]);
        }
        __syncthreads();
        const int col = lane * 8;
        const float4 qw0 = *reinterpret_cast<const float4 *>(qWeight + col);
        const float4 qw1 = *reinterpret_cast<const float4 *>(qWeight + col + 4);
        const float4 kw0 = *reinterpret_cast<const float4 *>(kWeight + col);
        const float4 kw1 = *reinterpret_cast<const float4 *>(kWeight + col + 4);
        for (int head = warp; head < qHeads + kvHeads; head += blockDim.x >> 5) {
            const bool isQuery = head < qHeads;
            const int h = isQuery ? head : head - qHeads;
            const half *input = isQuery ? qGate + (uint64_t(row) * qHeads + h) * 512 :
                                          key + (uint64_t(row) * kvHeads + h) * 256;
            const uint4 rawIn = *reinterpret_cast<const uint4 *>(input + col);
            const half2 *hIn = reinterpret_cast<const half2 *>(&rawIn);
            const float2 x0 = __half22float2(hIn[0]);
            const float2 x1 = __half22float2(hIn[1]);
            const float2 x2 = __half22float2(hIn[2]);
            const float2 x3 = __half22float2(hIn[3]);
            // Match FastllmRMSNormKernelInner1<64> without giving up the
            // vector loads. Each lane owns four half2 pairs. Fold the two
            // 128-channel halves, then the two logical warps of 32 pairs.
            float pairs[4] = {x0.x * x0.x + x0.y * x0.y, x1.x * x1.x + x1.y * x1.y,
                              x2.x * x2.x + x2.y * x2.y, x3.x * x3.x + x3.y * x3.y};
#pragma unroll
            for (int part = 0; part < 4; ++part) {
                pairs[part] += __shfl_xor_sync(0xffffffffu, pairs[part], 16);
#pragma unroll
                for (int s = 4; s; s >>= 1)
                    pairs[part] += __shfl_xor_sync(0xffffffffu, pairs[part], s);
            }
            float sum = (pairs[0] + pairs[2]) + (pairs[1] + pairs[3]);
            sum += __shfl_xor_sync(0xffffffffu, sum, 8);
            const float scale = rsqrtf(sum * (1.0f / 256.0f) + eps);
            const float4 w0 = isQuery ? qw0 : kw0;
            const float4 w1 = isQuery ? qw1 : kw1;
            half2 r[4];
            r[0] = __floats2half2_rn(x0.x * scale * w0.x, x0.y * scale * w0.y);
            r[1] = __floats2half2_rn(x1.x * scale * w0.z, x1.y * scale * w0.w);
            r[2] = __floats2half2_rn(x2.x * scale * w1.x, x2.y * scale * w1.y);
            r[3] = __floats2half2_rn(x3.x * scale * w1.z, x3.y * scale * w1.w);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float2 self = __half22float2(r[k]);
                const float2 peer = make_float2(__shfl_xor_sync(0xffffffffu, self.x, 4),
                                                __shfl_xor_sync(0xffffffffu, self.y, 4));
                if (lane < 8) {
                    const int j = (lane & 3) * 8 + 2 * k;
                    r[k] = (lane < 4)
                        ? __floats2half2_rn(self.x * cosine[j] - peer.x * sine[j], self.y * cosine[j + 1] - peer.y * sine[j + 1])
                        : __floats2half2_rn(peer.x * sine[j] + self.x * cosine[j], peer.y * sine[j + 1] + self.y * cosine[j + 1]);
                }
            }
            uint4 outVec;
            half2 *oH = reinterpret_cast<half2 *>(&outVec);
            oH[0] = r[0]; oH[1] = r[1]; oH[2] = r[2]; oH[3] = r[3];
            if (isQuery) {
                half *dstQ = query + ((uint64_t(batch * qHeads + h) * sequence + token) * 256);
                *reinterpret_cast<uint4 *>(dstQ + col) = outVec;
                if constexpr (!SkipGate) {
                    half *sideQ = gate + (uint64_t(row) * qHeads + h) * 256;
                    *reinterpret_cast<uint4 *>(sideQ + col) = *reinterpret_cast<const uint4 *>(input + 256 + col);
                }
            } else {
                const uint64_t cacheHead = batch * kvHeads + h;
                const uint4 vVec = *reinterpret_cast<const uint4 *>(value + (uint64_t(row) * kvHeads + h) * 256 + col);
                if constexpr (Fp8KV) {
                    if (address.fp4Blocks) {
                        const uint64_t kOff = address.Offset(false, cacheHead, previous + token, keyStride);
                        const uint64_t vOff = address.Offset(true, cacheHead, previous + token, valueStride);
                        address.StoreFp4Vector<8>(keyCacheRaw, kOff + col, reinterpret_cast<const half *>(&outVec));
                        address.StoreFp4Vector<8>(valueCacheRaw, vOff + col, reinterpret_cast<const half *>(&vVec));
                        continue;
                    }
                    const half2 *vH = reinterpret_cast<const half2 *>(&vVec);
                    uint16_t kPacked[4], vPacked[4];
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const __half2_raw rRaw = *reinterpret_cast<const __half2_raw *>(&r[k]);
                        const __half2_raw sRaw = *reinterpret_cast<const __half2_raw *>(&vH[k]);
                        kPacked[k] = __nv_cvt_halfraw2_to_fp8x2(rRaw, __NV_SATFINITE, __NV_E4M3);
                        vPacked[k] = __nv_cvt_halfraw2_to_fp8x2(sRaw, __NV_SATFINITE, __NV_E4M3);
                    }
                    uint2 kOut, vOut;
                    memcpy(&kOut, kPacked, 8);
                    memcpy(&vOut, vPacked, 8);
                    address.StorePrefillPack<uint8_t>(false, keyCacheRaw, cacheHead, previous + token, keyStride, col, kOut);
                    address.StorePrefillPack<uint8_t>(true, valueCacheRaw, cacheHead, previous + token, valueStride, col, vOut);
                } else {
                    address.StorePrefillPack<half>(false, keyCacheRaw, cacheHead, previous + token, keyStride, col, outVec);
                    address.StorePrefillPack<half>(true, valueCacheRaw, cacheHead, previous + token, valueStride, col, vVec);
                }
            }
        }
    }

    // Each block owns one Q or K head of one token. The 64-thread reduction
    // matches the public RMSNorm kernels for head widths below 512, including
    // their pair/quad grouping. Materialize the normalized activation in its
    // original dtype before applying RoPE, just as the unfused path does.
    template <typename T>
    __global__ void Qwen4AttentionPrepareKernel(
            const T *qGate, const T *key, const T *value,
            const float *qWeight, const float *kWeight,
            const float *positions, T *query, T *gate,
            T *keyCache, T *valueCache, int sequence,
            int qHeads, int kvHeads, int headDim, int rotaryDim,
            int positionStride, bool interleaved, int sectionH, int sectionW,
            float eps, float ropeTheta, int previousLength,
            uint64_t keyHeadStride, uint64_t valueHeadStride, Qwen4CacheAddress address) {
        const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
        const int row = blockIdx.x / (qHeads + kvHeads);
        const int head = blockIdx.x % (qHeads + kvHeads);
        const bool isQuery = head < qHeads;
        const int h = isQuery ? head : head - qHeads;
        const int batch = row / sequence, token = row % sequence;
        const T *input = isQuery
            ? qGate + ((uint64_t)row * qHeads + h) * headDim * 2
            : key + ((uint64_t)row * kvHeads + h) * headDim;
        const float *weight = isQuery ? qWeight : kWeight;
        __shared__ float warpSums[2], scale, normalized[512];
        float sum = 0.0f;
        if constexpr (std::is_same<T, float>::value) {
            for (int i = tid * 4; i < headDim; i += 64 * 4) {
                const float x = input[i], y = input[i + 1];
                const float z = input[i + 2], w = input[i + 3];
                sum += x * x + y * y + z * z + w * w;
            }
        } else {
            for (int i = tid * 2; i < headDim; i += 64 * 2) {
                const float x = Qwen4CudaToFloat(input[i]);
                const float y = Qwen4CudaToFloat(input[i + 1]);
                sum += x * x + y * y;
            }
        }
        for (int offset = 16; offset > 0; offset >>= 1) {
            sum += __shfl_down_sync(0xffffffffu, sum, offset);
        }
        if (lane == 0) warpSums[warp] = sum;
        __syncthreads();
        if (warp == 0) {
            float total = lane < 2 ? warpSums[lane] : 0.0f;
            for (int offset = 16; offset > 0; offset >>= 1) {
                total += __shfl_down_sync(0xffffffffu, total, offset);
            }
            if (lane == 0) scale = rsqrtf(total / headDim + eps);
        }
        __syncthreads();
        for (int d = tid; d < headDim; d += 64) {
            normalized[d] = Qwen4CudaToFloat(Qwen4CudaFromFloat<T>(
                Qwen4CudaToFloat(input[d]) * scale * weight[d]));
        }
        __syncthreads();
        auto storeKey = [&](int d, T v) {
            if (isQuery) query[((uint64_t)(batch * qHeads + h) * sequence + token) * headDim + d] = v;
            else if (address.fp4Blocks) normalized[d] = Qwen4CudaToFloat(v);
            else address.Store(false, keyCache, batch * kvHeads + h, previousLength + token,
                               keyHeadStride, d, v);
        };
        const int halfDim = rotaryDim / 2;
        for (int d = tid; d < halfDim; d += 64) {
            float angle;
            if (interleaved) {
                const int axis = d % 3 == 1 && d < sectionH * 3 ? 1 :
                                 d % 3 == 2 && d < sectionW * 3 ? 2 : 0;
                angle = positions[axis * positionStride + token] /
                        powf(ropeTheta, (float)(2 * d) / rotaryDim);
            } else {
                const float position = (float)(int)positions[batch * positionStride + token];
                angle = FastllmPreciseRopeAngle(position, d, rotaryDim, ropeTheta);
            }
            const float sn = sinf(angle), cs = cosf(angle);
            const float a = normalized[d], b = normalized[d + halfDim];
            storeKey(d, Qwen4CudaFromFloat<T>(a * cs - b * sn));
            storeKey(d + halfDim, Qwen4CudaFromFloat<T>(a * sn + b * cs));
        }
        for (int d = rotaryDim + tid; d < headDim; d += 64) {
            storeKey(d, Qwen4CudaFromFloat<T>(normalized[d]));
        }
        if (!isQuery && address.fp4Blocks) {
            __syncthreads();
            for (int col = 16 * tid; col < headDim; col += 16 * blockDim.x) {
                address.StoreBlock(false, keyCache, batch * kvHeads + h, previousLength + token, keyHeadStride,
                    col, normalized + col);
                address.StoreBlock(true, valueCache, batch * kvHeads + h, previousLength + token, valueHeadStride,
                    col, value + ((uint64_t)row * kvHeads + h) * headDim + col);
            }
            return;
        }
        for (int d = tid; d < headDim; d += 64) {
            if (isQuery) {
                gate[((uint64_t)row * qHeads + h) * headDim + d] = input[headDim + d];
            } else {
                address.Store(true, valueCache, batch * kvHeads + h, previousLength + token,
                    valueHeadStride, d, value[((uint64_t)row * kvHeads + h) * headDim + d]);
            }
        }
    }

    template <typename T>
    __device__ __forceinline__ T Qwen4AttentionGate(T x, T gate) {
        if constexpr (std::is_same<T, half>::value) {
#ifdef CUDA_NO_TENSOR_CORE
            const half probability = __float2half_rn(1.0 / (1.0 + expf(-__half2float(gate))));
            return __float2half_rn(__half2float(x) * __half2float(probability));
#else
            return __hmul(x, __hdiv(__float2half(1.0f),
                __hadd(__float2half(1.0f), hexp(-gate))));
#endif
        } else if constexpr (std::is_same<T, float>::value) {
            const float probability = 1.0 / (1.0 + expf(-gate));
            return x * probability;
        } else {
            const T probability = Qwen4CudaFromFloat<T>(
                1.0f / (1.0f + expf(-Qwen4CudaToFloat(gate))));
            return Qwen4CudaFromFloat<T>(
                Qwen4CudaToFloat(x) * Qwen4CudaToFloat(probability));
        }
    }

    template <typename T, bool PackedGate = false>
    __global__ void Qwen4AttentionOutputKernel(
            const T *context, const T *gate, T *output,
            uint64_t count, int heads, int sequence, int headDim,
            uint64_t contextHeadStride) {
        for (uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
             i < count; i += (uint64_t)blockDim.x * gridDim.x) {
            const int d = i % headDim, head = (i / headDim) % heads;
            const uint64_t row = i / (headDim * heads);
            const int token = row % sequence, batch = row / sequence;
            const uint64_t source = (batch * heads + head) * contextHeadStride +
                                    (uint64_t)token * headDim + d;
            const uint64_t gateIndex = PackedGate ? 2 * (i - d) + headDim + d : i;
            output[i] = Qwen4AttentionGate(context[source], gate[gateIndex]);
        }
    }

    template <typename T>
    __global__ void Qwen4KVAppendKernel(
            const T *key, const T *value, const int32_t *decodeMeta,
            T *keyCache, T *valueCache, int heads, int headDim,
            int sequence, int previousLength,
            int keyInputHeadStride, int valueInputHeadStride,
            int keyCacheHeadStride, int valueCacheHeadStride,
            int capacity, Qwen4CacheAddress address) {
        const int tokenBase = decodeMeta == nullptr
            ? previousLength : decodeMeta[0];
        if (tokenBase < 0 || tokenBase + sequence > capacity) {
            return;
        }
        const int count = heads * sequence * headDim;
        for (int item = blockIdx.x * blockDim.x + threadIdx.x;
             item < count; item += blockDim.x * gridDim.x) {
            const int column = item % headDim;
            const int token = (item / headDim) % sequence;
            const int head = item / (sequence * headDim);
            if (address.fp4Blocks) {
                if (!(column & 15)) {
                    address.StoreBlock(false, keyCache, head, tokenBase + token, keyCacheHeadStride, column,
                        key + uint64_t(head) * keyInputHeadStride + uint64_t(token) * headDim + column);
                    address.StoreBlock(true, valueCache, head, tokenBase + token, valueCacheHeadStride, column,
                        value + uint64_t(head) * valueInputHeadStride + uint64_t(token) * headDim + column);
                }
                continue;
            }
            address.Store(false, keyCache, head, tokenBase + token, keyCacheHeadStride, column,
                key[(uint64_t)head * keyInputHeadStride + (uint64_t)token * headDim + column]);
            address.Store(true, valueCache, head, tokenBase + token, valueCacheHeadStride, column,
                value[(uint64_t)head * valueInputHeadStride + (uint64_t)token * headDim + column]);
        }
    }

#if !defined(USE_ROCM) && !defined(CUDA_NO_TENSOR_CORE)
#include "qwen4-sparse-prefill.cuh"
#include "qwen4-sparse-prefill-bulk.cuh"
#include "qwen4-sparse-prefill-sm75.cuh"
#include "qwen4-hc-prefill-sm75.cuh"
#include "qwen4-gated-sparse-prefill.cuh"
#endif

    template <typename T>
    __global__ void Qwen4PackSparseQueryKernel(
            const T *query, T *packedQuery, int queryHeads,
            int sequence, int headDim, int rowStart, int rows) {
        const uint64_t total = (uint64_t)rows * queryHeads * headDim;
        for (uint64_t item = (uint64_t)blockIdx.x * blockDim.x +
                             threadIdx.x;
             item < total; item += (uint64_t)blockDim.x * gridDim.x) {
            const int column = item % headDim;
            const uint64_t rowHead = item / headDim;
            const int head = rowHead % queryHeads;
            const int row = rowHead / queryHeads;
            const uint64_t source =
                ((uint64_t)head * sequence + rowStart + row) * headDim +
                column;
            packedQuery[item] = query[source];
        }
    }

    template <typename T>
    __global__ void Qwen4GatherSparseBatchKVKernel(
            const T *key, const T *value, const int32_t *indices,
            T *compactKey, T *compactValue, T *paddingMask, int keyHeads,
            int keyLength, int keyHeadStride, int valueHeadStride,
            int headDim, int width,
            int rowStart, int rows, const int32_t *decodeMeta,
            int appendedSequence, Qwen4CacheAddress address) {
        if (decodeMeta != nullptr) {
            keyLength = decodeMeta[0] + appendedSequence;
        }
        const uint64_t total =
            (uint64_t)rows * keyHeads * width * headDim;
        for (uint64_t item = (uint64_t)blockIdx.x * blockDim.x +
                             threadIdx.x;
             item < total; item += (uint64_t)blockDim.x * gridDim.x) {
            const int column = item % headDim;
            const uint64_t vector = item / headDim;
            const int selected = vector % width;
            const int head = (vector / width) % keyHeads;
            const int row = vector / ((uint64_t)width * keyHeads);
            const int sourceToken = indices[
                (uint64_t)(rowStart + row) * width + selected];
            // Dense graph indices include every allocated column. A verifier
            // row must not see later draft rows already appended to the KV.
            const int rowLength = decodeMeta != nullptr
                ? decodeMeta[0] + rowStart + row + 1 : keyLength;
            const bool valid = sourceToken >= 0 && sourceToken < rowLength;
            if (valid) {
                compactKey[item] = address.Load(false, key, head, sourceToken, keyHeadStride, column);
                compactValue[item] = address.Load(true, value, head, sourceToken, valueHeadStride, column);
            } else {
                compactKey[item] = Qwen4CudaFromFloat<T>(0.0f);
                compactValue[item] = Qwen4CudaFromFloat<T>(0.0f);
            }
            if (column == 0 && head == 0) {
                paddingMask[(uint64_t)row * width + selected] =
                    Qwen4CudaFromFloat<T>(valid ? 0.0f : 1.0f);
            }
        }
    }

    template<bool COPY_VALUE = true>
    __global__ void Qwen4GatherSparseBatchKVHalf8Kernel(
            const half *key, const half *value, const int32_t *indices,
            half *compactKey, half *compactValue, half *paddingMask,
            int keyHeads, int keyLength, int keyHeadStride,
            int valueHeadStride, int headDim, int width,
            int rowStart, int rows, const int32_t *decodeMeta,
            int appendedSequence, Qwen4CacheAddress address) {
        if (decodeMeta != nullptr) {
            keyLength = decodeMeta[0] + appendedSequence;
        }
        constexpr int valuesPerVector = sizeof(uint4) / sizeof(half);
        const int vectorsPerToken = headDim / valuesPerVector;
        const uint64_t total =
            (uint64_t)rows * keyHeads * width * vectorsPerToken;
        for (uint64_t item = (uint64_t)blockIdx.x * blockDim.x +
                             threadIdx.x;
             item < total; item += (uint64_t)blockDim.x * gridDim.x) {
            const int vectorColumn = item % vectorsPerToken;
            const uint64_t tokenVector = item / vectorsPerToken;
            const int selected = tokenVector % width;
            const int head = (tokenVector / width) % keyHeads;
            const int row = tokenVector / ((uint64_t)width * keyHeads);
            const int sourceToken = indices[
                (uint64_t)(rowStart + row) * width + selected];
            const int rowLength = decodeMeta != nullptr
                ? decodeMeta[0] + rowStart + row + 1 : keyLength;
            const bool valid = sourceToken >= 0 && sourceToken < rowLength;
            uint4 keyVector = make_uint4(0, 0, 0, 0);
            uint4 valueVector = make_uint4(0, 0, 0, 0);
            if (valid) {
                const int column = vectorColumn * valuesPerVector;
                keyVector = address.LoadHalf8(false, key, head, sourceToken, keyHeadStride, column);
                if (COPY_VALUE)
                    valueVector = address.LoadHalf8(true, value, head, sourceToken, valueHeadStride, column);
            }
            reinterpret_cast<uint4 *>(compactKey)[item] = keyVector;
            if (COPY_VALUE) reinterpret_cast<uint4 *>(compactValue)[item] = valueVector;
            if (vectorColumn == 0 && head == 0) {
                paddingMask[(uint64_t)row * width + selected] =
                    __float2half_rn(valid ? 0.0f : 1.0f);
            }
        }
    }

    template <typename T>
    __global__ void Qwen4UnpackSparseOutputKernel(
            const T *packedOutput, T *output, int queryHeads,
            int sequence, int headDim, int rowStart, int rows) {
        const uint64_t total = (uint64_t)rows * queryHeads * headDim;
        for (uint64_t item = (uint64_t)blockIdx.x * blockDim.x +
                             threadIdx.x;
             item < total; item += (uint64_t)blockDim.x * gridDim.x) {
            const int column = item % headDim;
            const uint64_t rowHead = item / headDim;
            const int head = rowHead % queryHeads;
            const int row = rowHead / queryHeads;
            const uint64_t destination =
                ((uint64_t)head * sequence + rowStart + row) * headDim +
                column;
            output[destination] = packedOutput[item];
        }
    }

    bool Qwen4CudaActivationType(fastllm::DataType type) {
        return type == fastllm::DataType::FLOAT32 ||
               type == fastllm::DataType::FLOAT16 ||
               type == fastllm::DataType::BFLOAT16;
    }

    template <typename T, bool OUT_OF_PLACE_STATE>
    void Qwen4LaunchGatedDeltaRule(
            const fastllm::Data &qkv, const fastllm::Data &alpha,
            const fastllm::Data &beta, const fastllm::Data &aLog,
            const fastllm::Data &dtBias, fastllm::Data &state,
            fastllm::Data *stateOutput, fastllm::Data &output,
            int blocks, int keyHeads, int valueHeads, int sequence,
            float recurrentEps, float inverseHead,
            bool useValueTile, bool betaIsProbability) {
        float *nextState = OUT_OF_PLACE_STATE
            ? (float*)stateOutput->cudaData : nullptr;
        if (useValueTile) {
            Qwen4GatedDeltaRuleSequenceValueTileKernel<
                T, OUT_OF_PLACE_STATE><<<
                    blocks * 4, 32, 0, cudaStreamPerThread>>>(
                (const float*)qkv.cudaData, (const T*)alpha.cudaData,
                (const T*)beta.cudaData,
                (const float*)aLog.cudaData,
                (const float*)dtBias.cudaData,
                (float*)state.cudaData, nextState,
                (float*)output.cudaData, keyHeads, valueHeads,
                sequence, recurrentEps, inverseHead, betaIsProbability);
        } else {
            Qwen4GatedDeltaRuleDecodeKernel<T, OUT_OF_PLACE_STATE><<<
                blocks, 128, 0, cudaStreamPerThread>>>(
                (const float*)qkv.cudaData, (const T*)alpha.cudaData,
                (const T*)beta.cudaData,
                (const float*)aLog.cudaData,
                (const float*)dtBias.cudaData,
                (float*)state.cudaData, nextState,
                (float*)output.cudaData, keyHeads, valueHeads,
                sequence, recurrentEps, inverseHead, betaIsProbability);
        }
    }

    template <typename T>
    void Qwen4LaunchLinearReplaySequence(
            const std::vector<FastllmCudaQwen4LinearReplayItem> &items,
            int keyHeads, int valueHeads, int sequence, float recurrentEps) {
        Qwen4LinearReplaySequenceBatch layers{};
        for (size_t i = 0; i < items.size(); ++i) {
            auto &layer = layers.layers[i];
            const auto &item = items[i];
            layer.convolved = (float*)item.convolved->cudaData;
            layer.alpha = item.alpha->cudaData;
            layer.beta = item.beta->cudaData;
            layer.aLog = (float*)item.aLog->cudaData;
            layer.dtBias = (float*)item.dtBias->cudaData;
            layer.recurrentState = (float*)item.recurrentState->cudaData;
            layer.coreOutput = (float*)item.coreOutput->cudaData;
        }
        const float inverseHead = 1.0f / std::sqrt(128.0f);
        // Only the pointer source and independent layer grid differ from
        // separate sequence replays; retain the same kernel and lane mapping.
        Qwen4GatedDeltaRuleSequenceValueTileKernel<T, false, true><<<
            dim3(valueHeads * 4, items.size()), 32, 0, cudaStreamPerThread>>>(
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            nullptr, nullptr, keyHeads, valueHeads, sequence,
            recurrentEps, inverseHead, false, layers);
    }

    bool Qwen4CanRunGatedDeltaRule(
            const fastllm::Data &qkv, const fastllm::Data &alpha,
            const fastllm::Data &beta,
            const fastllm::Data &aLog, const fastllm::Data &dtBias,
            const fastllm::Data &state, const fastllm::Data &output,
            int keyHeads, int valueHeads, int keyDim, int valueDim,
            fastllm::DataType outputType) {
        for (const fastllm::Data *data :
                {&qkv, &alpha, &beta, &aLog, &dtBias, &state, &output}) {
            if (data->dataDevice != fastllm::DataDevice::CUDA ||
                data->cudaData == nullptr) {
                return false;
            }
        }
        const int batch = qkv.dims.empty() ? 0 : qkv.dims[0];
        const int sequence = qkv.dims.size() == 3 ? qkv.dims[1] : 0;
        const int qkvChannels = 2 * keyHeads * keyDim +
                                valueHeads * valueDim;
        if (qkv.dataType != fastllm::DataType::FLOAT32 ||
            state.dataType != fastllm::DataType::FLOAT32 ||
            aLog.dataType != fastllm::DataType::FLOAT32 ||
            dtBias.dataType != fastllm::DataType::FLOAT32 ||
            !Qwen4CudaActivationType(alpha.dataType) ||
            beta.dataType != alpha.dataType ||
            output.dataType != outputType || keyHeads <= 0 ||
            valueHeads <= 0 || valueHeads % keyHeads != 0 ||
            keyDim != 128 || valueDim != 128 || qkv.dims.size() != 3 ||
            sequence <= 0 || qkv.dims[2] != qkvChannels ||
            alpha.Count(0) !=
                (uint64_t)batch * sequence * valueHeads ||
            beta.Count(0) !=
                (uint64_t)batch * sequence * valueHeads ||
            aLog.Count(0) != (uint64_t)valueHeads ||
            dtBias.Count(0) != (uint64_t)valueHeads ||
            state.dims != std::vector<int>({batch, valueHeads, keyDim, valueDim})) {
            return false;
        }
        return true;
    }

}

bool FastllmCudaQwen4TopProbability(const float *logits, float *output,
                                   int vocabulary, float maxLogit) {
    if (logits == nullptr || output == nullptr || vocabulary <= 0) return false;
    Qwen4TopProbabilityKernel<false><<<1, 1024, 0, cudaStreamPerThread>>>(
        logits, output, vocabulary, maxLogit, nullptr);
    DeviceSync();
    return cudaGetLastError() == cudaSuccess;
}

bool FastllmCudaQwen4TopProbabilityFromTopK(const float *logits, float *output,
                                           int vocabulary, const float *top) {
    if (logits == nullptr || output == nullptr || top == nullptr || vocabulary <= 0)
        return false;
    Qwen4TopProbabilityKernel<true><<<1, 1024, 0, cudaStreamPerThread>>>(
        logits, output, vocabulary, 0.0f, top);
    DeviceSync();
    return cudaGetLastError() == cudaSuccess;
}

bool FastllmCudaQwen4MergeTpGreedy(const float *candidates, int *output,
                                 float *floatOutput, int vocabulary, int ranks) {
    if (candidates == nullptr || output == nullptr || floatOutput == nullptr ||
        ranks <= 0 || vocabulary / 256 < ranks) {
        return false;
    }
    Qwen4MergeTpGreedyKernel<<<1, 1, 0, cudaStreamPerThread>>>(
        candidates, output, floatOutput, vocabulary, ranks);
    return cudaGetLastError() == cudaSuccess;
}

bool FastllmCudaQwen4GroupedRMSNorm(
        const fastllm::Data &input, const fastllm::Data &weight,
        fastllm::Data &output, float eps, int groups) {
    if (input.dataDevice != fastllm::DataDevice::CUDA ||
        weight.dataDevice != fastllm::DataDevice::CUDA ||
        output.dataDevice != fastllm::DataDevice::CUDA ||
        input.cudaData == nullptr || weight.cudaData == nullptr ||
        output.cudaData == nullptr || input.dims.empty() || groups <= 0 ||
        input.dims.back() % groups != 0 ||
        !Qwen4CudaActivationType(input.dataType) ||
        weight.dataType != fastllm::DataType::FLOAT32 ||
        weight.Count(0) != (uint64_t)input.dims.back() ||
        output.dataType != input.dataType || output.dims != input.dims) {
        return false;
    }
    const int channels = input.dims.back();
    const int groupChannels = channels / groups;
    const int rows = (int)(input.Count(0) / channels);
    // Qwen4-Exp uses 2560 channels per hyper stream; FastLLM's regular
    // RMSNorm maps widths in [512, 4096) to 512 threads.  Use the same launch
    // geometry so the fused grouped form has identical reduction order.
    constexpr int threads = 512;
    if (input.dataType == fastllm::DataType::FLOAT32) {
        Qwen4GroupedRMSNormKernel<float, threads><<<
            rows * groups, threads, 0, cudaStreamPerThread>>>(
            (const float*)input.cudaData, (const float*)weight.cudaData,
            (float*)output.cudaData, rows, groups, groupChannels, eps);
    } else if (input.dataType == fastllm::DataType::FLOAT16) {
        Qwen4GroupedRMSNormKernel<half, threads><<<
            rows * groups, threads, 0, cudaStreamPerThread>>>(
            (const half*)input.cudaData, (const float*)weight.cudaData,
            (half*)output.cudaData, rows, groups, groupChannels, eps);
    } else {
        Qwen4GroupedRMSNormKernel<__nv_bfloat16, threads><<<
            rows * groups, threads, 0, cudaStreamPerThread>>>(
            (const __nv_bfloat16*)input.cudaData,
            (const float*)weight.cudaData,
            (__nv_bfloat16*)output.cudaData, rows, groups,
            groupChannels, eps);
    }
    DeviceSync();
    return cudaGetLastError() == cudaSuccess;
}

namespace {
struct PLEGateCase {
    const fastllm::Data *key, *query, *value;
    fastllm::Data *output;
    int rows, groups, width;
};
const fastllm::kernels::Family pleGateFamily{10, "qwen4.ple_gate", "2", {
    {"cuda.ple_gate.serial", json11::Json::object{{"backend","cuda"},{"reduction","reference left-to-right"},{"rows","arbitrary"}}},
    {"cuda.ple_gate.block256", json11::Json::object{{"backend","cuda"},{"reduction","parallel FP32 block/warp"},{"rows","arbitrary"},{"architecture","portable CUDA, no tensor cores"}}}
}};
const bool pleGateRegistered = [] { fastllm::kernels::Register(&pleGateFamily); return true; }();
bool RunPLEGate(void *opaque, int implementation) {
    const auto &c = *static_cast<PLEGateCase *>(opaque);
    auto launch = [&](auto scalar) {
        using T = decltype(scalar);
        if (implementation == 1)
            Qwen4PLEGateKernel<T, 256, true><<<c.rows*c.groups,256,0,cudaStreamPerThread>>>(
                (const T*)c.key->cudaData,(const T*)c.query->cudaData,(const T*)c.value->cudaData,
                (float*)c.output->cudaData,c.rows,c.groups,c.width);
        else
            Qwen4PLEGateKernel<T, 512, false><<<c.rows*c.groups,512,0,cudaStreamPerThread>>>(
                (const T*)c.key->cudaData,(const T*)c.query->cudaData,(const T*)c.value->cudaData,
                (float*)c.output->cudaData,c.rows,c.groups,c.width);
    };
    if (c.key->dataType == fastllm::FLOAT32) launch(float{});
    else if (c.key->dataType == fastllm::FLOAT16) launch(half{});
    else launch(__nv_bfloat16{});
    return cudaPeekAtLastError() == cudaSuccess;
}
}

bool FastllmCudaQwen4PLEGate(
        const fastllm::Data &key, const fastllm::Data &query,
        const fastllm::Data &value, fastllm::Data &output, int groups) {
    const int channels = key.dims.empty() ? 0 : key.dims.back();
    const int groupChannels = groups > 0 ? channels / groups : 0;
    const int rows = channels > 0
        ? (int)(key.Count(0) / channels) : 0;
    if (key.dataDevice != fastllm::DataDevice::CUDA ||
        query.dataDevice != fastllm::DataDevice::CUDA ||
        value.dataDevice != fastllm::DataDevice::CUDA ||
        output.dataDevice != fastllm::DataDevice::CUDA ||
        key.cudaData == nullptr || query.cudaData == nullptr ||
        value.cudaData == nullptr || output.cudaData == nullptr ||
        key.dims.empty() || key.dims != query.dims || groups <= 0 ||
        channels % groups != 0 || rows <= 0 ||
        key.dataType != query.dataType || key.dataType != value.dataType ||
        !Qwen4CudaActivationType(key.dataType) ||
        value.Count(0) != (uint64_t)rows * groupChannels ||
        output.dataType != fastllm::DataType::FLOAT32 ||
        output.dims != key.dims) {
        return false;
    }
    PLEGateCase operation{&key, &query, &value, &output, rows, groups, groupChannels};
    int selected = 1;
    if (fastllm::kernels::Enabled()) {
        fastllm::kernels::Signature signature{{10, FastllmCudaRuntimeArch(), FastllmCudaGetDevice(),
            rows, groups, groupChannels, int(key.dataType)}};
        fastllm::kernels::CudaOutputsCase benchmark{{&operation, RunPLEGate, [](void *, int) { return std::string{}; }, nullptr, 0, false},
            {{output.cudaData, output.Count(0), fastllm::FLOAT32}}};
        selected = fastllm::kernels::SelectCudaOutputs(pleGateFamily, signature, benchmark, 1);
    }
    if (!RunPLEGate(&operation, selected < 0 ? 0 : selected)) return false;
    DeviceSync();
    return cudaGetLastError() == cudaSuccess;
}

bool FastllmCudaQwen4PLEDecodeBatch(const fastllm::Data &normalized, const fastllm::Data &gated,
        const fastllm::Data &weight, const std::vector<float*> &histories, fastllm::Data &residual,
        int taps, int dilation) {
    using namespace fastllm;
    if (histories.empty() || taps < 2 || dilation <= 0 || residual.dims.size() != 3 ||
        residual.dims[0] != 1 || residual.dims[1] != histories.size() || residual.dims[2] <= 0 ||
        normalized.dims != residual.dims || gated.dims != residual.dims) return false;
    for (const Data *v : {&normalized, &gated, &weight, static_cast<const Data*>(&residual)})
        if (v->dataType != FLOAT32 || v->dataDevice != CUDA || !v->cudaData) return false;
    const int channels = residual.dims.back();
    if (weight.Count(0) != size_t(taps) * channels) return false;
    for (size_t first = 0; first < histories.size();) {
        PLEHistoryRows pack{};
        const size_t count = std::min(sizeof(pack.row)/sizeof(pack.row[0]), histories.size()-first);
        std::copy_n(histories.begin()+first, count, pack.row);
        const size_t offset = first * channels;
        Qwen4PLEDecodeBatchKernel<<<dim3((channels+255)/256, count),256,0,cudaStreamPerThread>>>(
            static_cast<const float*>(normalized.cudaData)+offset, static_cast<const float*>(gated.cudaData)+offset,
            static_cast<const float*>(weight.cudaData), pack, static_cast<float*>(residual.cudaData)+offset,
            channels, taps, dilation);
        if (cudaGetLastError() != cudaSuccess) return false;
        first += count;
    }
    return true;
}

bool FastllmCudaQwen4PLECausalConv(
        const fastllm::Data &normalized, const fastllm::Data &gated,
        const fastllm::Data &weight, const fastllm::Data &history,
        fastllm::Data &output, fastllm::Data &newHistory,
        int kernel, int dilation) {
    const int channels = normalized.dims.size() == 3
        ? normalized.dims[2] : 0;
    const int sequence = normalized.dims.size() == 3
        ? normalized.dims[1] : 0;
    const int historyLength = (kernel - 1) * dilation;
    if (normalized.dataDevice != fastllm::DataDevice::CUDA ||
        gated.dataDevice != fastllm::DataDevice::CUDA ||
        weight.dataDevice != fastllm::DataDevice::CUDA ||
        history.dataDevice != fastllm::DataDevice::CUDA ||
        output.dataDevice != fastllm::DataDevice::CUDA ||
        newHistory.dataDevice != fastllm::DataDevice::CUDA ||
        normalized.cudaData == nullptr || gated.cudaData == nullptr ||
        weight.cudaData == nullptr || history.cudaData == nullptr ||
        output.cudaData == nullptr || newHistory.cudaData == nullptr ||
        normalized.dims.size() != 3 || normalized.dims[0] != 1 ||
        normalized.dims != gated.dims || sequence <= 0 || channels <= 0 ||
        kernel <= 1 || dilation <= 0 ||
        normalized.dataType != fastllm::DataType::FLOAT32 ||
        gated.dataType != fastllm::DataType::FLOAT32 ||
        weight.dataType != fastllm::DataType::FLOAT32 ||
        history.dataType != fastllm::DataType::FLOAT32 ||
        output.dataType != fastllm::DataType::FLOAT32 ||
        newHistory.dataType != fastllm::DataType::FLOAT32 ||
        weight.Count(0) != (uint64_t)channels * kernel ||
        history.dims != std::vector<int>({historyLength, channels}) ||
        output.dims != normalized.dims ||
        newHistory.dims != history.dims) {
        return false;
    }

    constexpr int threads = 256;
    const uint64_t outputCount = (uint64_t)sequence * channels;
    const uint64_t historyCount = (uint64_t)historyLength * channels;
    const int outputBlocks = std::min<uint64_t>(
        65535, (outputCount + threads - 1) / threads);
    const int historyBlocks = std::min<uint64_t>(
        65535, (historyCount + threads - 1) / threads);
    if (kernel == 4 && sequence >= 128 && dilation <= 32 && sequence <= 65535 &&
        !(uintptr_t(weight.cudaData) & 15) && FastllmCudaRuntimeArch() == 75) {
        const int waves = (sequence + 8 * dilation - 1) / (8 * dilation);
        Qwen4PLEPrefillConv4Kernel<<<dim3((channels + threads - 1) / threads, waves * dilation),
            threads, 0, cudaStreamPerThread>>>((const float*)normalized.cudaData, (const float*)gated.cudaData,
                (const float4*)weight.cudaData, (const float*)history.cudaData, (float*)output.cudaData,
                sequence, channels, dilation);
    } else {
        Qwen4PLECausalConvKernel<<<
            outputBlocks, threads, 0, cudaStreamPerThread>>>(
            (const float*)normalized.cudaData,
            (const float*)gated.cudaData,
            (const float*)weight.cudaData,
            (const float*)history.cudaData,
            (float*)output.cudaData, outputCount, sequence, channels,
            kernel, dilation, historyLength);
    }
    Qwen4PLEUpdateHistoryKernel<<<
        historyBlocks, threads, 0, cudaStreamPerThread>>>(
        (const float*)normalized.cudaData,
        (const float*)history.cudaData,
        (float*)newHistory.cudaData, historyCount, sequence, channels,
        historyLength);
    DeviceSync();
    return cudaGetLastError() == cudaSuccess;
}

#ifndef USE_ROCM
namespace {
    __global__ void Qwen4PleFloat2HalfVec4Kernel(
            const float * __restrict__ src, half * __restrict__ dst, int totalVec4) {
        const int idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx >= totalVec4) return;
        const float4 f = reinterpret_cast<const float4 *>(src)[idx];
        const half2 h0 = __floats2half2_rn(f.x, f.y);
        const half2 h1 = __floats2half2_rn(f.z, f.w);
        reinterpret_cast<uint2 *>(dst)[idx] = {
            *reinterpret_cast<const uint32_t *>(&h0),
            *reinterpret_cast<const uint32_t *>(&h1)};
    }

    __device__ __forceinline__ float4 ple_ld_cs_f4(const float4 *p) {
        float4 v;
        asm volatile("ld.global.cs.v4.f32 {%0,%1,%2,%3}, [%4];"
                     : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p));
        return v;
    }
    __device__ __forceinline__ void ple_st_cs_f4(float4 *p, float4 v) {
        asm volatile("st.global.cs.v4.f32 [%0], {%1,%2,%3,%4};"
                     :: "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
    }

    // Fused RMSNorm(keyHalf) + RMSNorm(hyperQuery) + PLEGate + RMSNorm(gated) for groupChannels==2048.
    // Writes L2-resident normalizedOut [rows, 8192] + scalar probOut [rows, 4];
    // eliminates the [rows, 8192] FP32 gated intermediate completely.
    __global__ __launch_bounds__(256) void Qwen4PleFusedNormGateNorm2048Kernel(
            const half * __restrict__ keyHalf,
            const float * __restrict__ hyperQuery,
            const half * __restrict__ valHalf,
            const float * __restrict__ normKeyW,
            const float * __restrict__ normQueryW,
            const float * __restrict__ normConvW,
            float * __restrict__ probOut,
            float * __restrict__ normalizedOut,
            int rows, int groups, float eps) {
        constexpr int G = 2048;
        const int item = blockIdx.x;
        if (item >= rows * groups) return;
        const int row = item / groups;
        const int group = item - row * groups;
        const int tid = threadIdx.x;
        const int lane = tid & 31;
        const int warp = tid >> 5;
        const int col = tid * 8;
        const uint64_t rowBase = (uint64_t(row) * groups + group) * G + col;
        const uint64_t wBase = uint64_t(group) * G + col;

        const uint4 kRaw = *reinterpret_cast<const uint4 *>(keyHalf + rowBase);
        const half2 *kH2 = reinterpret_cast<const half2 *>(&kRaw);
        float k[8];
        float2 kf0 = __half22float2(kH2[0]); k[0] = kf0.x; k[1] = kf0.y;
        float2 kf1 = __half22float2(kH2[1]); k[2] = kf1.x; k[3] = kf1.y;
        float2 kf2 = __half22float2(kH2[2]); k[4] = kf2.x; k[5] = kf2.y;
        float2 kf3 = __half22float2(kH2[3]); k[6] = kf3.x; k[7] = kf3.y;

        const float4 q0 = ple_ld_cs_f4(reinterpret_cast<const float4 *>(hyperQuery + rowBase));
        const float4 q1 = ple_ld_cs_f4(reinterpret_cast<const float4 *>(hyperQuery + rowBase + 4));
        const float q[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};

        float sumK = 0.0f, sumQ = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            sumK = fmaf(k[i], k[i], sumK);
            sumQ = fmaf(q[i], q[i], sumQ);
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            sumK += __shfl_down_sync(0xffffffffu, sumK, off);
            sumQ += __shfl_down_sync(0xffffffffu, sumQ, off);
        }
        __shared__ float shK[8], shQ[8], shDot[8], shG[8];
        __shared__ float shScaleK, shScaleQ, shProb, shScaleG;
        if (lane == 0) { shK[warp] = sumK; shQ[warp] = sumQ; }
        __syncthreads();
        if (warp == 0) {
            float sk = (lane < 8) ? shK[lane] : 0.0f;
            float sq = (lane < 8) ? shQ[lane] : 0.0f;
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                sk += __shfl_down_sync(0xffffffffu, sk, off);
                sq += __shfl_down_sync(0xffffffffu, sq, off);
            }
            if (lane == 0) {
                shScaleK = rsqrtf(sk / float(G) + eps);
                shScaleQ = rsqrtf(sq / float(G) + eps);
            }
        }
        __syncthreads();

        const float scK = shScaleK, scQ = shScaleQ;
        const float4 wk0 = __ldg(reinterpret_cast<const float4 *>(normKeyW + wBase));
        const float4 wk1 = __ldg(reinterpret_cast<const float4 *>(normKeyW + wBase + 4));
        const float4 wq0 = __ldg(reinterpret_cast<const float4 *>(normQueryW + wBase));
        const float4 wq1 = __ldg(reinterpret_cast<const float4 *>(normQueryW + wBase + 4));
        const float wk[8] = {wk0.x, wk0.y, wk0.z, wk0.w, wk1.x, wk1.y, wk1.z, wk1.w};
        const float wq[8] = {wq0.x, wq0.y, wq0.z, wq0.w, wq1.x, wq1.y, wq1.z, wq1.w};

        float dot = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            dot = fmaf(k[i] * scK * wk[i], q[i] * scQ * wq[i], dot);
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            dot += __shfl_down_sync(0xffffffffu, dot, off);
        }
        if (lane == 0) shDot[warp] = dot;
        __syncthreads();
        if (warp == 0) {
            float d = (lane < 8) ? shDot[lane] : 0.0f;
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                d += __shfl_down_sync(0xffffffffu, d, off);
            }
            if (lane == 0) {
                const float invSqrt = 1.0f / sqrtf(float(G));
                float gate = d * invSqrt;
                if (gate != 0.0f) {
                    gate = copysignf(sqrtf(fmaxf(fabsf(gate), 1e-6f)), gate);
                }
                const float p = 1.0f / (1.0f + expf(-gate));
                shProb = p;
                probOut[item] = p;
            }
        }
        __syncthreads();

        const float prob = shProb;
        const uint4 vRaw = __ldg(reinterpret_cast<const uint4 *>(valHalf + uint64_t(row) * G + col));
        const half2 *vH2 = reinterpret_cast<const half2 *>(&vRaw);
        float g[8];
        float2 vf0 = __half22float2(vH2[0]); g[0] = prob * vf0.x; g[1] = prob * vf0.y;
        float2 vf1 = __half22float2(vH2[1]); g[2] = prob * vf1.x; g[3] = prob * vf1.y;
        float2 vf2 = __half22float2(vH2[2]); g[4] = prob * vf2.x; g[5] = prob * vf2.y;
        float2 vf3 = __half22float2(vH2[3]); g[6] = prob * vf3.x; g[7] = prob * vf3.y;

        float sumG = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) sumG = fmaf(g[i], g[i], sumG);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            sumG += __shfl_down_sync(0xffffffffu, sumG, off);
        }
        if (lane == 0) shG[warp] = sumG;
        __syncthreads();
        if (warp == 0) {
            float sg = (lane < 8) ? shG[lane] : 0.0f;
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                sg += __shfl_down_sync(0xffffffffu, sg, off);
            }
            if (lane == 0) shScaleG = rsqrtf(sg / float(G) + eps);
        }
        __syncthreads();

        const float scG = shScaleG;
        const float4 wc0 = __ldg(reinterpret_cast<const float4 *>(normConvW + wBase));
        const float4 wc1 = __ldg(reinterpret_cast<const float4 *>(normConvW + wBase + 4));
        *reinterpret_cast<float4 *>(normalizedOut + rowBase) = make_float4(
            g[0] * scG * wc0.x, g[1] * scG * wc0.y, g[2] * scG * wc0.z, g[3] * scG * wc0.w);
        *reinterpret_cast<float4 *>(normalizedOut + rowBase + 4) = make_float4(
            g[4] * scG * wc1.x, g[5] * scG * wc1.y, g[6] * scG * wc1.z, g[7] * scG * wc1.w);
    }

    // Vectorized float4 dilated causal conv1d (kernel==4) along stride-dilation sliding windows
    // + on-the-fly prob*valHalf gated term + SiLU + streaming in-place residual add into hyperResidual.
    __global__ __launch_bounds__(256) void Qwen4PleCausalConv4AddInplaceVec4Kernel(
            const float * __restrict__ normalized,
            const half * __restrict__ valHalf,
            const float * __restrict__ probOut,
            const float * __restrict__ convWeight,
            const float * __restrict__ history,
            float * __restrict__ hyperResidual,
            int sequence, int channels, int groupChannels, int groups, int dilation, int historyLength) {
        constexpr int K = 8;
        const int C4 = channels >> 2;
        const int G4 = groupChannels >> 2;
        const int c4 = blockIdx.x * 256 + threadIdx.x;
        if (c4 >= C4) return;
        const int group = c4 / G4;
        const int localC4 = c4 - group * G4;

        const int laneD = blockIdx.y % dilation;
        const int chunk = blockIdx.y / dilation;
        const int t0 = laneD + chunk * K * dilation;
        if (t0 >= sequence) return;

        const float4 *cw4 = reinterpret_cast<const float4 *>(convWeight);
        const float4 w0 = __ldg(cw4 + c4 * 4 + 0);
        const float4 w1 = __ldg(cw4 + c4 * 4 + 1);
        const float4 w2 = __ldg(cw4 + c4 * 4 + 2);
        const float4 w3 = __ldg(cw4 + c4 * 4 + 3);

        const float4 *norm4 = reinterpret_cast<const float4 *>(normalized);
        const float4 *hist4 = reinterpret_cast<const float4 *>(history);
        const uint2 *val2 = reinterpret_cast<const uint2 *>(valHalf);
        float4 *hyper4 = reinterpret_cast<float4 *>(hyperResidual);

        auto loadNorm = [&](int r) -> float4 {
            return (r >= 0) ? norm4[uint64_t(r) * C4 + c4]
                            : hist4[uint64_t(historyLength + r) * C4 + c4];
        };
        float4 s0 = loadNorm(t0 - historyLength);
        float4 s1 = loadNorm(t0 - historyLength + dilation);
        float4 s2 = loadNorm(t0 - historyLength + 2 * dilation);

#pragma unroll 1
        for (int step = 0; step < K; ++step) {
            const int tok = t0 + step * dilation;
            if (tok >= sequence) break;
            const float4 s3 = norm4[uint64_t(tok) * C4 + c4];
            const float sum0 = fmaf(s0.x, w0.x, fmaf(s1.x, w0.y, fmaf(s2.x, w0.z, s3.x * w0.w)));
            const float sum1 = fmaf(s0.y, w1.x, fmaf(s1.y, w1.y, fmaf(s2.y, w1.z, s3.y * w1.w)));
            const float sum2 = fmaf(s0.z, w2.x, fmaf(s1.z, w2.y, fmaf(s2.z, w2.z, s3.z * w2.w)));
            const float sum3 = fmaf(s0.w, w3.x, fmaf(s1.w, w3.y, fmaf(s2.w, w3.z, s3.w * w3.w)));

            const float prob = __ldg(probOut + tok * groups + group);
            const uint2 vRaw = val2[uint64_t(tok) * G4 + localC4];
            const float2 vf0 = __half22float2(*reinterpret_cast<const half2 *>(&vRaw.x));
            const float2 vf1 = __half22float2(*reinterpret_cast<const half2 *>(&vRaw.y));

            const uint64_t off4 = uint64_t(tok) * C4 + c4;
            float4 hr = ple_ld_cs_f4(hyper4 + off4);
            hr.x += fmaf(prob, vf0.x, sum0 / (1.0f + expf(-sum0)));
            hr.y += fmaf(prob, vf0.y, sum1 / (1.0f + expf(-sum1)));
            hr.z += fmaf(prob, vf1.x, sum2 / (1.0f + expf(-sum2)));
            hr.w += fmaf(prob, vf1.y, sum3 / (1.0f + expf(-sum3)));
            ple_st_cs_f4(hyper4 + off4, hr);

            s0 = s1; s1 = s2; s2 = s3;
        }
    }

    struct PleLtPlanKey {
        int m, n, k;
        bool operator<(const PleLtPlanKey &o) const {
            if (m != o.m) return m < o.m;
            if (n != o.n) return n < o.n;
            return k < o.k;
        }
    };
    struct PleLtPlan {
        cublasLtMatmulDesc_t desc = nullptr;
        cublasLtMatrixLayout_t lA = nullptr, lB = nullptr, lC = nullptr;
        cublasLtMatmulAlgo_t algo{};
        bool valid = false;
    };
    struct PleDeviceState {
        cublasLtHandle_t lt = nullptr;
        std::map<PleLtPlanKey, PleLtPlan> plans;
    };
    std::mutex gPleLtMutex;
    PleDeviceState gPleLtStates[64];

    bool RunPleLtHalf(int device, int outCols, int rows, int inCols,
                      const half *weight, const half *input, half *output,
                      void *ws, size_t wsBytes, cudaStream_t stream) {
        if (device < 0 || device >= 64) return false;
        cublasLtHandle_t lt = nullptr;
        PleLtPlan plan{};
        {
            std::lock_guard<std::mutex> lock(gPleLtMutex);
            auto &st = gPleLtStates[device];
            if (!st.lt && cublasLtCreate(&st.lt) != CUBLAS_STATUS_SUCCESS) return false;
            lt = st.lt;
            PleLtPlanKey key{outCols, rows, inCols};
            auto it = st.plans.find(key);
            if (it == st.plans.end()) {
                PleLtPlan p{};
                cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
                if (cublasLtMatmulDescCreate(&p.desc, CUBLAS_COMPUTE_16F, CUDA_R_16F) == CUBLAS_STATUS_SUCCESS &&
                    cublasLtMatmulDescSetAttribute(p.desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT)) == CUBLAS_STATUS_SUCCESS &&
                    cublasLtMatmulDescSetAttribute(p.desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN)) == CUBLAS_STATUS_SUCCESS &&
                    cublasLtMatrixLayoutCreate(&p.lA, CUDA_R_16F, inCols, outCols, inCols) == CUBLAS_STATUS_SUCCESS &&
                    cublasLtMatrixLayoutCreate(&p.lB, CUDA_R_16F, inCols, rows, inCols) == CUBLAS_STATUS_SUCCESS &&
                    cublasLtMatrixLayoutCreate(&p.lC, CUDA_R_16F, outCols, rows, outCols) == CUBLAS_STATUS_SUCCESS) {
                    cublasLtMatmulPreference_t pref = nullptr;
                    if (cublasLtMatmulPreferenceCreate(&pref) == CUBLAS_STATUS_SUCCESS) {
                        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &wsBytes, sizeof(wsBytes));
                        cublasLtMatmulHeuristicResult_t res[12]{};
                        int found = 0;
                        if (cublasLtMatmulAlgoGetHeuristic(lt, p.desc, p.lA, p.lB, p.lC, p.lC, pref, 12, res, &found) == CUBLAS_STATUS_SUCCESS &&
                            found > 0) {
                            const half a1 = __float2half_rn(1.0f), b0 = __float2half_rn(0.0f);
                            float bestMs = 1e30f;
                            cudaEvent_t ev0 = nullptr, ev1 = nullptr;
                            const bool canTime = (found > 1) && (rows >= 2048) &&
                                                 !FastllmCudaGraphIsCapturingFast() &&
                                                 cudaEventCreate(&ev0) == cudaSuccess &&
                                                 cudaEventCreate(&ev1) == cudaSuccess;
                            for (int i = 0; i < found; ++i) {
                                if (res[i].state != CUBLAS_STATUS_SUCCESS || res[i].workspaceSize > wsBytes) continue;
                                if (!p.valid) { p.algo = res[i].algo; p.valid = true; }
                                if (!canTime) break;
                                if (cublasLtMatmul(lt, p.desc, &a1, weight, p.lA, input, p.lB, &b0,
                                                   output, p.lC, output, p.lC, &res[i].algo, ws, wsBytes, stream) != CUBLAS_STATUS_SUCCESS)
                                    continue;
                                cudaEventRecord(ev0, stream);
                                for (int r = 0; r < 3; ++r) {
                                    cublasLtMatmul(lt, p.desc, &a1, weight, p.lA, input, p.lB, &b0,
                                                   output, p.lC, output, p.lC, &res[i].algo, ws, wsBytes, stream);
                                }
                                cudaEventRecord(ev1, stream);
                                if (cudaEventSynchronize(ev1) == cudaSuccess) {
                                    float ms = 0.0f;
                                    if (cudaEventElapsedTime(&ms, ev0, ev1) == cudaSuccess && ms < bestMs) {
                                        bestMs = ms;
                                        p.algo = res[i].algo;
                                        p.valid = true;
                                    }
                                }
                            }
                            if (ev0) cudaEventDestroy(ev0);
                            if (ev1) cudaEventDestroy(ev1);
                        }
                        cublasLtMatmulPreferenceDestroy(pref);
                    }
                }
                if (!p.valid) {
                    if (p.desc) cublasLtMatmulDescDestroy(p.desc);
                    if (p.lA) cublasLtMatrixLayoutDestroy(p.lA);
                    if (p.lB) cublasLtMatrixLayoutDestroy(p.lB);
                    if (p.lC) cublasLtMatrixLayoutDestroy(p.lC);
                    return false;
                }
                it = st.plans.emplace(key, p).first;
            }
            plan = it->second;
        }
        const half alpha = __float2half_rn(1.0f), beta = __float2half_rn(0.0f);
        return cublasLtMatmul(lt, plan.desc, &alpha, weight, plan.lA, input, plan.lB, &beta,
                              output, plan.lC, output, plan.lC, &plan.algo, ws, wsBytes, stream) == CUBLAS_STATUS_SUCCESS;
    }
}
#endif

bool fastllm::qwen4::TryFusedPlePrefillInplace(
        const Data &embedding, Data &hyperResidual,
        Data &keyProjWeight, Data &valueProjWeight,
        const Data &normKeyWeight, const Data &normQueryWeight, const Data &normConvWeight,
        const Data &convWeight, const Data &historyIn, Data &historyOut,
        int hcCount, int convKernel, int dilation, float eps) {
#if defined(USE_ROCM) || defined(CUDA_NO_TENSOR_CORE)
    return false;
#else
    if (FastllmCudaGraphIsCapturingFast()) return false;
    if (hcCount != 4 || convKernel != 4 || dilation <= 0) return false;
    if (embedding.dataDevice != DataDevice::CUDA || hyperResidual.dataDevice != DataDevice::CUDA ||
        keyProjWeight.dataDevice != DataDevice::CUDA || valueProjWeight.dataDevice != DataDevice::CUDA ||
        normKeyWeight.dataDevice != DataDevice::CUDA || normQueryWeight.dataDevice != DataDevice::CUDA ||
        normConvWeight.dataDevice != DataDevice::CUDA || convWeight.dataDevice != DataDevice::CUDA ||
        historyIn.dataDevice != DataDevice::CUDA || historyOut.dataDevice != DataDevice::CUDA)
        return false;
    const bool embIsHalf = (embedding.dataType == DataType::FLOAT16);
    const bool fp8 = embIsHalf && FastllmCudaCanUnpackBlockFp8LinearWeight(keyProjWeight) &&
                     FastllmCudaCanUnpackBlockFp8LinearWeight(valueProjWeight);
    if ((!embIsHalf && embedding.dataType != DataType::FLOAT32) || hyperResidual.dataType != DataType::FLOAT32 ||
        (!fp8 && (keyProjWeight.dataType != DataType::FLOAT16 || valueProjWeight.dataType != DataType::FLOAT16)) ||
        normKeyWeight.dataType != DataType::FLOAT32 || normQueryWeight.dataType != DataType::FLOAT32 ||
        normConvWeight.dataType != DataType::FLOAT32 || convWeight.dataType != DataType::FLOAT32 ||
        historyIn.dataType != DataType::FLOAT32 || historyOut.dataType != DataType::FLOAT32)
        return false;
    if (embedding.dims.size() != 3 || hyperResidual.dims.size() != 3 ||
        embedding.dims[0] != 1 || hyperResidual.dims[0] != 1 ||
        embedding.dims[1] < 2 || embedding.dims[1] != hyperResidual.dims[1])
        return false;

    const int rows = embedding.dims[1];
    const int embedDim = embedding.dims[2];
    const int channels = hyperResidual.dims[2];
    const int groupChannels = channels / hcCount;
    const int historyLength = (convKernel - 1) * dilation;
    const int tailRows = rows % HyperPrefillTileRows;
    if (fp8 && tailRows > 0 && tailRows < 16) return false; // Keep the small-row FP32 projection.
    if (groupChannels != 2048 || channels != hcCount * groupChannels || embedDim <= 0 || (embedDim & 7) != 0)
        return false;
    if (keyProjWeight.dims != std::vector<int>({channels, embedDim}) ||
        valueProjWeight.dims != std::vector<int>({groupChannels, embedDim}) ||
        normKeyWeight.Count(0) != (uint64_t)channels ||
        normQueryWeight.Count(0) != (uint64_t)channels ||
        normConvWeight.Count(0) != (uint64_t)channels ||
        convWeight.Count(0) != (uint64_t)channels * convKernel ||
        historyIn.dims != std::vector<int>({historyLength, channels}) ||
        historyOut.dims != std::vector<int>({historyLength, channels}))
        return false;

    auto aligned16 = [](const void *p) { return p != nullptr && (reinterpret_cast<uintptr_t>(p) & 15u) == 0u; };
    if (!aligned16(embedding.cudaData) || !aligned16(hyperResidual.cudaData) ||
        !aligned16(keyProjWeight.cudaData) || !aligned16(valueProjWeight.cudaData) ||
        !aligned16(normKeyWeight.cudaData) || !aligned16(normQueryWeight.cudaData) ||
        !aligned16(normConvWeight.cudaData) || !aligned16(convWeight.cudaData) ||
        !aligned16(historyIn.cudaData) || !aligned16(historyOut.cudaData))
        return false;

    const int device = FastllmCudaGetDevice();
    constexpr int kGemmTile = 4096;
    constexpr int kFuseSubTile = 512;
    const int maxGemmTile = std::min(rows, kGemmTile);
    const int maxSubTile = std::min(rows, kFuseSubTile);
    auto align256 = [](size_t n) { return (n + 255) & ~size_t(255); };
    const size_t embHalfBytes = embIsHalf ? 0 : align256(size_t(maxGemmTile) * embedDim * sizeof(half));
    const size_t keyHalfBytes = align256(size_t(maxGemmTile) * channels * sizeof(half));
    const size_t valHalfBytes = align256(size_t(maxGemmTile) * groupChannels * sizeof(half));
    const size_t probBytes = align256(size_t(maxSubTile) * hcCount * sizeof(float));
    const size_t normBytes = align256(size_t(maxSubTile) * channels * sizeof(float));
    const size_t histBytes = align256(size_t(historyLength) * channels * sizeof(float));
    constexpr size_t ltWsBytes = 16 * 1024 * 1024;
    // Reuse the Lt workspace for one block-aligned FP8 weight panel.
    const int panelRows = (ltWsBytes / (sizeof(half) * size_t(embedDim))) / 128 * 128;
    if (fp8 && panelRows == 0) return false;
    const int numGemmTiles = (rows + kGemmTile - 1) / kGemmTile;
    int totalSubTiles = 0;
    for (int t = 0; t < numGemmTiles; ++t) {
        const int cnt = std::min(kGemmTile, rows - t * kGemmTile);
        totalSubTiles += (cnt + kFuseSubTile - 1) / kFuseSubTile;
    }
    const size_t tmpHistCount = (totalSubTiles > 1) ? 2 : 0;
    const size_t totalBytes = embHalfBytes + keyHalfBytes + valHalfBytes +
                              probBytes + normBytes + tmpHistCount * histBytes + ltWsBytes;

    void *wsRaw = nullptr;
    if (FastllmCudaTryMalloc(&wsRaw, totalBytes) != FASTLLM_CUDA_TRY_MALLOC_SUCCESS || wsRaw == nullptr)
        return false;
    struct WsGuard {
        void *p;
        ~WsGuard() { if (p) FastllmCudaFree(p); }
    } wsGuard{wsRaw};

    uint8_t *cur = static_cast<uint8_t *>(wsRaw);
    half *embHalfScratch = embIsHalf ? nullptr : reinterpret_cast<half *>(cur); cur += embHalfBytes;
    half *keyHalf = reinterpret_cast<half *>(cur); cur += keyHalfBytes;
    half *valHalf = reinterpret_cast<half *>(cur); cur += valHalfBytes;
    float *probBuf = reinterpret_cast<float *>(cur); cur += probBytes;
    float *normalized = reinterpret_cast<float *>(cur); cur += normBytes;
    float *histTmp[2] = {nullptr, nullptr};
    for (size_t i = 0; i < tmpHistCount; ++i) {
        histTmp[i] = reinterpret_cast<float *>(cur);
        cur += histBytes;
    }
    void *ltWs = cur;

    cudaStream_t stream = cudaStreamPerThread;
    const float *embBaseF32 = embIsHalf ? nullptr : static_cast<const float *>(embedding.cudaData);
    const half *embBaseF16 = embIsHalf ? static_cast<const half *>(embedding.cudaData) : nullptr;
    float *hyperBase = static_cast<float *>(hyperResidual.cudaData);
    const half *keyW = static_cast<const half *>(keyProjWeight.cudaData);
    const half *valW = static_cast<const half *>(valueProjWeight.cudaData);
    const float *nkW = static_cast<const float *>(normKeyWeight.cudaData);
    const float *nqW = static_cast<const float *>(normQueryWeight.cudaData);
    const float *ncW = static_cast<const float *>(normConvWeight.cudaData);
    const float *convW = static_cast<const float *>(convWeight.cudaData);
    const float *origHist = static_cast<const float *>(historyIn.cudaData);
    float *finalHist = static_cast<float *>(historyOut.cudaData);

    int subIdx = 0;
    for (int t = 0; t < numGemmTiles; ++t) {
        const int first = t * kGemmTile;
        const int cnt = std::min(kGemmTile, rows - first);

        const half *embTileHalf = nullptr;
        if (embIsHalf) {
            embTileHalf = embBaseF16 + size_t(first) * embedDim;
        } else {
            const int totalVec4 = (cnt * embedDim) >> 2;
            Qwen4PleFloat2HalfVec4Kernel<<<(totalVec4 + 255) / 256, 256, 0, stream>>>(
                embBaseF32 + size_t(first) * embedDim, embHalfScratch, totalVec4);
            embTileHalf = embHalfScratch;
        }

        if (fp8) {
            auto project = [&](Data &weight, half *dst) {
                const int cols = weight.dims[0];
                const half alpha = __float2half_rn(256.f), beta = __float2half_rn(0.f);
                for (int col = 0; col < cols; col += panelRows) {
                    const int panel = std::min(panelRows, cols - col);
                    FastllmCudaUnpackBlockFp8LinearWeight(weight, col, panel, ltWs);
                    const auto status = cublasGemmEx(getFastllmCublasHandle(), CUBLAS_OP_T, CUBLAS_OP_N,
                        panel, cnt, embedDim, &alpha, ltWs, CUDA_R_16F, embedDim, embTileHalf, CUDA_R_16F,
                        embedDim, &beta, dst + col, CUDA_R_16F, cols, CUDA_R_16F, CUBLAS_GEMM_DEFAULT);
                    AssertInFastLLM(status == CUBLAS_STATUS_SUCCESS, "Qwen FP8 PLE prefill GEMM failed.");
                }
            };
            project(keyProjWeight, keyHalf);
            project(valueProjWeight, valHalf);
        } else if (!RunPleLtHalf(device, channels, cnt, embedDim, keyW, embTileHalf, keyHalf, ltWs, ltWsBytes, stream) ||
            !RunPleLtHalf(device, groupChannels, cnt, embedDim, valW, embTileHalf, valHalf, ltWs, ltWsBytes, stream)) {
            AssertInFastLLM(t == 0, "Fused PLE cuBLASLt failed mid-sequence.");
            return false;
        }

        for (int subOff = 0; subOff < cnt; subOff += kFuseSubTile) {
            const int sub = std::min(kFuseSubTile, cnt - subOff);
            const float *curHist = (subIdx == 0) ? origHist : histTmp[(subIdx - 1) & 1];
            float *nxtHist = (subIdx + 1 == totalSubTiles) ? finalHist : histTmp[subIdx & 1];

            const half *kSub = keyHalf + size_t(subOff) * channels;
            const half *vSub = valHalf + size_t(subOff) * groupChannels;
            float *hyperSub = hyperBase + size_t(first + subOff) * channels;

            Qwen4PleFusedNormGateNorm2048Kernel<<<sub * hcCount, 256, 0, stream>>>(
                kSub, hyperSub, vSub, nkW, nqW, ncW, probBuf, normalized, sub, hcCount, eps);

            const int C4 = channels >> 2;
            const int chainsPerD = (sub + dilation - 1) / dilation;
            const int chunksPerD = (chainsPerD + 7) / 8;
            dim3 convGrid((C4 + 255) / 256, dilation * chunksPerD);
            Qwen4PleCausalConv4AddInplaceVec4Kernel<<<convGrid, 256, 0, stream>>>(
                normalized, vSub, probBuf, convW, curHist, hyperSub,
                sub, channels, groupChannels, hcCount, dilation, historyLength);

            const uint64_t histTotal = uint64_t(historyLength) * channels;
            const int histBlocks = std::min<uint64_t>(1024, (histTotal + 255) / 256);
            Qwen4PLEUpdateHistoryKernel<<<histBlocks, 256, 0, stream>>>(
                normalized, curHist, nxtHist, histTotal, sub, channels, historyLength);
            ++subIdx;
        }
    }
    DeviceSync();
    return cudaGetLastError() == cudaSuccess;
#endif
}

bool FastllmCudaQwen4HyperMix(
        const fastllm::Data &normalized,
        const fastllm::Data &mixLogits,
        fastllm::Data &output, int groups) {
    if (normalized.dataDevice != fastllm::DataDevice::CUDA ||
        mixLogits.dataDevice != fastllm::DataDevice::CUDA ||
        output.dataDevice != fastllm::DataDevice::CUDA ||
        normalized.cudaData == nullptr || mixLogits.cudaData == nullptr ||
        output.cudaData == nullptr || normalized.dims.empty() || groups <= 0 ||
        normalized.dims != mixLogits.dims ||
        normalized.dims.back() % groups != 0 ||
        output.dataType != normalized.dataType ||
        !Qwen4CudaActivationType(normalized.dataType) ||
        !Qwen4CudaActivationType(mixLogits.dataType)) {
        return false;
    }
    const int outputChannels = normalized.dims.back() / groups;
    const uint64_t count = normalized.Count(0) / groups;
    constexpr int threads = 256;
    const int blocks = (int)((count + threads - 1) / threads);
    if (normalized.dataType == fastllm::DataType::FLOAT32) {
        if (mixLogits.dataType == fastllm::DataType::FLOAT32) {
            Qwen4LaunchHyperMix<float, float>(
                normalized.cudaData, mixLogits.cudaData, output.cudaData,
                blocks, threads, count, groups, outputChannels);
        } else if (mixLogits.dataType == fastllm::DataType::FLOAT16) {
            Qwen4LaunchHyperMix<float, half>(
                normalized.cudaData, mixLogits.cudaData, output.cudaData,
                blocks, threads, count, groups, outputChannels);
        } else {
            Qwen4LaunchHyperMix<float, __nv_bfloat16>(
                normalized.cudaData, mixLogits.cudaData, output.cudaData,
                blocks, threads, count, groups, outputChannels);
        }
    } else if (normalized.dataType == fastllm::DataType::FLOAT16) {
        if (mixLogits.dataType == fastllm::DataType::FLOAT32) {
            Qwen4LaunchHyperMix<half, float>(
                normalized.cudaData, mixLogits.cudaData, output.cudaData,
                blocks, threads, count, groups, outputChannels);
        } else if (mixLogits.dataType == fastllm::DataType::FLOAT16) {
            Qwen4LaunchHyperMix<half, half>(
                normalized.cudaData, mixLogits.cudaData, output.cudaData,
                blocks, threads, count, groups, outputChannels);
        } else {
            Qwen4LaunchHyperMix<half, __nv_bfloat16>(
                normalized.cudaData, mixLogits.cudaData, output.cudaData,
                blocks, threads, count, groups, outputChannels);
        }
    } else {
        if (mixLogits.dataType == fastllm::DataType::FLOAT32) {
            Qwen4LaunchHyperMix<__nv_bfloat16, float>(
                normalized.cudaData, mixLogits.cudaData, output.cudaData,
                blocks, threads, count, groups, outputChannels);
        } else if (mixLogits.dataType == fastllm::DataType::FLOAT16) {
            Qwen4LaunchHyperMix<__nv_bfloat16, half>(
                normalized.cudaData, mixLogits.cudaData, output.cudaData,
                blocks, threads, count, groups, outputChannels);
        } else {
            Qwen4LaunchHyperMix<__nv_bfloat16, __nv_bfloat16>(
                normalized.cudaData, mixLogits.cudaData, output.cudaData,
                blocks, threads, count, groups, outputChannels);
        }
    }
    DeviceSync();
    return cudaGetLastError() == cudaSuccess;
}

bool FastllmCudaQwen4HyperMixPromotedFloatLogits(
        const fastllm::Data &normalized,
        const fastllm::Data &mixLogits,
        fastllm::Data &output, int groups) {
    if (normalized.dataDevice != fastllm::DataDevice::CUDA ||
        mixLogits.dataDevice != fastllm::DataDevice::CUDA ||
        output.dataDevice != fastllm::DataDevice::CUDA ||
        normalized.dataType != fastllm::DataType::FLOAT32 ||
        mixLogits.dataType != fastllm::DataType::FLOAT16 ||
        (output.dataType != fastllm::FLOAT32 && output.dataType != fastllm::FLOAT16) ||
        normalized.cudaData == nullptr || mixLogits.cudaData == nullptr ||
        output.cudaData == nullptr || normalized.dims.empty() || groups <= 0 ||
        normalized.dims != mixLogits.dims ||
        normalized.dims.back() % groups != 0 || output.Count(0) != normalized.Count(0) / groups) {
        return false;
    }
    const int outputChannels = normalized.dims.back() / groups;
    const uint64_t count = normalized.Count(0) / groups;
    constexpr int threads = 256;
    auto launch = [&](auto *dst) {
#ifndef USE_ROCM
        if (groups == 4 && count >= 65536) {
            if (const float *table = Qwen4PromotedSigmoidTable()) {
                const uint64_t rows = count / outputChannels;
                if (rows >= 32 && outputChannels % 4 == 0 &&
                    (reinterpret_cast<uintptr_t>(normalized.cudaData) & 15) == 0 &&
                    (reinterpret_cast<uintptr_t>(mixLogits.cudaData) & 7) == 0 &&
                    (reinterpret_cast<uintptr_t>(dst) & (4 * sizeof(*dst) - 1)) == 0) {
                    constexpr int blockSize = 128;
                    const int vectors = outputChannels / 4;
                    const dim3 grid((vectors + blockSize - 1) / blockSize, std::min<uint64_t>(rows, 65535));
                    Qwen4HyperMixVector<<<grid, blockSize, 0, cudaStreamPerThread>>>(
                        static_cast<const float4 *>(normalized.cudaData), static_cast<const ushort4 *>(mixLogits.cudaData),
                        dst, table, vectors, rows);
                    return;
                }
                Qwen4HyperMixTable<<<(count + threads - 1) / threads, threads, 0, cudaStreamPerThread>>>(
                    (const float*)normalized.cudaData, (const half*)mixLogits.cudaData,
                    dst, table, count, outputChannels);
                return;
            }
        }
#endif
        if (groups == 4) {
            const int itemsPerBlock = threads / groups;
            const int blocks = (int)((count + itemsPerBlock - 1) /
                                     itemsPerBlock);
            Qwen4HyperMixFourGroupPromotedFloatKernel<half><<<
                blocks, threads, 0, cudaStreamPerThread>>>(
                (const float*)normalized.cudaData,
                (const half*)mixLogits.cudaData,
                dst, count, outputChannels);
        } else {
            const int blocks = (int)((count + threads - 1) / threads);
            Qwen4HyperMixPromotedFloatKernel<half><<<
                blocks, threads, 0, cudaStreamPerThread>>>(
                (const float*)normalized.cudaData,
                (const half*)mixLogits.cudaData,
                dst, count, groups, outputChannels);
        }
    };
    if (output.dataType == fastllm::FLOAT16) launch(static_cast<half *>(output.cudaData));
    else launch(static_cast<float *>(output.cudaData));
    DeviceSync();
    return cudaGetLastError() == cudaSuccess;
}

bool FastllmCudaQwen4HyperPrepare(
        const fastllm::Data &input,
        fastllm::Data &activated, int groups) {
    if (input.dataDevice != fastllm::DataDevice::CUDA ||
        activated.dataDevice != fastllm::DataDevice::CUDA ||
        input.cudaData == nullptr || activated.cudaData == nullptr ||
        input.dims.empty() || groups <= 0 ||
        input.dataType != activated.dataType ||
        !Qwen4CudaActivationType(input.dataType)) {
        return false;
    }
    const uint64_t count = input.Count(0);
    if (activated.Count(0) != count) {
        return false;
    }
    constexpr int threads = 256;
    const int blocks = (int)((count + threads - 1) / threads);
    if (input.dataType == fastllm::DataType::FLOAT32) {
        Qwen4HyperPrepareKernel<<<
            blocks, threads, 0, cudaStreamPerThread>>>(
            (const float*)input.cudaData, (float*)activated.cudaData,
            count, groups);
    } else if (input.dataType == fastllm::DataType::FLOAT16) {
        Qwen4HyperPrepareKernel<<<
            blocks, threads, 0, cudaStreamPerThread>>>(
            (const half*)input.cudaData, (half*)activated.cudaData,
            count, groups);
    } else {
        Qwen4HyperPrepareKernel<<<
            blocks, threads, 0, cudaStreamPerThread>>>(
            (const __nv_bfloat16*)input.cudaData,
            (__nv_bfloat16*)activated.cudaData,
            count, groups);
    }
    DeviceSync();
    return cudaGetLastError() == cudaSuccess;
}

bool FastllmCudaQwen4HyperInject(
        const fastllm::Data &input, fastllm::Data &output, int groups) {
    if (input.dataDevice != fastllm::DataDevice::CUDA ||
        output.dataDevice != fastllm::DataDevice::CUDA ||
        input.cudaData == nullptr || output.cudaData == nullptr ||
        input.dims.empty() || groups <= 0 || input.dims.back() != groups ||
        input.dataType != output.dataType ||
        !Qwen4CudaActivationType(input.dataType)) {
        return false;
    }
    const uint64_t count = input.Count(0);
    constexpr int threads = 256;
    const int blocks = (int)((count + threads - 1) / threads);
    if (input.dataType == fastllm::DataType::FLOAT32) {
        Qwen4HyperInjectKernel<<<blocks, threads, 0, cudaStreamPerThread>>>(
            (const float*)input.cudaData, (float*)output.cudaData,
            count, groups);
    } else if (input.dataType == fastllm::DataType::FLOAT16) {
        Qwen4HyperInjectKernel<<<blocks, threads, 0, cudaStreamPerThread>>>(
            (const half*)input.cudaData, (half*)output.cudaData,
            count, groups);
    } else {
        Qwen4HyperInjectKernel<<<blocks, threads, 0, cudaStreamPerThread>>>(
            (const __nv_bfloat16*)input.cudaData,
            (__nv_bfloat16*)output.cudaData, count, groups);
    }
    DeviceSync();
    return cudaGetLastError() == cudaSuccess;
}

bool FastllmCudaQwen4HyperCombine(
        const fastllm::Data &hyperInput,
        const fastllm::Data &blockOutput,
        const fastllm::Data &injection,
        fastllm::Data &output, int groups) {
    if (hyperInput.dataDevice != fastllm::DataDevice::CUDA ||
        blockOutput.dataDevice != fastllm::DataDevice::CUDA ||
        injection.dataDevice != fastllm::DataDevice::CUDA ||
        output.dataDevice != fastllm::DataDevice::CUDA ||
        hyperInput.cudaData == nullptr || blockOutput.cudaData == nullptr ||
        injection.cudaData == nullptr || output.cudaData == nullptr ||
        hyperInput.dims.empty() || groups <= 0 ||
        hyperInput.dims.back() % groups != 0 ||
        hyperInput.dataType != output.dataType ||
        !Qwen4CudaActivationType(hyperInput.dataType) ||
        !Qwen4CudaActivationType(blockOutput.dataType) ||
        !Qwen4CudaActivationType(injection.dataType)) {
        return false;
    }
    const int blockChannels = hyperInput.dims.back() / groups;
    const int rows = (int)(hyperInput.Count(0) / hyperInput.dims.back());
    if (blockOutput.Count(0) != (uint64_t)rows * blockChannels ||
        injection.Count(0) != (uint64_t)rows * groups) {
        return false;
    }
    const uint64_t count = hyperInput.Count(0);
    constexpr int threads = 256;
    const int blocks = (int)((count + threads - 1) / threads);
    if (hyperInput.dataType == fastllm::DataType::FLOAT32) {
        const bool canVec4 =
            (blockChannels % 4 == 0) &&
            injection.dataType == fastllm::DataType::FLOAT32 &&
            (blockOutput.dataType == fastllm::DataType::FLOAT32 ||
             blockOutput.dataType == fastllm::DataType::FLOAT16) &&
            ((reinterpret_cast<uintptr_t>(hyperInput.cudaData) |
              reinterpret_cast<uintptr_t>(output.cudaData) |
              reinterpret_cast<uintptr_t>(blockOutput.cudaData)) & 15u) == 0u;
        if (canVec4) {
#if !defined(USE_ROCM) && CUDART_VERSION >= 11030
            fastllm_moe_soa_sm75::CapturedReduction reduction;
            if (groups == 4 && blockChannels == 2048 && blockOutput.dataType == fastllm::FLOAT32 &&
                FastllmCudaRuntimeArch() == 75 && reduction.match(blockOutput.cudaData, rows)) {
                // The temporary slice buffer may have been recycled for the residual.
                auto overlaps = [&](const void *ptr, size_t bytes) {
                    const auto dst = uintptr_t(output.cudaData), src = uintptr_t(ptr);
                    return dst < src + bytes && src < dst + count * sizeof(float);
                };
                if (!overlaps(reduction.input.partials, rows * 64 * 2048 * sizeof(float)) &&
                    !overlaps(reduction.input.indices, rows * 8 * sizeof(int32_t)) &&
                    reduction.replace(Qwen4MoeHyperCombineKernel, dim3(64, rows), dim3(32, 8),
                        reduction.input, hyperInput.cudaData, injection.cudaData, output.cudaData)) return true;
            }
#endif
            const int blockChannels4 = blockChannels / 4;
            const uint64_t totalVecs = (uint64_t)rows * (uint64_t)blockChannels4;
            const int vecBlocks = (int)((totalVecs + threads - 1) / threads);
            Qwen4HyperCombineFp32Vec4Kernel<<<vecBlocks, threads, 0, cudaStreamPerThread>>>(
                (const float4*)hyperInput.cudaData,
                blockOutput.cudaData, (int)blockOutput.dataType,
                (const float*)injection.cudaData,
                (float4*)output.cudaData, (uint64_t)rows, groups, blockChannels4);
        } else {
            Qwen4HyperCombineKernel<<<blocks, threads, 0, cudaStreamPerThread>>>(
                (const float*)hyperInput.cudaData,
                blockOutput.cudaData, (int)blockOutput.dataType,
                injection.cudaData, (int)injection.dataType,
                (float*)output.cudaData, count, groups, blockChannels);
        }
    } else if (hyperInput.dataType == fastllm::DataType::FLOAT16) {
        Qwen4HyperCombineKernel<<<blocks, threads, 0, cudaStreamPerThread>>>(
            (const half*)hyperInput.cudaData,
            blockOutput.cudaData, (int)blockOutput.dataType,
            injection.cudaData, (int)injection.dataType,
            (half*)output.cudaData, count, groups, blockChannels);
    } else {
        Qwen4HyperCombineKernel<<<blocks, threads, 0, cudaStreamPerThread>>>(
            (const __nv_bfloat16*)hyperInput.cudaData,
            blockOutput.cudaData, (int)blockOutput.dataType,
            injection.cudaData, (int)injection.dataType,
            (__nv_bfloat16*)output.cudaData, count, groups,
            blockChannels);
    }
    DeviceSync();
    return cudaGetLastError() == cudaSuccess;
}

bool FastllmCudaQwen4HyperCombineRMSNorm(
        const fastllm::Data &hyperInput,
        const fastllm::Data &blockOutput,
        const fastllm::Data &injection,
        const fastllm::Data &normWeight,
        fastllm::Data &residual,
        fastllm::Data &normalized,
        float eps, int groups,
        fastllm::Data *normalizedStorage) {
    if (hyperInput.dataDevice != fastllm::DataDevice::CUDA ||
        blockOutput.dataDevice != fastllm::DataDevice::CUDA ||
        injection.dataDevice != fastllm::DataDevice::CUDA ||
        normWeight.dataDevice != fastllm::DataDevice::CUDA ||
        residual.dataDevice != fastllm::DataDevice::CUDA ||
        normalized.dataDevice != fastllm::DataDevice::CUDA ||
        hyperInput.cudaData == nullptr || blockOutput.cudaData == nullptr ||
        injection.cudaData == nullptr || normWeight.cudaData == nullptr ||
        residual.cudaData == nullptr || normalized.cudaData == nullptr ||
        hyperInput.dims.empty() || groups <= 0 ||
        hyperInput.dims.back() % groups != 0 ||
        hyperInput.dataType != residual.dataType ||
        hyperInput.dataType != normalized.dataType ||
        residual.dims != hyperInput.dims ||
        normalized.dims != hyperInput.dims ||
        (normalizedStorage != nullptr &&
         (normalizedStorage->dataDevice != fastllm::DataDevice::CUDA ||
          normalizedStorage->cudaData == nullptr ||
          normalizedStorage->dims != hyperInput.dims ||
          !Qwen4CudaActivationType(normalizedStorage->dataType))) ||
        normWeight.dataType != fastllm::DataType::FLOAT32 ||
        !Qwen4CudaActivationType(hyperInput.dataType) ||
        !Qwen4CudaActivationType(blockOutput.dataType) ||
        !Qwen4CudaActivationType(injection.dataType)) {
        return false;
    }
    const int groupChannels = hyperInput.dims.back() / groups;
    const int rows = (int)(hyperInput.Count(0) / hyperInput.dims.back());
    if (blockOutput.Count(0) != (uint64_t)rows * groupChannels ||
        injection.Count(0) != (uint64_t)rows * groups ||
        normWeight.Count(0) != (uint64_t)hyperInput.dims.back()) {
        return false;
    }

    constexpr int threads = 512;
    const int blocks = rows * groups;
    void *storageData = normalizedStorage == nullptr
        ? nullptr : normalizedStorage->cudaData;
    const int storageType = normalizedStorage == nullptr
        ? (int)fastllm::DataType::FLOAT16
        : (int)normalizedStorage->dataType;
    if (hyperInput.dataType == fastllm::DataType::FLOAT32) {
        auto launch = [&](auto tiles) {
            constexpr int TILES = decltype(tiles)::value;
#if !defined(USE_ROCM) && CUDART_VERSION >= 12000
            if constexpr (TILES > 0) {
                if (rows >= 1 && rows <= 8 && FastllmCudaRuntimeArch() >= 90) {
                    static thread_local int prevDev = -1;
                    static thread_local bool pdlOk = false;
                    const int dev = FastllmCudaGetDevice();
                    if (dev != prevDev) {
                        cudaFuncAttributes attr{};
                        auto rc = cudaFuncGetAttributes(&attr, Qwen4HyperCombineRMSNormKernel<float, threads, TILES, true>);
                        pdlOk = (rc == cudaSuccess && attr.binaryVersion >= 90 && attr.ptxVersion >= 90);
                        if (rc != cudaSuccess) cudaGetLastError();
                        prevDev = dev;
                    }
                    if (pdlOk) {
                        cudaLaunchAttribute attr{};
                        attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
                        attr.val.programmaticStreamSerializationAllowed = 1;
                        cudaLaunchConfig_t cfg{};
                        cfg.gridDim = dim3(blocks);
                        cfg.blockDim = dim3(threads);
                        cfg.dynamicSmemBytes = 0;
                        cfg.stream = cudaStreamPerThread;
                        cfg.attrs = &attr;
                        cfg.numAttrs = 1;
                        if (cudaLaunchKernelEx(&cfg, Qwen4HyperCombineRMSNormKernel<float, threads, TILES, true>,
                                (const float*)hyperInput.cudaData,
                                blockOutput.cudaData, (int)blockOutput.dataType,
                                injection.cudaData, (int)injection.dataType,
                                (const float*)normWeight.cudaData,
                                (float*)residual.cudaData, (float*)normalized.cudaData,
                                storageData, storageType,
                                rows, groups, groupChannels, eps) == cudaSuccess) {
                            return;
                        }
                    }
                }
            }
#endif
            Qwen4HyperCombineRMSNormKernel<float, threads, TILES, false><<<
                blocks, threads, 0, cudaStreamPerThread>>>(
                (const float*)hyperInput.cudaData,
                blockOutput.cudaData, (int)blockOutput.dataType,
                injection.cudaData, (int)injection.dataType,
                (const float*)normWeight.cudaData,
                (float*)residual.cudaData, (float*)normalized.cudaData,
                storageData, storageType,
                rows, groups, groupChannels, eps);
        };
        // Keep each thread's residual in registers through the RMS reduction.
        // Emit its FP16 projection view from the same FP32 normalized values.
        if (rows >= 1 && groupChannels % 4 == 0 && groupChannels <= 2 * 4 * threads &&
            (!storageData || storageType == int(fastllm::FLOAT16)))
            launch(std::integral_constant<int, 2>{});
        else launch(std::integral_constant<int, 0>{});
    } else if (hyperInput.dataType == fastllm::DataType::FLOAT16) {
        Qwen4HyperCombineRMSNormKernel<half, threads><<<
            blocks, threads, 0, cudaStreamPerThread>>>(
            (const half*)hyperInput.cudaData,
            blockOutput.cudaData, (int)blockOutput.dataType,
            injection.cudaData, (int)injection.dataType,
            (const float*)normWeight.cudaData,
            (half*)residual.cudaData, (half*)normalized.cudaData,
            storageData, storageType,
            rows, groups, groupChannels, eps);
    } else {
        Qwen4HyperCombineRMSNormKernel<__nv_bfloat16, threads><<<
            blocks, threads, 0, cudaStreamPerThread>>>(
            (const __nv_bfloat16*)hyperInput.cudaData,
            blockOutput.cudaData, (int)blockOutput.dataType,
            injection.cudaData, (int)injection.dataType,
            (const float*)normWeight.cudaData,
            (__nv_bfloat16*)residual.cudaData,
            (__nv_bfloat16*)normalized.cudaData,
            storageData, storageType,
            rows, groups, groupChannels, eps);
    }
    DeviceSync();
    return cudaGetLastError() == cudaSuccess;
}

#ifndef USE_ROCM
namespace fastllm::qwen4 {
bool TryFactoredNorm(const Data &input, const Data &block, const Data &injection, const Data &weight,
                     int groups, float eps, Data &residual, Data &scales, Data &projection) {
    constexpr int threads = 512, tiles = 2;
    if (&input == &residual && (input.isFake || input.cudaDataBorrowed || !input.cudaData ||
        input.expansionBytes < input.GetBytes())) return false;
    if (groups != 4 || input.dims.empty() || input.dims.back() <= 0 ||
        input.dims.back() % (4 * groups) || input.dataType != FLOAT32 || weight.dataType != FLOAT32 ||
        !Qwen4CudaActivationType(block.dataType) || !Qwen4CudaActivationType(injection.dataType) ||
        input.dataDeviceIds.size() != 1 || input.dataDeviceIds.front() != FastllmCudaGetDevice()) return false;
    const int width = input.dims.back() / groups;
    const auto n = input.Count(0) / input.dims.back();
    if (n < 32 || n > INT_MAX / groups || width > tiles * threads * 4 ||
        block.Count(0) != n * width || injection.Count(0) != n * groups ||
        weight.Count(0) != size_t(input.dims.back())) return false;
    for (const Data *tensor : {&input, &block, &injection, &weight})
        if (!DenseOn(*tensor, input.dataDeviceIds) || uintptr_t(tensor->cudaData) % 16) return false;
    const int device = input.dataDeviceIds.front(), rows = int(n);
    if (!PrepareOutput(residual, FLOAT32, input.dims, device) ||
        !PrepareOutput(scales, FLOAT32, {rows, groups}, device) ||
        !PrepareOutput(projection, FLOAT16, input.dims, device)) return false;
    auto launch = [&](auto *values) {
        Qwen4FactoredPrefillNorm<threads, tiles><<<rows * groups, threads, 0, cudaStreamPerThread>>>(
            static_cast<const float4 *>(input.cudaData), values, injection.cudaData, int(injection.dataType),
            static_cast<const float4 *>(weight.cudaData), static_cast<float4 *>(residual.cudaData),
            static_cast<float *>(scales.cudaData), static_cast<ushort4 *>(projection.cudaData), width / 4, groups, eps);
    };
    if (block.dataType == FLOAT32) launch(static_cast<const float *>(block.cudaData));
    else if (block.dataType == FLOAT16) launch(static_cast<const half *>(block.cudaData));
    else launch(static_cast<const __nv_bfloat16 *>(block.cudaData));
    AssertInFastLLM(cudaGetLastError() == cudaSuccess, "Qwen HC prefill normalization failed.");
    return true;
}

// Called after RunHyperMix has checked the shapes, layouts and output aliases.
bool TrySm75UpMix(const Data &residual, const Data &scales, const Data &weight,
                  const Data &lowRank, const Data &up, Data &mixed) {
#if !defined(CUDA_NO_TENSOR_CORE)
    const int rows = scales.dims[0];
    if (rows < 512 || mixed.dataType != FLOAT16 ||
        lowRank.dims.back() != 256 || residual.dims.back() != 8192 ||
        (uintptr_t(residual.cudaData) | uintptr_t(weight.cudaData) | uintptr_t(lowRank.cudaData) |
         uintptr_t(up.cudaData) | uintptr_t(mixed.cudaData)) % 16 ||
        FastllmCudaRuntimeArch() != 75 ||
        GetSm75HcKind(up.cudaData, FastllmCudaGetDevice()) != Sm75HcKind::Up8192x256 ||
        !(up.dataType == DATA_GGUF_FORMAT ? Qwen4HasKernelImage<qwen4_sm75::UpMix<true>, 75>()
                                          : Qwen4HasKernelImage<qwen4_sm75::UpMix<false>, 75>())) return false;
    bool arithmetic;
    const float *table = Qwen4PromotedSigmoidTable(&arithmetic);
    if (!table || !arithmetic) return false;
    auto launch = [&](auto q8) {
        qwen4_sm75::UpMix<decltype(q8)::value><<<dim3(64, ((rows + 511) / 512) * 8), 128, 0, cudaStreamPerThread>>>(
            static_cast<const uint4 *>(lowRank.cudaData), static_cast<const uint4 *>(up.cudaData),
            static_cast<const float4 *>(residual.cudaData), static_cast<const float *>(scales.cudaData),
            static_cast<const float4 *>(weight.cudaData), table, static_cast<ushort4 *>(mixed.cudaData), rows);
    };
    if (up.dataType == DATA_GGUF_FORMAT) launch(std::true_type{});
    else launch(std::false_type{});
    AssertInFastLLM(cudaGetLastError() == cudaSuccess, "Qwen HC up projection and mix failed.");
    return true;
#else
    return false;
#endif
}

bool FinishFactoredMix(const Data &residual, const Data &scales, const Data &weight, const Data &logits,
                       int groups, Data &mixed) {
    bool arithmetic;
    const float *table = Qwen4PromotedSigmoidTable(&arithmetic);
    const int vectors = residual.dims.back() / (4 * groups), rows = scales.dims[0];
    constexpr int threads = 128;
    auto launch = [&](auto fast, auto *out) {
        using Out = std::remove_pointer_t<decltype(out)>;
        Qwen4HyperMixVector<Out, true, decltype(fast)::value><<<
            dim3((vectors + threads - 1) / threads, std::min(rows, 65535)), threads, 0, cudaStreamPerThread>>>(
            static_cast<const float4 *>(residual.cudaData), static_cast<const ushort4 *>(logits.cudaData),
            out, table, vectors, rows, static_cast<const float *>(scales.cudaData),
            static_cast<const float4 *>(weight.cudaData));
    };
    auto dispatch = [&](auto *out) {
        if (!table) launch(std::integral_constant<Qwen4Gate, Qwen4Gate::Promoted>{}, out);
        else if (arithmetic) launch(std::integral_constant<Qwen4Gate, Qwen4Gate::Arithmetic>{}, out);
        else launch(std::integral_constant<Qwen4Gate, Qwen4Gate::Table>{}, out);
    };
    if (mixed.dataType == FLOAT16) dispatch(static_cast<half *>(mixed.cudaData));
    else if (mixed.dataType == FLOAT32) dispatch(static_cast<float *>(mixed.cudaData));
    else return false;
    return cudaGetLastError() == cudaSuccess;
}
}
#endif

static bool Qwen4SelectBlocksRaw(const float *scores, int32_t *selectedBlocks,
        int rows, int scoreCapacity, int selectedK, int queryStart,
        int compressRatio, const int32_t *decodeMeta) {
    // Bound the per-thread row cache as capacity grows. Wider blocks spread
    // long decode rows across more warps; batched prefill uses the 2-pass
    // 12-bit radix selector on SM70+ for large candidate counts. Dispatch uses
    // physical capacity so graph replay can advance the logical length safely.
    if (rows > 1 && decodeMeta == nullptr) {
        if (selectedK > 0 && selectedK <= 512 && scoreCapacity >= 2048 &&
            Qwen4HasKernelImage<Qwen4QSARadixSelectFast2PassKernel<512, 2048>, 70>()) {
            Qwen4QSARadixSelectFast2PassKernel<512, 2048><<<rows, 512, 0, cudaStreamPerThread>>>(
                scores, selectedBlocks, rows, scoreCapacity, selectedK,
                queryStart, compressRatio, decodeMeta);
            const cudaError_t fastErr = cudaGetLastError();
            if (fastErr == cudaSuccess) return true;
            if (fastErr != cudaErrorInvalidConfiguration &&
                fastErr != cudaErrorLaunchOutOfResources &&
                fastErr != cudaErrorNoKernelImageForDevice &&
                fastErr != cudaErrorInvalidDeviceFunction) {
                return false;
            }
        }
        if (scoreCapacity >= 32768) {
            Qwen4QSARadixSelectKernel<0, 1024><<<rows, 1024, 0, cudaStreamPerThread>>>(
                scores, selectedBlocks, rows, scoreCapacity, selectedK,
                queryStart, compressRatio, decodeMeta);
            const cudaError_t wideErr = cudaGetLastError();
            if (wideErr == cudaSuccess) return true;
            if (wideErr != cudaErrorInvalidConfiguration &&
                wideErr != cudaErrorLaunchOutOfResources) {
                return false;
            }
        }
    }
    auto selectKernel = Qwen4QSARadixSelectKernel<0>;
    int selectThreads = 256;
    if (rows == 1) {
        static const struct {
            int threads;
            int items;
            decltype(selectKernel) kernel;
        } kernels[] = {
            {256, 8, Qwen4QSARadixSelectKernel<8>},
            {256, 16, Qwen4QSARadixSelectKernel<16>},
            {256, 24, Qwen4QSARadixSelectKernel<24>},
            {256, 32, Qwen4QSARadixSelectKernel<32>},
            {256, 40, Qwen4QSARadixSelectKernel<40>},
            {512, 32, Qwen4QSARadixSelectKernel<32, 512>},
            {512, 40, Qwen4QSARadixSelectKernel<40, 512>},
            {1024, 24, Qwen4QSARadixSelectKernel<24, 1024>},
            {1024, 32, Qwen4QSARadixSelectKernel<32, 1024>},
            {1024, 36, Qwen4QSARadixSelectKernel<36, 1024>},
            {1024, 40, Qwen4QSARadixSelectKernel<40, 1024>},
            {1024, 64, Qwen4QSARadixSelectKernel<64, 1024>},
            {1024, 72, Qwen4QSARadixSelectKernel<72, 1024>}
        };
        selectKernel = Qwen4QSARadixSelectKernel<0, 1024>;
        selectThreads = 1024;
        for (const auto &entry : kernels) {
            if (scoreCapacity <= entry.threads * entry.items) {
                selectKernel = entry.kernel;
                selectThreads = entry.threads;
                break;
            }
        }
    } else {
        // Prefill rows also benefit hugely from single-pass register caching
        // (avoids 6x global-memory re-reads per row across 4 radix passes + compact).
        static const struct {
            int items;
            decltype(selectKernel) kernel;
        } prefillKernels[] = {
            {8, Qwen4QSARadixSelectKernel<8>},
            {16, Qwen4QSARadixSelectKernel<16>},
            {24, Qwen4QSARadixSelectKernel<24>},
            {32, Qwen4QSARadixSelectKernel<32>},
            {40, Qwen4QSARadixSelectKernel<40>}
        };
        for (const auto &entry : prefillKernels) {
            if (scoreCapacity <= 256 * entry.items) {
                selectKernel = entry.kernel;
                selectThreads = 256;
                break;
            }
        }
    }
    selectKernel<<<rows, selectThreads, 0, cudaStreamPerThread>>>(
        scores, selectedBlocks, rows, scoreCapacity, selectedK,
        queryStart, compressRatio, decodeMeta);
    const cudaError_t selectError = cudaGetLastError();
    if (selectError != cudaSuccess) {
        // Configuration/resource errors enqueue no work. Preserve a small
        // generic fallback on devices that cannot launch the wider variant.
        if (selectError != cudaErrorInvalidConfiguration &&
            selectError != cudaErrorLaunchOutOfResources) {
            return false;
        }
        Qwen4QSARadixSelectKernel<0><<<rows, 256, 0, cudaStreamPerThread>>>(
            scores, selectedBlocks, rows, scoreCapacity, selectedK,
            queryStart, compressRatio, decodeMeta);
        if (cudaGetLastError() != cudaSuccess) return false;
    }
    return true;
}

static bool FastllmCudaQwen4QSASelectLaunch(
        const fastllm::Data &query,
        const fastllm::Data &compressedKeys,
        const int32_t *decodeMeta,
        float *scores, int32_t *selectedBlocks,
        fastllm::Data *indices,
        int rows, int scoreCapacity, int selectedK, int outputWidth,
        int heads, int headDim,
        int compressRatio, int queryStart, int keyLength, int firstRow = 0,
        const half *splitKHi = nullptr, const half *splitKLo = nullptr) {
    constexpr int threads = 256;
    constexpr int warpsPerBlock = threads / 32;
    const int scoreItemsPerBlock = heads == 4
        ? threads / 4 : (heads < 4 ? threads : warpsPerBlock);
    const int scoreBlocks = std::min<uint64_t>(
        1024,
        ((uint64_t)rows * scoreCapacity + scoreItemsPerBlock - 1) /
            scoreItemsPerBlock);
    const float inverseSqrt = 1.0f / std::sqrt((float)headDim);
    const int activeBlocks = queryStart < 0 ? scoreCapacity
        : std::min(scoreCapacity, (queryStart + rows) / compressRatio);
    const bool hmmaEligible = decodeMeta == nullptr && rows >= 1 &&
        rows <= 64 * 65535 && activeBlocks >= 64 && heads == 4 && headDim == 128 &&
        (activeBlocks + int64_t(63)) / 64 <= 65535;
    bool tiledPrefill = decodeMeta == nullptr && rows >= 16 &&
        rows <= 8 * 65535 && activeBlocks >= 64 && heads == 4 && headDim == 128;
    if (tiledPrefill) {
        // No SM-specific instructions or reduced-precision math are required.
        // Retain the established kernel on devices that cannot fit the tile.
        static thread_local int checkedDevice = -1;
        static thread_local bool supported = false;
        int device = -1;
        if (cudaGetDevice(&device) != cudaSuccess) {
            tiledPrefill = false;
        } else {
            if (checkedDevice != device) {
                cudaDeviceProp properties{};
                supported = cudaGetDeviceProperties(&properties, device) == cudaSuccess &&
                    properties.warpSize == 32 && properties.maxThreadsPerBlock >= threads &&
                    properties.sharedMemPerBlock >= 16 * (129 + 33) * sizeof(float);
                checkedDevice = device;
            }
            tiledPrefill = supported;
        }
    }
    auto launchScore = [&](const auto *typedQuery) {
        typedQuery += (size_t)firstRow * heads * headDim;
        using T = std::remove_cv_t<std::remove_pointer_t<decltype(typedQuery)>>;
        if (rows == 1 && heads == 4 && headDim == 128) {
            Qwen4QSAScoreDecodeKernel<<<(scoreCapacity + 31) / 32, 128, 0, cudaStreamPerThread>>>(
                typedQuery, Qwen4IndexPayload(compressedKeys), Qwen4IndexMapping(compressedKeys), scores,
                scoreCapacity, inverseSqrt, queryStart, compressRatio, decodeMeta);
            const cudaError_t error = cudaGetLastError();
            if (error == cudaSuccess) return true;
            if (error != cudaErrorInvalidConfiguration && error != cudaErrorLaunchOutOfResources &&
                error != cudaErrorNoKernelImageForDevice && error != cudaErrorInvalidDeviceFunction)
                return false;
        }
        if (hmmaEligible) {
            if constexpr (std::is_same_v<T, half>) {
                const int skipRowBlocks = (indices != nullptr && queryStart >= 0) ? selectedK : 0;
                if (splitKHi != nullptr && splitKLo != nullptr &&
                    FastllmCudaRuntimeArch() >= 80 &&
                    Qwen4HasKernelImage<Qwen4QSAScorePrefillSplitCpAsyncKernel, 80>() &&
                    (uintptr_t(typedQuery) & 15u) == 0u &&
                    (uintptr_t(splitKHi) & 15u) == 0u && (uintptr_t(splitKLo) & 15u) == 0u) {
                    static thread_local int smemAttrDevice = -1;
                    static thread_local bool smemAttrOk = false;
                    int curDev = -1;
                    if (cudaGetDevice(&curDev) == cudaSuccess) {
                        if (smemAttrDevice != curDev) {
                            smemAttrOk = (cudaFuncSetAttribute(
                                Qwen4QSAScorePrefillSplitCpAsyncKernel,
                                cudaFuncAttributeMaxDynamicSharedMemorySize, 49152) == cudaSuccess);
                            smemAttrDevice = curDev;
                        }
                    }
                    if (smemAttrOk) {
                        const dim3 grid((rows + 63) / 64, (activeBlocks + 63) / 64);
                        Qwen4QSAScorePrefillSplitCpAsyncKernel<<<grid, 256, 49152, cudaStreamPerThread>>>(
                            typedQuery, splitKHi, splitKLo, scores,
                            rows, scoreCapacity, queryStart, compressRatio, skipRowBlocks);
                        const cudaError_t error = cudaGetLastError();
                        if (error == cudaSuccess) return true;
                        if (error != cudaErrorInvalidConfiguration && error != cudaErrorLaunchOutOfResources &&
                            error != cudaErrorNoKernelImageForDevice && error != cudaErrorInvalidDeviceFunction) {
                            return false;
                        }
                    }
                }
                if (Qwen4HasKernelImage<Qwen4QSAScorePrefillHmmaKernel<64, 64>, 75>() && (uintptr_t(typedQuery) & 15u) == 0u &&
                    (uintptr_t(Qwen4IndexPayload(compressedKeys)) & 15u) == 0u) {
                    auto run = [&](auto q, auto k) {
                        constexpr int bq = decltype(q)::value, bk = decltype(k)::value;
                        const dim3 grid((rows + bq - 1) / bq, (activeBlocks + bk - 1) / bk);
                        Qwen4QSAScorePrefillHmmaKernel<bq, bk><<<grid, 256, 0, cudaStreamPerThread>>>(
                            typedQuery, Qwen4IndexPayload(compressedKeys), Qwen4IndexMapping(compressedKeys), scores,
                            rows, scoreCapacity, queryStart, compressRatio);
                    };
                    // At 1M the bounded score arena fits only 48 queries.
                    // Match the last tile without enlarging the workspace,
                    // changing the key split or reordering the accumulations.
                    using Tile64 = std::integral_constant<int, 64>;
                    if (FastllmCudaRuntimeArch() == 75 && activeBlocks >= 1024) {
                        if (rows > 32 && rows <= 48)
                            run(std::integral_constant<int, 48>{}, Tile64{});
                        else
                            run(std::integral_constant<int, 32>{}, std::integral_constant<int, 128>{});
                    } else {
                        run(Tile64{}, Tile64{});
                    }
                    const cudaError_t error = cudaGetLastError();
                    if (error == cudaSuccess) return true;
                    if (error != cudaErrorInvalidConfiguration && error != cudaErrorLaunchOutOfResources &&
                        error != cudaErrorNoKernelImageForDevice && error != cudaErrorInvalidDeviceFunction) {
                        return false;
                    }
                }
            }
        }
        if (tiledPrefill) {
            if constexpr (std::is_same_v<T, half> || std::is_same_v<T, float>) {
                const int arch = FastllmCudaRuntimeArch();
                if (arch >= 80 &&
                    (uintptr_t(typedQuery) & 15u) == 0u &&
                    (uintptr_t(Qwen4IndexPayload(compressedKeys)) & 15u) == 0u) {
                    const dim3 grid((activeBlocks + 63) / 64, (rows + 31) / 32);
                    Qwen4QSAScorePrefillSm80Kernel<T><<<grid, 256, 0, cudaStreamPerThread>>>(
                        typedQuery, Qwen4IndexPayload(compressedKeys), Qwen4IndexMapping(compressedKeys), scores,
                        rows, scoreCapacity, queryStart, compressRatio);
                    const cudaError_t error = cudaGetLastError();
                    if (error == cudaSuccess) return true;
                    if (error != cudaErrorInvalidConfiguration && error != cudaErrorLaunchOutOfResources &&
                        error != cudaErrorNoKernelImageForDevice && error != cudaErrorInvalidDeviceFunction) {
                        return false;
                    }
                }
            }
            if constexpr (std::is_same_v<T, half>) {
                const int arch = FastllmCudaRuntimeArch();
                const bool packed = arch == 75 && (uintptr_t(typedQuery) & 7u) == 0u;
                const bool wmma = arch == 70 && (uintptr_t(typedQuery) & 15u) == 0u;
                if ((packed || wmma) && (uintptr_t(Qwen4IndexPayload(compressedKeys)) & 15u) == 0u) {
                    const int tileKeys = packed ? 128 : 64;
                    const dim3 grid((activeBlocks - 1) / tileKeys + 1, (rows + 15) / 16);
                    auto kernel = packed ? Qwen4QSAScorePrefillKernel<T, true> : Qwen4QSAScorePrefillSm70Kernel;
                    kernel<<<grid, 128, 0, cudaStreamPerThread>>>(
                        typedQuery, Qwen4IndexPayload(compressedKeys), Qwen4IndexMapping(compressedKeys), scores,
                        rows, scoreCapacity, queryStart, compressRatio);
                    const cudaError_t error = cudaGetLastError();
                    if (error == cudaSuccess) return true;
                    if (error != cudaErrorInvalidConfiguration && error != cudaErrorLaunchOutOfResources &&
                        error != cudaErrorNoKernelImageForDevice && error != cudaErrorInvalidDeviceFunction) {
                        return false;
                    }
                }
            }
            const dim3 grid((activeBlocks - 1) / 128 + 1, (rows + 7) / 8);
            Qwen4QSAScorePrefillKernel<<<grid, 128, 0, cudaStreamPerThread>>>(
                typedQuery, Qwen4IndexPayload(compressedKeys), Qwen4IndexMapping(compressedKeys), scores,
                rows, scoreCapacity, queryStart, compressRatio);
            const cudaError_t error = cudaGetLastError();
            if (error == cudaSuccess) return true;
            // These launch failures enqueue no work; retry the generic score
            // kernel. Execution faults must propagate, not be hidden by retry.
            if (error != cudaErrorInvalidConfiguration && error != cudaErrorLaunchOutOfResources &&
                error != cudaErrorNoKernelImageForDevice && error != cudaErrorInvalidDeviceFunction) {
                return false;
            }
        }
        auto kernel = heads == 4
            ? Qwen4QSAScoreFourHeadKernel<T>
            : (heads < 4 ? Qwen4QSAScoreSerialKernel<T> : Qwen4QSAScoreKernel<T>);
        kernel<<<scoreBlocks, threads, 0, cudaStreamPerThread>>>(
            typedQuery, Qwen4IndexPayload(compressedKeys), Qwen4IndexMapping(compressedKeys), scores,
            rows, scoreCapacity, heads, headDim, inverseSqrt,
            queryStart, compressRatio, decodeMeta);
        return true;
    };
    const bool scored = query.dataType == fastllm::DataType::FLOAT32
        ? launchScore((const float*)query.cudaData)
        : query.dataType == fastllm::DataType::FLOAT16
            ? launchScore((const half*)query.cudaData)
            : launchScore((const __nv_bfloat16*)query.cudaData);
    if (!scored) return false;
    bool fusedSelected = false;
    if (indices != nullptr && decodeMeta == nullptr &&
        rows > 1 && selectedK > 0 && selectedK <= 512 && compressRatio == 4 &&
        outputWidth >= selectedK * 4) {
        int32_t *indicesDst = (int32_t*)indices->cudaData + (size_t)firstRow * outputWidth;
        if (activeBlocks <= 4096 && Qwen4HasKernelImage<Qwen4QSARadixSelectCompactRegFusedKernel<256, 16>, 70>()) {
            Qwen4QSARadixSelectCompactRegFusedKernel<256, 16><<<rows, 256, 0, cudaStreamPerThread>>>(
                scores, indicesDst, rows, scoreCapacity, selectedK, outputWidth, queryStart, keyLength);
            const cudaError_t err = cudaGetLastError();
            if (err == cudaSuccess) fusedSelected = true;
            else if (err != cudaErrorInvalidConfiguration && err != cudaErrorLaunchOutOfResources &&
                     err != cudaErrorNoKernelImageForDevice && err != cudaErrorInvalidDeviceFunction) return false;
        } else if (activeBlocks <= 8192 && Qwen4HasKernelImage<Qwen4QSARadixSelectCompactRegFusedKernel<512, 16>, 70>()) {
            Qwen4QSARadixSelectCompactRegFusedKernel<512, 16><<<rows, 512, 0, cudaStreamPerThread>>>(
                scores, indicesDst, rows, scoreCapacity, selectedK, outputWidth, queryStart, keyLength);
            const cudaError_t err = cudaGetLastError();
            if (err == cudaSuccess) fusedSelected = true;
            else if (err != cudaErrorInvalidConfiguration && err != cudaErrorLaunchOutOfResources &&
                     err != cudaErrorNoKernelImageForDevice && err != cudaErrorInvalidDeviceFunction) return false;
        } else if (Qwen4HasKernelImage<Qwen4QSARadixSelectStreamFusedKernel<512, 4096>, 70>()) {
            Qwen4QSARadixSelectStreamFusedKernel<512, 4096><<<rows, 512, 0, cudaStreamPerThread>>>(
                scores, indicesDst, rows, scoreCapacity, selectedK, outputWidth, queryStart, keyLength);
            const cudaError_t err = cudaGetLastError();
            if (err == cudaSuccess) fusedSelected = true;
            else if (err != cudaErrorInvalidConfiguration && err != cudaErrorLaunchOutOfResources &&
                     err != cudaErrorNoKernelImageForDevice && err != cudaErrorInvalidDeviceFunction) return false;
        }
    }
    if (!fusedSelected) {
        if (!Qwen4SelectBlocksRaw(scores, selectedBlocks, rows, scoreCapacity,
                selectedK, queryStart, compressRatio, decodeMeta)) return false;
        if (indices != nullptr) {
            const int expandBlocks = std::min<uint64_t>(
                1024,
                ((uint64_t)rows * outputWidth + threads - 1) / threads);
            Qwen4QSAExpandIndicesKernel<<<
                expandBlocks, threads, 0, cudaStreamPerThread>>>(
                selectedBlocks, (int32_t*)indices->cudaData + (size_t)firstRow * outputWidth,
                rows, selectedK, compressRatio, scoreCapacity,
                keyLength, outputWidth, queryStart, decodeMeta);
        }
    }
    DeviceSync();
    return cudaGetLastError() == cudaSuccess;
}

bool FastllmCudaQwen4SelectBlocks(const fastllm::Data &scores,
        int selectedK, int queryStart, int compressRatio, fastllm::Data &selected) {
    using namespace fastllm;
    if (scores.dataDevice != DataDevice::CUDA || scores.dataType != FLOAT32 ||
        !scores.cudaData || scores.dims.size() != 3 || scores.dims[0] != 1 ||
        scores.dims[1] != 1 || scores.dims[2] <= 0 || selectedK <= 0 ||
        compressRatio <= 0 || queryStart < 0 ||
        (queryStart + 1) / compressRatio > scores.dims[2]) return false;
    selected.dataType = INT32;
    selected.UpdateUnitSize();
    selected.Resize({1, selectedK});
    selected.ToDevice(DataDevice::CUDA, scores.dataDeviceIds, false);
    selected.Allocate(false);
    return Qwen4SelectBlocksRaw((const float*)scores.cudaData,
        (int32_t*)selected.cudaData, 1, scores.dims[2], selectedK,
        queryStart, compressRatio, nullptr);
}

bool FastllmCudaQwen4ExpandSelectedBlocks(const fastllm::Data &selected,
        int keyLength, int queryStart, int compressRatio, fastllm::Data &indices,
        const fastllm::Data *pageTable, int pageLen) {
    using namespace fastllm;
    if (selected.dataDevice != DataDevice::CUDA || selected.dataType != INT32 ||
        !selected.cudaData || selected.dims.size() != 2 || selected.dims[0] <= 0 ||
        selected.dims[1] <= 0 || compressRatio <= 0 || queryStart < 0 ||
        (int64_t)queryStart + selected.dims[0] > keyLength) return false;
    if (pageTable != nullptr && (pageLen <= 0 ||
        pageTable->dataDevice != DataDevice::CUDA || pageTable->dataType != INT32 ||
        !pageTable->cudaData || pageTable->Count(0) < (uint64_t)(keyLength + pageLen - 1) / pageLen ||
        pageTable->dataDeviceIds != selected.dataDeviceIds)) return false;
    const int rows = selected.dims[0], count = selected.dims[1];
    const int width = count * compressRatio + compressRatio - 1;
    indices.dataType = INT32;
    indices.Resize({rows, width});
    indices.ToDevice(DataDevice::CUDA, selected.dataDeviceIds, false);
    indices.Allocate(false);
    const int blocks = std::min<uint64_t>(1024, ((uint64_t)rows * width + 255) / 256);
    Qwen4QSAExpandIndicesKernel<<<blocks, 256, 0, cudaStreamPerThread>>>(
        (const int32_t *)selected.cudaData, (int32_t *)indices.cudaData,
        rows, count, compressRatio, keyLength / compressRatio,
        keyLength, width, queryStart, nullptr,
        pageTable == nullptr ? nullptr : (const int32_t*)pageTable->cudaData, pageLen);
    return cudaGetLastError() == cudaSuccess;
}

bool FastllmCudaHybridDsaSelect(const fastllm::Data &scores, const fastllm::Data &position,
        const fastllm::Data &pageTable, int pageLen, fastllm::Data &indices) {
    using namespace fastllm;
    if (scores.dataDevice != DataDevice::CUDA || scores.dataType != FLOAT32 || !scores.cudaData ||
        scores.dims.size() != 3 || scores.dims[0] != 1 || scores.dims[1] != 1 || scores.dims[2] < 512 ||
        position.dataDevice != DataDevice::CUDA || position.dataType != INT32 || !position.cudaData ||
        position.Count(0) != 1 || position.dataDeviceIds != scores.dataDeviceIds ||
        pageTable.dataDevice != DataDevice::CUDA || pageTable.dataType != INT32 || !pageTable.cudaData ||
        pageTable.dataDeviceIds != scores.dataDeviceIds || pageLen <= 0) return false;
    Data selected(INT32);
    selected.Resize({1, 512});
    selected.ToDevice(DataDevice::CUDA, scores.dataDeviceIds, false);
    selected.Allocate(false);
    const auto *meta = (const int32_t *)position.cudaData;
    if (!Qwen4SelectBlocksRaw((const float*)scores.cudaData, (int32_t*)selected.cudaData,
            1, scores.dims[2], 512, -2, 4, meta)) return false;
    indices.dataType = INT32;
    indices.UpdateUnitSize();
    indices.Resize({1, 2051});
    indices.ToDevice(DataDevice::CUDA, scores.dataDeviceIds, false);
    indices.Allocate(false);
    Qwen4QSAExpandIndicesKernel<<<9, 256, 0, cudaStreamPerThread>>>(
        (const int32_t *)selected.cudaData, (int32_t *)indices.cudaData,
        1, 512, 4, scores.dims[2], 0, 2051, -2, meta,
        (const int32_t *)pageTable.cudaData, pageLen);
    return cudaGetLastError() == cudaSuccess;
}

// With a staged KVMem index, the front of the device's prefill arena
// is free until sparse attention. Reuse it instead of leaving a series
// of growing score allocations in the CUDA pool as the prompt advances.
struct Qwen4PrefillScores {
    std::unique_ptr<void, decltype(&FastllmCudaFree)> owned{nullptr, FastllmCudaFree};
    float *data = nullptr;
    Qwen4PrefillScores(const fastllm::Data &keys, int rows, int blocks) {
        const size_t bytes = size_t(rows) * blocks * sizeof(float);
        if (keys.isFake && !keys.pagedKVCacheData && !FastllmCudaGraphIsCapturingFast()) {
            size_t capacity = 0;
            void *arena = FastllmCudaTryGetFlashInferFloatWorkspace(&capacity);
            if (arena && fastllm::qwen4::QsaValueTail(arena, capacity, keys.GetBytes()) == keys.cudaData &&
                fastllm::qwen4::QsaPlanFits(arena, bytes, keys.cudaData)) {
                data = static_cast<float *>(arena);
                return;
            }
        }
        owned.reset(FastllmCudaMalloc(bytes));
        data = static_cast<float *>(owned.get());
    }
};

bool FastllmCudaQwen4QSASelect(
        const fastllm::Data &query,
        const fastllm::Data &compressedKeys,
        fastllm::Data &indices, int keyLength,
        int heads, int headDim, int tokenBudget,
        int compressRatio, int queryStart) {
    const int completeBlocks = compressRatio > 0
        ? keyLength / compressRatio : 0;
    const int selectedK = compressRatio > 0
        ? tokenBudget / compressRatio : 0;
    const int rows = heads > 0 && headDim > 0
        ? (int)(query.Count(0) / ((uint64_t)heads * headDim)) : 0;
    const int outputWidth = compressRatio > 0
        ? (queryStart >= 0
            ? tokenBudget + compressRatio - 1
            : tokenBudget + keyLength % compressRatio)
        : 0;
    if (query.dataDevice != fastllm::DataDevice::CUDA ||
        compressedKeys.dataDevice != fastllm::DataDevice::CUDA ||
        indices.dataDevice != fastllm::DataDevice::CUDA ||
        query.cudaData == nullptr || compressedKeys.cudaData == nullptr ||
        indices.cudaData == nullptr || !Qwen4CudaActivationType(query.dataType) ||
        compressedKeys.dataType != fastllm::DataType::FLOAT32 ||
        indices.dataType != fastllm::DataType::INT32 ||
        compressedKeys.dims.size() != 2 ||
        compressedKeys.dims[0] < completeBlocks ||
        compressedKeys.dims[1] != headDim || rows <= 0 || heads <= 0 ||
        heads > 32 ||
        headDim <= 0 || tokenBudget <= 0 || compressRatio <= 0 ||
        tokenBudget % compressRatio != 0 || completeBlocks < selectedK ||
        (queryStart != -1 &&
         (queryStart < 0 || queryStart + rows > keyLength)) ||
        indices.dims != std::vector<int>({rows, outputWidth})) {
        return false;
    }

    // A query's top-K uses all its visible blocks, independently of other
    // query rows. Reuse the score storage on the same stream across tiles.
    const int tileRows = fastllm::qwen4::QsaScoreTileRows(rows, completeBlocks);
    Qwen4PrefillScores scores(compressedKeys, tileRows, completeBlocks);
    int32_t *selectedBlocks = (int32_t*)FastllmCudaMalloc(
        (size_t)tileRows * selectedK * sizeof(int32_t));
    if (scores.data == nullptr || selectedBlocks == nullptr) {
        FastllmCudaFree(selectedBlocks);
        return false;
    }
    half *splitKHi = nullptr;
    half *splitKLo = nullptr;
    if (rows > 1 && heads == 4 && headDim == 128 &&
        query.dataType == fastllm::DataType::FLOAT16 &&
        FastllmCudaRuntimeArch() >= 80 &&
        (uintptr_t(Qwen4IndexPayload(compressedKeys)) & 15u) == 0u) {
        const size_t splitBytes = (size_t)completeBlocks * headDim * sizeof(half);
        splitKHi = (half *)FastllmCudaMalloc(splitBytes);
        splitKLo = (half *)FastllmCudaMalloc(splitBytes);
        if (splitKHi != nullptr && splitKLo != nullptr) {
            const int totalVec = completeBlocks * 32;
            Qwen4SplitCompressedKeysKernel<<<(totalVec + 255) / 256, 256, 0, cudaStreamPerThread>>>(
                Qwen4IndexPayload(compressedKeys), Qwen4IndexMapping(compressedKeys),
                splitKHi, splitKLo, completeBlocks);
            if (cudaGetLastError() != cudaSuccess) {
                FastllmCudaFree(splitKHi);
                FastllmCudaFree(splitKLo);
                splitKHi = splitKLo = nullptr;
            }
        } else {
            FastllmCudaFree(splitKHi);
            FastllmCudaFree(splitKLo);
            splitKHi = splitKLo = nullptr;
        }
    }
    bool success = true;
    for (int first = 0; first < rows && success; first += tileRows) {
        success = FastllmCudaQwen4QSASelectLaunch(
            query, compressedKeys, nullptr, scores.data, selectedBlocks, &indices,
            std::min(tileRows, rows - first), completeBlocks, selectedK, outputWidth,
            heads, headDim, compressRatio, queryStart < 0 ? queryStart : queryStart + first,
            keyLength, first, splitKHi, splitKLo);
    }
    FastllmCudaFree(splitKHi);
    FastllmCudaFree(splitKLo);
    FastllmCudaFree(selectedBlocks);
    return success;
}

bool FastllmCudaQwen4QSASelectBlocksRange(
        const fastllm::Data &query,
        const fastllm::Data &compressedKeys,
        fastllm::Data &selectedBlocks, int keyLength,
        int heads, int headDim, int tokenBudget,
        int compressRatio, int queryStart,
        int rowStart, int rowCount) {
    const int completeBlocks = compressRatio > 0 ? keyLength / compressRatio : 0;
    const int selectedK = compressRatio > 0 ? tokenBudget / compressRatio : 0;
    const int totalRows = heads > 0 && headDim > 0
        ? (int)(query.Count(0) / ((uint64_t)heads * headDim)) : 0;
    if (query.dataDevice != fastllm::DataDevice::CUDA ||
        compressedKeys.dataDevice != fastllm::DataDevice::CUDA ||
        selectedBlocks.dataDevice != fastllm::DataDevice::CUDA ||
        compressedKeys.dataDeviceIds != query.dataDeviceIds || selectedBlocks.dataDeviceIds != query.dataDeviceIds ||
        query.cudaData == nullptr || compressedKeys.cudaData == nullptr ||
        selectedBlocks.cudaData == nullptr || !Qwen4CudaActivationType(query.dataType) ||
        compressedKeys.dataType != fastllm::DataType::FLOAT32 ||
        selectedBlocks.dataType != fastllm::DataType::INT32 ||
        compressedKeys.dims.size() != 2 ||
        compressedKeys.dims[0] < completeBlocks ||
        compressedKeys.dims[1] != headDim || totalRows <= 0 || heads <= 0 ||
        heads > 32 || headDim <= 0 || tokenBudget <= 0 || compressRatio <= 0 ||
        tokenBudget % compressRatio != 0 || completeBlocks < selectedK ||
        rowStart < 0 || rowCount <= 0 || int64_t(rowStart) + rowCount > totalRows ||
        (queryStart != -1 && (queryStart < 0 || int64_t(queryStart) + totalRows > keyLength)) ||
        selectedBlocks.dims != std::vector<int>({totalRows, selectedK})) {
        return false;
    }

    const int tileRows = fastllm::qwen4::QsaScoreTileRows(rowCount, completeBlocks);
    Qwen4PrefillScores scores(compressedKeys, tileRows, completeBlocks);
    if (!scores.data) return false;
    bool success = true;
    for (int offset = 0; offset < rowCount && success; offset += tileRows) {
        const int first = rowStart + offset;
        const int n = std::min(tileRows, rowCount - offset);
        int32_t *dst = static_cast<int32_t *>(selectedBlocks.cudaData) + (size_t)first * selectedK;
        success = FastllmCudaQwen4QSASelectLaunch(
            query, compressedKeys, nullptr, scores.data, dst, nullptr,
            n, completeBlocks, selectedK, 0,
            heads, headDim, compressRatio, queryStart < 0 ? queryStart : queryStart + first,
            keyLength, first);
    }
    return success;
}

bool FastllmCudaQwen4QSAAppendRaggedGraph(
        const fastllm::Data &rawKey,
        const fastllm::Data &position,
        const int32_t *decodeMeta, int tokenOffset,
        int compressRatio,
        fastllm::Data &tailKeys,
        fastllm::Data &tailPositions, const int32_t *validRows) {
    const int headDim = tailKeys.dims.size() == 2
        ? tailKeys.dims[1] : 0;
    const int tailCapacity = tailKeys.expansionDims.size() == 2
        ? tailKeys.expansionDims[0]
        : (tailKeys.dims.size() == 2 ? tailKeys.dims[0] : 0);
    const int positionCapacity = tailPositions.expansionDims.size() == 1
        ? tailPositions.expansionDims[0]
        : (tailPositions.dims.size() == 1 ? tailPositions.dims[0] : 0);
    if (decodeMeta == nullptr || tokenOffset < 0 || compressRatio <= 0 ||
        rawKey.dataDevice != fastllm::DataDevice::CUDA ||
        position.dataDevice != fastllm::DataDevice::CUDA ||
        tailKeys.dataDevice != fastllm::DataDevice::CUDA ||
        tailPositions.dataDevice != fastllm::DataDevice::CUDA ||
        rawKey.cudaData == nullptr || position.cudaData == nullptr ||
        tailKeys.cudaData == nullptr || tailPositions.cudaData == nullptr ||
        rawKey.dataType != fastllm::DataType::FLOAT32 ||
        position.dataType != fastllm::DataType::FLOAT32 ||
        tailKeys.dataType != fastllm::DataType::FLOAT32 ||
        tailPositions.dataType != fastllm::DataType::FLOAT32 ||
        headDim <= 0 || rawKey.Count(0) != (uint64_t)headDim ||
        position.Count(0) < 1 || tailCapacity < compressRatio ||
        positionCapacity < compressRatio || tailKeys.strides.size() != 2 ||
        tailKeys.strides[0] != (uint64_t)headDim) {
        return false;
    }
    constexpr int threads = 128;
    Qwen4QSAAppendGraphKernel<<<
        1, threads, 0, cudaStreamPerThread>>>(
        (const float*)rawKey.cudaData,
        (const float*)position.cudaData, decodeMeta,
        (float*)tailKeys.cudaData,
        (float*)tailPositions.cudaData, headDim, tokenOffset,
        compressRatio, validRows);
    DeviceSync();
    return cudaGetLastError() == cudaSuccess;
}

bool FastllmCudaQwen4QSACommitRaggedGraph(
        const fastllm::Data &compressedKey,
        const int32_t *decodeMeta, int tokenOffset,
        int compressRatio,
        fastllm::Data &compressedKeys, const int32_t *validRows) {
    const int headDim = compressedKeys.dims.size() == 2
        ? compressedKeys.dims[1] : 0;
    const int capacity = compressedKeys.expansionDims.size() == 2
        ? compressedKeys.expansionDims[0]
        : (compressedKeys.dims.size() == 2
            ? compressedKeys.dims[0] : 0);
    if (decodeMeta == nullptr || tokenOffset < 0 || compressRatio <= 0 ||
        compressedKey.dataDevice != fastllm::DataDevice::CUDA ||
        compressedKeys.dataDevice != fastllm::DataDevice::CUDA ||
        compressedKey.cudaData == nullptr ||
        compressedKeys.cudaData == nullptr ||
        compressedKey.dataType != fastllm::DataType::FLOAT32 ||
        compressedKeys.dataType != fastllm::DataType::FLOAT32 ||
        headDim <= 0 || capacity <= 0 ||
        compressedKey.Count(0) != (uint64_t)headDim ||
        compressedKeys.strides.size() != 2 ||
        compressedKeys.strides[0] != (uint64_t)headDim) {
        return false;
    }
    constexpr int threads = 128;
    Qwen4QSACommitGraphKernel<<<
        1, threads, 0, cudaStreamPerThread>>>(
        (const float*)compressedKey.cudaData, decodeMeta,
        Qwen4IndexPayload(compressedKeys), Qwen4IndexMapping(compressedKeys), headDim,
        compressRatio, tokenOffset, capacity, validRows);
    DeviceSync();
    return cudaGetLastError() == cudaSuccess;
}

static bool FastllmCudaQwen4QSAAppendCompress4Launch(
        const fastllm::Data &rawKeys,
        const fastllm::Data &positions,
        const fastllm::Data &normWeight,
        float ropeTheta,
        const int32_t *decodeMeta, int previousLength,
        fastllm::Data &tailKeys,
        fastllm::Data &tailPositions,
        fastllm::Data &compressedKeys,
        float eps, const int32_t *validRows) {
    const int sequence = rawKeys.dims.size() == 2 ? rawKeys.dims[0] : 0;
    constexpr int ratio = 4;
    constexpr int headDim = 128;
    const int tailCapacity = tailKeys.expansionDims.size() == 2
        ? tailKeys.expansionDims[0]
        : (tailKeys.dims.size() == 2 ? tailKeys.dims[0] : 0);
    const int positionCapacity = tailPositions.expansionDims.size() == 1
        ? tailPositions.expansionDims[0]
        : (tailPositions.dims.size() == 1
            ? tailPositions.dims[0] : 0);
    const int compressedCapacity =
        compressedKeys.expansionDims.size() == 2
            ? compressedKeys.expansionDims[0]
            : (compressedKeys.dims.size() == 2
                ? compressedKeys.dims[0] : 0);
    if ((decodeMeta == nullptr && previousLength < 0) ||
        rawKeys.dataDevice != fastllm::DataDevice::CUDA ||
        positions.dataDevice != fastllm::DataDevice::CUDA ||
        normWeight.dataDevice != fastllm::DataDevice::CUDA ||
        tailKeys.dataDevice != fastllm::DataDevice::CUDA ||
        tailPositions.dataDevice != fastllm::DataDevice::CUDA ||
        compressedKeys.dataDevice != fastllm::DataDevice::CUDA ||
        rawKeys.cudaData == nullptr || positions.cudaData == nullptr ||
        normWeight.cudaData == nullptr || tailKeys.cudaData == nullptr ||
        tailPositions.cudaData == nullptr ||
        compressedKeys.cudaData == nullptr ||
        rawKeys.dataType != fastllm::DataType::FLOAT32 ||
        positions.dataType != fastllm::DataType::FLOAT32 ||
        normWeight.dataType != fastllm::DataType::FLOAT32 ||
        tailKeys.dataType != fastllm::DataType::FLOAT32 ||
        tailPositions.dataType != fastllm::DataType::FLOAT32 ||
        compressedKeys.dataType != fastllm::DataType::FLOAT32 ||
        sequence < 1 || sequence > ratio ||
        rawKeys.dims != std::vector<int>({sequence, headDim}) ||
        positions.Count(0) < sequence ||
        normWeight.Count(0) != headDim ||
        ropeTheta <= 0.0f || tailCapacity < ratio ||
        positionCapacity < ratio || compressedCapacity <= 0 ||
        (decodeMeta == nullptr &&
         ((int64_t)previousLength + sequence) / ratio > compressedCapacity) ||
        tailKeys.strides.size() != 2 ||
        tailKeys.strides[0] != headDim ||
        compressedKeys.strides.size() != 2 ||
        compressedKeys.strides[0] != headDim) {
        return false;
    }
    Qwen4QSAAppendCompress4ExactKernel<<<
        1, 64, 0, cudaStreamPerThread>>>(
        (const float *)rawKeys.cudaData,
        (const float *)positions.cudaData,
        (const float *)normWeight.cudaData,
        ropeTheta,
        decodeMeta, previousLength,
        (float *)tailKeys.cudaData,
        (float *)tailPositions.cudaData,
        Qwen4IndexPayload(compressedKeys),
        compressedCapacity, sequence, eps, validRows, Qwen4IndexMapping(compressedKeys));
    DeviceSync();
    return cudaGetLastError() == cudaSuccess;
}

bool FastllmCudaQwen4QSAAppendCompress4(
        const fastllm::Data &rawKeys,
        const fastllm::Data &positions,
        const fastllm::Data &normWeight,
        float ropeTheta,
        int previousLength,
        fastllm::Data &tailKeys,
        fastllm::Data &tailPositions,
        fastllm::Data &compressedKeys,
        float eps) {
    return FastllmCudaQwen4QSAAppendCompress4Launch(
        rawKeys, positions, normWeight, ropeTheta,
        nullptr, previousLength, tailKeys, tailPositions,
        compressedKeys, eps, nullptr);
}

bool FastllmCudaQwen4QSAAppendCompress4RaggedGraph(
        const fastllm::Data &rawKeys,
        const fastllm::Data &positions,
        const fastllm::Data &normWeight,
        float ropeTheta,
        const int32_t *decodeMeta,
        fastllm::Data &tailKeys,
        fastllm::Data &tailPositions,
        fastllm::Data &compressedKeys,
        float eps, const int32_t *validRows) {
    if (decodeMeta == nullptr) {
        return false;
    }
    return FastllmCudaQwen4QSAAppendCompress4Launch(
        rawKeys, positions, normWeight, ropeTheta,
        decodeMeta, 0, tailKeys, tailPositions,
        compressedKeys, eps, validRows);
}

bool FastllmCudaQwen4QSASelectGraph(
        const fastllm::Data &query,
        const fastllm::Data &compressedKeys,
        const int32_t *decodeMeta, fastllm::Data &scores,
        fastllm::Data &selectedBlocks, fastllm::Data &indices,
        int heads, int headDim, int tokenBudget,
        int compressRatio) {
    const int selectedK = compressRatio > 0
        ? tokenBudget / compressRatio : 0;
    const int rows = heads > 0 && headDim > 0
        ? (int)(query.Count(0) / ((uint64_t)heads * headDim)) : 0;
    const int outputWidth = indices.dims.size() == 2
        ? indices.dims[1] : 0;
    const int capacity = compressedKeys.expansionDims.size() == 2
        ? compressedKeys.expansionDims[0]
        : (compressedKeys.dims.size() == 2
            ? compressedKeys.dims[0] : 0);
    if (decodeMeta == nullptr ||
        query.dataDevice != fastllm::DataDevice::CUDA ||
        compressedKeys.dataDevice != fastllm::DataDevice::CUDA ||
        scores.dataDevice != fastllm::DataDevice::CUDA ||
        selectedBlocks.dataDevice != fastllm::DataDevice::CUDA ||
        indices.dataDevice != fastllm::DataDevice::CUDA ||
        query.cudaData == nullptr || compressedKeys.cudaData == nullptr ||
        scores.cudaData == nullptr || selectedBlocks.cudaData == nullptr ||
        indices.cudaData == nullptr || !Qwen4CudaActivationType(query.dataType) ||
        compressedKeys.dataType != fastllm::DataType::FLOAT32 ||
        scores.dataType != fastllm::DataType::FLOAT32 ||
        selectedBlocks.dataType != fastllm::DataType::INT32 ||
        indices.dataType != fastllm::DataType::INT32 ||
        compressedKeys.dims.size() != 2 ||
        compressedKeys.dims[1] != headDim ||
        compressedKeys.strides.size() != 2 ||
        compressedKeys.strides[0] != (uint64_t)headDim ||
        rows <= 0 || heads <= 0 || heads > 32 || headDim <= 0 ||
        tokenBudget <= 0 || compressRatio <= 0 ||
        tokenBudget % compressRatio != 0 || capacity < selectedK ||
        outputWidth < tokenBudget ||
        outputWidth >= tokenBudget + compressRatio ||
        scores.dims != std::vector<int>({rows, capacity}) ||
        selectedBlocks.dims != std::vector<int>({rows, selectedK}) ||
        indices.dims != std::vector<int>({rows, outputWidth})) {
        return false;
    }

    const int queryStart = rows > 1 ? -2 : -1;
    return FastllmCudaQwen4QSASelectLaunch(
        query, compressedKeys, decodeMeta,
        reinterpret_cast<float *>(scores.cudaData),
        reinterpret_cast<int32_t *>(selectedBlocks.cudaData), &indices,
        rows, capacity, selectedK, outputWidth,
        heads, headDim, compressRatio, queryStart,
        capacity * compressRatio);
}

static bool Qwen4AttentionCudaData(const fastllm::Data &data, int device,
                                  bool dense = true) {
    if (data.dataDevice != fastllm::DataDevice::CUDA || !data.cudaData ||
        data.multiDeviceData || (!data.dataDeviceIds.empty() &&
        data.dataDeviceIds[0] != device) ||
        (dense && data.strides.size() != data.dims.size())) {
        return false;
    }
    if (dense) {
        uint64_t stride = 1;
        for (int i = (int)data.dims.size() - 1; i >= 0; --i) {
            if (data.strides[i] != stride) return false;
            stride *= data.dims[i];
        }
    }
    return true;
}

static void Qwen4AttentionAllocate(fastllm::Data &data,
                                   const fastllm::Data &reference,
                                   const std::vector<int> &shape, bool initialize = true) {
    data.dataType = reference.dataType;
    data.UpdateUnitSize();
    data.Resize(shape);
    data.ToDevice(fastllm::DataDevice::CUDA, reference.dataDeviceIds, false);
    data.Allocate(initialize);
}

bool fastllm::qwen4::TryPlePrefillGateNorm(const Data &key, const Data &query, const Data &value,
        Data &normWeight, Data &gated, Data &normalized, int groups, float eps) {
    if (groups != 4 || key.dims.size() != 3 || key.dims[0] != 1 || key.dims[1] < 128 ||
        key.dims[1] > 65535 || key.dims[2] != groups * 2048 || query.dims != key.dims ||
        value.dims.size() != 3 || value.dims[0] != 1 || value.dims[1] != key.dims[1] || value.dims[2] != 2048 ||
        normWeight.Count(0) != size_t(groups * 2048) ||
        normWeight.dataType != FLOAT32 || key.dataType != FLOAT32 || query.dataType != FLOAT32 || value.dataType != FLOAT32 ||
        fastllm::kernels::Enabled() || FastllmCudaRuntimeArch() != 75 || FastllmCudaGraphIsCapturingFast()) return false;
    const int device = FastllmCudaGetDevice();
    for (const Data *t : {&key, &query, &value}) {
        if (!Qwen4AttentionCudaData(*t, device) || (uintptr_t(t->cudaData) & 15)) return false;
    }
    normWeight.ToDevice(CUDA, key.dataDeviceIds);
    if (!Qwen4AttentionCudaData(normWeight, device) || (uintptr_t(normWeight.cudaData) & 15)) return false;
    Qwen4AttentionAllocate(gated, key, key.dims, false);
    Qwen4AttentionAllocate(normalized, key, key.dims, false);
    Qwen4PLEGateKernel<float, 256, true, true><<<key.dims[1] * groups, 256, 0, cudaStreamPerThread>>>(
        (const float*)key.cudaData, (const float*)query.cudaData, (const float*)value.cudaData,
        (float*)gated.cudaData, key.dims[1], groups, 2048, (const float*)normWeight.cudaData,
        (float*)normalized.cudaData, eps);
    return cudaGetLastError() == cudaSuccess;
}

// Store only the unfinished group. Existing prefix slots survive an append
// that does not close a group; all reads by compression precede this launch.
__global__ static void Qwen4StoreIndexTail(const float *keys, const float *positions,
        float *tail, float *tailPositions, int previous, int rows, int axes, int axisStride) {
    const int remaining = (previous + rows) % 4;
    for (int i = threadIdx.x; i < remaining * 128; i += blockDim.x) {
        const int row = i / 128;
        const int source = rows - remaining + row;
        if (source < 0) continue;
        tail[i] = keys[uint64_t(source) * 128 + i % 128];
        if (i % 128 < axes)
            tailPositions[row * axes + i % 128] = positions[(i % 128) * axisStride + source];
    }
}

void FastllmCudaQwen4AppendPagedIndex(const fastllm::Data &keys, const fastllm::Data &positions,
        const fastllm::Data &norm, int previous, int axes, int sectionH, int sectionW, float eps,
        float theta, fastllm::Data &tail, fastllm::Data &tailPositions, fastllm::Data &blocks) {
    const int rows = keys.dims[0], completed = (previous % 4 + rows) / 4;
    const int stride = positions.Count(0) == uint64_t(rows) * 3 ? rows : 0;
    if (completed) {
        Qwen4QSAAppendCompress4ExactKernel<true><<<completed, 64, 0, cudaStreamPerThread>>>(
            (const float*)keys.cudaData, (const float*)positions.cudaData, (const float*)norm.cudaData, theta,
            nullptr, previous, (float*)tail.cudaData, (float*)tailPositions.cudaData, Qwen4IndexPayload(blocks),
            blocks.expansionDims[0], rows, eps, nullptr, Qwen4IndexMapping(blocks), stride, axes, sectionH, sectionW);
        fastllm::AssertInFastLLM(cudaGetLastError() == cudaSuccess, "QSA paged compression failed.");
    }
    if ((previous + rows) % 4) {
        Qwen4StoreIndexTail<<<1, 128, 0, cudaStreamPerThread>>>((const float*)keys.cudaData,
            (const float*)positions.cudaData, (float*)tail.cudaData, (float*)tailPositions.cudaData,
            previous, rows, axes, stride);
        fastllm::AssertInFastLLM(cudaGetLastError() == cudaSuccess, "QSA tail append failed.");
    }
}

bool FastllmCudaQwen4CompressPrefillGroups(const fastllm::Data &keys, const fastllm::Data &positions,
        const fastllm::Data &norm, int ratio, int rotary, float eps, float theta, fastllm::Data &output) {
    const int device = FastllmCudaGetDevice();
    if (ratio != 4 || rotary != 64 || keys.dims.size() != 2 || keys.dims[1] != 128 ||
        keys.dims[0] < 4 || positions.dims != std::vector<int>{keys.dims[0]} ||
        norm.dims != std::vector<int>{128} || keys.dataType != fastllm::FLOAT32 ||
        positions.dataType != keys.dataType || norm.dataType != keys.dataType ||
        !Qwen4AttentionCudaData(keys, device) || !Qwen4AttentionCudaData(positions, device) ||
        !Qwen4AttentionCudaData(norm, device) || (uintptr_t(norm.cudaData) & 15)) return false;
    const int blocks = keys.dims[0] / ratio;
    Qwen4AttentionAllocate(output, keys, {blocks, 128}, false);
    Qwen4QSAAppendCompress4ExactKernel<true><<<blocks, 64, 0, cudaStreamPerThread>>>(
        (const float *)keys.cudaData, (const float *)positions.cudaData, (const float *)norm.cudaData, theta,
        nullptr, 0, nullptr, nullptr, (float *)output.cudaData, blocks, 4, eps, nullptr);
    fastllm::AssertInFastLLM(cudaGetLastError() == cudaSuccess, "QSA prefill group compression failed.");
    return true;
}

bool FastllmCudaQwen4AttentionPrepare(
        const fastllm::Data &qGate, const fastllm::Data &key,
        const fastllm::Data &value, const fastllm::Data &qNorm,
        const fastllm::Data &kNorm, const fastllm::Data &positions,
        fastllm::Data &query, fastllm::Data &gate,
        fastllm::Data &keyCache, fastllm::Data &valueCache,
        int headDim, int rotaryDim, int sectionH, int sectionW,
        float eps, float ropeTheta, int previousLength,
        bool skipGateCopy) {
    const int device = FastllmCudaGetDevice();
    if (headDim <= 0 || headDim >= 512 || headDim % 4 ||
        rotaryDim <= 0 || rotaryDim > headDim || rotaryDim % 2 ||
        !std::isfinite(eps) || eps <= 0 || !std::isfinite(ropeTheta) || ropeTheta <= 0 ||
        !Qwen4CudaActivationType(qGate.dataType) ||
        qGate.dims.size() != 3 || key.dims.size() != 3 ||
        key.dataType != qGate.dataType || value.dataType != qGate.dataType ||
        value.dims != key.dims || qGate.dims[0] != key.dims[0] ||
        qGate.dims[1] != key.dims[1] || qGate.dims[0] <= 0 || qGate.dims[1] <= 0 ||
        qGate.dims[2] <= 0 || qGate.dims[2] % (headDim * 2) ||
        key.dims[2] <= 0 || key.dims[2] % headDim ||
        qNorm.dataType != fastllm::DataType::FLOAT32 || kNorm.dataType != qNorm.dataType ||
        qNorm.dims != std::vector<int>({headDim}) || kNorm.dims != qNorm.dims ||
        positions.dataType != fastllm::DataType::FLOAT32 || positions.dims.size() != 2) {
        return false;
    }
    const int batch = qGate.dims[0], sequence = qGate.dims[1];
    const int qHeads = qGate.dims[2] / (headDim * 2), kvHeads = key.dims[2] / headDim;
    const bool interleaved = positions.dims[0] == 3;
    if (positions.dims[1] < sequence || qHeads % kvHeads ||
        (interleaved ? (batch != 1 || sectionH < 0 || sectionW < 0 ||
                        sectionH + sectionW > rotaryDim / 2)
                     : positions.dims[0] != batch)) return false;
    for (const auto *data : {&qGate, &key, &value, &qNorm, &kNorm, &positions}) {
        if (!Qwen4AttentionCudaData(*data, device)) return false;
    }
    if (keyCache.dataType != valueCache.dataType) return false;
    for (const auto *cache : {&keyCache, &valueCache}) {
        const auto &capacity = cache->expansionDims.empty() ? cache->dims : cache->expansionDims;
        if (!Qwen4AttentionCudaData(*cache, device, false) ||
            (cache->dataType != qGate.dataType && !Qwen4IsQuantizedKV(cache->dataType)) || capacity.size() != 3 ||
            capacity[0] != batch * kvHeads || capacity[2] != headDim ||
            cache->strides.size() != 3 || cache->strides[2] != 1 ||
            cache->strides[1] != (uint64_t)headDim ||
            cache->strides[0] < (uint64_t)capacity[1] * headDim ||
            previousLength < 0 || (int64_t)previousLength + sequence > capacity[1]) return false;
    }
    Qwen4AttentionAllocate(query, qGate, {batch * qHeads, sequence, headDim}, false);
    const bool packedCache = Qwen4IsQuantizedKV(keyCache.dataType);
    const bool fastPrefillVec =
        (keyCache.dataType == fastllm::FLOAT16 || packedCache) && qGate.dataType == fastllm::FLOAT16 &&
        sequence >= 32 && headDim == 256 && rotaryDim == 64 &&
        (!keyCache.kvMemCache || keyCache.dataType != fastllm::FP4_E2M1) &&
        !(keyCache.strides[0] & 7) && !(valueCache.strides[0] & 7) &&
        !((uintptr_t(qGate.cudaData) | uintptr_t(key.cudaData) | uintptr_t(value.cudaData) | uintptr_t(query.cudaData)) & 15) &&
        !((uintptr_t(Qwen4CachePayload(keyCache)) | uintptr_t(Qwen4CachePayload(valueCache))) & (packedCache ? 7 : 15)) &&
        !((uintptr_t(qNorm.cudaData) | uintptr_t(kNorm.cudaData)) & 15);
    const bool doSkipGate = fastPrefillVec && skipGateCopy;
    if (!doSkipGate) {
        Qwen4AttentionAllocate(gate, qGate, {batch, sequence, qHeads * headDim}, false);
    }
    const bool canUseFast = fastPrefillVec && (doSkipGate || !(uintptr_t(gate.cudaData) & 15));
    auto launch = [&](auto scalar) {
        using T = decltype(scalar);
        Qwen4AttentionPrepareKernel<T><<<batch * sequence * (qHeads + kvHeads), 64, 0, cudaStreamPerThread>>>(
            (const T*)qGate.cudaData, (const T*)key.cudaData, (const T*)value.cudaData,
            (const float*)qNorm.cudaData, (const float*)kNorm.cudaData,
            (const float*)positions.cudaData, (T*)query.cudaData, (T*)gate.cudaData,
            (T*)Qwen4CachePayload(keyCache), (T*)Qwen4CachePayload(valueCache), sequence, qHeads, kvHeads,
            headDim, rotaryDim, positions.dims[1], interleaved, sectionH, sectionW,
            eps, ropeTheta, previousLength, keyCache.strides[0], valueCache.strides[0], Qwen4GetCacheAddress(keyCache, valueCache));
    };
    if (canUseFast) {
        const Qwen4RopeFreqs32 freqs = MakeQwen4RopeFreqs32(ropeTheta);
        const int prepThreads = 256;
        auto runFast = [&](auto fp8Tag, auto skipTag) {
            Qwen4PreparePrefillHeads<decltype(fp8Tag)::value, decltype(skipTag)::value><<<batch * sequence, prepThreads, 0, cudaStreamPerThread>>>(
                (const half *)qGate.cudaData, (const half *)key.cudaData, (const half *)value.cudaData,
                (const float *)qNorm.cudaData, (const float *)kNorm.cudaData, (const float *)positions.cudaData,
                (half *)query.cudaData, doSkipGate ? nullptr : (half *)gate.cudaData, Qwen4CachePayload(keyCache),
                Qwen4CachePayload(valueCache), sequence, qHeads, kvHeads, positions.dims[1],
                interleaved, sectionH, sectionW, eps, ropeTheta, freqs, previousLength, keyCache.strides[0],
                valueCache.strides[0], Qwen4GetCacheAddress(keyCache, valueCache));
        };
        if (packedCache) {
            if (doSkipGate) runFast(std::true_type{}, std::true_type{});
            else runFast(std::true_type{}, std::false_type{});
        } else {
            if (doSkipGate) runFast(std::false_type{}, std::true_type{});
            else runFast(std::false_type{}, std::false_type{});
        }
    } else if (qGate.dataType == fastllm::DataType::FLOAT32) launch(float{});
    else if (qGate.dataType == fastllm::DataType::FLOAT16) launch(half{});
    else launch(__nv_bfloat16{});
    DeviceSync();
    fastllm::AssertInFastLLM(cudaGetLastError() == cudaSuccess,
                            "Qwen4 fused attention preparation failed.");
    return true;
}

bool FastllmCudaQwen4AttentionOutput(
        const fastllm::Data &context, const fastllm::Data &gate,
        fastllm::Data &output) {
    const int device = FastllmCudaGetDevice();
    if (context.dims.size() != 3 || gate.dims.size() != 3 ||
        !Qwen4CudaActivationType(context.dataType) || gate.dataType != context.dataType ||
        !Qwen4AttentionCudaData(context, device, false) ||
        !Qwen4AttentionCudaData(gate, device) || gate.dims[0] <= 0 ||
        context.dims[0] <= 0 || context.dims[0] % gate.dims[0] ||
        context.dims[1] <= 0 || context.dims[2] <= 0 ||
        context.dims[1] != gate.dims[1] ||
        context.strides[2] != 1 || context.strides[1] != (uint64_t)context.dims[2] ||
        context.strides[0] < (uint64_t)context.dims[1] * context.dims[2] ||
        &output == &context || &output == &gate) return false;
    const int heads = context.dims[0] / gate.dims[0];
    const int64_t width = int64_t(heads) * context.dims[2];
    const bool packed = gate.dims[2] == 2 * width &&
        (gate.dataType == fastllm::FLOAT16 || gate.dataType == fastllm::BFLOAT16);
    if (!packed && gate.dims[2] != width) return false;
    if (packed) Qwen4AttentionAllocate(output, gate, {gate.dims[0], gate.dims[1], int(width)}, false);
    else Qwen4AttentionAllocate(output, gate, gate.dims, false);
    const uint64_t count = output.Count(0);
    const int blocks = std::min<uint64_t>(65535, (count + 255) / 256);
    auto launch = [&](auto scalar) {
        using T = decltype(scalar);
        Qwen4AttentionOutputKernel<T><<<blocks, 256, 0, cudaStreamPerThread>>>(
            (const T*)context.cudaData, (const T*)gate.cudaData, (T*)output.cudaData,
            count, heads, context.dims[1], context.dims[2],
            context.strides[0]);
    };
    if (packed) {
        if (context.dataType == fastllm::DataType::BFLOAT16) {
            Qwen4AttentionOutputKernel<__nv_bfloat16, true><<<blocks, 256, 0, cudaStreamPerThread>>>(
                (const __nv_bfloat16*)context.cudaData, (const __nv_bfloat16*)gate.cudaData,
                (__nv_bfloat16*)output.cudaData, count, heads, context.dims[1], context.dims[2], context.strides[0]);
        } else {
            Qwen4AttentionOutputKernel<half, true><<<blocks, 256, 0, cudaStreamPerThread>>>(
                (const half*)context.cudaData, (const half*)gate.cudaData, (half*)output.cudaData,
                count, heads, context.dims[1], context.dims[2], context.strides[0]);
        }
    } else if (context.dataType == fastllm::DataType::FLOAT32) launch(float{});
    else if (context.dataType == fastllm::DataType::FLOAT16) launch(half{});
    else launch(__nv_bfloat16{});
    DeviceSync();
    fastllm::AssertInFastLLM(cudaGetLastError() == cudaSuccess,
                            "Qwen4 fused attention output failed.");
    return true;
}

static bool FastllmCudaQwen4KVAppendImpl(
        const fastllm::Data &key, const fastllm::Data &value,
        const int32_t *decodeMeta, int previousLength,
        fastllm::Data &keyCache, fastllm::Data &valueCache) {
    const int heads = key.dims.size() == 3 ? key.dims[0] : 0;
    const int sequence = key.dims.size() == 3 ? key.dims[1] : 0;
    const int headDim = key.dims.size() == 3 ? key.dims[2] : 0;
    const int keyCacheHeads = keyCache.dims.size() == 3
        ? keyCache.dims[0]
        : (keyCache.expansionDims.size() == 3
            ? keyCache.expansionDims[0] : 0);
    const int valueCacheHeads = valueCache.dims.size() == 3
        ? valueCache.dims[0]
        : (valueCache.expansionDims.size() == 3
            ? valueCache.expansionDims[0] : 0);
    const int keyCacheDim = keyCache.dims.size() == 3
        ? keyCache.dims[2]
        : (keyCache.expansionDims.size() == 3
            ? keyCache.expansionDims[2] : 0);
    const int valueCacheDim = valueCache.dims.size() == 3
        ? valueCache.dims[2]
        : (valueCache.expansionDims.size() == 3
            ? valueCache.expansionDims[2] : 0);
    const int keyCapacity = keyCache.expansionDims.size() == 3
        ? keyCache.expansionDims[1]
        : (keyCache.dims.size() == 3 ? keyCache.dims[1] : 0);
    const int valueCapacity = valueCache.expansionDims.size() == 3
        ? valueCache.expansionDims[1]
        : (valueCache.dims.size() == 3 ? valueCache.dims[1] : 0);
    if (key.dataDevice != fastllm::DataDevice::CUDA ||
        value.dataDevice != fastllm::DataDevice::CUDA ||
        keyCache.dataDevice != fastllm::DataDevice::CUDA ||
        valueCache.dataDevice != fastllm::DataDevice::CUDA ||
        key.cudaData == nullptr || value.cudaData == nullptr ||
        keyCache.cudaData == nullptr || valueCache.cudaData == nullptr ||
        !Qwen4CudaActivationType(key.dataType) ||
        value.dataType != key.dataType || valueCache.dataType != keyCache.dataType ||
        (keyCache.dataType != key.dataType && !Qwen4IsQuantizedKV(keyCache.dataType)) || key.dims.size() != 3 ||
        value.dims != key.dims || heads <= 0 || sequence <= 0 ||
        headDim <= 0 || keyCacheHeads != heads ||
        valueCacheHeads != heads || keyCacheDim != headDim ||
        valueCacheDim != headDim || keyCapacity <= 0 ||
        valueCapacity <= 0 || key.strides.size() != 3 ||
        value.strides.size() != 3 || keyCache.strides.size() != 3 ||
        valueCache.strides.size() != 3 ||
        key.strides[1] != (uint64_t)headDim ||
        value.strides[1] != (uint64_t)headDim ||
        keyCache.strides[1] != (uint64_t)headDim ||
        valueCache.strides[1] != (uint64_t)headDim ||
        (decodeMeta == nullptr &&
         (previousLength < 0 || previousLength + sequence > keyCapacity ||
          previousLength + sequence > valueCapacity)) ||
        (decodeMeta != nullptr &&
         (sequence > keyCapacity || sequence > valueCapacity))) {
        return false;
    }
    constexpr int threads = 256;
    const int blocks = std::min(
        1024, (heads * sequence * headDim + threads - 1) / threads);
    const auto address = Qwen4GetCacheAddress(keyCache, valueCache);
    auto launch = [&](auto tag) {
        using T = decltype(tag);
        Qwen4KVAppendKernel<<<blocks, threads, 0, cudaStreamPerThread>>>(
            (const T*)key.cudaData, (const T*)value.cudaData,
            decodeMeta, (T*)Qwen4CachePayload(keyCache),
            (T*)Qwen4CachePayload(valueCache), heads, headDim,
            sequence, previousLength,
            (int)key.strides[0], (int)value.strides[0],
            (int)keyCache.strides[0], (int)valueCache.strides[0],
            std::min(keyCapacity, valueCapacity), address);
    };
    if (key.dataType == fastllm::DataType::FLOAT32) launch(float{});
    else if (key.dataType == fastllm::DataType::FLOAT16) launch(half{});
    else launch(__nv_bfloat16{});
    DeviceSync();
    return cudaGetLastError() == cudaSuccess;
}

bool FastllmCudaQwen4KVAppend(
        const fastllm::Data &key, const fastllm::Data &value,
        int previousLength,
        fastllm::Data &keyCache, fastllm::Data &valueCache) {
    return FastllmCudaQwen4KVAppendImpl(
        key, value, nullptr, previousLength, keyCache, valueCache);
}

bool FastllmCudaQwen4KVAppendGraph(
        const fastllm::Data &key, const fastllm::Data &value,
        const int32_t *decodeMeta,
        fastllm::Data &keyCache, fastllm::Data &valueCache) {
    if (decodeMeta == nullptr) {
        return false;
    }
    return FastllmCudaQwen4KVAppendImpl(
        key, value, decodeMeta, 0, keyCache, valueCache);
}

static bool FastllmCudaQwen4GatherKVImpl(
        const fastllm::Data &key, const fastllm::Data &value,
        const fastllm::Data &indices, const int32_t *decodeMeta,
        fastllm::Data &compactKey, fastllm::Data &compactValue) {
    const int keyHeads = key.dims.size() == 3 ? key.dims[0] : 0;
    const int keyLength = key.dims.size() == 3 ? key.dims[1] : 0;
    const int headDim = key.dims.size() == 3 ? key.dims[2] : 0;
    const int width = indices.dims.size() == 2 ? indices.dims[1] : 0;
    const std::vector<int> compactDims = {keyHeads, width, headDim};
    const bool graphMode = decodeMeta != nullptr;
    const int capacity = graphMode && key.expansionDims.size() == 3
        ? key.expansionDims[1] : keyLength;
    const int valueCapacity = value.expansionDims.size() == 3
        ? value.expansionDims[1]
        : (value.dims.size() == 3 ? value.dims[1] : 0);
    if (key.dataDevice != fastllm::DataDevice::CUDA ||
        value.dataDevice != fastllm::DataDevice::CUDA ||
        indices.dataDevice != fastllm::DataDevice::CUDA ||
        compactKey.dataDevice != fastllm::DataDevice::CUDA ||
        compactValue.dataDevice != fastllm::DataDevice::CUDA ||
        key.cudaData == nullptr || value.cudaData == nullptr ||
        indices.cudaData == nullptr || compactKey.cudaData == nullptr ||
        compactValue.cudaData == nullptr ||
        !Qwen4CudaActivationType(compactKey.dataType) || value.dataType != key.dataType ||
        (key.dataType != compactKey.dataType && !Qwen4IsQuantizedKV(key.dataType)) ||
        compactValue.dataType != compactKey.dataType ||
        indices.dataType != fastllm::DataType::INT32 ||
        key.dims.size() != 3 || value.dims != key.dims ||
        indices.dims.size() != 2 || indices.dims[0] != 1 ||
        keyHeads <= 0 || keyLength <= 0 || headDim <= 0 || width <= 0 ||
        capacity <= 0 ||
        compactKey.dims != compactDims || compactValue.dims != compactDims ||
        key.strides.size() != 3 || value.strides.size() != 3 ||
        indices.strides.size() != 2 ||
        key.strides[1] != (uint64_t)headDim ||
        value.strides[1] != (uint64_t)headDim ||
        indices.strides[0] != (uint64_t)width ||
        (graphMode &&
         (valueCapacity != capacity || compactKey.strides.size() != 3 ||
          compactValue.strides.size() != 3 ||
          compactKey.strides[0] != (uint64_t)width * headDim ||
          compactValue.strides[0] != (uint64_t)width * headDim))) {
        return false;
    }
    constexpr int threads = 256;
    const uint64_t count = (uint64_t)keyHeads * width * headDim;
    const int blocks = std::min<uint64_t>(
        1024, (count + threads - 1) / threads);
    if (auto *cache = fastllm::Qwen4GetKvMem(key))
        cache->Prepare(indices, 0, 1, keyLength, decodeMeta);
    const auto address = Qwen4GetCacheAddress(key, value);
    auto launch = [&](auto tag) {
        using T = decltype(tag);
        Qwen4GatherKVKernel<<<blocks, threads, 0, cudaStreamPerThread>>>(
            (const T*)Qwen4CachePayload(key), (const T*)Qwen4CachePayload(value),
            (const int32_t*)indices.cudaData, (T*)compactKey.cudaData,
            (T*)compactValue.cudaData, keyHeads, capacity,
            (int)key.strides[0], (int)value.strides[0],
            headDim, width, decodeMeta, address);
    };
    if (compactKey.dataType == fastllm::DataType::FLOAT32) launch(float{});
    else if (compactKey.dataType == fastllm::DataType::FLOAT16) launch(half{});
    else launch(__nv_bfloat16{});
    DeviceSync();
    return cudaGetLastError() == cudaSuccess;
}

bool FastllmCudaQwen4GatherKVGraph(
        const fastllm::Data &key, const fastllm::Data &value,
        const fastllm::Data &indices, const int32_t *decodeMeta,
        fastllm::Data &compactKey, fastllm::Data &compactValue) {
    if (decodeMeta == nullptr) {
        return false;
    }
    return FastllmCudaQwen4GatherKVImpl(
        key, value, indices, decodeMeta, compactKey, compactValue);
}

bool FastllmCudaQwen4QSABuildMask(
        const fastllm::Data &indices,
        const fastllm::Data &reference,
        fastllm::Data &mask, int keyLength) {
    const int rows = indices.dims.size() == 2 ? indices.dims[0] : 0;
    const int width = indices.dims.size() == 2 ? indices.dims[1] : 0;
    if (indices.dataDevice != fastllm::DataDevice::CUDA ||
        reference.dataDevice != fastllm::DataDevice::CUDA ||
        mask.dataDevice != fastllm::DataDevice::CUDA ||
        indices.cudaData == nullptr || reference.cudaData == nullptr ||
        mask.cudaData == nullptr ||
        indices.dataType != fastllm::DataType::INT32 ||
        !Qwen4CudaActivationType(reference.dataType) ||
        mask.dataType != reference.dataType ||
        indices.dims.size() != 2 || rows <= 0 || width <= 0 ||
        keyLength <= 0 ||
        mask.dims != std::vector<int>({1, rows, keyLength})) {
        return false;
    }
    constexpr int threads = 256;
    const uint64_t maskCount = (uint64_t)rows * keyLength;
    const int fillBlocks = std::min<uint64_t>(
        1024, (maskCount + threads - 1) / threads);
    const int scatterBlocks = std::min(
        1024, (rows * width + threads - 1) / threads);
    if (reference.dataType == fastllm::DataType::FLOAT32) {
        Qwen4QSAFillMaskKernel<<<
            fillBlocks, threads, 0, cudaStreamPerThread>>>(
            (float*)mask.cudaData, maskCount);
        Qwen4QSAScatterMaskKernel<<<
            scatterBlocks, threads, 0, cudaStreamPerThread>>>(
            (const int32_t*)indices.cudaData, (float*)mask.cudaData,
            rows, width, keyLength);
    } else if (reference.dataType == fastllm::DataType::FLOAT16) {
        Qwen4QSAFillMaskKernel<<<
            fillBlocks, threads, 0, cudaStreamPerThread>>>(
            (half*)mask.cudaData, maskCount);
        Qwen4QSAScatterMaskKernel<<<
            scatterBlocks, threads, 0, cudaStreamPerThread>>>(
            (const int32_t*)indices.cudaData, (half*)mask.cudaData,
            rows, width, keyLength);
    } else {
        Qwen4QSAFillMaskKernel<<<
            fillBlocks, threads, 0, cudaStreamPerThread>>>(
            (__nv_bfloat16*)mask.cudaData, maskCount);
        Qwen4QSAScatterMaskKernel<<<
            scatterBlocks, threads, 0, cudaStreamPerThread>>>(
            (const int32_t*)indices.cudaData,
            (__nv_bfloat16*)mask.cudaData,
            rows, width, keyLength);
    }
    DeviceSync();
    return cudaGetLastError() == cudaSuccess;
}

bool FastllmCudaQwen4GatherKV(
        const fastllm::Data &key, const fastllm::Data &value,
        const fastllm::Data &indices, fastllm::Data &compactKey,
        fastllm::Data &compactValue) {
    return FastllmCudaQwen4GatherKVImpl(
        key, value, indices, nullptr, compactKey, compactValue);
}

static bool FastllmCudaQwen4PrepareSparseBatchImpl(
        const fastllm::Data &query, const fastllm::Data &key,
        const fastllm::Data &value, const fastllm::Data &indices,
        fastllm::Data &packedQuery, fastllm::Data &compactKey,
        fastllm::Data &compactValue, fastllm::Data &paddingMask,
        int rowStart, int rows, const int32_t *decodeMeta,
        int appendedSequence) {
    const int queryHeads = query.dims.size() == 3 ? query.dims[0] : 0;
    const int sequence = query.dims.size() == 3 ? query.dims[1] : 0;
    const int headDim = query.dims.size() == 3 ? query.dims[2] : 0;
    const int keyHeads = key.dims.size() == 3 ? key.dims[0] : 0;
    const int keyLength = key.dims.size() == 3 ? key.dims[1] : 0;
    const bool graphMode = decodeMeta != nullptr;
    const int keyCapacity = graphMode && key.expansionDims.size() == 3
        ? key.expansionDims[1] : keyLength;
    const int valueCapacity = graphMode && value.expansionDims.size() == 3
        ? value.expansionDims[1]
        : (value.dims.size() == 3 ? value.dims[1] : 0);
    const int width = indices.dims.size() == 2 ? indices.dims[1] : 0;
    const std::vector<int> packedQueryDims = {
        rows * queryHeads, 1, headDim};
    const std::vector<int> compactDims = {
        rows * keyHeads, width, headDim};
    const std::vector<int> maskDims = {rows, 1, width};
    if (query.dataDevice != fastllm::DataDevice::CUDA ||
        key.dataDevice != fastllm::DataDevice::CUDA ||
        value.dataDevice != fastllm::DataDevice::CUDA ||
        indices.dataDevice != fastllm::DataDevice::CUDA ||
        packedQuery.dataDevice != fastllm::DataDevice::CUDA ||
        compactKey.dataDevice != fastllm::DataDevice::CUDA ||
        compactValue.dataDevice != fastllm::DataDevice::CUDA ||
        paddingMask.dataDevice != fastllm::DataDevice::CUDA ||
        query.cudaData == nullptr || key.cudaData == nullptr ||
        value.cudaData == nullptr || indices.cudaData == nullptr ||
        packedQuery.cudaData == nullptr || compactKey.cudaData == nullptr ||
        compactValue.cudaData == nullptr || paddingMask.cudaData == nullptr ||
        !Qwen4CudaActivationType(query.dataType) ||
        (key.dataType != query.dataType && !Qwen4IsQuantizedKV(key.dataType)) || value.dataType != key.dataType ||
        packedQuery.dataType != query.dataType ||
        compactKey.dataType != query.dataType ||
        compactValue.dataType != query.dataType ||
        paddingMask.dataType != query.dataType ||
        indices.dataType != fastllm::DataType::INT32 ||
        query.dims.size() != 3 || key.dims.size() != 3 ||
        value.dims != key.dims || indices.dims.size() != 2 ||
        indices.dims[0] != sequence || queryHeads <= 0 || keyHeads <= 0 ||
        keyLength <= 0 || keyCapacity <= 0 || headDim <= 0 ||
        key.dims[2] != headDim ||
        width <= 0 || rowStart < 0 || rows <= 0 ||
        rowStart + rows > sequence ||
        (graphMode &&
         (appendedSequence <= 0 || appendedSequence != sequence ||
          valueCapacity != keyCapacity)) ||
        packedQuery.dims != packedQueryDims ||
        compactKey.dims != compactDims || compactValue.dims != compactDims ||
        paddingMask.dims != maskDims ||
        key.strides.size() != 3 || value.strides.size() != 3 ||
        key.strides[1] != (uint64_t)headDim ||
        value.strides[1] != (uint64_t)headDim) {
        return false;
    }

    constexpr int threads = 256;
    const uint64_t queryCount =
        (uint64_t)rows * queryHeads * headDim;
    const uint64_t kvCount =
        (uint64_t)rows * keyHeads * width * headDim;
    const int queryBlocks = std::min<uint64_t>(
        1024, (queryCount + threads - 1) / threads);
    const int kvBlocks = std::min<uint64_t>(
        1024, (kvCount + threads - 1) / threads);
    const int32_t *indexData = (const int32_t*)indices.cudaData;
    if (auto *cache = fastllm::Qwen4GetKvMem(key))
        cache->Prepare(indices, rowStart, rows, keyLength, decodeMeta, appendedSequence);
    const auto address = Qwen4GetCacheAddress(key, value);
    auto launch = [&](auto tag) {
        using T = decltype(tag);
        Qwen4PackSparseQueryKernel<<<queryBlocks, threads, 0, cudaStreamPerThread>>>(
            (const T*)query.cudaData, (T*)packedQuery.cudaData,
            queryHeads, sequence, headDim, rowStart, rows);
        Qwen4GatherSparseBatchKVKernel<<<kvBlocks, threads, 0, cudaStreamPerThread>>>(
            (const T*)Qwen4CachePayload(key), (const T*)Qwen4CachePayload(value),
            indexData, (T*)compactKey.cudaData,
            (T*)compactValue.cudaData, (T*)paddingMask.cudaData,
            keyHeads, keyCapacity,
            (int)key.strides[0], (int)value.strides[0], headDim,
            width, rowStart, rows, decodeMeta, appendedSequence, address);
    };
    if (query.dataType == fastllm::DataType::FLOAT32) {
        launch(float{});
    } else if (key.dataType == fastllm::FLOAT16 && query.dataType == fastllm::DataType::FLOAT16 &&
               headDim % (int)(sizeof(uint4) / sizeof(half)) == 0 &&
               ((uintptr_t)Qwen4CachePayload(key) % alignof(uint4)) == 0 &&
               ((uintptr_t)Qwen4CachePayload(value) % alignof(uint4)) == 0 &&
               ((uintptr_t)compactKey.cudaData % alignof(uint4)) == 0 &&
               ((uintptr_t)compactValue.cudaData % alignof(uint4)) == 0) {
        Qwen4PackSparseQueryKernel<<<queryBlocks, threads, 0, cudaStreamPerThread>>>(
            (const half*)query.cudaData, (half*)packedQuery.cudaData,
            queryHeads, sequence, headDim, rowStart, rows);
        constexpr int valuesPerVector = sizeof(uint4) / sizeof(half);
        const uint64_t vectorCount = kvCount / valuesPerVector;
        const int vectorBlocks = std::min<uint64_t>(
            1024, (vectorCount + threads - 1) / threads);
        Qwen4GatherSparseBatchKVHalf8Kernel<<<
            vectorBlocks, threads, 0, cudaStreamPerThread>>>(
            (const half*)Qwen4CachePayload(key), (const half*)Qwen4CachePayload(value),
            indexData, (half*)compactKey.cudaData,
            (half*)compactValue.cudaData, (half*)paddingMask.cudaData,
            keyHeads, keyCapacity,
            (int)key.strides[0], (int)value.strides[0], headDim,
            width, rowStart, rows, decodeMeta, appendedSequence, address);
    } else if (query.dataType == fastllm::DataType::FLOAT16) {
        launch(half{});
    } else {
        launch(__nv_bfloat16{});
    }
    DeviceSync();
    return cudaGetLastError() == cudaSuccess;
}

bool FastllmCudaQwen4PrepareSparseBatch(
        const fastllm::Data &query, const fastllm::Data &key,
        const fastllm::Data &value, const fastllm::Data &indices,
        fastllm::Data &packedQuery, fastllm::Data &compactKey,
        fastllm::Data &compactValue, fastllm::Data &paddingMask,
        int rowStart, int rows) {
    return FastllmCudaQwen4PrepareSparseBatchImpl(
        query, key, value, indices, packedQuery, compactKey,
        compactValue, paddingMask, rowStart, rows, nullptr, 0);
}

bool FastllmCudaQwen4PrepareSparseBatchGraph(
        const fastllm::Data &query, const fastllm::Data &key,
        const fastllm::Data &value, const fastllm::Data &indices,
        const int32_t *decodeMeta, int appendedSequence,
        fastllm::Data &packedQuery, fastllm::Data &compactKey,
        fastllm::Data &compactValue, fastllm::Data &paddingMask,
        int rowStart, int rows) {
    if (decodeMeta == nullptr) {
        return false;
    }
    return FastllmCudaQwen4PrepareSparseBatchImpl(
        query, key, value, indices, packedQuery, compactKey,
        compactValue, paddingMask, rowStart, rows,
        decodeMeta, appendedSequence);
}

bool FastllmCudaQwen4UnpackSparseBatch(
        const fastllm::Data &packedOutput, fastllm::Data &output,
        int rowStart, int rows) {
    const int queryHeads = output.dims.size() == 3 ? output.dims[0] : 0;
    const int sequence = output.dims.size() == 3 ? output.dims[1] : 0;
    const int headDim = output.dims.size() == 3 ? output.dims[2] : 0;
    const std::vector<int> packedDims = {
        rows * queryHeads, 1, headDim};
    if (packedOutput.dataDevice != fastllm::DataDevice::CUDA ||
        output.dataDevice != fastllm::DataDevice::CUDA ||
        packedOutput.cudaData == nullptr || output.cudaData == nullptr ||
        !Qwen4CudaActivationType(output.dataType) ||
        packedOutput.dataType != output.dataType ||
        output.dims.size() != 3 || packedOutput.dims != packedDims ||
        queryHeads <= 0 || sequence <= 0 || headDim <= 0 ||
        rowStart < 0 || rows <= 0 || rowStart + rows > sequence) {
        return false;
    }
    constexpr int threads = 256;
    const uint64_t count = (uint64_t)rows * queryHeads * headDim;
    const int blocks = std::min<uint64_t>(
        1024, (count + threads - 1) / threads);
    if (output.dataType == fastllm::DataType::FLOAT32) {
        Qwen4UnpackSparseOutputKernel<<<
            blocks, threads, 0, cudaStreamPerThread>>>(
            (const float*)packedOutput.cudaData, (float*)output.cudaData,
            queryHeads, sequence, headDim, rowStart, rows);
    } else if (output.dataType == fastllm::DataType::FLOAT16) {
        Qwen4UnpackSparseOutputKernel<<<
            blocks, threads, 0, cudaStreamPerThread>>>(
            (const half*)packedOutput.cudaData, (half*)output.cudaData,
            queryHeads, sequence, headDim, rowStart, rows);
    } else {
        Qwen4UnpackSparseOutputKernel<<<
            blocks, threads, 0, cudaStreamPerThread>>>(
            (const __nv_bfloat16*)packedOutput.cudaData,
            (__nv_bfloat16*)output.cudaData,
            queryHeads, sequence, headDim, rowStart, rows);
    }
    DeviceSync();
    return cudaGetLastError() == cudaSuccess;
}

namespace {
bool Qwen4DenseCudaTensor(const fastllm::Data &data, int device) {
    if (data.dataDevice != fastllm::CUDA || !data.cudaData || data.multiDeviceData ||
        (!data.dataDeviceIds.empty() && data.dataDeviceIds != std::vector<int>{device}) ||
        data.dims.empty() || data.strides.size() != data.dims.size()) return false;
    uint64_t stride = 1;
    for (int i = int(data.dims.size()) - 1; i >= 0; --i) {
        if (data.dims[i] <= 0 || (data.dims[i] > 1 && data.strides[i] != stride)) return false;
        stride *= data.dims[i];
    }
    return true;
}
struct CausalConvDecodeCase {
    const void *input;
    const float *weight;
    float *state, *nextState, *output;
    int inputType,total,channels,kernel;
    bool silu;
};
const fastllm::kernels::Family causalConvDecodeFamily{13,"conv.causal_depthwise.decode","1",{
    {"cuda.conv.decode.reference",json11::Json::object{{"backend","cuda"},{"kernel_size","arbitrary"},{"state","FP32"}}},
    {"cuda.conv.decode.vec4.block64",json11::Json::object{{"backend","cuda"},{"kernel_size",4},{"inputs","FP32/FP16/BF16"},{"state","FP32, 16-byte aligned"},{"threads",64},{"rows","arbitrary"},{"architecture","portable CUDA, no tensor cores"}}},
    {"cuda.conv.decode.vec4.block128",json11::Json::object{{"backend","cuda"},{"kernel_size",4},{"inputs","FP32/FP16/BF16"},{"state","FP32, 16-byte aligned"},{"threads",128},{"rows","arbitrary"},{"architecture","portable CUDA, no tensor cores"}}},
    {"cuda.conv.decode.vec4.block256",json11::Json::object{{"backend","cuda"},{"kernel_size",4},{"inputs","FP32/FP16/BF16"},{"state","FP32, 16-byte aligned"},{"threads",256},{"rows","arbitrary"},{"architecture","portable CUDA, no tensor cores"}}}
}};
const bool causalConvDecodeRegistered=[] {fastllm::kernels::Register(&causalConvDecodeFamily);return true;}();
std::string CausalConvDecodeSupport(void *opaque,int implementation) {
    const auto &c=*static_cast<CausalConvDecodeCase*>(opaque);
    if(!implementation)return {};
    if(c.kernel!=4)return "requires four convolution taps";
    if((reinterpret_cast<uintptr_t>(c.weight)|reinterpret_cast<uintptr_t>(c.state)|
        reinterpret_cast<uintptr_t>(c.nextState))&15)return "requires 16-byte-aligned weights and state";
    return {};
}
bool RunCausalConvDecode(void *opaque,int implementation) {
    const auto &c=*static_cast<CausalConvDecodeCase*>(opaque);
    if(!implementation) {
        auto launch=[&](auto separateState) {
            CausalDepthwiseConv1DDecodeKernel<decltype(separateState)::value><<<
                (c.total+255)/256,256,0,cudaStreamPerThread>>>(c.input,c.inputType,c.weight,
                c.state,c.output,c.total,c.channels,c.kernel,c.silu,c.nextState);
        };
        if(c.state==c.nextState)launch(std::false_type{});else launch(std::true_type{});
    } else {
        auto launch=[&](auto scalar,auto threads) {
            using T=decltype(scalar);constexpr int block=decltype(threads)::value;
            fastllm_causal_conv::Decode4<T,block><<<
                (c.total+block-1)/block,block,0,cudaStreamPerThread>>>(
                (const T*)c.input,(const float4*)c.weight,(const float4*)c.state,
                (float4*)c.nextState,c.output,c.total,c.channels,c.silu);
        };
        auto dispatch=[&](auto scalar) {
            if(implementation==1)launch(scalar,std::integral_constant<int,64>{});
            else if(implementation==2)launch(scalar,std::integral_constant<int,128>{});
            else launch(scalar,std::integral_constant<int,256>{});
        };
        if(c.inputType==fastllm::FLOAT32)dispatch(float{});
        else if(c.inputType==fastllm::FLOAT16)dispatch(half{});
        else dispatch(__nv_bfloat16{});
    }
    return cudaPeekAtLastError()==cudaSuccess;
}
double MeasureCausalConvDecode(void *opaque,int implementation,int repeats) {
    auto &benchmark=*static_cast<fastllm::kernels::CudaOutputsCase*>(opaque);
    auto &trial=*static_cast<CausalConvDecodeCase*>(benchmark.operation.context);
    float *checkpoint=trial.state;
    try {
        fastllm::kernels::CudaCheck(cudaMemcpyAsync(trial.nextState,checkpoint,
            size_t(trial.total)*trial.kernel*sizeof(float),cudaMemcpyDeviceToDevice,cudaStreamPerThread));
        trial.state=trial.nextState;
        const double ms=fastllm::kernels::CudaOutputsMeasure(opaque,implementation,repeats);
        trial.state=checkpoint;return ms;
    }catch(...){trial.state=checkpoint;throw;}
}
void SelectAndRunCausalConvDecode(CausalConvDecodeCase &operation) {
    using namespace fastllm;
    int selected=0;
    if(kernels::Enabled()) {
        const int aligned=CausalConvDecodeSupport(&operation,1).empty();
        kernels::Signature signature{{13,FastllmCudaRuntimeArch(),FastllmCudaGetDevice(),
            operation.total/operation.channels,operation.channels,operation.kernel,
            operation.inputType,operation.silu,aligned}};
        CausalConvDecodeCase trial=operation;
        Data stateScratch(FLOAT32),outputScratch(FLOAT32);
        kernels::CudaOutputsCase benchmark{{&trial,RunCausalConvDecode,
            CausalConvDecodeSupport,nullptr,0,false},{}};
        if(!FastllmCudaGraphIsCapturing() && !FastllmCudaGraphMemoryPoolActive() &&
                kernels::NeedsPreparation(signature)) {
            stateScratch.Resize({operation.total,operation.kernel});
            outputScratch.Resize({operation.total});
            for(Data *d:{&stateScratch,&outputScratch}) {
                d->ToDevice(CUDA,{FastllmCudaGetDevice()},false);d->Allocate(false);
            }
            trial.nextState=(float*)stateScratch.cudaData;trial.output=(float*)outputScratch.cudaData;
            benchmark.outputs={{trial.nextState,stateScratch.Count(0),FLOAT32},
                               {trial.output,outputScratch.Count(0),FLOAT32}};
        }
        selected=kernels::Select({&causalConvDecodeFamily,signature,&benchmark,
            FastllmCudaGraphIsCapturing() || FastllmCudaGraphMemoryPoolActive(),
            kernels::CudaOutputsUnsupported,MeasureCausalConvDecode,
            kernels::CudaOutputsValidate,kernels::CudaHardware,0});
    }
    // A submitted history update cannot be retried through another kernel.
    AssertInFastLLM(RunCausalConvDecode(&operation,selected<0?0:selected),
                   "Causal depthwise decode launch failed.");
}
} // namespace

bool FastllmCudaCausalDepthwiseConv1DDecodeBatch(const fastllm::Data &input, const fastllm::Data &weight,
        const std::vector<fastllm::Data *> &histories, fastllm::Data &output, int taps, bool silu) {
    using namespace fastllm;
    using namespace fastllm_causal_conv;
    const int device = FastllmCudaGetDevice();
    if (!Qwen4DenseCudaTensor(input, device) || !Qwen4DenseCudaTensor(weight, device) ||
        !Qwen4DenseCudaTensor(output, device) || !Qwen4CudaActivationType(input.dataType) ||
        weight.dataType != FLOAT32 || output.dataType != FLOAT32 || input.dims.size() != 3 ||
        input.dims[0] != 1 || size_t(input.dims[1]) != histories.size() ||
        output.dims != input.dims || taps <= 0) return false;
    const int channels = input.dims.back();
    if (weight.Count(0) != uint64_t(channels) * taps) return false;
    // Validate all write ranges before the first launch. A late rejection
    // must leave every request eligible for the caller's scalar fallback.
    using Range = std::pair<uintptr_t, uintptr_t>;
    auto range = [](const Data &d) -> Range {
        const uintptr_t begin = reinterpret_cast<uintptr_t>(d.cudaData);
        return {begin, begin + d.GetBytes()};
    };
    auto overlaps = [](Range a, Range b) { return a.first < b.second && b.first < a.second; };
    std::vector<Range> writes{range(output)};
    bool vectorFour = taps == 4 && range(weight).first % alignof(float4) == 0;
    const std::vector<int> shape{1, channels, taps};
    for (const auto *state : histories) {
        if (!state || !Qwen4DenseCudaTensor(*state, device) || state->dataType != FLOAT32 ||
            state->dims != shape) return false;
        writes.push_back(range(*state));
        vectorFour &= writes.back().first % alignof(float4) == 0;
    }
    std::sort(writes.begin(), writes.end());
    for (size_t i = 0; i < writes.size(); ++i)
        if (overlaps(writes[i], range(input)) || overlaps(writes[i], range(weight)) ||
            (i && overlaps(writes[i - 1], writes[i]))) return false;

    constexpr int threads = 128;
    for (size_t first = 0; first < histories.size(); first += HistoryRows::capacity) {
        const int count = int(std::min<size_t>(HistoryRows::capacity, histories.size() - first));
        HistoryRows rows{};
        for (int r = 0; r < count; ++r) rows.state[r] = static_cast<float *>(histories[first + r]->cudaData);
        const dim3 grid((unsigned(channels) - 1) / threads + 1, count);
        const size_t offset = first * channels;
        auto launch = [&](auto *typedInput) {
            const float *w = static_cast<const float *>(weight.cudaData);
            float *dst = static_cast<float *>(output.cudaData) + offset;
            using T = std::remove_cv_t<std::remove_pointer_t<decltype(typedInput)>>;
            if (vectorFour) {
#if !defined(USE_ROCM) && CUDART_VERSION >= 12000
                if (count == 1 && FastllmCudaRuntimeArch() >= 90) {
                    cudaLaunchAttribute attr{};
                    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
                    attr.val.programmaticStreamSerializationAllowed = 1;
                    cudaLaunchConfig_t cfg{};
                    cfg.gridDim = grid; cfg.blockDim = dim3(threads); cfg.dynamicSmemBytes = 0;
                    cfg.stream = cudaStreamPerThread; cfg.attrs = &attr; cfg.numAttrs = 1;
                    if (cudaLaunchKernelEx(&cfg, CausalDepthwiseConv1DDecodeRowsKernel<T, true, true>,
                            typedInput + offset, w, rows, dst, channels, taps, silu) == cudaSuccess) return;
                }
#endif
                CausalDepthwiseConv1DDecodeRowsKernel<T, true, false><<<grid, threads, 0, cudaStreamPerThread>>>(
                    typedInput + offset, w, rows, dst, channels, taps, silu);
            } else CausalDepthwiseConv1DDecodeRowsKernel<T, false, false><<<grid, threads, 0, cudaStreamPerThread>>>(
                typedInput + offset, w, rows, dst, channels, taps, silu);
        };
        if (input.dataType == FLOAT16) launch(static_cast<const half *>(input.cudaData));
        else if (input.dataType == BFLOAT16) launch(static_cast<const __nv_bfloat16 *>(input.cudaData));
        else launch(static_cast<const float *>(input.cudaData));
        AssertInFastLLM(cudaPeekAtLastError() == cudaSuccess, "Batched causal depthwise decode launch failed");
    }
    DeviceSync();
    return true;
}

bool FastllmCudaCausalDepthwiseConv1DDecode(
        const fastllm::Data &input, const fastllm::Data &weight,
        fastllm::Data &state, fastllm::Data &output,
        int kernel, bool silu, bool initializeState) {
    const int batch = input.dims.empty() ? 0 : input.dims[0];
    const int channels = input.dims.size() == 3 ? input.dims[1] : 0;
    if (input.dataDevice != fastllm::DataDevice::CUDA ||
        weight.dataDevice != fastllm::DataDevice::CUDA ||
        state.dataDevice != fastllm::DataDevice::CUDA ||
        output.dataDevice != fastllm::DataDevice::CUDA ||
        input.cudaData == nullptr || weight.cudaData == nullptr ||
        state.cudaData == nullptr || output.cudaData == nullptr ||
        !Qwen4CudaActivationType(input.dataType) ||
        weight.dataType != fastllm::DataType::FLOAT32 ||
        state.dataType != fastllm::DataType::FLOAT32 ||
        output.dataType != fastllm::DataType::FLOAT32 ||
        batch <= 0 || channels <= 0 || kernel <= 0 ||
        input.dims.size() != 3 || input.dims[2] != 1 ||
        weight.Count(0) != (uint64_t)channels * kernel ||
        state.dims != std::vector<int>({batch, channels, kernel}) ||
        output.dims != std::vector<int>({batch, 1, channels})) {
        return false;
    }
    if (initializeState) {
        FastllmCudaMemset0(state.cudaData, state.GetBytes());
    }
    CausalConvDecodeCase operation{input.cudaData,(const float*)weight.cudaData,
        (float*)state.cudaData,(float*)state.cudaData,(float*)output.cudaData,
        int(input.dataType),batch*channels,channels,kernel,silu};
    SelectAndRunCausalConvDecode(operation);
    DeviceSync();
    return cudaGetLastError() == cudaSuccess;
}

bool FastllmCudaCausalDepthwiseConv1DPrefill(
        const fastllm::Data &input, const fastllm::Data &weight,
        fastllm::Data &state, fastllm::Data &output,
        int kernel, bool silu, bool initializeState) {
    const int batch = input.dims.empty() ? 0 : input.dims[0];
    const int sequence = input.dims.size() == 3 ? input.dims[1] : 0;
    const int channels = input.dims.size() == 3 ? input.dims[2] : 0;
    if (input.dataDevice != fastllm::DataDevice::CUDA ||
        weight.dataDevice != fastllm::DataDevice::CUDA ||
        state.dataDevice != fastllm::DataDevice::CUDA ||
        output.dataDevice != fastllm::DataDevice::CUDA ||
        input.cudaData == nullptr || weight.cudaData == nullptr ||
        state.cudaData == nullptr || output.cudaData == nullptr ||
        !Qwen4CudaActivationType(input.dataType) ||
        weight.dataType != fastllm::DataType::FLOAT32 ||
        state.dataType != fastllm::DataType::FLOAT32 ||
        !Qwen4CudaActivationType(output.dataType) ||
        batch <= 0 || sequence <= 0 || channels <= 0 || kernel <= 0 ||
        input.dims.size() != 3 ||
        weight.Count(0) != (uint64_t)channels * kernel ||
        state.dims != std::vector<int>({batch, channels, kernel}) ||
        output.dims != input.dims) {
        return false;
    }
    if (initializeState) {
        FastllmCudaMemset0(state.cudaData, state.GetBytes());
    }
    constexpr int threads = 256;
    const uint64_t outputCount = (uint64_t)batch * sequence * channels;
    const int outputBlocks = std::min<uint64_t>(
        65535, (outputCount + threads - 1) / threads);
    const int stateItems = batch * channels;
    const int stateBlocks = (stateItems + threads - 1) / threads;
    if (input.dataType == fastllm::DataType::FLOAT32) {
        Qwen4DispatchCausalDepthwiseConv1DPrefillOutput<float>(
            input, weight, state, output, outputCount, outputBlocks,
            stateItems, stateBlocks, sequence, channels, kernel, silu);
    } else if (input.dataType == fastllm::DataType::FLOAT16) {
        Qwen4DispatchCausalDepthwiseConv1DPrefillOutput<half>(
            input, weight, state, output, outputCount, outputBlocks,
            stateItems, stateBlocks, sequence, channels, kernel, silu);
    } else {
        Qwen4DispatchCausalDepthwiseConv1DPrefillOutput<__nv_bfloat16>(
            input, weight, state, output, outputCount, outputBlocks,
            stateItems, stateBlocks, sequence, channels, kernel, silu);
    }
    DeviceSync();
    return cudaGetLastError() == cudaSuccess;
}

bool FastllmCudaQwen4GatedDeltaRuleDecode(
        const fastllm::Data &qkv, const fastllm::Data &alpha,
        const fastllm::Data &beta,
        const fastllm::Data &aLog, const fastllm::Data &dtBias,
        fastllm::Data &state, fastllm::Data &output,
        int keyHeads, int valueHeads, int keyDim, int valueDim,
        float recurrentEps, fastllm::Data *stateOutput) {
    return FastllmCudaGatedDeltaRuleSequence(qkv, alpha, beta, aLog, dtBias, state, output,
        keyHeads, valueHeads, keyDim, valueDim, recurrentEps, stateOutput, false);
}

// One token per request, with the same FP32 accumulator and reduction order
// as BF16 single-token decode. The scheduler owns each request's state.
void FastllmCudaGdnBf16DecodeRows(const fastllm::Data &qkv, const fastllm::Data &alpha,
        const fastllm::Data &beta, const fastllm::Data &aLog, const fastllm::Data &dtBias,
        const std::vector<fastllm::Data*> &states, int keyHeads, int valueHeads, fastllm::Data &core) {
    const int width = 128 * valueHeads, channels = 128 * (2 * keyHeads + valueHeads);
    const int rows = states.size();
    for (int first = 0; first < rows; first += GdnStateRows::capacity) {
        GdnStateRows table{};
        table.requestStride = 1;
        table.gatePitch = valueHeads;
        const int count = std::min(rows - first, GdnStateRows::capacity);
        for (int row = 0; row < count; ++row) table.state[row] = (float*)states[first + row]->cudaData;
        Qwen4GatedDeltaRuleDecodeKernel<__nv_bfloat16, false, false, false, true>
            <<<count * valueHeads, 128, 0, cudaStreamPerThread>>>(
                (const float*)qkv.cudaData + size_t(first) * channels,
                (const __nv_bfloat16*)alpha.cudaData + size_t(first) * valueHeads,
                (const __nv_bfloat16*)beta.cudaData + size_t(first) * valueHeads,
                (const float*)aLog.cudaData, (const float*)dtBias.cudaData, nullptr, nullptr,
                (float*)core.cudaData + size_t(first) * width, keyHeads, valueHeads, 1,
                1e-6f / 128, 1.0f / std::sqrt(128.f), true, nullptr, nullptr, 0.f, false, {}, table);
    }
}

// Advance each request in place, saving the intermediate states needed for rollback.
void FastllmCudaGdnBf16VerifyRows(const fastllm::Data &qkv, const fastllm::Data &alpha, const fastllm::Data &beta,
                                  const fastllm::Data &aLog, const fastllm::Data &dtBias,
                                  const std::vector<fastllm::Data *> &states,
                                  std::vector<std::pair<fastllm::Data, fastllm::Data>> &prefixes, int steps,
                                  int keyHeads, int valueHeads, bool mergedBA, fastllm::Data &core) {
    const int width = 128 * valueHeads, channels = 128 * (2 * keyHeads + valueHeads);
    const int batch = states.size(), gatePitch = beta.dims.back();
    GdnStateRows table{};
    table.requestStride = steps;
    table.gatePitch = gatePitch;
    for (int b = 0; b < batch; ++b)
        table.state[b] = (float *)states[b]->cudaData;
    for (int t = 0; t < steps; ++t) {
        Qwen4GatedDeltaRuleDecodeKernel<__nv_bfloat16, false, false, false, true>
            <<<batch * valueHeads, 128, 0, cudaStreamPerThread>>>(
                (const float *)qkv.cudaData + t * channels,
                (const __nv_bfloat16 *)alpha.cudaData + t * gatePitch + (mergedBA ? valueHeads : 0),
                (const __nv_bfloat16 *)beta.cudaData + t * gatePitch, (const float *)aLog.cudaData,
                (const float *)dtBias.cudaData, nullptr, nullptr, (float *)core.cudaData + t * width, keyHeads,
                valueHeads, 1, 1e-6f / 128, 1.0f / std::sqrt(128.f), true, nullptr, nullptr, 0.f, false, {}, table);
        // In-place GDN and out-of-place GDN contract different FP32 products.
        // Snapshot after the update to retain the single-request reduction.
        if (t + 1 < steps) {
            for (int b = 0; b < batch; ++b) {
                auto status = cudaMemcpyAsync(prefixes[b * (steps - 1) + t].second.cudaData, states[b]->cudaData,
                                              states[b]->GetBytes(), cudaMemcpyDeviceToDevice, cudaStreamPerThread);
                if (status != cudaSuccess)
                    throw std::runtime_error(cudaGetErrorString(status));
            }
        }
    }
}

bool FastllmCudaGatedDeltaRuleSequence(
        const fastllm::Data &qkv, const fastllm::Data &alpha,
        const fastllm::Data &beta,
        const fastllm::Data &aLog, const fastllm::Data &dtBias,
        fastllm::Data &state, fastllm::Data &output,
        int keyHeads, int valueHeads, int keyDim, int valueDim,
        float recurrentEps, fastllm::Data *stateOutput, bool betaIsProbability) {
    const bool halfQkvInput = (qkv.dataType == fastllm::DataType::FLOAT16 &&
        qkv.dims.size() == 3 && qkv.dims[0] == 1 && keyDim == 128 && valueDim == 128 &&
        fastllm::qwen4::SupportsGdnConvPrefill(qkv.dims[1]));
    auto canRun = [&]() -> bool {
        if (!halfQkvInput) {
            return Qwen4CanRunGatedDeltaRule(qkv, alpha, beta, aLog, dtBias, state,
                output, keyHeads, valueHeads, keyDim, valueDim, fastllm::DataType::FLOAT32);
        }
        const fastllm::Data *ptrs[] = {&qkv, &alpha, &beta, &aLog, &dtBias, &state, &output};
        for (const fastllm::Data *data : ptrs) {
            if (data->dataDevice != fastllm::DataDevice::CUDA || data->cudaData == nullptr) return false;
        }
        const int batch = qkv.dims[0], sequence = qkv.dims[1];
        const int qkvChannels = 2 * keyHeads * keyDim + valueHeads * valueDim;
        return state.dataType == fastllm::DataType::FLOAT32 &&
            aLog.dataType == fastllm::DataType::FLOAT32 &&
            dtBias.dataType == fastllm::DataType::FLOAT32 &&
            Qwen4CudaActivationType(alpha.dataType) &&
            beta.dataType == alpha.dataType &&
            output.dataType == fastllm::DataType::FLOAT32 &&
            keyHeads > 0 && valueHeads > 0 && (valueHeads % keyHeads == 0) &&
            qkv.dims[2] == qkvChannels &&
            alpha.Count(0) == (uint64_t)batch * sequence * valueHeads &&
            beta.Count(0) == (uint64_t)batch * sequence * valueHeads &&
            aLog.Count(0) == (uint64_t)valueHeads &&
            dtBias.Count(0) == (uint64_t)valueHeads &&
            state.dims == std::vector<int>({batch, valueHeads, keyDim, valueDim}) &&
            output.dims == std::vector<int>({batch, sequence, valueHeads * valueDim});
    };
    if (!canRun() ||
        (stateOutput != nullptr &&
         (stateOutput->dataDevice != fastllm::DataDevice::CUDA ||
          stateOutput->cudaData == nullptr ||
          stateOutput->dataType != fastllm::DataType::FLOAT32 ||
          stateOutput->dims != state.dims))) {
        return false;
    }
    const int batch = qkv.dims[0];
    const int sequence = qkv.dims[1];
    const int blocks = batch * valueHeads;
    // RunLinearAttention constructs this value on the host and then uses it
    // as both the RMSNorm weight and the subsequent query scale.  Passing the
    // same host result avoids the one-ULP difference of device rsqrtf().
    const float inverseHead = 1.0f / std::sqrt((float)keyDim);
    // Keep a state tile on chip across recurrent steps. The benefit comes
    // from state reuse and additional independent blocks, not an ISA or a
    // particular speculative width. Single-token decode keeps its mapping.
    const bool useValueTile = sequence > 1;
    if (sequence >= 64) {
        cudaStreamCaptureStatus capture;
        const auto status = cudaStreamIsCapturing(cudaStreamPerThread, &capture);
        if (status != cudaSuccess) return false;
        const size_t rows = size_t(batch) * sequence;
        const size_t normBytes = rows * keyHeads * 256 * sizeof(float);
        const size_t gateCount = rows * valueHeads;
        // The WY tensor-core path stores intermediate matrices in FP16.
        // Keep the FP32 recurrence for callers supplying FP32 QKV.
        if (halfQkvInput && capture == cudaStreamCaptureStatusNone) {
            static thread_local int gdnCarveoutDev = -1;
            const int curDev = FastllmCudaGetDevice();
            const bool narrowValueTile = valueHeads <= 16 && (FastllmCudaRuntimeArch() == 70 || FastllmCudaRuntimeArch() == 120);
            if (gdnCarveoutDev != curDev) {
                cudaFuncSetAttribute(Qwen4GdnChunkPrepareWU_8W<float>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                cudaFuncSetAttribute(Qwen4GdnChunkPrepareWU_8W<half>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                cudaFuncSetAttribute(Qwen4GdnChunkPrepareWU_8W<__nv_bfloat16>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                cudaFuncSetAttribute(Qwen4GdnChunkRecurrentWU_4W, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                cudaFuncSetAttribute(Qwen4GdnChunkRecurrentWU_V16_4W, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                cudaGetLastError();
                gdnCarveoutDev = curDev;
            }
            const int numChunks = (sequence + 63) / 64;
            const size_t valueTile = size_t(valueHeads) * 64 * 128 * sizeof(half);
            const size_t keyTile = size_t(keyHeads) * 64 * 128 * sizeof(half);
            const size_t matrixTile = size_t(valueHeads) * 64 * 64 * sizeof(half);
            const size_t gateTile = size_t(valueHeads) * 64 * sizeof(float);
            const size_t chunkBytes = 2 * (valueTile + keyTile) + matrixTile + gateTile;
            const int stepChunks = std::min<size_t>(std::min(numChunks, 32), (size_t(64) << 20) / chunkBytes);
            if (stepChunks > 0) {
                const size_t wyNeed = stepChunks * chunkBytes;
                size_t available = 0;
                bool own = false;
                void *scratch = FastllmBorrowCudaTempBuffer(wyNeed, &available, &own);
                if (scratch && available >= wyNeed) {
                    auto *base = static_cast<uint8_t *>(scratch);
                    auto *bufW = reinterpret_cast<half *>(base); base += stepChunks * valueTile;
                    auto *bufU = reinterpret_cast<half *>(base); base += stepChunks * valueTile;
                    auto *bufM = reinterpret_cast<half *>(base); base += stepChunks * matrixTile;
                    auto *bufQ = reinterpret_cast<half *>(base); base += stepChunks * keyTile;
                    auto *bufK = reinterpret_cast<half *>(base); base += stepChunks * keyTile;
                    auto *bufG = reinterpret_cast<float *>(base);
                    const size_t qkvChannels = size_t(2 * keyHeads + valueHeads) * 128;
                    auto *stateDst = (float *)(stateOutput ? stateOutput->cudaData : state.cudaData);
                    for (int chunkStart = 0; chunkStart < numChunks; chunkStart += stepChunks) {
                        const int curChunks = std::min(stepChunks, numChunks - chunkStart);
                        const int curSeq = std::min(sequence - chunkStart * 64, curChunks * 64);
                        const size_t tokOff = size_t(chunkStart) * 64;
                        auto launchPrep = [&](auto *typedAlpha, auto *typedBeta) {
                            using GateT = std::remove_cv_t<std::remove_pointer_t<decltype(typedAlpha)>>;
                            const half *qkvPtr = (const half *)qkv.cudaData + tokOff * qkvChannels;
                            Qwen4GdnChunkPrepareWU_8W<GateT><<<dim3(curChunks, valueHeads), 256, 0, cudaStreamPerThread>>>(
                                qkvPtr, typedAlpha + tokOff * valueHeads, typedBeta + tokOff * valueHeads,
                                (const float *)aLog.cudaData, (const float *)dtBias.cudaData,
                                bufW, bufU, bufM, bufQ, bufK, bufG,
                                keyHeads, valueHeads, curSeq, curChunks,
                                recurrentEps, inverseHead, betaIsProbability);
                        };
                        if (alpha.dataType == fastllm::FLOAT32)
                            launchPrep((const float *)alpha.cudaData, (const float *)beta.cudaData);
                        else if (alpha.dataType == fastllm::FLOAT16)
                            launchPrep((const half *)alpha.cudaData, (const half *)beta.cudaData);
                        else
                            launchPrep((const __nv_bfloat16 *)alpha.cudaData, (const __nv_bfloat16 *)beta.cudaData);
                        auto recurrent = narrowValueTile ? Qwen4GdnChunkRecurrentWU_V16_4W : Qwen4GdnChunkRecurrentWU_4W;
                        recurrent<<<dim3(valueHeads, narrowValueTile ? 8 : 4), 128, 0, cudaStreamPerThread>>>(
                            bufW, bufU, bufM, bufQ, bufK, bufG,
                            chunkStart == 0 ? static_cast<const float *>(state.cudaData) : stateDst,
                            stateDst, static_cast<float *>(output.cudaData) + tokOff * valueHeads * 128,
                            keyHeads, valueHeads, curSeq, curChunks);
                    }
                    const auto launch = cudaGetLastError();
                    if (own) DeviceSync();
                    FastllmReleaseCudaTempBuffer(scratch, own);
                    return launch == cudaSuccess;
                }
                if (own) DeviceSync();
                FastllmReleaseCudaTempBuffer(scratch, own);
            }
        }
        if (halfQkvInput) return false;
        const size_t need = normBytes + gateCount * sizeof(float2);
        if (capture == cudaStreamCaptureStatusNone && need <= (size_t(256) << 20)) {
            size_t available = 0;
            bool own = false;
            void *scratch = FastllmBorrowCudaTempBuffer(need, &available, &own);
            if (scratch && available >= need) {
                auto *normalized = static_cast<float *>(scratch);
                auto *gates = reinterpret_cast<float2 *>(static_cast<uint8_t *>(scratch) + normBytes);
                Qwen4PrefillNormalizeKernel<<<rows * keyHeads, 32, 0, cudaStreamPerThread>>>(
                    (const float *)qkv.cudaData, normalized, keyHeads, valueHeads, recurrentEps, inverseHead);
                const int gateBlocks = int(std::min(size_t(1024), (gateCount + 255) / 256));
                auto prepareGates = [&](auto *typedAlpha) {
                    using T = std::remove_cv_t<std::remove_pointer_t<decltype(typedAlpha)>>;
                    Qwen4PrefillGatesKernel<T><<<gateBlocks, 256, 0, cudaStreamPerThread>>>(
                        typedAlpha, (const T *)beta.cudaData, (const float *)aLog.cudaData,
                        (const float *)dtBias.cudaData, gates, valueHeads, gateCount, betaIsProbability);
                };
                if (alpha.dataType == fastllm::FLOAT32) prepareGates((const float *)alpha.cudaData);
                else if (alpha.dataType == fastllm::FLOAT16) prepareGates((const half *)alpha.cudaData);
                else prepareGates((const __nv_bfloat16 *)alpha.cudaData);
                Qwen4PrefillRecurrentKernel<<<blocks * 8, 128, 0, cudaStreamPerThread>>>(
                    (const float *)qkv.cudaData, normalized, gates, (const float *)state.cudaData,
                    (float *)(stateOutput ? stateOutput->cudaData : state.cudaData),
                    (float *)output.cudaData, keyHeads, valueHeads, sequence);
                const auto launch = cudaGetLastError();
                FastllmReleaseCudaTempBuffer(scratch, own);
                DeviceSync();
                return launch == cudaSuccess;
            }
            FastllmReleaseCudaTempBuffer(scratch, own);
        }
    }
    if (alpha.dataType == fastllm::DataType::FLOAT32) {
        if (stateOutput == nullptr) {
            Qwen4LaunchGatedDeltaRule<float, false>(
                qkv, alpha, beta, aLog, dtBias, state, nullptr, output,
                blocks, keyHeads, valueHeads, sequence, recurrentEps,
                inverseHead, useValueTile, betaIsProbability);
        } else {
            Qwen4LaunchGatedDeltaRule<float, true>(
                qkv, alpha, beta, aLog, dtBias, state, stateOutput, output,
                blocks, keyHeads, valueHeads, sequence, recurrentEps,
                inverseHead, useValueTile, betaIsProbability);
        }
    } else if (alpha.dataType == fastllm::DataType::FLOAT16) {
        if (stateOutput == nullptr) {
            Qwen4LaunchGatedDeltaRule<half, false>(
                qkv, alpha, beta, aLog, dtBias, state, nullptr, output,
                blocks, keyHeads, valueHeads, sequence, recurrentEps,
                inverseHead, useValueTile, betaIsProbability);
        } else {
            Qwen4LaunchGatedDeltaRule<half, true>(
                qkv, alpha, beta, aLog, dtBias, state, stateOutput, output,
                blocks, keyHeads, valueHeads, sequence, recurrentEps,
                inverseHead, useValueTile, betaIsProbability);
        }
    } else if (stateOutput == nullptr) {
        Qwen4LaunchGatedDeltaRule<__nv_bfloat16, false>(
            qkv, alpha, beta, aLog, dtBias, state, nullptr, output,
            blocks, keyHeads, valueHeads, sequence, recurrentEps,
            inverseHead, useValueTile, betaIsProbability);
    } else {
        Qwen4LaunchGatedDeltaRule<__nv_bfloat16, true>(
            qkv, alpha, beta, aLog, dtBias, state, stateOutput, output,
            blocks, keyHeads, valueHeads, sequence, recurrentEps,
            inverseHead, useValueTile, betaIsProbability);
    }
    DeviceSync();
    return cudaGetLastError() == cudaSuccess;
}

namespace {
// Each graph branch owns its partials and completion counters.
template<class Requests>
bool TryTiledGdn(const Requests &requests, int count, const float *aLog, const float *dtBias,
                 const float *norm, int keyHeads, int valueHeads, float recurrentEps,
                 float normEps, float invHead, bool tiledOutput) {
    if (count < 1 || count > 8 || valueHeads < 1 || valueHeads > 64 ||
        FastllmCudaRuntimeArch() != 120) return false;
    const size_t heads = size_t(count) * valueHeads;
    int *counters = FastllmCudaSplitKGraphCounters::Scope::Take(heads);
    struct Workspace {
        void *ptr = nullptr;
        ~Workspace() { if (ptr) FastllmCudaFree(ptr); }
    } scratch;
    if (FastllmCudaTryMalloc(&scratch.ptr, heads * 128 * sizeof(float) + (counters ? 0 : heads * sizeof(int))) !=
        FASTLLM_CUDA_TRY_MALLOC_SUCCESS) return false;
    auto *core = static_cast<float *>(scratch.ptr);
    if (!counters) {
        counters = reinterpret_cast<int *>(core + heads * 128);
        fastllm::kernels::CudaCheck(cudaMemsetAsync(counters, 0, heads * sizeof(int), cudaStreamPerThread));
    }
    const dim3 grid(valueHeads * 8, count);
#if !defined(USE_ROCM) && CUDART_VERSION >= 12000
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = grid;
    cfg.blockDim = dim3(128);
    cfg.stream = cudaStreamPerThread;
    cfg.attrs = &attr;
    cfg.numAttrs = 1;
    fastllm::kernels::CudaCheck(cudaLaunchKernelEx(&cfg,
        fastllm_strata_gdn::step_norm_tiled_kernel<16, 8, true, Requests>,
        requests, aLog, dtBias, norm, core, counters, keyHeads, valueHeads,
        recurrentEps, normEps, invHead, tiledOutput));
#else
    fastllm_strata_gdn::step_norm_tiled_kernel<16, 8, false, Requests><<<grid, 128, 0, cudaStreamPerThread>>>(
        requests, aLog, dtBias, norm, core, counters, keyHeads, valueHeads,
        recurrentEps, normEps, invHead, tiledOutput);
    fastllm::kernels::CudaCheck(cudaPeekAtLastError());
#endif
    return true;
}

struct GdnDecodeCase {
    std::vector<fastllm_strata_gdn::Request> requests;
    const float *aLog, *dtBias, *normWeight;
    int keyHeads, valueHeads;
    float recurrentEps, normEps;
    bool tiledOutput;
};
const fastllm::kernels::Family gdnDecodeFamily{12,"gdn.decode.fp16","3",{
    {"cuda.gdn.reference",json11::Json::object{{"backend","cuda"},{"arithmetic","original serial FP32 recurrence"}}},
    {"cuda.gdn.register.rg1",json11::Json::object{{"backend","cuda"},{"source","Strata MIT, 9f7d977d"},{"state","FP32, head x 128 x 128"},{"activation","FP16"},{"row_groups",1},{"requests","arbitrary"},{"architecture","portable CUDA, no tensor cores"}}},
    {"cuda.gdn.register.rg2",json11::Json::object{{"backend","cuda"},{"source","Strata MIT, 9f7d977d"},{"state","FP32, head x 128 x 128"},{"activation","FP16"},{"row_groups",2},{"requests","arbitrary"},{"architecture","portable CUDA, no tensor cores"}}},
    {"cuda.gdn.register.rg4",json11::Json::object{{"backend","cuda"},{"source","Strata MIT, 9f7d977d"},{"state","FP32, head x 128 x 128"},{"activation","FP16"},{"row_groups",4},{"requests","arbitrary"},{"architecture","portable CUDA, no tensor cores"}}},
    {"cuda.gdn.tiled.sm120",json11::Json::object{{"backend","cuda"},{"source","Strata MIT, 9f7d977d"},{"state","FP32, head x 128 x 128"},{"activation","FP16"},{"row_groups",8},{"requests",8},{"architecture","SM120"}}}
}};
const bool gdnDecodeRegistered=[] {fastllm::kernels::Register(&gdnDecodeFamily);return true;}();
bool RunGdnDecode(void *opaque,int implementation) {
    const auto &c=*static_cast<GdnDecodeCase*>(opaque);
    constexpr int capacity=fastllm_strata_gdn::Requests::CAPACITY;
    static_assert(capacity == Qwen4GdnDecodeBatch::CAPACITY);
    for(size_t first=0;first<c.requests.size();first+=capacity) {
        const int count=std::min<size_t>(capacity,c.requests.size()-first);
        if(!implementation) {
            Qwen4GdnDecodeBatch tile{};
            for(int i=0;i<count;++i) {
                const auto &r=c.requests[first+i];
                tile.requests[i]={r.qkv,r.alpha,r.beta,r.gate,
                    const_cast<float*>(r.state),r.nextState,r.output};
            }
            auto launch=[&](auto separateState) {
                constexpr bool separate=decltype(separateState)::value;
                Qwen4GatedDeltaRuleDecodeKernel<half,separate,true,true><<<
                    dim3(c.valueHeads,count),128,0,cudaStreamPerThread>>>(
                    nullptr,nullptr,nullptr,c.aLog,c.dtBias,nullptr,nullptr,nullptr,
                    c.keyHeads,c.valueHeads,1,c.recurrentEps,1.f/std::sqrt(128.f),
                    false,c.normWeight,nullptr,c.normEps,c.tiledOutput,tile);
            };
            if(c.requests[first].state==c.requests[first].nextState)
                launch(std::false_type{});
            else launch(std::true_type{});
        } else {
            fastllm_strata_gdn::Requests tile{};
            for (int i = 0; i < count; ++i) tile.items[i] = c.requests[first + i];
            if (implementation == 4) {
                if (!TryTiledGdn(tile, count, c.aLog, c.dtBias, c.normWeight, c.keyHeads, c.valueHeads,
                                 c.recurrentEps, c.normEps, 1.f / std::sqrt(128.f), c.tiledOutput)) return false;
            } else {
                auto launch=[&](auto groups) {
                    constexpr int rg=decltype(groups)::value;
                    fastllm_strata_gdn::step_norm_kernel<rg, false><<<
                        dim3(c.valueHeads,count),dim3(128,rg),0,cudaStreamPerThread>>>(
                        tile,c.aLog,c.dtBias,c.normWeight,c.keyHeads,c.valueHeads,
                        c.recurrentEps,c.normEps,1.f/std::sqrt(128.f),c.tiledOutput);
                };
                if(implementation==1)launch(std::integral_constant<int,1>{});
                else if(implementation==2)launch(std::integral_constant<int,2>{});
                else launch(std::integral_constant<int,4>{});
            }
        }
        if(cudaPeekAtLastError()!=cudaSuccess)return false;
    }
    return true;
}
double MeasureGdnDecode(void *opaque,int implementation,int repeats) {
    auto &benchmark=*static_cast<fastllm::kernels::CudaOutputsCase*>(opaque);
    auto &trial=*static_cast<GdnDecodeCase*>(benchmark.operation.context);
    const auto original=trial.requests;
    // Numeric validation reads an immutable checkpoint. Timing instead uses
    // private in-place states, matching inference for every candidate. Copy
    // the checkpoint once, outside the measured graph, never per iteration.
    try {
        for(auto &r:trial.requests) {
            fastllm::kernels::CudaCheck(cudaMemcpyAsync(r.nextState,r.state,
                size_t(trial.valueHeads)*128*128*sizeof(float),
                cudaMemcpyDeviceToDevice,cudaStreamPerThread));
            r.state=r.nextState;
        }
        const double ms=fastllm::kernels::CudaOutputsMeasure(opaque,implementation,repeats);
        trial.requests=original;
        return ms;
    } catch(...) {trial.requests=original;throw;}
}
void SelectAndRunGdnDecode(GdnDecodeCase &operation) {
    using namespace fastllm;
    // Without tuning, match the separate FP32 recurrence bit for bit.
    // Register and tiled variants require validation against that baseline.
    int selected = 0;
    if(kernels::Enabled()) {
        uint32_t re,ne;
        std::memcpy(&re,&operation.recurrentEps,4);
        std::memcpy(&ne,&operation.normEps,4);
        kernels::Signature signature{{12,FastllmCudaRuntimeArch(),FastllmCudaGetDevice(),
            int64_t(operation.requests.size()),operation.keyHeads,operation.valueHeads,
            128,re,ne,operation.tiledOutput}};
        // Validation clears its outputs and timing replays the operation.
        // Trial writes must never touch live recurrent states. Read the current
        // state as an immutable checkpoint and direct every trial to scratch.
        GdnDecodeCase trial=operation;
        Data stateScratch(FLOAT32),outputScratch(FLOAT16);
        kernels::CudaOutputsCase benchmark{{&trial,RunGdnDecode,
            [](void *opaque, int candidate) {
                const auto &op = *static_cast<GdnDecodeCase *>(opaque);
                if (candidate == 4 && (FastllmCudaRuntimeArch() != 120 ||
                    op.requests.size() > 8 || op.valueHeads > 64))
                    return std::string("SM120, at most eight requests and 64 heads");
                return std::string{};
            },nullptr,0,false},{}};
        if(!FastllmCudaGraphIsCapturing() && !FastllmCudaGraphMemoryPoolActive() &&
                kernels::NeedsPreparation(signature)) {
            const int count=int(operation.requests.size());
            stateScratch.Resize({count,operation.valueHeads,128,128});
            outputScratch.Resize({count,operation.valueHeads,128});
            for(Data *d:{&stateScratch,&outputScratch}) {
                d->ToDevice(CUDA,{FastllmCudaGetDevice()},false);d->Allocate(false);
            }
            for(int i=0;i<count;++i) {
                trial.requests[i].nextState=(float*)stateScratch.cudaData+
                    size_t(i)*operation.valueHeads*128*128;
                trial.requests[i].output=(half*)outputScratch.cudaData+
                    size_t(i)*operation.valueHeads*128;
                benchmark.outputs.push_back({trial.requests[i].nextState,
                    size_t(operation.valueHeads)*128*128,FLOAT32});
                benchmark.outputs.push_back({trial.requests[i].output,
                    size_t(operation.valueHeads)*128,FLOAT16});
            }
        }
        selected=kernels::Select({&gdnDecodeFamily,signature,&benchmark,
            FastllmCudaGraphIsCapturing() || FastllmCudaGraphMemoryPoolActive(),
            kernels::CudaOutputsUnsupported,MeasureGdnDecode,
            kernels::CudaOutputsValidate,kernels::CudaHardware,0});
    }
    // A failed launch may already have updated some state tiles. Never retry
    // the recurrence; report the error just as for the original fused path.
    AssertInFastLLM(RunGdnDecode(&operation,selected<0?0:selected),
                   "GDN decode launch failed.");
}
} // namespace

static bool Qwen4CanRunGdnDecodeOutput(
        const fastllm::Data &qkv, const fastllm::Data &alpha,
        const fastllm::Data &beta, const fastllm::Data &aLog,
        const fastllm::Data &dtBias, const fastllm::Data &normWeight,
        const fastllm::Data &gate, fastllm::Data &state,
        fastllm::Data &output, int keyHeads, int valueHeads,
        float recurrentEps, float normEps, bool tiledOutput) {
    const fastllm::DataType actType = alpha.dataType;
    if ((actType != fastllm::DataType::FLOAT16 && actType != fastllm::DataType::BFLOAT16) ||
        !Qwen4CanRunGatedDeltaRule(qkv, alpha, beta, aLog, dtBias, state,
            output, keyHeads, valueHeads, 128, 128, actType) ||
        qkv.dims[0] <= 0 || qkv.dims[1] != 1 ||
        normWeight.dataDevice != fastllm::DataDevice::CUDA ||
        gate.dataDevice != fastllm::DataDevice::CUDA ||
        normWeight.cudaData == nullptr || gate.cudaData == nullptr ||
        normWeight.dataType != fastllm::DataType::FLOAT32 ||
        gate.dataType != actType ||
        normWeight.Count(0) != 128 || !(normEps > 0.0f) ||
        gate.Count(0) != (uint64_t)qkv.dims[0] * valueHeads * 128 ||
        output.Count(0) != gate.Count(0)) {
        return false;
    }
    const int device = FastllmCudaGetDevice();
    if (output.multiDeviceData ||
        (!output.dataDeviceIds.empty() && output.dataDeviceIds[0] != device)) {
        return false;
    }
    const fastllm::Data *inputs[] = {
        &qkv, &alpha, &beta, &aLog, &dtBias, &normWeight, &gate, &state};
    for (const fastllm::Data *data : inputs) {
        if (data->multiDeviceData ||
            (!data->dataDeviceIds.empty() && data->dataDeviceIds[0] != device) ||
            data->cudaData == output.cudaData) {
            return false;
        }
    }
    return true;
}

bool FastllmCudaQwen4GatedDeltaRuleDecodeOutput(
        const fastllm::Data &qkv, const fastllm::Data &alpha,
        const fastllm::Data &beta, const fastllm::Data &aLog,
        const fastllm::Data &dtBias, const fastllm::Data &normWeight,
        const fastllm::Data &gate, fastllm::Data &state,
        fastllm::Data &output, int keyHeads, int valueHeads,
        float recurrentEps, float normEps, bool tiledOutput) {
    if (!Qwen4CanRunGdnDecodeOutput(qkv,alpha,beta,aLog,dtBias,normWeight,gate,state,
            output,keyHeads,valueHeads,recurrentEps,normEps,tiledOutput)) return false;
    if (alpha.dataType == fastllm::DataType::BFLOAT16) {
        const float invHead = 1.f / std::sqrt(128.f);
        constexpr int cap = fastllm_strata_gdn::RequestsT<__nv_bfloat16>::CAPACITY;
        for (int first = 0; first < qkv.dims[0]; first += cap) {
            const int count = std::min(cap, qkv.dims[0] - first);
            fastllm_strata_gdn::RequestsT<__nv_bfloat16> tile{};
            for (int i = 0; i < count; ++i) {
                const int b = first + i;
                float *cur = (float*)state.cudaData + size_t(b) * valueHeads * 128 * 128;
                tile.items[i] = {(const float*)qkv.cudaData + size_t(b) * (2 * keyHeads + valueHeads) * 128,
                    (const __nv_bfloat16*)alpha.cudaData + size_t(b) * valueHeads,
                    (const __nv_bfloat16*)beta.cudaData + size_t(b) * valueHeads,
                    (const __nv_bfloat16*)gate.cudaData + size_t(b) * valueHeads * 128,
                    cur, cur, (__nv_bfloat16*)output.cudaData + size_t(b) * valueHeads * 128};
            }
            if (!TryTiledGdn(tile, count, (const float*)aLog.cudaData, (const float*)dtBias.cudaData,
                    (const float*)normWeight.cudaData, keyHeads, valueHeads, recurrentEps, normEps, invHead, tiledOutput)) {
                fastllm_strata_gdn::step_norm_kernel<2, false, fastllm_strata_gdn::RequestsT<__nv_bfloat16>><<<
                    dim3(valueHeads, count), dim3(128, 2), 0, cudaStreamPerThread>>>(
                    tile, (const float*)aLog.cudaData, (const float*)dtBias.cudaData, (const float*)normWeight.cudaData,
                    keyHeads, valueHeads, recurrentEps, normEps, invHead, tiledOutput);
            }
        }
        fastllm::AssertInFastLLM(cudaGetLastError() == cudaSuccess,
                               "Qwen4 fused BF16 GDN decode launch failed.");
        DeviceSync();
        return true;
    }
    GdnDecodeCase operation{{}, (const float*)aLog.cudaData,
        (const float*)dtBias.cudaData, (const float*)normWeight.cudaData,
        keyHeads, valueHeads, recurrentEps, normEps, tiledOutput};
    for (int i=0; i<qkv.dims[0]; ++i) {
        float *current=(float*)state.cudaData+size_t(i)*valueHeads*128*128;
        operation.requests.push_back({(const float*)qkv.cudaData+size_t(i)*(2*keyHeads+valueHeads)*128,
            (const half*)alpha.cudaData+size_t(i)*valueHeads,
            (const half*)beta.cudaData+size_t(i)*valueHeads,
            (const half*)gate.cudaData+size_t(i)*valueHeads*128,
            current,current,(half*)output.cudaData+size_t(i)*valueHeads*128});
    }
    SelectAndRunGdnDecode(operation);
    // A submitted state update must never be retried through the fallback.
    fastllm::AssertInFastLLM(cudaGetLastError() == cudaSuccess,
                           "Qwen4 fused GDN decode launch failed.");
    DeviceSync();
    return true;
}

bool FastllmCudaQwen4GatedDeltaRuleDecodeOutputBatch(
        const std::vector<FastllmCudaQwen4GdnDecodeRequest> &requests,
        const fastllm::Data &aLog, const fastllm::Data &dtBias,
        const fastllm::Data &normWeight, int keyHeads, int valueHeads,
        float recurrentEps, float normEps, bool tiledOutput) {
    using namespace fastllm;
    if (requests.empty()) return false;
    // Validate the entire batch before any recurrent state is updated.
    // Dense independent request states retain the original arithmetic and
    // are selected with blockIdx.y, so graph replay needs no pointer upload.
    std::vector<const Data *> reads{&aLog,&dtBias,&normWeight}, writes;
    auto dense = [](const Data &d) {
        if (d.dims.empty() || d.strides.size() != d.dims.size()) return false;
        uint64_t stride=1;
        for (int i=int(d.dims.size())-1;i>=0;--i) {
            if (d.dims[i]<=0 || (d.dims[i]>1 && uint64_t(d.strides[i])!=stride)) return false;
            stride*=d.dims[i];
        }
        return true;
    };
    for (const auto &r:requests) {
        if (!r.qkv || !r.alpha || !r.beta || !r.gate || !r.state || !r.output ||
            r.qkv->dims.empty() || r.qkv->dims[0]!=1 ||
            !Qwen4CanRunGdnDecodeOutput(*r.qkv,*r.alpha,*r.beta,aLog,dtBias,normWeight,
                *r.gate,*r.state,*r.output,keyHeads,valueHeads,recurrentEps,normEps,false)) return false;
        for (const Data *d:{r.qkv,r.alpha,r.beta,r.gate}) reads.push_back(d);
        writes.push_back(r.state); writes.push_back(r.output);
    }
    for (const Data *d:reads) if (!dense(*d)) return false;
    auto overlap=[](const Data &a,const Data &b) {
        uintptr_t x=reinterpret_cast<uintptr_t>(a.cudaData),y=reinterpret_cast<uintptr_t>(b.cudaData);
        return x<y+b.GetBytes() && y<x+a.GetBytes();
    };
    for (size_t i=0;i<writes.size();++i) {
        if (!dense(*writes[i])) return false;
        for (const Data *d:reads) if (overlap(*writes[i],*d)) return false;
        for (size_t j=0;j<i;++j) if (overlap(*writes[i],*writes[j])) return false;
    }
    const DataType actType = requests.front().alpha->dataType;
    for (const auto &r : requests) {
        if (r.alpha->dataType != actType) return false;
    }
    if (actType == BFLOAT16) {
        const float invHead = 1.f / std::sqrt(128.f);
        constexpr int cap = fastllm_strata_gdn::RequestsT<__nv_bfloat16>::CAPACITY;
        for (size_t first = 0; first < requests.size(); first += cap) {
            const int count = int(std::min<size_t>(cap, requests.size() - first));
            fastllm_strata_gdn::RequestsT<__nv_bfloat16> tile{};
            for (int i = 0; i < count; ++i) {
                const auto &r = requests[first + i];
                tile.items[i] = {(const float*)r.qkv->cudaData,
                    (const __nv_bfloat16*)r.alpha->cudaData, (const __nv_bfloat16*)r.beta->cudaData,
                    (const __nv_bfloat16*)r.gate->cudaData, (const float*)r.state->cudaData,
                    (float*)r.state->cudaData, (__nv_bfloat16*)r.output->cudaData};
            }
            if (!TryTiledGdn(tile, count, (const float*)aLog.cudaData, (const float*)dtBias.cudaData,
                    (const float*)normWeight.cudaData, keyHeads, valueHeads, recurrentEps, normEps, invHead, tiledOutput)) {
                fastllm_strata_gdn::step_norm_kernel<2, false, fastllm_strata_gdn::RequestsT<__nv_bfloat16>><<<
                    dim3(valueHeads, count), dim3(128, 2), 0, cudaStreamPerThread>>>(
                    tile, (const float*)aLog.cudaData, (const float*)dtBias.cudaData, (const float*)normWeight.cudaData,
                    keyHeads, valueHeads, recurrentEps, normEps, invHead, tiledOutput);
            }
        }
        fastllm::AssertInFastLLM(cudaGetLastError() == cudaSuccess,
                               "Qwen4 fused BF16 GDN decode batch launch failed.");
        DeviceSync();
        return true;
    }
    GdnDecodeCase operation{{}, (const float*)aLog.cudaData,
        (const float*)dtBias.cudaData, (const float*)normWeight.cudaData,
        keyHeads, valueHeads, recurrentEps, normEps, tiledOutput};
    for (const auto &r:requests) {
        operation.requests.push_back({(const float*)r.qkv->cudaData,
            (const half*)r.alpha->cudaData,(const half*)r.beta->cudaData,
            (const half*)r.gate->cudaData,(const float*)r.state->cudaData,
            (float*)r.state->cudaData,(half*)r.output->cudaData});
    }
    SelectAndRunGdnDecode(operation);
    DeviceSync();
    return true;
}

bool FastllmCudaQwen4TryGdnChunkOutput(const fastllm::Data &core, const fastllm::Data &gate,
        const fastllm::Data &weight, fastllm::Data &output, float eps) {
    using namespace fastllm;
    const int device = FastllmCudaGetDevice();
    if (core.dims.size() != 4 || gate.dims.size() != 4 || core.dataType != FLOAT16 ||
        gate.dataType != FLOAT16 || weight.dataType != FLOAT32 || core.dims[3] != 128 ||
        gate.dims[3] != 128 || weight.Count(0) != 128 || gate.dims[0] != core.dims[0] ||
        gate.dims[1] > core.dims[2] || gate.dims[2] != core.dims[1] ||
        !Qwen4DenseCudaTensor(core, device) || !Qwen4DenseCudaTensor(gate, device) ||
        !Qwen4DenseCudaTensor(weight, device) || !(eps > 0.f)) return false;
    const uint64_t rows = gate.Count(0) / 128;
    if (rows > INT_MAX) return false;
    output.dataType = FLOAT16;
    output.UpdateUnitSize();
    output.ToDevice(CUDA, {device}, false);
    output.Resize(gate.dims);
    output.Allocate(false);
    Qwen4GdnChunkOutputGate<<<(rows + 3) / 4, 128, 0, cudaStreamPerThread>>>(
        (const half *)core.cudaData, (const half *)gate.cudaData, (const float *)weight.cudaData,
        (half *)output.cudaData, gate.dims[1], core.dims[2], gate.dims[2], rows, eps);
    return cudaGetLastError() == cudaSuccess;
}

bool FastllmCudaQwen4GdnOutputGateExact(
        const fastllm::Data &input,
        const fastllm::Data &normWeight,
        const fastllm::Data &gate,
        fastllm::Data &output, float eps,
        bool tiledOutput, int keyHeads, int valueHeads) {
    constexpr int CHANNELS = 128;
    if (input.dataDevice != fastllm::DataDevice::CUDA ||
        normWeight.dataDevice != fastllm::DataDevice::CUDA ||
        gate.dataDevice != fastllm::DataDevice::CUDA ||
        output.dataDevice != fastllm::DataDevice::CUDA ||
        input.dataType != fastllm::DataType::FLOAT32 ||
        normWeight.dataType != fastllm::DataType::FLOAT32 ||
        (gate.dataType != fastllm::DataType::FLOAT16 && gate.dataType != fastllm::DataType::BFLOAT16) ||
        output.dataType != gate.dataType ||
        input.cudaData == nullptr || normWeight.cudaData == nullptr ||
        gate.cudaData == nullptr || output.cudaData == nullptr ||
        input.multiDeviceData || normWeight.multiDeviceData ||
        gate.multiDeviceData || output.multiDeviceData ||
        input.dims.empty() || input.dims.back() != CHANNELS ||
        input.dims != gate.dims || input.dims != output.dims ||
        normWeight.Count(0) != CHANNELS || !(eps > 0.0f)) {
        return false;
    }
    const uint64_t count = input.Count(0);
    if (count == 0 || count % CHANNELS != 0 ||
        count / CHANNELS > (uint64_t)std::numeric_limits<int>::max()) {
        return false;
    }
    const int device = input.dataDeviceIds.empty()
        ? FastllmCudaGetDevice() : input.dataDeviceIds[0];
    const auto onDevice = [&](const fastllm::Data &data) {
        return data.dataDeviceIds.empty() ||
               data.dataDeviceIds[0] == device;
    };
    if (!onDevice(normWeight) || !onDevice(gate) || !onDevice(output)) {
        return false;
    }

    const int totalRows = (int)(count / CHANNELS);
    const bool validTiled = tiledOutput && keyHeads > 0 && valueHeads > 0 &&
        (valueHeads % keyHeads) == 0 && (totalRows % valueHeads) == 0;
    if (tiledOutput && !validTiled) return false;
    const bool aligned4W =
        ((uintptr_t(input.cudaData) | uintptr_t(normWeight.cudaData)) & 15u) == 0u &&
        ((uintptr_t(gate.cudaData) | uintptr_t(output.cudaData)) & 7u) == 0u;
    if (validTiled && !aligned4W) return false;
    if (gate.dataType == fastllm::DataType::BFLOAT16) {
        if (!aligned4W) return false;
        if (validTiled) {
            Qwen4GdnOutputGateExact4WKernel<true, false, __nv_bfloat16><<<
                (totalRows + 3) / 4, 128, 0, cudaStreamPerThread>>>(
                (const float*)input.cudaData, (const float*)normWeight.cudaData,
                (const __nv_bfloat16*)gate.cudaData, (__nv_bfloat16*)output.cudaData,
                totalRows, eps, keyHeads, valueHeads);
        } else {
            Qwen4GdnOutputGateExact4WKernel<false, false, __nv_bfloat16><<<
                (totalRows + 3) / 4, 128, 0, cudaStreamPerThread>>>(
                (const float*)input.cudaData, (const float*)normWeight.cudaData,
                (const __nv_bfloat16*)gate.cudaData, (__nv_bfloat16*)output.cudaData,
                totalRows, eps, keyHeads, valueHeads);
        }
        DeviceSync();
        return cudaGetLastError() == cudaSuccess;
    }

    bool launchedPdl = false;
#if !defined(USE_ROCM) && CUDART_VERSION >= 12000
    if (FastllmCudaRuntimeArch() >= 90) {
        cudaLaunchAttribute attr{};
        attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr.val.programmaticStreamSerializationAllowed = 1;
        cudaLaunchConfig_t cfg{};
        cfg.dynamicSmemBytes = 0;
        cfg.stream = cudaStreamPerThread;
        cfg.attrs = &attr;
        cfg.numAttrs = 1;
        if (aligned4W) {
            cfg.gridDim = dim3((totalRows + 3) / 4);
            cfg.blockDim = dim3(128);
            if (validTiled) {
                launchedPdl = (cudaLaunchKernelEx(&cfg, Qwen4GdnOutputGateExact4WKernel<true, true>,
                    (const float*)input.cudaData, (const float*)normWeight.cudaData,
                    (const half*)gate.cudaData, (half*)output.cudaData,
                    totalRows, eps, keyHeads, valueHeads) == cudaSuccess);
            } else {
                launchedPdl = (cudaLaunchKernelEx(&cfg, Qwen4GdnOutputGateExact4WKernel<false, true>,
                    (const float*)input.cudaData, (const float*)normWeight.cudaData,
                    (const half*)gate.cudaData, (half*)output.cudaData,
                    totalRows, eps, keyHeads, valueHeads) == cudaSuccess);
            }
        } else {
            cfg.gridDim = dim3(totalRows);
            cfg.blockDim = dim3(32);
            launchedPdl = (cudaLaunchKernelEx(&cfg, Qwen4GdnOutputGateExactKernel<true>,
                (const float*)input.cudaData, (const float*)normWeight.cudaData,
                (const half*)gate.cudaData, (half*)output.cudaData, eps) == cudaSuccess);
        }
    }
#endif
    if (!launchedPdl) {
        if (aligned4W) {
            if (validTiled) {
                Qwen4GdnOutputGateExact4WKernel<true, false><<<
                    (totalRows + 3) / 4, 128, 0, cudaStreamPerThread>>>(
                    (const float*)input.cudaData, (const float*)normWeight.cudaData,
                    (const half*)gate.cudaData, (half*)output.cudaData,
                    totalRows, eps, keyHeads, valueHeads);
            } else {
                Qwen4GdnOutputGateExact4WKernel<false, false><<<
                    (totalRows + 3) / 4, 128, 0, cudaStreamPerThread>>>(
                    (const float*)input.cudaData, (const float*)normWeight.cudaData,
                    (const half*)gate.cudaData, (half*)output.cudaData,
                    totalRows, eps, keyHeads, valueHeads);
            }
        } else {
            Qwen4GdnOutputGateExactKernel<false><<<
                totalRows, 32, 0, cudaStreamPerThread>>>(
                (const float*)input.cudaData, (const float*)normWeight.cudaData,
                (const half*)gate.cudaData, (half*)output.cudaData, eps);
        }
    }
    DeviceSync();
    return cudaGetLastError() == cudaSuccess;
}

namespace {
struct Qwen4LinearCommitBatch {
    // A launch-argument tile, not a limit on layer or request count.
    static constexpr int CAPACITY = 32;
    FastllmCudaQwen4LinearUpdate layers[CAPACITY];
};
__global__ void Qwen4CommitLinearUpdatesKernel(Qwen4LinearCommitBatch batch, int committed, int mode) {
    const auto &p = batch.layers[blockIdx.y];
    const uint64_t begin = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = uint64_t(gridDim.x) * blockDim.x;
    if (mode != 1) {
        if (p.batch == 1 && p.heads == int(gridDim.x) && committed > 0 && committed <= 8) {
            const int valueHead = blockIdx.x;
            __shared__ float shU[8][260];
            for (int token = 0; token < committed; ++token) {
                const float *u = p.updates + (uint64_t(token) * p.heads + valueHead) * 257;
                for (int t = threadIdx.x; t < 257; t += blockDim.x) {
                    shU[token][t] = u[t];
                }
            }
            __syncthreads();
            const uint64_t headBase = uint64_t(valueHead) * (128 * 32);
            const float4 * __restrict__ src = reinterpret_cast<const float4 *>(p.recurrentCheckpoint) + headBase;
            float4 * __restrict__ dst = reinterpret_cast<float4 *>(p.recurrentState) + headBase;
            const int valVec = threadIdx.x & 31;
            const int keyStart = threadIdx.x >> 5;
            const int valOff = 128 + valVec * 4;
#pragma unroll 4
            for (int key = keyStart; key < 128; key += 8) {
                const int idx = key * 32 + valVec;
                float4 state;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
                asm("ld.global.cs.v4.f32 {%0,%1,%2,%3}, [%4];"
                    : "=f"(state.x), "=f"(state.y), "=f"(state.z), "=f"(state.w) : "l"(src + idx));
#else
                state = src[idx];
#endif
                for (int token = 0; token < committed; ++token) {
                    const float k = shU[token][key];
                    const float decay = shU[token][256];
                    const float4 uv = *reinterpret_cast<const float4 *>(&shU[token][valOff]);
                    // Preserve the verifier's rounded decay then rank-one update.
                    state.x = __fmul_rn(state.x, decay); state.x = fmaf(k, uv.x, state.x);
                    state.y = __fmul_rn(state.y, decay); state.y = fmaf(k, uv.y, state.y);
                    state.z = __fmul_rn(state.z, decay); state.z = fmaf(k, uv.z, state.z);
                    state.w = __fmul_rn(state.w, decay); state.w = fmaf(k, uv.w, state.w);
                }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
                asm volatile("st.global.cs.v4.f32 [%0], {%1,%2,%3,%4};"
                             :: "l"(dst + idx), "f"(state.x), "f"(state.y), "f"(state.z), "f"(state.w) : "memory");
#else
                dst[idx] = state;
#endif
            }
        } else {
            const uint64_t vectors = uint64_t(p.batch) * p.heads * 128 * 32;
            for (uint64_t i = begin; i < vectors; i += stride) {
                const int head = i / (128 * 32);
                const int request = head / p.heads, valueHead = head % p.heads;
                const int key = (i / 32) % 128, value = (i % 32) * 4;
                float4 state = reinterpret_cast<const float4 *>(p.recurrentCheckpoint)[i];
                for (int token = 0; token < committed; ++token) {
                    const float *u = p.updates + ((uint64_t(request) * p.rows + token) * p.heads + valueHead) * 257;
                    const float k = u[key], decay = u[256];
                    // Preserve rounded decay then rank-one update.
                    state.x = __fmul_rn(state.x, decay); state.x = fmaf(k, u[128 + value], state.x);
                    state.y = __fmul_rn(state.y, decay); state.y = fmaf(k, u[129 + value], state.y);
                    state.z = __fmul_rn(state.z, decay); state.z = fmaf(k, u[130 + value], state.z);
                    state.w = __fmul_rn(state.w, decay); state.w = fmaf(k, u[131 + value], state.w);
                }
                reinterpret_cast<float4 *>(p.recurrentState)[i] = state;
            }
        }
    }
    if (mode != 2) {
        const uint64_t conv = uint64_t(p.batch) * p.channels * p.kernel;
        for (uint64_t i = begin; i < conv; i += stride) {
            const int tap = i % p.kernel, channel = (i / p.kernel) % p.channels;
            const int request = i / (uint64_t(p.kernel) * p.channels);
            const int token = committed + tap - p.kernel;
            float value;
            if (token < 0) value = p.convCheckpoint[i + committed];
            else {
                const uint64_t source = (uint64_t(request) * p.rows + token) * p.channels + channel;
                if (p.inputType == int(fastllm::FLOAT32)) value = static_cast<const float *>(p.input)[source];
                else if (p.inputType == int(fastllm::FLOAT16)) value = Qwen4CudaToFloat(static_cast<const half *>(p.input)[source]);
                else value = Qwen4CudaToFloat(static_cast<const __nv_bfloat16 *>(p.input)[source]);
            }
            p.convState[i] = value;
        }
    }
}
}

bool FastllmCudaQwen4GatedDeltaRuleCaptureUpdates(
        const fastllm::Data &qkv, const fastllm::Data &alpha, const fastllm::Data &beta,
        const fastllm::Data &aLog, const fastllm::Data &dtBias, fastllm::Data &state,
        fastllm::Data &nextState, fastllm::Data &output, fastllm::Data &updates,
        int keyHeads, int valueHeads, float recurrentEps) {
    using namespace fastllm;
    if (!Qwen4CanRunGatedDeltaRule(qkv, alpha, beta, aLog, dtBias, state, output,
            keyHeads, valueHeads, 128, 128, FLOAT32) || !(recurrentEps > 0)) return false;
    const int device = FastllmCudaGetDevice(), rows = qkv.dims[1], batch = qkv.dims[0];
    for (const Data *d : {&qkv, &alpha, &beta, &aLog, &dtBias,
                         static_cast<const Data *>(&state), static_cast<const Data *>(&nextState),
                         static_cast<const Data *>(&output), static_cast<const Data *>(&updates)})
        if (!Qwen4DenseCudaTensor(*d, device)) return false;
    if (nextState.dataType != FLOAT32 || nextState.dims != state.dims ||
        nextState.cudaData == state.cudaData || updates.dataType != FLOAT32 ||
        updates.dims != std::vector<int>({batch, rows, valueHeads, 257}) ||
        output.dims != std::vector<int>({batch, rows, valueHeads * 128})) return false;
    const float inverseHead = 1.0f / std::sqrt(128.0f);
    auto launch = [&](auto *typedAlpha) {
        using T = std::remove_cv_t<std::remove_pointer_t<decltype(typedAlpha)>>;
        if (FastllmCudaRuntimeArch() >= 80) {
            bool pdlOk = false;
#if !defined(USE_ROCM) && CUDART_VERSION >= 12000
            if (FastllmCudaRuntimeArch() >= 90) {
                cudaLaunchAttribute attr{};
                attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
                attr.val.programmaticStreamSerializationAllowed = 1;
                cudaLaunchConfig_t cfg{};
                cfg.gridDim = dim3(batch * valueHeads * 8);
                cfg.blockDim = dim3(16, 8);
                cfg.dynamicSmemBytes = 0;
                cfg.stream = cudaStreamPerThread;
                cfg.attrs = &attr;
                cfg.numAttrs = 1;
                pdlOk = (cudaLaunchKernelEx(&cfg, Qwen4GatedDeltaRuleSequenceRegKernel<T, true, true, 16, 8, true>,
                    static_cast<const float *>(qkv.cudaData), typedAlpha,
                    static_cast<const T *>(beta.cudaData), static_cast<const float *>(aLog.cudaData),
                    static_cast<const float *>(dtBias.cudaData), static_cast<float *>(state.cudaData),
                    static_cast<float *>(nextState.cudaData), static_cast<float *>(output.cudaData),
                    keyHeads, valueHeads, rows, recurrentEps, inverseHead, false, static_cast<float *>(updates.cudaData)) == cudaSuccess);
            }
#endif
            if (!pdlOk) {
                Qwen4GatedDeltaRuleSequenceRegKernel<T, true, true, 16, 8, false><<<
                    batch * valueHeads * 8, dim3(16, 8), 0, cudaStreamPerThread>>>(
                    static_cast<const float *>(qkv.cudaData), typedAlpha,
                    static_cast<const T *>(beta.cudaData), static_cast<const float *>(aLog.cudaData),
                    static_cast<const float *>(dtBias.cudaData), static_cast<float *>(state.cudaData),
                    static_cast<float *>(nextState.cudaData), static_cast<float *>(output.cudaData),
                    keyHeads, valueHeads, rows, recurrentEps, inverseHead, false, static_cast<float *>(updates.cudaData));
            }
        } else {
            Qwen4GatedDeltaRuleSequenceValueTileKernel<T, true, false, true><<<
                batch * valueHeads * 4, 32, 0, cudaStreamPerThread>>>(
                static_cast<const float *>(qkv.cudaData), typedAlpha,
                static_cast<const T *>(beta.cudaData), static_cast<const float *>(aLog.cudaData),
                static_cast<const float *>(dtBias.cudaData), static_cast<float *>(state.cudaData),
                static_cast<float *>(nextState.cudaData), static_cast<float *>(output.cudaData),
                keyHeads, valueHeads, rows, recurrentEps, inverseHead, false, {}, static_cast<float *>(updates.cudaData));
        }
    };
    if (alpha.dataType == FLOAT32) launch(static_cast<const float *>(alpha.cudaData));
    else if (alpha.dataType == FLOAT16) launch(static_cast<const half *>(alpha.cudaData));
    else launch(static_cast<const __nv_bfloat16 *>(alpha.cudaData));
    AssertInFastLLM(cudaGetLastError() == cudaSuccess, "Qwen4 recurrent update capture failed.");
    DeviceSync();
    return true;
}

bool FastllmCudaQwen4BatchGdnConv1DSequence(
        const fastllm::Data &qkv, const fastllm::Data &weight,
        const std::vector<FastllmCudaQwen4BatchGdnConvItem> &items,
        fastllm::Data &output, int kernel) {
    using namespace fastllm;
    const int count = int(items.size());
    if (count <= 0 || count > kQwen4BatchGdnMaxReqs || kernel != 4) return false;
    const int device = FastllmCudaGetDevice();
    if (!Qwen4DenseCudaTensor(qkv, device) || !Qwen4DenseCudaTensor(weight, device) ||
        !Qwen4DenseCudaTensor(output, device)) return false;
    if (qkv.dataType != FLOAT16 || weight.dataType != FLOAT32 || output.dataType != FLOAT32 ||
        qkv.dims.size() != 3 || qkv.dims[0] != 1 || output.dims != qkv.dims) return false;
    const int totalRows = qkv.dims[1];
    const int channels = qkv.dims[2];
    if (channels <= 0 || weight.Count(0) != uint64_t(channels) * 4) return false;

    Qwen4BatchConv1DSpec spec{};
    spec.count = count;
    int maxSeq = 0;
    for (int i = 0; i < count; ++i) {
        const auto &it = items[i];
        if (!it.convState || !Qwen4DenseCudaTensor(*it.convState, device) ||
            it.convState->dataType != FLOAT32 || it.convState->Count(0) != uint64_t(channels) * 4 ||
            it.seqLen <= 0 || it.startRow < 0 || it.startRow + it.seqLen > totalRows) return false;
        spec.states[i] = static_cast<float *>(it.convState->cudaData);
        if (it.convCapture) {
            if (!Qwen4DenseCudaTensor(*it.convCapture, device) || it.convCapture->dataType != FLOAT16 ||
                it.convCapture->dims != std::vector<int>({1, it.seqLen, channels})) return false;
            spec.captureOut[i] = static_cast<half *>(it.convCapture->cudaData);
        } else {
            spec.captureOut[i] = nullptr;
        }
        spec.startRow[i] = it.startRow;
        spec.seqLen[i] = it.seqLen;
        if (it.seqLen > maxSeq) maxSeq = it.seqLen;
    }
    if (maxSeq <= 8 && count <= 65535 && ((uintptr_t(weight.cudaData) & 15) == 0)) {
        bool allAligned = true;
        for (int i = 0; i < count; ++i) {
            if ((uintptr_t(spec.states[i]) & 15) != 0) { allAligned = false; break; }
        }
        if (allAligned) {
            const dim3 grid1((channels + 63) / 64, count);
            bool launchedPdl1 = false;
#if !defined(USE_ROCM) && CUDART_VERSION >= 12000
            if (FastllmCudaRuntimeArch() >= 90) {
                cudaLaunchAttribute attr{};
                attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
                attr.val.programmaticStreamSerializationAllowed = 1;
                cudaLaunchConfig_t cfg{};
                cfg.gridDim = grid1;
                cfg.blockDim = dim3(64);
                cfg.dynamicSmemBytes = 0;
                cfg.stream = cudaStreamPerThread;
                cfg.attrs = &attr;
                cfg.numAttrs = 1;
                launchedPdl1 = (cudaLaunchKernelEx(&cfg, CausalDepthwiseConv1DPrefillBatchSingleTileKernel<true, Qwen4BatchConv1DSpecVal>,
                    static_cast<const half *>(qkv.cudaData), static_cast<const float *>(weight.cudaData),
                    Qwen4BatchConv1DSpecVal{spec}, static_cast<float *>(output.cudaData), channels) == cudaSuccess);
            }
#endif
            if (!launchedPdl1) {
                CausalDepthwiseConv1DPrefillBatchSingleTileKernel<false, Qwen4BatchConv1DSpecVal><<<grid1, 64, 0, cudaStreamPerThread>>>(
                    static_cast<const half *>(qkv.cudaData), static_cast<const float *>(weight.cudaData),
                    Qwen4BatchConv1DSpecVal{spec}, static_cast<float *>(output.cudaData), channels);
            }
            return cudaGetLastError() == cudaSuccess;
        }
    }
    const int tiles = (maxSeq + 3) / 4;
    if (uint64_t(count) * tiles > 65535) return false;
    const dim3 grid((channels + 31) / 32, count * tiles);
    bool launchedPdl = false;
#if !defined(USE_ROCM) && CUDART_VERSION >= 12000
    if (FastllmCudaRuntimeArch() >= 90) {
        cudaLaunchAttribute attr{};
        attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr.val.programmaticStreamSerializationAllowed = 1;
        cudaLaunchConfig_t cfg{};
        cfg.gridDim = grid;
        cfg.blockDim = dim3(32);
        cfg.dynamicSmemBytes = 0;
        cfg.stream = cudaStreamPerThread;
        cfg.attrs = &attr;
        cfg.numAttrs = 1;
        launchedPdl = (cudaLaunchKernelEx(&cfg, CausalDepthwiseConv1DPrefillBatchKernel<4, true, Qwen4BatchConv1DSpecVal>,
            static_cast<const half *>(qkv.cudaData), static_cast<const float *>(weight.cudaData),
            Qwen4BatchConv1DSpecVal{spec}, static_cast<float *>(output.cudaData), channels, tiles) == cudaSuccess);
    }
#endif
    if (!launchedPdl) {
        CausalDepthwiseConv1DPrefillBatchKernel<4, false, Qwen4BatchConv1DSpecVal><<<grid, 32, 0, cudaStreamPerThread>>>(
            static_cast<const half *>(qkv.cudaData), static_cast<const float *>(weight.cudaData),
            Qwen4BatchConv1DSpecVal{spec}, static_cast<float *>(output.cudaData), channels, tiles);
    }
    return cudaGetLastError() == cudaSuccess;
}

bool FastllmCudaQwen4BatchGdnCaptureUpdates(
        const fastllm::Data &qkv, const fastllm::Data &alpha, const fastllm::Data &beta,
        const fastllm::Data &aLog, const fastllm::Data &dtBias,
        const std::vector<FastllmCudaQwen4BatchGdnSeqItem> &items,
        fastllm::Data &output, int keyHeads, int valueHeads, float recurrentEps) {
    using namespace fastllm;
    const int count = int(items.size());
    if (count <= 0 || count > kQwen4BatchGdnMaxReqs || FastllmCudaRuntimeArch() < 80) return false;
    const int device = FastllmCudaGetDevice();
    for (const Data *d : {&qkv, &alpha, &beta, &aLog, &dtBias, static_cast<const Data *>(&output)})
        if (!Qwen4DenseCudaTensor(*d, device)) return false;
    if (keyHeads <= 0 || valueHeads <= 0 || (valueHeads % keyHeads) != 0 ||
        qkv.dataType != FLOAT32 || aLog.dataType != FLOAT32 || dtBias.dataType != FLOAT32 ||
        output.dataType != FLOAT32 || alpha.dataType != beta.dataType ||
        (alpha.dataType != FLOAT32 && alpha.dataType != FLOAT16 && alpha.dataType != BFLOAT16)) return false;
    if (qkv.dims.size() != 3 || qkv.dims[0] != 1 || alpha.dims.size() != 3 || alpha.dims[0] != 1 ||
        beta.dims != alpha.dims || output.dims.size() != 3 || output.dims[0] != 1) return false;
    const int totalRows = qkv.dims[1];
    if (qkv.dims[2] != (2 * keyHeads + valueHeads) * 128 ||
        alpha.dims[1] != totalRows || alpha.dims[2] != valueHeads ||
        output.dims[1] != totalRows || output.dims[2] != valueHeads * 128 ||
        aLog.Count(0) != uint64_t(valueHeads) || dtBias.Count(0) != uint64_t(valueHeads)) return false;

    Qwen4BatchGdnSeqSpec spec{};
    spec.count = count;
    for (int i = 0; i < count; ++i) {
        const auto &it = items[i];
        if (!it.state || !it.updates ||
            !Qwen4DenseCudaTensor(*it.state, device) ||
            !Qwen4DenseCudaTensor(*it.updates, device) ||
            it.state->dataType != FLOAT32 || it.updates->dataType != FLOAT32 ||
            it.state->dims != std::vector<int>({1, valueHeads, 128, 128}) ||
            it.updates->dims != std::vector<int>({1, it.seqLen, valueHeads, 257}) ||
            it.seqLen <= 0 || it.startRow < 0 || it.startRow + it.seqLen > totalRows) return false;
        float *nextPtr = nullptr;
        if (it.nextState) {
            if (!Qwen4DenseCudaTensor(*it.nextState, device) || it.nextState->dataType != FLOAT32 ||
                it.nextState->dims != std::vector<int>({1, valueHeads, 128, 128})) return false;
            nextPtr = static_cast<float *>(it.nextState->cudaData);
        }
        const float *pendPtr = nullptr;
        int pendCount = 0;
        if (it.pendingCommitted > 0) {
            if (!it.pendingUpdates || !Qwen4DenseCudaTensor(*it.pendingUpdates, device) ||
                it.pendingUpdates->dataType != FLOAT32 || it.pendingUpdates->dims.size() != 4 ||
                it.pendingUpdates->dims[0] != 1 || it.pendingUpdates->dims[1] < it.pendingCommitted ||
                it.pendingUpdates->dims[2] != valueHeads || it.pendingUpdates->dims[3] != 257 ||
                it.pendingUpdates->cudaData == it.updates->cudaData) return false;
            pendPtr = static_cast<const float *>(it.pendingUpdates->cudaData);
            pendCount = it.pendingCommitted;
        }
        spec.states[i] = static_cast<float *>(it.state->cudaData);
        spec.nextStates[i] = nextPtr;
        spec.updates[i] = static_cast<float *>(it.updates->cudaData);
        spec.pendingUpdates[i] = pendPtr;
        spec.pendingCommitted[i] = pendCount;
        if (it.alphaCapture) {
            if (!Qwen4DenseCudaTensor(*it.alphaCapture, device) ||
                it.alphaCapture->dataType != alpha.dataType ||
                it.alphaCapture->dims != std::vector<int>({1, it.seqLen, valueHeads})) return false;
            spec.alphaCap[i] = it.alphaCapture->cudaData;
        }
        if (it.betaCapture) {
            if (!Qwen4DenseCudaTensor(*it.betaCapture, device) ||
                it.betaCapture->dataType != beta.dataType ||
                it.betaCapture->dims != std::vector<int>({1, it.seqLen, valueHeads})) return false;
            spec.betaCap[i] = it.betaCapture->cudaData;
        }
        spec.startRow[i] = it.startRow;
        spec.seqLen[i] = it.seqLen;
    }

    const float inverseHead = 1.0f / std::sqrt(128.0f);
    auto launch = [&](auto *typedAlpha) {
        using T = std::remove_cv_t<std::remove_pointer_t<decltype(typedAlpha)>>;
        auto runV = [&](auto vtTag) {
            constexpr int VT = decltype(vtTag)::value;
            constexpr int KG = 128 / VT;
            const dim3 grid(valueHeads * (128 / VT), count);
            bool pdlOk = false;
#if !defined(USE_ROCM) && CUDART_VERSION >= 12000
            if (FastllmCudaRuntimeArch() >= 90) {
                cudaLaunchAttribute attr{};
                attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
                attr.val.programmaticStreamSerializationAllowed = 1;
                cudaLaunchConfig_t cfg{};
                cfg.gridDim = grid;
                cfg.blockDim = dim3(VT, KG);
                cfg.dynamicSmemBytes = 0;
                cfg.stream = cudaStreamPerThread;
                cfg.attrs = &attr;
                cfg.numAttrs = 1;
                pdlOk = (cudaLaunchKernelEx(&cfg, Qwen4GatedDeltaRuleSequenceRegBatchKernel<T, VT, KG, true, Qwen4BatchGdnSeqSpecVal>,
                    static_cast<const float *>(qkv.cudaData), typedAlpha,
                    static_cast<const T *>(beta.cudaData), static_cast<const float *>(aLog.cudaData),
                    static_cast<const float *>(dtBias.cudaData), Qwen4BatchGdnSeqSpecVal{spec}, static_cast<float *>(output.cudaData),
                    keyHeads, valueHeads, recurrentEps, inverseHead,
                    static_cast<const half *>(nullptr), static_cast<const float *>(nullptr),
                    static_cast<half *>(nullptr), 0.0f, false, static_cast<int *>(nullptr)) == cudaSuccess);
            }
#endif
            if (!pdlOk) {
                Qwen4GatedDeltaRuleSequenceRegBatchKernel<T, VT, KG, false, Qwen4BatchGdnSeqSpecVal><<<grid, dim3(VT, KG), 0, cudaStreamPerThread>>>(
                    static_cast<const float *>(qkv.cudaData), typedAlpha,
                    static_cast<const T *>(beta.cudaData), static_cast<const float *>(aLog.cudaData),
                    static_cast<const float *>(dtBias.cudaData), Qwen4BatchGdnSeqSpecVal{spec}, static_cast<float *>(output.cudaData),
                    keyHeads, valueHeads, recurrentEps, inverseHead);
            }
        };
        runV(std::integral_constant<int, 32>{});
    };
    if (alpha.dataType == FLOAT32) launch(static_cast<const float *>(alpha.cudaData));
    else if (alpha.dataType == FLOAT16) launch(static_cast<const half *>(alpha.cudaData));
    else launch(static_cast<const __nv_bfloat16 *>(alpha.cudaData));
    return cudaGetLastError() == cudaSuccess;
}

bool FastllmCudaQwen4PrepareLinearUpdates(
        const std::vector<FastllmCudaQwen4LinearCommitItem> &items, int committedInputs,
        std::vector<FastllmCudaQwen4LinearUpdate> &prepared) {
    using namespace fastllm;
    if (items.empty() || committedInputs <= 0) return false;
    const int device = FastllmCudaGetDevice();
    // Validate all sources before submitting any state mutation.
    for (const auto &p : items) {
        for (const Data *d : {p.convInput, p.convCheckpoint, p.recurrentCheckpoint, p.updates,
                static_cast<const Data *>(p.convState), static_cast<const Data *>(p.recurrentState)})
            if (!d || !Qwen4DenseCudaTensor(*d, device)) return false;
        const auto &s = *p.recurrentState, &c = *p.convState, &u = *p.updates, &input = *p.convInput;
        if (s.dataType != FLOAT32 || s.dims.size() != 4 || s.dims[2] != 128 || s.dims[3] != 128 ||
            p.recurrentCheckpoint->dataType != FLOAT32 || p.recurrentCheckpoint->dims != s.dims ||
            c.dataType != FLOAT32 || c.dims.size() != 3 || c.dims[0] != s.dims[0] ||
            p.convCheckpoint->dataType != FLOAT32 || p.convCheckpoint->dims != c.dims ||
            p.convCheckpoint->cudaData == c.cudaData || u.dataType != FLOAT32 ||
            u.dims.size() != 4 || u.dims[0] != s.dims[0] || u.dims[1] < committedInputs ||
            u.dims[2] != s.dims[1] || u.dims[3] != 257 ||
            !Qwen4CudaActivationType(input.dataType) ||
            input.dims != std::vector<int>({s.dims[0], u.dims[1], c.dims[1]}) ||
            ((uintptr_t(s.cudaData) | uintptr_t(p.recurrentCheckpoint->cudaData)) & 15)) return false;
    }
    prepared.clear(); prepared.reserve(items.size());
    for (const auto &p : items) {
        const auto &c = *p.convState, &s = *p.recurrentState;
        prepared.push_back({p.convInput->cudaData,
            static_cast<const float *>(p.convCheckpoint->cudaData),
            static_cast<const float *>(p.recurrentCheckpoint->cudaData),
            static_cast<const float *>(p.updates->cudaData), static_cast<float *>(c.cudaData),
            static_cast<float *>(s.cudaData), s.dims[0], s.dims[1], c.dims[1],
            p.updates->dims[1], c.dims[2], int(p.convInput->dataType)});
    }
    return true;
}

void FastllmCudaQwen4LaunchLinearUpdates(
        const std::vector<FastllmCudaQwen4LinearUpdate> &prepared, int committedInputs, void *stream, int mode) {
    int blocksX = (mode == 1) ? 4 : 32;
    if (mode != 1 && !prepared.empty() && prepared[0].batch == 1 &&
        prepared[0].heads > 0 && prepared[0].heads <= 32) {
        bool uniformHeads = true;
        for (size_t i = 1; i < prepared.size(); ++i) {
            if (prepared[i].batch != 1 || prepared[i].heads != prepared[0].heads) {
                uniformHeads = false;
                break;
            }
        }
        if (uniformHeads) blocksX = prepared[0].heads;
    }
    for (size_t begin = 0; begin < prepared.size(); begin += Qwen4LinearCommitBatch::CAPACITY) {
        Qwen4LinearCommitBatch batch{};
        const int count = int(std::min(size_t(Qwen4LinearCommitBatch::CAPACITY), prepared.size() - begin));
        std::copy_n(prepared.data() + begin, count, batch.layers);
        Qwen4CommitLinearUpdatesKernel<<<dim3(blocksX, count), 256, 0,
            stream ? static_cast<cudaStream_t>(stream) : cudaStreamPerThread>>>(batch, committedInputs, mode);
        fastllm::AssertInFastLLM(cudaGetLastError() == cudaSuccess, "Qwen4 recurrent update commit failed.");
    }
}

bool FastllmCudaQwen4CommitLinearUpdates(
        const std::vector<FastllmCudaQwen4LinearCommitItem> &items, int committedInputs) {
    std::vector<FastllmCudaQwen4LinearUpdate> prepared;
    if (!FastllmCudaQwen4PrepareLinearUpdates(items, committedInputs, prepared)) return false;
    FastllmCudaQwen4LaunchLinearUpdates(prepared, committedInputs, nullptr);
    return true;
}

bool FastllmCudaQwen4ReplayLinearAttentionBatch(
        const std::vector<FastllmCudaQwen4LinearReplayItem> &items,
        fastllm::Data &pointerWorkspace,
        std::vector<uint8_t> &pointerCache,
        int sequence, int convKernel, bool silu,
        int keyHeads, int valueHeads, int keyDim, int valueDim,
        float recurrentEps, bool batchRecurrent, bool synchronize) {
    if (items.empty() || sequence <= 0 || convKernel <= 0 ||
        keyHeads <= 0 || valueHeads <= 0 ||
        valueHeads % keyHeads != 0 ||
        keyDim != 128 || valueDim != 128) {
        return false;
    }
    const int qkvChannels =
        2 * keyHeads * keyDim + valueHeads * valueDim;
    const fastllm::Data *firstInput = items.front().convInput;
    if (firstInput == nullptr ||
        firstInput->dataDevice != fastllm::DataDevice::CUDA ||
        firstInput->cudaData == nullptr ||
        !Qwen4CudaActivationType(firstInput->dataType)) {
        return false;
    }
    const int device = firstInput->dataDeviceIds.empty()
        ? FastllmCudaGetDevice() : firstInput->dataDeviceIds[0];
    const fastllm::DataType inputType = firstInput->dataType;
    fastllm::DataType gateType = fastllm::DataType::FLOAT32;
    bool gateTypeReady = false;
    auto onDevice = [&](const fastllm::Data *data) {
        return data != nullptr &&
            data->dataDevice == fastllm::DataDevice::CUDA &&
            data->cudaData != nullptr &&
            (data->dataDeviceIds.empty() ||
             data->dataDeviceIds[0] == device);
    };

    const size_t pointerBytes =
        items.size() * sizeof(Qwen4LinearReplayPointers);
    bool pointerCacheMatches = pointerCache.size() == pointerBytes;
    auto makeReplayPointers = [](
            const FastllmCudaQwen4LinearReplayItem &item) {
        return Qwen4LinearReplayPointers {
            item.convInput->cudaData,
            (const float*)item.convWeight->cudaData,
            (const float*)item.convCheckpoint->cudaData,
            (float*)item.convState->cudaData,
            (float*)item.convolved->cudaData,
            item.alpha->cudaData,
            item.beta->cudaData,
            (const float*)item.aLog->cudaData,
            (const float*)item.dtBias->cudaData,
            (const float*)item.recurrentCheckpoint->cudaData,
            (float*)item.recurrentState->cudaData,
            (float*)item.coreOutput->cudaData
        };
    };
    auto hasExactDims3 = [](const fastllm::Data *data,
                            int dim0, int dim1, int dim2) {
        return data->dims.size() == 3 &&
            data->dims[0] == dim0 && data->dims[1] == dim1 &&
            data->dims[2] == dim2;
    };
    auto hasExactDims4 = [](const fastllm::Data *data,
                            int dim0, int dim1, int dim2, int dim3) {
        return data->dims.size() == 4 &&
            data->dims[0] == dim0 && data->dims[1] == dim1 &&
            data->dims[2] == dim2 && data->dims[3] == dim3;
    };
    size_t pointerOffset = 0;
    for (const auto &item : items) {
        if (!onDevice(item.convInput) || !onDevice(item.convWeight) ||
            !onDevice(item.convCheckpoint) ||
            !onDevice(item.convState) || !onDevice(item.convolved) ||
            !onDevice(item.alpha) || !onDevice(item.beta) ||
            !onDevice(item.aLog) || !onDevice(item.dtBias) ||
            !onDevice(item.recurrentCheckpoint) ||
            !onDevice(item.recurrentState) ||
            !onDevice(item.coreOutput) ||
            item.convInput->dataType != inputType ||
            item.convInput->dims.size() != 3 ||
            item.convInput->dims[0] != 1 ||
            item.convInput->dims[1] < sequence ||
            item.convInput->dims[2] != qkvChannels ||
            item.convWeight->dataType != fastllm::DataType::FLOAT32 ||
            item.convWeight->Count(0) !=
                (uint64_t)qkvChannels * convKernel ||
            item.convCheckpoint->dataType !=
                fastllm::DataType::FLOAT32 ||
            !hasExactDims3(
                item.convCheckpoint, 1, qkvChannels, convKernel) ||
            item.convState->dataType != fastllm::DataType::FLOAT32 ||
            !hasExactDims3(
                item.convState, 1, qkvChannels, convKernel) ||
            item.convolved->dataType != fastllm::DataType::FLOAT32 ||
            !hasExactDims3(
                item.convolved, 1, sequence, qkvChannels) ||
            !Qwen4CudaActivationType(item.alpha->dataType) ||
            item.beta->dataType != item.alpha->dataType ||
            item.alpha->Count(0) <
                (uint64_t)sequence * valueHeads ||
            item.beta->Count(0) <
                (uint64_t)sequence * valueHeads ||
            item.aLog->dataType != fastllm::DataType::FLOAT32 ||
            item.dtBias->dataType != fastllm::DataType::FLOAT32 ||
            item.aLog->Count(0) != (uint64_t)valueHeads ||
            item.dtBias->Count(0) != (uint64_t)valueHeads ||
            item.recurrentState->dataType !=
                fastllm::DataType::FLOAT32 ||
            item.recurrentCheckpoint->dataType !=
                fastllm::DataType::FLOAT32 ||
            !hasExactDims4(
                item.recurrentCheckpoint, 1, valueHeads,
                keyDim, valueDim) ||
            !hasExactDims4(
                item.recurrentState, 1, valueHeads,
                keyDim, valueDim) ||
            item.coreOutput->dataType !=
                fastllm::DataType::FLOAT32 ||
            !hasExactDims3(
                item.coreOutput, 1, sequence,
                valueHeads * valueDim)) {
            return false;
        }
        if (!gateTypeReady) {
            gateType = item.alpha->dataType;
            gateTypeReady = true;
        } else if (gateType != item.alpha->dataType) {
            return false;
        }
        if (pointerCacheMatches) {
            const Qwen4LinearReplayPointers current =
                makeReplayPointers(item);
            pointerCacheMatches = std::memcmp(
                pointerCache.data() + pointerOffset, &current,
                sizeof(current)) == 0;
        }
        pointerOffset += sizeof(Qwen4LinearReplayPointers);
    }

    FastllmCudaSetDevice(device);
    const bool workspaceCompatible =
        pointerWorkspace.dataType == fastllm::DataType::INT8 &&
        pointerWorkspace.dataDevice == fastllm::DataDevice::CUDA &&
        pointerWorkspace.cudaData != nullptr &&
        pointerWorkspace.Count(0) == pointerBytes &&
        !pointerWorkspace.dataDeviceIds.empty() &&
        pointerWorkspace.dataDeviceIds[0] == device;
    if (!workspaceCompatible) {
        pointerWorkspace.dataType = fastllm::DataType::INT8;
        pointerWorkspace.UpdateUnitSize();
        pointerWorkspace.Resize({(int)pointerBytes});
        pointerWorkspace.ToDevice(
            fastllm::DataDevice::CUDA, std::vector<int>({device}));
        pointerWorkspace.Allocate(false);
    }
    if (pointerWorkspace.cudaData == nullptr) {
        return false;
    }
    const bool pointersChanged =
        !workspaceCompatible || !pointerCacheMatches;
    if (pointersChanged) {
        pointerCache.resize(pointerBytes);
        for (size_t i = 0; i < items.size(); i++) {
            const Qwen4LinearReplayPointers current =
                makeReplayPointers(items[i]);
            std::memcpy(
                pointerCache.data() +
                    i * sizeof(Qwen4LinearReplayPointers),
                &current, sizeof(current));
        }
        if (cudaMemcpy(
                pointerWorkspace.cudaData, pointerCache.data(), pointerBytes,
                cudaMemcpyHostToDevice) != cudaSuccess) {
            pointerCache.clear();
            return false;
        }
    }
    const Qwen4LinearReplayPointers *devicePointers =
        (const Qwen4LinearReplayPointers*)pointerWorkspace.cudaData;
    constexpr int threads = 256;
    const int convVectors = qkvChannels * convKernel / 4;
    const int recurrentVectors = valueHeads * keyDim * valueDim / 4;
    bool restoreRecurrent = false;
    for (const auto &item : items) {
        restoreRecurrent = restoreRecurrent ||
            item.recurrentCheckpoint->cudaData !=
                item.recurrentState->cudaData;
    }
    const int vectorsPerLayer = convVectors +
        (restoreRecurrent ? recurrentVectors : 0);
    const uint64_t restoreVectors =
        (uint64_t)items.size() * vectorsPerLayer;
    const int restoreBlocks = std::min<uint64_t>(
        65535, (restoreVectors + threads - 1) / threads);
    Qwen4LinearReplayRestoreKernel<<<
        restoreBlocks, threads, 0, cudaStreamPerThread>>>(
        devicePointers, restoreVectors, vectorsPerLayer, convVectors);
    const uint64_t convCount =
        (uint64_t)items.size() * sequence * qkvChannels;
    const int convBlocks = std::min<uint64_t>(
        65535, (convCount + threads - 1) / threads);
    const int stateCount = (int)items.size() * qkvChannels;
    const int stateBlocks = (stateCount + threads - 1) / threads;
    if (inputType == fastllm::DataType::FLOAT32) {
        Qwen4LinearReplayConvOutputKernel<float><<<
            convBlocks, threads, 0, cudaStreamPerThread>>>(
            devicePointers, convCount, sequence, qkvChannels,
            convKernel, silu);
        Qwen4LinearReplayConvStateKernel<float><<<
            stateBlocks, threads, 0, cudaStreamPerThread>>>(
            devicePointers, stateCount, sequence, qkvChannels,
            convKernel);
    } else if (inputType == fastllm::DataType::FLOAT16) {
        Qwen4LinearReplayConvOutputKernel<half><<<
            convBlocks, threads, 0, cudaStreamPerThread>>>(
            devicePointers, convCount, sequence, qkvChannels,
            convKernel, silu);
        Qwen4LinearReplayConvStateKernel<half><<<
            stateBlocks, threads, 0, cudaStreamPerThread>>>(
            devicePointers, stateCount, sequence, qkvChannels,
            convKernel);
    } else {
        Qwen4LinearReplayConvOutputKernel<__nv_bfloat16><<<
            convBlocks, threads, 0, cudaStreamPerThread>>>(
            devicePointers, convCount, sequence, qkvChannels,
            convKernel, silu);
        Qwen4LinearReplayConvStateKernel<__nv_bfloat16><<<
            stateBlocks, threads, 0, cudaStreamPerThread>>>(
            devicePointers, stateCount, sequence, qkvChannels,
            convKernel);
    }

    if (!batchRecurrent) {
        // Preserve the sequence kernel's reduction order on pipeline stages.
        if (sequence > 1 && sequence <= 4 &&
            items.size() <= Qwen4LinearReplaySequenceBatch::MAX_LAYERS) {
            if (gateType == fastllm::DataType::FLOAT32) {
                Qwen4LaunchLinearReplaySequence<float>(items,
                    keyHeads, valueHeads, sequence, recurrentEps);
            } else if (gateType == fastllm::DataType::FLOAT16) {
                Qwen4LaunchLinearReplaySequence<half>(items,
                    keyHeads, valueHeads, sequence, recurrentEps);
            } else {
                Qwen4LaunchLinearReplaySequence<__nv_bfloat16>(items,
                    keyHeads, valueHeads, sequence, recurrentEps);
            }
        } else {
            // Keep the established per-layer recurrence arithmetic for placement
            // paths that previously replayed through GatedDeltaRuleSequence.
            // Batched restore/convolution still remove their copies and slicing.
            for (const auto &item : items) {
                fastllm::Data alpha, beta;
                alpha.FakeFrom(*item.alpha, 0);
                beta.FakeFrom(*item.beta, 0);
                alpha.Resize({1, sequence, valueHeads});
                beta.Resize({1, sequence, valueHeads});
                if (!FastllmCudaQwen4GatedDeltaRuleDecode(
                        *item.convolved, alpha, beta, *item.aLog, *item.dtBias,
                        *item.recurrentState, *item.coreOutput, keyHeads, valueHeads,
                        keyDim, valueDim, recurrentEps, nullptr)) return false;
            }
        }
        if (synchronize) ForceDeviceSync();
        return cudaGetLastError() == cudaSuccess;
    }
    const int recurrentBlocks = (int)items.size() * valueHeads;
    const float inverseHead = 1.0f / std::sqrt((float)keyDim);
    if (gateType == fastllm::DataType::FLOAT32) {
        Qwen4LinearReplayGatedDeltaStateKernel<float><<<
            recurrentBlocks, 128, 0, cudaStreamPerThread>>>(
            devicePointers, valueHeads, keyHeads, sequence,
            recurrentEps, inverseHead);
    } else if (gateType == fastllm::DataType::FLOAT16) {
        Qwen4LinearReplayGatedDeltaStateKernel<half><<<
            recurrentBlocks, 128, 0, cudaStreamPerThread>>>(
            devicePointers, valueHeads, keyHeads, sequence,
            recurrentEps, inverseHead);
    } else {
        Qwen4LinearReplayGatedDeltaStateKernel<__nv_bfloat16><<<
            recurrentBlocks, 128, 0, cudaStreamPerThread>>>(
            devicePointers, valueHeads, keyHeads, sequence,
            recurrentEps, inverseHead);
    }
    // The model executor may dispatch the following layer on another host
    // thread (and therefore another per-thread CUDA stream).  Complete this
    // rejected-prefix transition before publishing the restored caches.
    if (synchronize) ForceDeviceSync();
    return cudaGetLastError() == cudaSuccess;
}

bool FastllmCudaQwen4CausalPrefill(const fastllm::Data &query, const fastllm::Data &key,
        const fastllm::Data &value, const fastllm::Data &indices,
        fastllm::Data &output, int groups, float scale, int previousLength,
        int denseContextLimit) {
#if defined(USE_ROCM) || defined(CUDA_NO_TENSOR_CORE)
    return false;
#else
    using namespace fastllm;
    if (query.dataType != FLOAT16 || (key.dataType != FLOAT16 && !Qwen4IsQuantizedKV(key.dataType)) || value.dataType != key.dataType ||
        indices.dataType != INT32 || query.dims.size() != 3 || key.dims.size() != 3 ||
        value.dims != key.dims || indices.dims.size() != 2 || groups <= 0 ||
        query.dims[0] != key.dims[0] * groups || query.dims[2] != key.dims[2] ||
        query.dims[1] != indices.dims[0] || query.dims[2] <= 0 || query.dims[2] > 256 ||
        query.dims[2] % 16 || indices.dims[1] <= 0 || indices.dims[1] > 3072 ||
        query.dataDevice != CUDA || key.dataDevice != CUDA || value.dataDevice != CUDA ||
        indices.dataDevice != CUDA || !query.cudaData || !key.cudaData || !value.cudaData ||
        !indices.cudaData || previousLength < 0 || denseContextLimit <= previousLength ||
        denseContextLimit > 4096 || key.dims[1] != previousLength + query.dims[1] ||
        query.strides != std::vector<uint64_t>({uint64_t(query.dims[1]) * query.dims[2],
            uint64_t(query.dims[2]), 1}) ||
        indices.strides != std::vector<uint64_t>({uint64_t(indices.dims[1]), 1}) ||
        FastllmCudaGraphIsCapturingFast()) return false;
    const int prefix = denseContextLimit - previousLength, rows = query.dims[1];
    if (prefix < 32 || rows - prefix < 32) return false;
    const int heads = query.dims[0], dim = query.dims[2], width = indices.dims[1];
    const int device = FastllmCudaGetDevice();
    const auto stream = cudaStreamPerThread;
    auto allocate = [&](Data &data) {
        data.cudaWorkspace = query.cudaWorkspace;
        data.dataDevice = CUDA;
        data.dataDeviceIds = {device};
        data.Allocate(false);
    };
    output.dataType = FLOAT16;
    output.UpdateUnitSize();
    output.Resize(query.dims);
    output.dataDevice = CUDA;
    output.dataDeviceIds = {device};
    output.Allocate(false);
    for (int part = 0; part < 2; ++part) {
        const int start = part ? prefix : 0, n = part ? rows - prefix : prefix;
        Data q(FLOAT16, {heads, n, dim}), result(FLOAT16, {heads, n, dim});
        allocate(q); allocate(result);
        AssertInFastLLM(cudaMemcpy2DAsync(q.cudaData, size_t(n) * dim * 2,
            static_cast<const half *>(query.cudaData) + size_t(start) * dim,
            size_t(rows) * dim * 2, size_t(n) * dim * 2, heads,
            cudaMemcpyDeviceToDevice, stream) == cudaSuccess, "QSA query slice failed");
        Data selected(INT32, {n, width}, CUDA,
            static_cast<int32_t *>(indices.cudaData) + size_t(start) * width);
        selected.cudaDataBorrowed = true;
        selected.dataDeviceIds = {device};
        if (part == 0) {
            Data prefixIds(INT32, {1, denseContextLimit});
            allocate(prefixIds);
            Qwen4FillArangeKernel<<<(denseContextLimit + 255) / 256, 256, 0, stream>>>(
                static_cast<int32_t *>(prefixIds.cudaData), denseContextLimit);
            Data k(FLOAT16, {key.dims[0], denseContextLimit, dim}), v(FLOAT16, k.dims);
            Data mask(FLOAT16, {1, n, denseContextLimit});
            allocate(k); allocate(v); allocate(mask);
            // Gather logical KV rows: this also handles paged and host-tiered caches.
            if (!FastllmCudaQwen4GatherKV(key, value, prefixIds, k, v)) return false;
            AssertInFastLLM(FastllmCudaQwen4QSABuildMask(selected, q, mask, denseContextLimit),
                           "QSA prefix mask failed");
            if (!FastllmCudaHalfAttention(q, k, v, mask, result, groups, scale, 1)) return false;
        } else if (!FastllmCudaQwen4SparsePrefill(q, key, value, selected, result, groups, scale)) {
            return false;
        }
        AssertInFastLLM(cudaMemcpy2DAsync(static_cast<half *>(output.cudaData) + size_t(start) * dim,
            size_t(rows) * dim * 2, result.cudaData, size_t(n) * dim * 2,
            size_t(n) * dim * 2, heads, cudaMemcpyDeviceToDevice, stream) == cudaSuccess,
            "QSA output slice failed");

    }
    return true;
#endif
}

bool FastllmCudaQwen4GatedSparsePrefill(const fastllm::Data &query, const fastllm::Data &key,
        const fastllm::Data &value, const fastllm::Data &indices, const fastllm::Data &gate,
        fastllm::Data &output, float scale) {
#if defined(USE_ROCM) || defined(CUDA_NO_TENSOR_CORE)
    return false;
#else
    using namespace fastllm;
    using namespace qwen4_prefill;
    const int device = FastllmCudaGetDevice();
    const int arch = FastllmCudaRuntimeArch();
    const bool isBf16 = (query.dataType == BFLOAT16);
    const bool validTypes = isBf16
        ? (gate.dataType == BFLOAT16 && key.dataType == BFLOAT16 && value.dataType == BFLOAT16)
        : (query.dataType == FLOAT16 && gate.dataType == FLOAT16 &&
           (key.dataType == FLOAT16 || Qwen4IsQuantizedKV(key.dataType)) && value.dataType == key.dataType);
    if (arch < 80 || FastllmCudaGraphIsCapturingFast() ||
        query.dims.size() != 3 || key.dims.size() != 3 || value.dims != key.dims ||
        indices.dims.size() != 2 || !validTypes ||
        indices.dataType != INT32 ||
        !key.isPagedKVCache || !value.isPagedKVCache || key.kvMemCache || value.kvMemCache ||
        !key.pagedKVCacheData || !value.pagedKVCacheData || key.pageLen <= 0 || key.pageLen != value.pageLen ||
        !Qwen4AttentionCudaData(query, device) || !Qwen4AttentionCudaData(gate, device) ||
        !Qwen4AttentionCudaData(indices, device) || !Qwen4AttentionCudaData(key, device, false) ||
        !Qwen4AttentionCudaData(value, device, false)) return false;
    const int heads = query.dims[0], rows = query.dims[1], kvHeads = key.dims[0], width = indices.dims[1];
    if (kvHeads <= 0 || kvHeads > 65535) return false;
    const int groups = heads / kvHeads;
    if (query.dims[2] != Dim || key.dims[2] != Dim || rows < 16 || indices.dims[0] != rows ||
        width < 128 || width > 3072 || heads % kvHeads ||
        groups < 8 || groups > 16 || key.dims[1] <= 0 || heads > INT_MAX / Dim) return false;
    const bool packedQGate = (gate.dims == std::vector<int>({1, rows, heads * Dim * 2}));
    if (!packedQGate && gate.dims != std::vector<int>({1, rows, heads * Dim})) return false;
    const int gateHeadStride = packedQGate ? (Dim * 2) : Dim;
    const int gateHeadOffset = packedQGate ? Dim : 0;
    for (auto *pool : {key.pagedKVCacheData, value.pagedKVCacheData})
        if (pool->dataType != key.dataType || !pool->cudaData || (uintptr_t(pool->cudaData) & 15) ||
            pool->dims.size() != 4 || pool->dims[0] <= 0 || pool->dims[0] > INT_MAX / key.pageLen ||
            pool->dims[1] != key.pageLen || pool->dims[2] != kvHeads || pool->dims[3] != Dim) return false;
    if ((uintptr_t(query.cudaData) | uintptr_t(gate.cudaData)) & 15) return false;
    const bool packedKV = Qwen4IsQuantizedKV(key.dataType);
    const uint64_t keyStride = key.strides.empty() ? 0ULL : key.strides[0];
    const uint64_t valueStride = value.strides.empty() ? 0ULL : value.strides[0];
    const auto address = Qwen4GetCacheAddress(key, value);
    const void *keyData = Qwen4CachePayload(key);
    const void *valueData = Qwen4CachePayload(value);
    const float roundedScale = isBf16
        ? __bfloat162float(__float2bfloat16_rn(scale))
        : float(__float2half_rn(scale));

    static thread_local int lastUnionDev = -1;
    static thread_local bool unionReady = false;
    static thread_local int lastFallbackDev = -1, fallbackSmemLimit = 0;
    if (lastUnionDev != device) {
        cudaFuncAttributes attr{};
        unionReady = cudaFuncGetAttributes(&attr, UnionPage4Sm80<false, true>) == cudaSuccess && attr.ptxVersion >= 80;
        if (unionReady) {
            unionReady = cudaFuncSetAttribute(Qwen4SparsePage4PlanSm70, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536) == cudaSuccess;
            cudaFuncSetAttribute(Qwen4SparsePage4PlanSm70, cudaFuncAttributePreferredSharedMemoryCarveout, 100);


            cudaFuncSetAttribute(UnionPage4Sm80<false, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(UnionPage4Sm80<true, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(UnionPage4FullDSm80<false, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(UnionPage4FullDSm80<true, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(UnionPage4Sm80<false, true, __nv_bfloat16>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(UnionPage4FullDSm80<false, true, false, __nv_bfloat16>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaGetLastError();
        }
        lastUnionDev = device;
    }

    const int pitch = (width + 15) / 16 * 16;
    const size_t fallbackShared = size_t(groups) * pitch * sizeof(half) + size_t(pitch) * sizeof(int);
    if (lastFallbackDev != device) {
        cudaFuncAttributes attr{};
        int limit = 0;
        if (cudaFuncGetAttributes(&attr, PagedGated<false, true>) == cudaSuccess && attr.ptxVersion >= 80 &&
            cudaDeviceGetAttribute(&limit, cudaDevAttrMaxSharedMemoryPerBlockOptin, device) == cudaSuccess) {
            const int dynLimit = std::min(limit - int(attr.sharedSizeBytes) - 1024, 96 * 1024);
            cudaFuncSetAttribute(PagedGated<false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, dynLimit);
            cudaFuncSetAttribute(PagedGated<true, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, dynLimit);
            cudaFuncSetAttribute(PagedGated<false, true, false, __nv_bfloat16>, cudaFuncAttributeMaxDynamicSharedMemorySize, dynLimit);
            cudaGetLastError();
            fallbackSmemLimit = dynLimit;
        }
        lastFallbackDev = device;
    }
    if (fallbackShared > size_t(fallbackSmemLimit)) return false;

    output.dataType = query.dataType;
    output.UpdateUnitSize();
    output.Resize({1, rows, heads * Dim});
    output.dataDevice = CUDA;
    output.dataDeviceIds = {device};
    output.Allocate(false);
    if ((uintptr_t(output.cudaData) & 15) != 0) return false;

    const int numPages = (key.dims[1] + 3) / 4;
    if (unionReady && groups == 8 && rows >= 16 && numPages > 0 && ((keyStride | valueStride) & 255ULL) == 0ULL) {
        const int numGroups = (rows + 7) / 8;
        const int maxPlanPages = std::min(numPages, ((width + 3) / 4) * 8 + 16);
        const size_t pagesBytes = (size_t(numGroups) * maxPlanPages * sizeof(int32_t) + 255) & ~size_t(255);
        const size_t masksBytes = (size_t(numGroups) * maxPlanPages * sizeof(uint32_t) + 255) & ~size_t(255);
        const size_t countsBytes = (size_t(numGroups) * sizeof(int32_t) + 255) & ~size_t(255);
        const size_t ovGroupsBytes = (size_t(numGroups) * sizeof(int32_t) + 255) & ~size_t(255);
        const size_t ovCountBytes = 256;
        const size_t planNeed = pagesBytes + masksBytes + countsBytes + ovGroupsBytes + ovCountBytes;
        bool ownPlan = false;
        void *planScratch = Qwen4BorrowSparsePlan(value, planNeed, ownPlan);
        if (planScratch) {
            auto *base = static_cast<uint8_t *>(planScratch);
            auto *planPages = reinterpret_cast<int32_t *>(base);
            auto *planMasks = reinterpret_cast<uint32_t *>(base + pagesBytes);
            auto *planCounts = reinterpret_cast<int32_t *>(base + pagesBytes + masksBytes);
            auto *overflowGroups = reinterpret_cast<int32_t *>(base + pagesBytes + masksBytes + countsBytes);
            auto *overflowCount = reinterpret_cast<int32_t *>(base + pagesBytes + masksBytes + countsBytes + ovGroupsBytes);
            cudaMemsetAsync(overflowCount, 0, sizeof(int32_t), cudaStreamPerThread);
            const size_t planSmem = size_t(std::min(numPages, 16384)) * sizeof(uint32_t);
            Qwen4SparsePage4PlanSm70<<<numGroups, 256, planSmem, cudaStreamPerThread>>>(
                static_cast<const int32_t *>(indices.cudaData),
                planPages, planMasks, planCounts,
                rows, width, key.dims[1], numPages, maxPlanPages,
                overflowGroups, overflowCount);
            if (isBf16) {
                LaunchUnionPrefill<false, true, __nv_bfloat16>(
                    static_cast<const __nv_bfloat16 *>(query.cudaData), keyData, valueData,
                    static_cast<const int *>(indices.cudaData), static_cast<const __nv_bfloat16 *>(gate.cudaData),
                    static_cast<__nv_bfloat16 *>(output.cudaData),
                    planPages, planMasks, planCounts, rows, heads, kvHeads, groups, key.dims[1], width,
                    maxPlanPages, keyStride, valueStride, roundedScale, address, fallbackShared, gateHeadStride, gateHeadOffset,
                    overflowGroups, overflowCount);
            } else {
                auto launch = [&](auto fp8) {
                    LaunchUnionPrefill<decltype(fp8)::value, true, half>(
                        static_cast<const half *>(query.cudaData), keyData, valueData,
                        static_cast<const int *>(indices.cudaData), static_cast<const half *>(gate.cudaData), static_cast<half *>(output.cudaData),
                        planPages, planMasks, planCounts, rows, heads, kvHeads, groups, key.dims[1], width,
                        maxPlanPages, keyStride, valueStride, roundedScale, address, fallbackShared, gateHeadStride, gateHeadOffset,
                        overflowGroups, overflowCount);
                };
                if (packedKV) launch(std::true_type{});
                else launch(std::false_type{});
            }
            const auto err = cudaGetLastError();
            if (ownPlan) FastllmCudaSyncCurrentThreadStream();
            FastllmReleaseCudaTempBuffer(planScratch, ownPlan);
            AssertInFastLLM(err == cudaSuccess, std::string("QSA union gated prefill launch failed: ") + cudaGetErrorString(err));
            return true;
        }
    }

    if (isBf16) {
        PagedGated<false, true, false, __nv_bfloat16><<<dim3(rows, kvHeads), Warps * 32, fallbackShared, cudaStreamPerThread>>>(
            static_cast<const __nv_bfloat16 *>(query.cudaData), keyData, valueData,
            static_cast<const int *>(indices.cudaData), static_cast<const __nv_bfloat16 *>(gate.cudaData),
            static_cast<__nv_bfloat16 *>(output.cudaData), rows, heads, groups, key.dims[1], width,
            keyStride, valueStride, roundedScale, address, nullptr, gateHeadStride, gateHeadOffset);
    } else if (packedKV) {
        PagedGated<true, true><<<dim3(rows, kvHeads), Warps * 32, fallbackShared, cudaStreamPerThread>>>(
            static_cast<const half *>(query.cudaData), keyData, valueData,
            static_cast<const int *>(indices.cudaData), static_cast<const half *>(gate.cudaData),
            static_cast<half *>(output.cudaData), rows, heads, groups, key.dims[1], width,
            keyStride, valueStride, roundedScale, address, nullptr, gateHeadStride, gateHeadOffset);
    } else {
        PagedGated<false, true><<<dim3(rows, kvHeads), Warps * 32, fallbackShared, cudaStreamPerThread>>>(
            static_cast<const half *>(query.cudaData), keyData, valueData,
            static_cast<const int *>(indices.cudaData), static_cast<const half *>(gate.cudaData),
            static_cast<half *>(output.cudaData), rows, heads, groups, key.dims[1], width,
            keyStride, valueStride, roundedScale, address, nullptr, gateHeadStride, gateHeadOffset);
    }
    AssertInFastLLM(cudaGetLastError() == cudaSuccess, "QSA gated prefill launch failed.");
    return true;
#endif
}

namespace fastllm::qwen4 {
bool TryGatedSparsePrefillOutProj(const Data &query, const Data &key, const Data &value,
                                  const Data &indices, const Data &gate, Data &oProjWeight,
                                  Data &output, float scale) {
#if defined(USE_ROCM) || defined(CUDA_NO_TENSOR_CORE)
    (void)query; (void)key; (void)value; (void)indices; (void)gate; (void)oProjWeight; (void)output; (void)scale;
    return false;
#else
    using namespace qwen4_prefill;
    const int device = FastllmCudaGetDevice();
    const int arch = FastllmCudaRuntimeArch();
    if (arch < 89 || FastllmCudaGraphIsCapturingFast() ||
        query.dims.size() != 3 || key.dims.size() != 3 || value.dims != key.dims ||
        indices.dims.size() != 2 || query.dataType != FLOAT16 || gate.dataType != FLOAT16 ||
        (key.dataType != FLOAT16 && !Qwen4IsQuantizedKV(key.dataType)) || value.dataType != key.dataType ||
        indices.dataType != INT32 ||
        !key.isPagedKVCache || !value.isPagedKVCache || key.kvMemCache || value.kvMemCache ||
        !key.pagedKVCacheData || !value.pagedKVCacheData || key.pageLen <= 0 || key.pageLen != value.pageLen ||
        !Qwen4AttentionCudaData(query, device) || !Qwen4AttentionCudaData(gate, device) ||
        !Qwen4AttentionCudaData(indices, device) || !Qwen4AttentionCudaData(key, device, false) ||
        !Qwen4AttentionCudaData(value, device, false)) return false;
    const int heads = query.dims[0], rows = query.dims[1], kvHeads = key.dims[0], width = indices.dims[1];
    if (kvHeads <= 0 || kvHeads > 65535) return false;
    const int groups = heads / kvHeads;
    if (query.dims[2] != Dim || key.dims[2] != Dim || rows < 16 || indices.dims[0] != rows ||
        width < 128 || width > 3072 || heads % kvHeads ||
        groups != 8 || key.dims[1] <= 0 || heads > INT_MAX / Dim) return false;
    const int hidden = heads * Dim;
    if (oProjWeight.dataDevice != CUDA || oProjWeight.dataDeviceIds != query.dataDeviceIds ||
        oProjWeight.dims.size() != 2 || oProjWeight.dims[1] != hidden) return false;
    const int outFeatures = oProjWeight.dims[0];
    if (!FastllmCudaCutlassCanLinearFP8E4M3Block128(oProjWeight, FLOAT16, rows, hidden, outFeatures)) return false;

    const bool packedQGate = (gate.dims == std::vector<int>({1, rows, hidden * 2}));
    if (!packedQGate && gate.dims != std::vector<int>({1, rows, hidden})) return false;
    const int gateHeadStride = packedQGate ? (Dim * 2) : Dim;
    const int gateHeadOffset = packedQGate ? Dim : 0;
    for (auto *pool : {key.pagedKVCacheData, value.pagedKVCacheData})
        if (pool->dataType != key.dataType || !pool->cudaData || (uintptr_t(pool->cudaData) & 15) ||
            pool->dims.size() != 4 || pool->dims[0] <= 0 || pool->dims[0] > INT_MAX / key.pageLen ||
            pool->dims[1] != key.pageLen || pool->dims[2] != kvHeads || pool->dims[3] != Dim) return false;
    if ((uintptr_t(query.cudaData) | uintptr_t(gate.cudaData)) & 15) return false;

    const uint64_t keyStride = key.strides.empty() ? 0ULL : key.strides[0];
    const uint64_t valueStride = value.strides.empty() ? 0ULL : value.strides[0];
    if (((keyStride | valueStride) & 255ULL) != 0ULL) return false;
    const auto address = Qwen4GetCacheAddress(key, value);
    if (address.residentSlots) return false;

    const int numPages = (key.dims[1] + 3) / 4;
    if (numPages <= 0) return false;

    static thread_local int lastQuantDev = -1;
    static thread_local bool quantReady = false;
    static thread_local int quantFallbackLimit = 0;
    if (lastQuantDev != device) {
        cudaFuncAttributes uAttr{}, pAttr{};
        int limit = 0;
        quantReady = cudaFuncGetAttributes(&uAttr, UnionPage4FullDSm80<false, true, true>) == cudaSuccess &&
                     uAttr.ptxVersion >= 89 &&
                     cudaFuncGetAttributes(&pAttr, PagedGated<false, true, true>) == cudaSuccess &&
                     pAttr.ptxVersion >= 89 &&
                     cudaDeviceGetAttribute(&limit, cudaDevAttrMaxSharedMemoryPerBlockOptin, device) == cudaSuccess;
        if (quantReady) {
            quantReady = cudaFuncSetAttribute(Qwen4SparsePage4PlanSm70, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536) == cudaSuccess;
            cudaFuncSetAttribute(Qwen4SparsePage4PlanSm70, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(UnionPage4FullDSm80<false, true, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(UnionPage4FullDSm80<true, true, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            const int dynLimit = std::min(limit - int(pAttr.sharedSizeBytes) - 1024, 96 * 1024);
            cudaFuncSetAttribute(PagedGated<false, true, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, dynLimit);
            cudaFuncSetAttribute(PagedGated<true, true, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, dynLimit);
            cudaGetLastError();
            quantFallbackLimit = dynLimit;
        }
        lastQuantDev = device;
    }
    const int pitch = (width + 15) / 16 * 16;
    const size_t fallbackShared = size_t(groups) * pitch * sizeof(half) + size_t(pitch) * sizeof(int);
    if (!quantReady || fallbackShared > size_t(quantFallbackLimit)) return false;

    void *quantPtr = nullptr;
    float *scalesPtr = nullptr;
    if (!FastllmCudaCutlassAcquireFp8InputScratch(rows, hidden, &quantPtr, &scalesPtr)) return false;

    const int numGroups = (rows + 7) / 8;
    const int maxPlanPages = std::min(numPages, ((width + 3) / 4) * 8 + 16);
    const size_t pagesBytes = (size_t(numGroups) * maxPlanPages * sizeof(int32_t) + 255) & ~size_t(255);
    const size_t masksBytes = (size_t(numGroups) * maxPlanPages * sizeof(uint32_t) + 255) & ~size_t(255);
    const size_t countsBytes = (size_t(numGroups) * sizeof(int32_t) + 255) & ~size_t(255);
    const size_t ovGroupsBytes = (size_t(numGroups) * sizeof(int32_t) + 255) & ~size_t(255);
    const size_t ovCountBytes = 256;
    const size_t planNeed = pagesBytes + masksBytes + countsBytes + ovGroupsBytes + ovCountBytes;
    bool ownPlan = false;
    void *planScratch = Qwen4BorrowSparsePlan(value, planNeed, ownPlan);
    if (!planScratch) return false;

    output.dataType = FLOAT16;
    output.UpdateUnitSize();
    output.Resize({1, rows, outFeatures});
    output.dataDevice = CUDA;
    output.dataDeviceIds = {device};
    output.Allocate(false);
    if (!output.cudaData) {
        FastllmReleaseCudaTempBuffer(planScratch, ownPlan);
        return false;
    }

    const bool packedKV = Qwen4IsQuantizedKV(key.dataType);
    const void *keyData = Qwen4CachePayload(key);
    const void *valueData = Qwen4CachePayload(value);
    const float roundedScale = float(__float2half_rn(scale));
    auto *base = static_cast<uint8_t *>(planScratch);
    auto *planPages = reinterpret_cast<int32_t *>(base);
    auto *planMasks = reinterpret_cast<uint32_t *>(base + pagesBytes);
    auto *planCounts = reinterpret_cast<int32_t *>(base + pagesBytes + masksBytes);
    auto *overflowGroups = reinterpret_cast<int32_t *>(base + pagesBytes + masksBytes + countsBytes);
    auto *overflowCount = reinterpret_cast<int32_t *>(base + pagesBytes + masksBytes + countsBytes + ovGroupsBytes);
    cudaMemsetAsync(overflowCount, 0, sizeof(int32_t), cudaStreamPerThread);
    const size_t planSmem = size_t(std::min(numPages, 16384)) * sizeof(uint32_t);
    Qwen4SparsePage4PlanSm70<<<numGroups, 256, planSmem, cudaStreamPerThread>>>(
        static_cast<const int32_t *>(indices.cudaData),
        planPages, planMasks, planCounts,
        rows, width, key.dims[1], numPages, maxPlanPages,
        overflowGroups, overflowCount);
    auto launch = [&](auto fp8) {
        LaunchUnionPrefillQuantFp8<decltype(fp8)::value>(
            static_cast<const half *>(query.cudaData), keyData, valueData,
            static_cast<const int *>(indices.cudaData), static_cast<const half *>(gate.cudaData),
            static_cast<uint8_t *>(quantPtr), scalesPtr,
            planPages, planMasks, planCounts, rows, heads, kvHeads, groups, key.dims[1], width,
            maxPlanPages, keyStride, valueStride, roundedScale, address, fallbackShared,
            gateHeadStride, gateHeadOffset, overflowGroups, overflowCount);
    };
    if (packedKV) launch(std::true_type{});
    else launch(std::false_type{});
    const auto err = cudaGetLastError();
    if (ownPlan) FastllmCudaSyncCurrentThreadStream();
    FastllmReleaseCudaTempBuffer(planScratch, ownPlan);
    AssertInFastLLM(err == cudaSuccess, std::string("QSA union gated FP8-quant prefill launch failed: ") + cudaGetErrorString(err));

    return FastllmCudaCutlassLinearFP8E4M3Block128FromPreQuant(
        quantPtr, scalesPtr, oProjWeight, output, rows, hidden, outFeatures);
#endif
}

struct BatchZero64 {
    void *ptrs[64];
    size_t bytes[64];
    int count;
};

__global__ void Qwen4BatchZeroKernel(BatchZero64 args) {
    const size_t tid = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = size_t(gridDim.x) * blockDim.x;
    for (int i = 0; i < args.count; ++i) {
        uint8_t *p = static_cast<uint8_t *>(args.ptrs[i]);
        const size_t n = args.bytes[i];
        if (!p || n == 0) continue;
        if ((reinterpret_cast<uintptr_t>(p) & 15u) == 0u) {
            const size_t n16 = n >> 4;
            uint4 *p4 = reinterpret_cast<uint4 *>(p);
            for (size_t j = tid; j < n16; j += stride) {
                p4[j] = make_uint4(0u, 0u, 0u, 0u);
            }
            const size_t rem = n16 << 4;
            for (size_t j = rem + tid; j < n; j += stride) {
                p[j] = 0;
            }
        } else {
            for (size_t j = tid; j < n; j += stride) {
                p[j] = 0;
            }
        }
    }
}

void Memset0BatchAsync(void *const *ptrs, const size_t *bytes, int count) {
    if (!ptrs || !bytes || count <= 0) return;
    if (count == 1) {
        FastllmCudaMemset0AsyncCurrentThread(ptrs[0], bytes[0]);
        return;
    }
    int offset = 0;
    while (offset < count) {
        BatchZero64 args{};
        const int n = std::min(64, count - offset);
        size_t totalBytes = 0;
        for (int i = 0; i < n; ++i) {
            args.ptrs[i] = ptrs[offset + i];
            args.bytes[i] = bytes[offset + i];
            totalBytes += bytes[offset + i];
        }
        args.count = n;
        if (totalBytes > 0) {
            const int blocks = std::max(1, std::min(110, int((totalBytes + 4095) / 4096)));
            Qwen4BatchZeroKernel<<<blocks, 256, 0, cudaStreamPerThread>>>(args);
        }
        offset += n;
    }
}
}  // namespace fastllm::qwen4

bool FastllmCudaQwen4SparsePrefill(const fastllm::Data &query, const fastllm::Data &key,
                                   const fastllm::Data &value, const fastllm::Data &indices,
                                   fastllm::Data &output, int groups, float scale) {
    return fastllm::Qwen4KvMem::SparsePrefill(query, key, value, indices, output, groups, scale, nullptr);
}

static int Qwen4PageShift(int pageLen) {
    if (pageLen <= 0 || (pageLen & (pageLen - 1))) return -1;
    int shift = 0;
    while (pageLen > 1) {
        ++shift;
        pageLen >>= 1;
    }
    return shift;
}

bool fastllm::Qwen4KvMem::SparsePrefill(const Data &query, const Data &key, const Data &value,
                                        const Data &indices, Data &output, int groups, float scale,
                                        Qwen4KvMem *tileSource) {
#if defined(USE_ROCM) || defined(CUDA_NO_TENSOR_CORE)
    return false;
#else
    using namespace fastllm;
    if (query.dataType != FLOAT16 || (key.dataType != FLOAT16 && !Qwen4IsQuantizedKV(key.dataType)) || value.dataType != key.dataType ||
        output.dataType != FLOAT16 || indices.dataType != INT32 || query.dims.size() != 3 ||
        key.dims.size() != 3 || value.dims != key.dims || indices.dims.size() != 2 || groups <= 0 ||
        int64_t(query.dims[0]) != int64_t(key.dims[0]) * groups || query.dims[1] != indices.dims[0] ||
        query.dims[2] != key.dims[2] || query.dims[2] % 16 || query.dims[2] <= 0 ||
        query.dims[2] > 256 || key.dims[0] <= 0 || key.dims[1] <= 0 ||
        query.dims[1] < (tileSource && key.cudaData == tileSource->pageSlots ? 2 : 32) ||
        query.dims[1] > 65535 || indices.dims[1] <= 0 || indices.dims[1] > 3072 ||
        query.dataDevice != CUDA || key.dataDevice != CUDA || value.dataDevice != CUDA ||
        indices.dataDevice != CUDA || output.dataDevice != CUDA || !query.cudaData ||
        !key.cudaData || !value.cudaData || !indices.cudaData || FastllmCudaGraphIsCapturingFast())
        return false;
    if (query.strides.size() != 3 || key.strides.size() != 3 || value.strides.size() != 3 ||
        indices.strides.size() != 2 || query.strides[2] != 1 || key.strides[2] != 1 ||
        value.strides[2] != 1 || indices.strides[0] != indices.dims[1] || indices.strides[1] != 1 ||
        query.strides[0] != uint64_t(query.dims[1]) * query.dims[2] ||
        query.strides[1] != query.dims[2] || key.strides[1] != key.dims[2] ||
        value.strides[1] != value.dims[2] || key.strides[0] % 8 || value.strides[0] % 8 ||
        (reinterpret_cast<uintptr_t>(query.cudaData) & 15))
        return false;
    const int device = FastllmCudaGetDevice();
    int major = 0, minor = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) != cudaSuccess ||
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device) != cudaSuccess)
        return false;
    const int arch = major * 10 + minor;
    if (arch < 75) {
        // Volta uses one WMMA head tile per KV head. Wider groups keep the
        // cuBLAS reference path. Pascal-targeted PTX lacks the WMMA body.
        cudaFuncAttributes image{};
        if (arch != 70 || groups > 16 ||
            cudaFuncGetAttributes(&image, Qwen4SparseQK<false, false>) != cudaSuccess ||
            image.ptxVersion < 70)
            return false;
    }
    const int rows = query.dims[1], heads = query.dims[0], dim = query.dims[2],
              width = indices.dims[1];
    const uint64_t headTiles = uint64_t(key.dims[0]) * ((uint64_t(groups) + 15) / 16);
    if (headTiles > 65535)
        return false;
    if ((key.pagedKVCacheData && key.pagedKVCacheData->dataType != key.dataType) ||
        (value.pagedKVCacheData && value.pagedKVCacheData->dataType != value.dataType))
        return false;
    const auto *tiered = Qwen4GetKvMem(key);
    int tileRows = std::min(rows, 512);
    const bool usesSlots = tileSource && key.cudaData == tileSource->pageSlots;
    if (tileSource) {
        if (tiered || !Qwen4IsPagedKV(key) || !Qwen4IsPagedKV(value) ||
            key.pageLen != (usesSlots ? Qwen4KvMem::pageTokens : 1) ||
            value.pageLen != key.pageLen || key.cudaData != value.cudaData ||
            key.dataType != tileSource->type || key.dataType == FP4_E2M1 ||
            key.dims[0] != tileSource->heads || dim != tileSource->dim ||
            key.dims[1] > tileSource->capacity || device != tileSource->device ||
            key.pagedKVCacheData->maxPages != value.pagedKVCacheData->maxPages)
            return false;
        if (!usesSlots) tileRows = std::min(tileRows, key.pagedKVCacheData->maxPages / width);
        if (tileRows <= 0) return false;
    }
    const auto address = Qwen4GetCacheAddress(key, value);
    const void *keyData = Qwen4CachePayload(key);
    const void *valueData = Qwen4CachePayload(value);
    if (!keyData || !valueData || (reinterpret_cast<uintptr_t>(keyData) & 15) ||
        (reinterpret_cast<uintptr_t>(valueData) & 15))
        return false;
    const bool stage = tiered && !tiered->HasResidentPrefix(key.dims[1]);
    Data stagedKey(key.dataType), stagedValue(value.dataType);
    if (stage) {
        // Prefill reuses one layer's staging area across all attention layers.
        // Stable capacity avoids accumulating differently sized free buffers
        // as prompt chunks grow. Only the active prefix is copied from host.
        for (Data *tensor : {&stagedKey, &stagedValue}) {
            tensor->Resize({key.dims[0], tiered->capacity, dim});
            tensor->dataDevice = CUDA;
            tensor->dataDeviceIds = {device};
            tensor->Allocate(false);
        }
        AssertInFastLLM(tiered->StagePrefix(stagedKey.cudaData, stagedValue.cudaData, key.dims[1]),
            "Qwen4 KVMem prefill staging failed.");
    }
    // A staged prefix and a fully resident prefix both have contiguous
    // token-major rows. Use the same attention math as device-only KV.
    auto layout = address;
    layout.residentSlots = nullptr;
    layout.contiguousTokenMajor = tiered != nullptr;
    const void *prefillKey = stage ? stagedKey.cudaData : keyData;
    const void *prefillValue = stage ? stagedValue.cudaData : valueData;
    if (!tileSource && arch >= 80 && dim == 256 && groups == 8 && rows >= 16 && width > 0 &&
        (!tiered || address.fp8 || address.fp4Blocks)) {
        using namespace qwen4_prefill;
        const int numPages = (key.dims[1] + 3) / 4;
        static thread_local int sp80Dev = -1;
        static thread_local bool sp80Ready = false;
        static thread_local int sp80FallbackSmem = 0;
        if (sp80Dev != device) {
            cudaFuncAttributes attr{};
            int limit = 0;
            sp80Ready = cudaFuncGetAttributes(&attr, UnionPage4Sm80<false, false>) == cudaSuccess &&
                        attr.ptxVersion >= 80 &&
                        cudaDeviceGetAttribute(&limit, cudaDevAttrMaxSharedMemoryPerBlockOptin, device) == cudaSuccess;
            if (sp80Ready) {
                sp80Ready = cudaFuncSetAttribute(Qwen4SparsePage4PlanSm70, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536) == cudaSuccess;
                cudaFuncSetAttribute(Qwen4SparsePage4PlanSm70, cudaFuncAttributePreferredSharedMemoryCarveout, 100);


                cudaFuncSetAttribute(UnionPage4Sm80<false, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                cudaFuncSetAttribute(UnionPage4Sm80<true, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                cudaFuncSetAttribute(UnionPage4FullDSm80<false, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                cudaFuncSetAttribute(UnionPage4FullDSm80<true, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                cudaFuncAttributes fbAttr{};
                const int fbStatic = (cudaFuncGetAttributes(&fbAttr, PagedGated<false, false>) == cudaSuccess)
                    ? int(fbAttr.sharedSizeBytes) : 1024;
                const int dynLimit = std::min(limit - fbStatic - 1024, 96 * 1024);
                cudaFuncSetAttribute(PagedGated<false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, dynLimit);
                cudaFuncSetAttribute(PagedGated<true, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, dynLimit);
                cudaGetLastError();
                sp80FallbackSmem = dynLimit;
            }
            sp80Dev = device;
        }
        const int pitch = (width + 15) / 16 * 16;
        const size_t fallbackShared = size_t(groups) * pitch * sizeof(half) + size_t(pitch) * sizeof(int);
        if (sp80Ready && numPages > 0 && fallbackShared <= size_t(sp80FallbackSmem) && ((key.strides.empty() ? 0ULL : key.strides[0]) & 255ULL) == 0ULL && ((value.strides.empty() ? 0ULL : value.strides[0]) & 255ULL) == 0ULL) {
            output.Resize(query.dims);
            output.Allocate(false);
            if ((uintptr_t(output.cudaData) & 15) == 0) {
                const int numGroups = (rows + 7) / 8;
                const int maxPlanPages = std::min(numPages, ((width + 3) / 4) * 8 + 16);
                const size_t pagesBytes = (size_t(numGroups) * maxPlanPages * sizeof(int32_t) + 255) & ~size_t(255);
                const size_t masksBytes = (size_t(numGroups) * maxPlanPages * sizeof(uint32_t) + 255) & ~size_t(255);
                const size_t countsBytes = (size_t(numGroups) * sizeof(int32_t) + 255) & ~size_t(255);
                const size_t ovGroupsBytes = (size_t(numGroups) * sizeof(int32_t) + 255) & ~size_t(255);
                const size_t ovCountBytes = 256;
                const size_t planNeed = pagesBytes + masksBytes + countsBytes + ovGroupsBytes + ovCountBytes;
                bool ownPlan = false;
                void *planScratch = Qwen4BorrowSparsePlan(value, planNeed, ownPlan);
                if (planScratch) {
                    const float roundedScale = __half2float(__float2half_rn(scale));
                    const uint64_t keyStride = key.strides.empty() ? 0ULL : key.strides[0];
                    const uint64_t valueStride = value.strides.empty() ? 0ULL : value.strides[0];
                    auto *base = static_cast<uint8_t *>(planScratch);
                    auto *planPages = reinterpret_cast<int32_t *>(base);
                    auto *planMasks = reinterpret_cast<uint32_t *>(base + pagesBytes);
                    auto *planCounts = reinterpret_cast<int32_t *>(base + pagesBytes + masksBytes);
                    auto *overflowGroups = reinterpret_cast<int32_t *>(base + pagesBytes + masksBytes + countsBytes);
                    auto *overflowCount = reinterpret_cast<int32_t *>(base + pagesBytes + masksBytes + countsBytes + ovGroupsBytes);
                    cudaMemsetAsync(overflowCount, 0, sizeof(int32_t), cudaStreamPerThread);
                    const size_t planSmem = size_t(std::min(numPages, 16384)) * sizeof(uint32_t);
                    Qwen4SparsePage4PlanSm70<<<numGroups, 256, planSmem, cudaStreamPerThread>>>(
                        static_cast<const int32_t *>(indices.cudaData),
                        planPages, planMasks, planCounts,
                        rows, width, key.dims[1], numPages, maxPlanPages,
                        overflowGroups, overflowCount);
                    auto launch = [&](auto fp8) {
                        LaunchUnionPrefill<decltype(fp8)::value, false, half>(
                            static_cast<const half *>(query.cudaData),
                            prefillKey, prefillValue,
                            static_cast<const int *>(indices.cudaData), nullptr, static_cast<half *>(output.cudaData),
                            planPages, planMasks, planCounts, rows, heads, int(key.dims[0]), groups, key.dims[1], width,
                            maxPlanPages, keyStride, valueStride, roundedScale, layout, fallbackShared,
                            256, 0, overflowGroups, overflowCount);
                    };
                    if (address.fp8 || address.fp4Blocks) launch(std::true_type{});
                    else launch(std::false_type{});
                    const auto err = cudaGetLastError();
                    if (ownPlan) FastllmCudaSyncCurrentThreadStream();
                    FastllmReleaseCudaTempBuffer(planScratch, ownPlan);
                    AssertInFastLLM(err == cudaSuccess, std::string("Qwen4 SM80+ union page4 sparse prefill launch failed: ") + cudaGetErrorString(err));
                    return true;
                }
            }
        }
    }
    if (usesSlots && arch < 75) return false;
    if (arch == 70 && dim == 256 && groups <= 16 && width > 0) {
        static thread_local int spCarveoutDev = -1;
        if (spCarveoutDev != device) {
            cudaFuncSetAttribute(Qwen4SparseFlashSm70<false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(Qwen4SparseFlashSm70<true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(Qwen4SparsePage4PlanSm70, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(Qwen4SparsePage4PlanSm70, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536);
            cudaFuncSetAttribute(Qwen4SparseFlashPage4Sm70<false, 4>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(Qwen4SparseFlashPage4Sm70<false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(Qwen4SparseFlashPage4Sm70<true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaGetLastError();
            spCarveoutDev = device;
        }
        output.Resize(query.dims);
        output.Allocate(false);
        const float roundedScale = __half2float(__float2half_rn(scale));
        auto launchSm70 = [&](auto fp8Tag, auto groupTag) {
            constexpr int pageGroups = decltype(groupTag)::value;
            constexpr bool isFp8 = decltype(fp8Tag)::value;
            auto launchRows = [&](const int32_t *pagePlanCounts, int first, int count) {
                const auto *ids = static_cast<const int32_t *>(indices.cudaData) + size_t(first) * width;
                if (tileSource) tileSource->StageSelected(ids, count * width, key, value);
                // Slice the row pointers but keep the original stride between heads.
                const size_t offset = size_t(first) * dim;
                Qwen4SparseFlashSm70<isFp8><<<dim3(count, int(headTiles)), 256, 0, cudaStreamPerThread>>>(
                    static_cast<const half *>(query.cudaData) + offset, prefillKey, prefillValue,
                    ids, static_cast<half *>(output.cudaData) + offset,
                    rows, heads, groups, key.dims[1], width, key.strides[0], value.strides[0],
                    roundedScale, layout, pagePlanCounts);
            };
            // A shared one-token page table may be repopulated between query
            // tiles. Keep each row's reduction independent of tile boundaries.
            if (address.pageLen == 1 && key.cudaData == value.cudaData) {
                const int step = tileSource ? tileRows : rows;
                for (int first = 0; first < rows; first += step)
                    launchRows(nullptr, first, std::min(step, rows - first));
                AssertInFastLLM(cudaGetLastError() == cudaSuccess, "Qwen4 SM70 paged sparse prefill launch failed.");
                return;
            }
            const int numPages = (key.dims[1] + 3) / 4;
            if (groups == pageGroups && rows >= 16 && numPages > 0 && numPages <= 16384) {
                const int numGroups = (rows + 7) / 8;
                const size_t pagesBytes = (size_t(numGroups) * numPages * sizeof(int32_t) + 255) & ~size_t(255);
                const size_t masksBytes = (size_t(numGroups) * numPages * sizeof(uint32_t) + 255) & ~size_t(255);
                const size_t countsBytes = (size_t(numGroups) * sizeof(int32_t) + 255) & ~size_t(255);
                const size_t planNeed = pagesBytes + masksBytes + countsBytes;
                bool ownPlan = false;
                void *planScratch = Qwen4BorrowSparsePlan(value, planNeed, ownPlan);
                if (planScratch) {
                    auto *base = static_cast<uint8_t *>(planScratch);
                    auto *planPages = reinterpret_cast<int32_t *>(base);
                    auto *planMasks = reinterpret_cast<uint32_t *>(base + pagesBytes);
                    auto *planCounts = reinterpret_cast<int32_t *>(base + pagesBytes + masksBytes);
                    Qwen4SparsePage4PlanSm70<<<numGroups, 256, size_t(numPages) * sizeof(uint32_t), cudaStreamPerThread>>>(
                        static_cast<const int32_t *>(indices.cudaData),
                        planPages, planMasks, planCounts,
                        rows, width, key.dims[1], numPages, numPages);
                    const int pageShift = Qwen4PageShift(address.pageLen);
                    const int pageMask = pageShift < 0 ? 0 : address.pageLen - 1;
                    const dim3 grid(numGroups, int(key.dims[0]));
                    Qwen4SparseFlashPage4Sm70<isFp8, pageGroups><<<grid, 256, 0, cudaStreamPerThread>>>(
                        static_cast<const half *>(query.cudaData), prefillKey, prefillValue,
                        planPages, planMasks, planCounts, static_cast<half *>(output.cudaData),
                        rows, heads, numPages, key.strides[0], value.strides[0],
                        roundedScale, layout, pageShift, pageMask);
                    launchRows(planCounts, 0, rows);
                    const auto err = cudaGetLastError();
                    if (ownPlan) DeviceSync();
                    FastllmReleaseCudaTempBuffer(planScratch, ownPlan);
                    AssertInFastLLM(err == cudaSuccess, "Qwen4 SM70 page4 sparse prefill launch failed.");
                    return;
                }
            }
            launchRows(nullptr, 0, rows);
            AssertInFastLLM(cudaGetLastError() == cudaSuccess, "Qwen4 SM70 fused sparse prefill launch failed.");
        };
        if (address.fp8 || address.fp4Blocks) {
            launchSm70(std::true_type{}, std::integral_constant<int, 8>{});
        } else if (groups == 4 && !fastllm::qwen4::Sm70StrictReduction()) {
            launchSm70(std::false_type{}, std::integral_constant<int, 4>{});
        } else {
            launchSm70(std::false_type{}, std::integral_constant<int, 8>{});
        }
        return true;
    }

    // A live KVMem slot table is meaningful only after resolving and
    // refilling it. Use the same bulk path for short appended prompts;
    // otherwise the caller falls back to reading mapped K/V over PCIe.
    const bool bulkShape = !tiered && arch >= 75 && dim == 256 && width >= 512 &&
                           (rows >= 128 || usesSlots);
    // Older PTX can run on newer GPUs without containing the SM75 MMA body.
    static thread_local int bulkDevice = -1;
    static thread_local bool hasBulkImage = false;
    if (bulkShape && bulkDevice != device) {
        cudaFuncAttributes image{};
        hasBulkImage = cudaFuncGetAttributes(&image, Qwen4BulkQKAsync<true, false>) == cudaSuccess &&
                       image.ptxVersion >= 75;
        if (hasBulkImage && arch == 75) {
            auto preferShared = [](auto kernel) {
                if (cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout,
                                         cudaSharedmemCarveoutMaxShared) != cudaSuccess) cudaGetLastError();
            };
            preferShared(Qwen4BulkQKAsync<false, false>);
            preferShared(Qwen4BulkQKAsync<true, false>);
            preferShared(Qwen4BulkQKAsync<false, true>);
            preferShared(Qwen4BulkQKAsync<true, true>);
            preferShared(Qwen4PagedPrefillPVCoalesced<false>);
            preferShared(Qwen4PagedPrefillPVCoalesced<true>);
        }
        bulkDevice = device;
    }
    const bool bulk = bulkShape && hasBulkImage && (!address.fp4Blocks || address.keyPages);
    const bool resolvePages = bulk && address.keyPages && address.valuePages &&
        !key.pagedKVCacheData->dims.empty() && !value.pagedKVCacheData->dims.empty() &&
        std::max(key.pagedKVCacheData->dims[0], value.pagedKVCacheData->dims[0]) <= INT_MAX / address.pageLen;
    // At longer prefixes the eight queries share fewer pages. Bound the
    // length relative to the selection width and the bitmap to 32 KiB.
    if (arch == 75 && resolvePages && address.fp8 && groups == 8 && !tileSource &&
        address.pageLen >= 4 && (address.pageLen & (address.pageLen - 1)) == 0 &&
        key.dims[1] <= std::min(width * 16, 32768) && Qwen4HasKernelImage<qwen4_sm75::UnionPrefill, 75>()) {
        const int pages = (key.dims[1] + 3) / 4;
        const int blocks = (rows + 7) / 8;
        const size_t entries = size_t(blocks) * pages;
        const size_t bytes = entries * (sizeof(int32_t) + sizeof(uint32_t)) + size_t(blocks) * sizeof(int32_t);
        output.Resize(query.dims);
        output.Allocate(false);
        bool owned = false;
        auto *plan = static_cast<int32_t *>(Qwen4BorrowSparsePlan(value, bytes, owned));
        if (plan) {
            auto *masks = reinterpret_cast<uint32_t *>(plan + entries);
            auto *counts = plan + 2 * entries;
            const auto *ids = static_cast<const int32_t *>(indices.cudaData);
            const auto *q = static_cast<const half *>(query.cudaData);
            auto *out = static_cast<half *>(output.cudaData);
            const float roundedScale = __half2float(__float2half_rn(scale));
            Qwen4SparsePage4PlanSm70<<<blocks, 256, pages * sizeof(uint32_t), cudaStreamPerThread>>>(
                ids, plan, masks, counts, rows, width, key.dims[1], pages, pages);
            qwen4_sm75::UnionPrefill<<<dim3(blocks, address.heads), 128, 0, cudaStreamPerThread>>>(
                q, keyData, valueData, out, plan, masks, counts, rows, pages,
                Qwen4PageShift(address.pageLen), roundedScale, address);
            // Duplicate indices cannot be represented by a bitmap. The row kernel
            // processes only those groups the device planner marked as invalid.
            Qwen4SparseFlashSm70<true><<<dim3(rows, address.heads), 256, 0, cudaStreamPerThread>>>(
                q, keyData, valueData, ids, out, rows, heads, groups, key.dims[1], width,
                key.strides[0], value.strides[0], roundedScale, address, counts);
            const auto err = cudaGetLastError();
            if (owned) FastllmCudaSyncCurrentThreadStream();
            FastllmReleaseCudaTempBuffer(plan, owned);
            AssertInFastLLM(err == cudaSuccess, "Qwen4 SM75 sparse prefill launch failed.");
            return true;
        }
    }
    // Reuse resident pages across query tiles, evicting only pages outside
    // the current selection. Keep the bounded gather for small KV caches.
    const bool refill = tileSource && resolvePages && tileSource->resident >= Qwen4KvMem::minPrefillResident;
    if (usesSlots && !refill) return false;
    auto pageAddress = address;
    if (refill) {
        pageAddress.keyPages = pageAddress.valuePages = tileSource->pageSlots;
        pageAddress.pageLen = Qwen4KvMem::pageTokens;
        keyData = tileSource->deviceKey;
        valueData = tileSource->deviceValue;
        tileRows = std::min(rows, 512);
    }
    // Round only the temporary score/page rows. Padded logits are -infinity
    // and padded values are zero, so they contribute nothing to softmax or PV.
    const int pitch = resolvePages ? (width + 15) / 16 * 16 : width;
    Data resolved(INT32);
    if (resolvePages) {
        resolved.Resize({2, tileRows, pitch});
        resolved.dataDevice = CUDA;
        resolved.dataDeviceIds = {device};
        resolved.Allocate(false);
    }
    Data scores(FLOAT16, {tileRows, heads, pitch});
    scores.dataDevice = CUDA;
    scores.dataDeviceIds = {device};
    scores.Allocate(false);
    output.Resize(query.dims);
    output.Allocate(false);
    const float roundedScale = __half2float(__float2half_rn(scale));
    // K and V share the exact same slot table on the refill path. Borrow
    // the second ID plane for a bounded look-ahead, including its counters.
    const int length = key.dims[1], pages = (length - 1) / Qwen4KvMem::pageTokens + 1;
    const size_t plane = size_t(tileRows) * pitch;
    auto *plan = refill && rows >= 512 && pages >= tileSource->residentPages + tileSource->residentPages / 2 &&
                 size_t(pages) + planGroups + planCounts + tileSource->residentPages <= plane
        ? static_cast<unsigned *>(resolved.cudaData) + plane : nullptr;
    const int groupRows = plan && length / tileSource->resident >= 3 ? 64 : 128;
    unsigned groupSizes[planGroups];
    int ready = 0, probeRows = rows;
    for (int start = 0; start < rows;) {
        if (refill && start == ready) {
            const auto *ids = static_cast<const int *>(indices.cudaData) + size_t(start) * width;
            const int group = start / groupRows % planGroups;
            if (plan && start % (planGroups * groupRows) == 0) {
                const int n = std::min(rows - start, planGroups * groupRows);
                Qwen4KvMemCheck(cudaMemsetAsync(plan, 0, sizeof(unsigned) * (pages + planGroups), cudaStreamPerThread));
                Qwen4KvMemPlan<<<dim3((width + 255) / 256, n), 256, 0, cudaStreamPerThread>>>(
                    ids, width, length, groupRows, plan, plan + pages);
                Qwen4KvMemCheck(cudaMemcpyAsync(groupSizes, plan + pages, sizeof(groupSizes),
                                               cudaMemcpyDeviceToHost, cudaStreamPerThread));
                Qwen4KvMemCheck(cudaStreamSynchronize(cudaStreamPerThread));
            }
            const int limit = plan ? std::min(rows - start, groupRows - start % groupRows) : rows - start;
            if (plan && groupSizes[group] <= unsigned(tileSource->residentPages)) {
                tileSource->RefillPages(plan, pages, group);
                ready = start + limit;
            } else {
                // On overflow retry a smaller range without evicting live
                // pages. Grow the probe cautiously between adjacent tiles.
                const int count = tileSource->PreparePrefill(ids, std::min(limit, probeRows), width, length);
                if (!count) return false;
                ready = start + count;
                probeRows = count + std::max(1, count / 4);
            }
        }
        const int n = std::min(tileRows, (refill ? ready : rows) - start);
        if (tileSource && !refill)
            tileSource->StageSelected(static_cast<const int *>(indices.cudaData) + size_t(start) * width,
                                      n * width, key, value);
        scores.Resize({n, heads, pitch});
        const dim3 qkGrid((width + 63) / 64, n, static_cast<unsigned int>(headTiles));
        auto attend = [&](auto staged, auto physical, auto fp8Tag) {
            constexpr bool resolvedPages = decltype(physical)::value;
            constexpr int packed = decltype(fp8Tag)::value;
            const auto *keyIds = static_cast<const int*>(indices.cudaData);
            const auto *valueIds = keyIds;
            if constexpr (resolvedPages) {
                auto *k = static_cast<int*>(resolved.cudaData);
                auto *v = plan ? k : k + plane;
                const int count = n * pitch;
                Qwen4ResolvePages<<<(count - 1) / 256 + 1, 256, 0, cudaStreamPerThread>>>(
                    keyIds + size_t(start) * width, k, v, count, key.dims[1], width, pitch, pageAddress);
                keyIds = k;
                valueIds = v;
            }
            constexpr bool stagedKv = decltype(staged)::value;
            const dim3 bulkGrid((pitch + 255) / 256, n, qkGrid.z);
            if constexpr (resolvedPages) {
                auto runQK = [&](auto compact) {
                    Qwen4BulkQKAsync<decltype(compact)::value, packed><<<bulkGrid, 128, 0, cudaStreamPerThread>>>(
                        static_cast<const half *>(query.cudaData), keyData, keyIds,
                        static_cast<half *>(scores.cudaData), rows, heads, groups, pitch,
                        start, roundedScale, address, width);
                };
                if (groups <= 8) runQK(std::true_type{});
                else runQK(std::false_type{});
            } else if (bulk && !address.fp4Blocks) {
                Qwen4BulkQK<packed == 1><<<bulkGrid, 128, 0, cudaStreamPerThread>>>(
                    static_cast<const half *>(query.cudaData), keyData, keyIds,
                    static_cast<half *>(scores.cudaData), rows, heads, groups, key.dims[1], width,
                    start, key.strides[0], roundedScale, address);
            } else {
                Qwen4SparseQK<false, stagedKv><<<qkGrid, 128,
                    (16 + 64) * (dim + 8) * sizeof(half) + 1024 * sizeof(float), cudaStreamPerThread>>>(
                    (const half *)query.cudaData, static_cast<const half *>(keyData),
                    (const int32_t *)indices.cudaData, (half *)scores.cudaData, rows, heads, groups,
                    key.dims[1], dim, width, start, key.strides[0], roundedScale, address,
                    nullptr, (const half *)stagedKey.cudaData);
            }
            FastllmCudaSoftmax(scores, scores, -1);
            if constexpr (resolvedPages) {
                Qwen4PagedPrefillPVCoalesced<packed><<<dim3(1, n, qkGrid.z), 128, 0, cudaStreamPerThread>>>(
                    static_cast<const half *>(scores.cudaData), valueData, valueIds,
                    static_cast<half *>(output.cudaData), rows, heads, groups, address.heads, pitch, start, address);
            } else {
                Qwen4SparsePV<false, half, stagedKv><<<dim3((dim + 63) / 64, n, qkGrid.z), 128,
                    0, cudaStreamPerThread>>>(
                    (const half *)scores.cudaData, static_cast<const half *>(valueData),
                    valueIds, (half *)output.cudaData, rows, heads, groups,
                    key.dims[1], dim, width, start, value.strides[0], address,
                    nullptr, (const half *)stagedValue.cudaData);
            }
        };
        auto dispatch = [&](auto fp8Tag) {
            if (resolvePages) attend(std::false_type{}, std::true_type{}, fp8Tag);
            else if (stage) attend(std::true_type{}, std::false_type{}, fp8Tag);
            else attend(std::false_type{}, std::false_type{}, fp8Tag);
        };
        if (address.fp4Blocks) dispatch(std::integral_constant<int, 2>{});
        else if (address.fp8) dispatch(std::true_type{});
        else dispatch(std::false_type{});
        start += n;
    }
    AssertInFastLLM(cudaGetLastError() == cudaSuccess, "Qwen4 sparse prefill launch failed.");

    return true;
#endif
}

// Single-query QSA keeps the same FP16 score/probability boundaries as the
// gather + attention path, including zero K/V for invalid selected positions.
// decodeMeta makes cache length dynamic during CUDA graph replay.
bool FastllmCudaQwen4SparseDecode(const fastllm::Data &query, const fastllm::Data &key,
                                 const fastllm::Data &value, const fastllm::Data &indices,
                                 fastllm::Data &output, int groups, float scale,
                                 const int32_t *decodeMeta) {
#if defined(USE_ROCM) || defined(CUDA_NO_TENSOR_CORE)
    return false;
#else
    using namespace fastllm;
    if (query.dataType != FLOAT16 || (key.dataType != FLOAT16 && !Qwen4IsQuantizedKV(key.dataType)) || value.dataType != key.dataType ||
        indices.dataType != INT32 || query.dims.size() != 3 || key.dims.size() != 3 ||
        value.dims != key.dims || indices.dims.size() != 2 || groups <= 0 || groups > 32 ||
        int64_t(query.dims[0]) != int64_t(key.dims[0]) * groups || query.dims[1] != 1 ||
        indices.dims[0] != 1 || query.dims[2] != key.dims[2] || query.dims[2] <= 0 ||
        query.dims[2] > 256 || query.dims[2] % 16 || key.dims[0] <= 0 || key.dims[1] <= 0 ||
        indices.dims[1] < 128 || indices.dims[1] > 3072 ||
        query.dataDevice != CUDA || key.dataDevice != CUDA || value.dataDevice != CUDA ||
        indices.dataDevice != CUDA || !query.cudaData || !key.cudaData || !value.cudaData ||
        !indices.cudaData || query.strides.size() != 3 || key.strides.size() != 3 ||
        value.strides.size() != 3 || indices.strides.size() != 2 || query.strides[2] != 1 ||
        query.strides[0] != uint64_t(query.dims[2]) || query.strides[1] != query.strides[0] ||
        key.strides[2] != 1 || value.strides[2] != 1 || key.strides[1] != key.dims[2] ||
        value.strides[1] != value.dims[2] || key.strides[0] % 8 || value.strides[0] % 8 ||
        indices.strides[0] != indices.dims[1] || indices.strides[1] != 1 ||
        (reinterpret_cast<uintptr_t>(query.cudaData) & 15))
        return false;
    const int device = FastllmCudaGetDevice();
    int major = 0, minor = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) != cudaSuccess ||
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device) != cudaSuccess ||
        major * 10 + minor < 75)
        return false;
    const int heads = query.dims[0], dim = query.dims[2], width = indices.dims[1];
    const uint64_t headTiles = uint64_t(key.dims[0]) * ((uint64_t(groups) + 15) / 16);
    if (headTiles > 65535 || uint64_t(heads) * dim > INT_MAX)
        return false;
    const auto address = Qwen4GetCacheAddress(key, value);
    const auto *keyData = static_cast<const half *>(Qwen4CachePayload(key));
    const auto *valueData = static_cast<const half *>(Qwen4CachePayload(value));
    if (!keyData || !valueData || (reinterpret_cast<uintptr_t>(keyData) & 15) ||
        (reinterpret_cast<uintptr_t>(valueData) & 15))
        return false;
    const int splits = (width + 127) / 128;
    Data scores(FLOAT16, {heads, width}), partials(FLOAT32, {splits, heads, dim});
    for (Data *tensor : {&scores, &partials}) {
        tensor->dataDevice = CUDA;
        tensor->dataDeviceIds = {device};
        tensor->Allocate(false);
    }
    output.dataType = FLOAT16;
    output.UpdateUnitSize();
    output.Resize(query.dims);
    output.ToDevice(CUDA, std::vector<int>{device}, false);
    output.Allocate(false);
    if (auto *cache = Qwen4GetKvMem(key)) cache->Prepare(indices, 0, 1, key.dims[1], decodeMeta);
    Qwen4SparseQK<true><<<dim3((width + 63) / 64, 1, headTiles), 128,
                         (16 + 64) * (dim + 8) * sizeof(half) + 1024 * sizeof(float),
                         cudaStreamPerThread>>>(
        (const half *)query.cudaData, keyData, (const int32_t *)indices.cudaData,
        (half *)scores.cudaData, 1, heads, groups, key.dims[1], dim, width, 0,
        key.strides[0], __half2float(__float2half_rn(scale)), address, decodeMeta);
    FastllmCudaSoftmax(scores, scores, -1);
    Qwen4SparsePV<true><<<dim3((dim + 63) / 64, splits, headTiles), 128, 0,
                         cudaStreamPerThread>>>(
        (const half *)scores.cudaData, valueData, (const int32_t *)indices.cudaData,
        (float *)partials.cudaData, 1, heads, groups, key.dims[1], dim, width, 0,
        value.strides[0], address, decodeMeta);
    Qwen4SparseDecodeReduce<<<(heads * dim + 255) / 256, 256, 0, cudaStreamPerThread>>>(
        (const float *)partials.cudaData, (half *)output.cudaData, heads * dim, splits);
    AssertInFastLLM(cudaGetLastError() == cudaSuccess, "Qwen4 sparse decode launch failed.");
    DeviceSync();
    return true;
#endif
}

static bool Qwen4SparseBatchSupported(const fastllm::Data &query,const fastllm::Data &key,
        const fastllm::Data &value,const fastllm::Data &indices,int groups,const int32_t *decodeMeta) {
#if defined(USE_ROCM) || defined(CUDA_NO_TENSOR_CORE)
    return false;
#else
    using namespace fastllm;
    if(query.dataType!=FLOAT16 || (key.dataType!=FLOAT16 && !Qwen4IsQuantizedKV(key.dataType)) || value.dataType!=key.dataType ||
       indices.dataType!=INT32 || query.dims.size()!=3 || key.dims.size()!=3 ||
       value.dims!=key.dims || indices.dims.size()!=2 || groups<=0 || groups>32 ||
       int64_t(query.dims[0])!=int64_t(key.dims[0])*groups || query.dims[1]<=0 ||
       indices.dims[0]!=query.dims[1] || query.dims[2]!=key.dims[2] ||
       query.dims[2]<=0 || query.dims[2]>256 || query.dims[2]%16 ||
       key.dims[0]<=0 || key.dims[1]<=0 || indices.dims[1]<128 || indices.dims[1]>3072 ||
       query.dataDevice!=CUDA || key.dataDevice!=CUDA || value.dataDevice!=CUDA || indices.dataDevice!=CUDA ||
       !query.cudaData || !key.cudaData || !value.cudaData || !indices.cudaData || !decodeMeta ||
       query.strides!=std::vector<uint64_t>({uint64_t(query.dims[1])*query.dims[2],uint64_t(query.dims[2]),1}) ||
       key.strides.size()!=3 || value.strides.size()!=3 || key.strides[2]!=1 || value.strides[2]!=1 ||
       key.strides[1]!=key.dims[2] || value.strides[1]!=value.dims[2] || key.strides[0]%8 || value.strides[0]%8 ||
       indices.strides!=std::vector<uint64_t>({uint64_t(indices.dims[1]),1}) ||
       (reinterpret_cast<uintptr_t>(query.cudaData)&15) || FastllmCudaRuntimeArch()<75)return false;
    const uint64_t headTiles=uint64_t(key.dims[0])*((groups+15)/16);
    if(headTiles>65535 || uint64_t(query.dims[0])*query.dims[2]>INT_MAX)return false;
    const auto *keyData=static_cast<const half *>(Qwen4CachePayload(key));
    const auto *valueData=static_cast<const half *>(Qwen4CachePayload(value));
    return keyData && valueData && !(reinterpret_cast<uintptr_t>(keyData)&15) && !(reinterpret_cast<uintptr_t>(valueData)&15);
#endif
}

// Multi-row verification uses indexed KV directly. FP16 score and probability
// boundaries are retained; split PV shares the established decode reduction.
static bool Qwen4SparseBatchDirect(const fastllm::Data &query,const fastllm::Data &key,
        const fastllm::Data &value,const fastllm::Data &indices,fastllm::Data &output,
        int groups,float scale,const int32_t *decodeMeta,bool cublasQK) {
#if defined(USE_ROCM) || defined(CUDA_NO_TENSOR_CORE)
    return false;
#else
    using namespace fastllm;
    if(!Qwen4SparseBatchSupported(query,key,value,indices,groups,decodeMeta))return false;
    const int rows=query.dims[1],heads=query.dims[0],dim=query.dims[2],width=indices.dims[1];
    const uint64_t headTiles=uint64_t(key.dims[0])*((groups+15)/16);
    const auto address=Qwen4GetCacheAddress(key,value);
    const auto *keyData=static_cast<const half *>(Qwen4CachePayload(key));
    const auto *valueData=static_cast<const half *>(Qwen4CachePayload(value));
    const int splits=(width+127)/128,tileRows=std::min(rows,65535/splits),device=FastllmCudaGetDevice();
    Data scores(FLOAT16,{tileRows,heads,width}),partials(FLOAT32,{tileRows,splits,heads,dim});
    for(Data *v:{&scores,&partials}) {v->dataDevice=CUDA;v->dataDeviceIds={device};v->Allocate(false);}
    Data packedQuery(FLOAT16),compactKey(FLOAT16),mask(FLOAT16);
    if(cublasQK) {
        packedQuery.Resize({tileRows,heads,dim});compactKey.Resize({tileRows,key.dims[0],width,dim});mask.Resize({tileRows,1,width});
        for(Data *v:{&packedQuery,&compactKey,&mask}){v->dataDevice=CUDA;v->dataDeviceIds={device};v->Allocate(false);}
    }
    output.dataType=FLOAT16;output.UpdateUnitSize();output.Resize(query.dims);
    output.ToDevice(CUDA,std::vector<int>{device},false);output.Allocate(false);
    if(auto *cache=Qwen4GetKvMem(key))cache->Prepare(indices,0,rows,key.dims[1],decodeMeta,rows);
    const float roundedScale=__half2float(__float2half_rn(scale));
    for(int first=0;first<rows;first+=tileRows) {
        const int count=std::min(tileRows,rows-first);scores.Resize({count,heads,width});
        if(cublasQK) {
            // Preserve cuBLAS QK rounding for sharper real-model logits, but
            // gather only K. PV reads V directly from the indexed cache.
            Qwen4PackSparseQueryKernel<<<std::min<uint64_t>(1024,(uint64_t(count)*heads*dim+255)/256),256,0,cudaStreamPerThread>>>(
                (const half*)query.cudaData,(half*)packedQuery.cudaData,heads,rows,dim,first,count);
            Qwen4GatherSparseBatchKVHalf8Kernel<false><<<std::min<uint64_t>(1024,(uint64_t(count)*key.dims[0]*width*(dim/8)+255)/256),256,0,cudaStreamPerThread>>>(
                keyData,valueData,(const int32_t*)indices.cudaData,(half*)compactKey.cudaData,nullptr,(half*)mask.cudaData,
                key.dims[0],key.dims[1],key.strides[0],value.strides[0],dim,width,first,count,decodeMeta,rows,address);
            const half alpha=__float2half_rn(scale),beta=__float2half_rn(0);
            if(cublasHgemmStridedBatched(getFastllmCublasHandle(),CUBLAS_OP_T,CUBLAS_OP_N,width,groups,dim,&alpha,
                    (half*)compactKey.cudaData,dim,uint64_t(width)*dim,(half*)packedQuery.cudaData,dim,uint64_t(groups)*dim,
                    &beta,(half*)scores.cudaData,width,uint64_t(width)*groups,count*key.dims[0])!=CUBLAS_STATUS_SUCCESS)return false;
            mask.Resize({count,1,width});
            FastllmCudaAttentionMask(scores,mask,-10000.0f);
        } else {
        Qwen4SparseQK<false><<<dim3((width+63)/64,count,headTiles),128,
            (16+64)*(dim+8)*sizeof(half)+1024*sizeof(float),cudaStreamPerThread>>>(
            (const half*)query.cudaData,keyData,(const int32_t*)indices.cudaData,(half*)scores.cudaData,
            rows,heads,groups,key.dims[1],dim,width,first,key.strides[0],roundedScale,address,decodeMeta);
        }
        FastllmCudaSoftmax(scores,scores,-1);
        Qwen4SparsePV<false,float,false,true><<<dim3((dim+63)/64,count*splits,headTiles),128,0,cudaStreamPerThread>>>(
            (const half*)scores.cudaData,valueData,(const int32_t*)indices.cudaData,(float*)partials.cudaData,
            rows,heads,groups,key.dims[1],dim,width,first,value.strides[0],address,decodeMeta);
        const int blocks=std::min<uint64_t>(65535,(uint64_t(count)*heads*dim+255)/256);
        Qwen4SparseBatchReduce<<<blocks,256,0,cudaStreamPerThread>>>(
            (const float*)partials.cudaData,(half*)output.cudaData,heads*dim,splits,rows,count,first,dim);
    }
    AssertInFastLLM(cudaGetLastError()==cudaSuccess,"Qwen4 sparse batch graph launch failed.");
    DeviceSync();return true;
#endif
}

namespace {
const fastllm::kernels::Family sparseBatchFamily{8,"attention.indexed.fp16",__DATE__ " " __TIME__,{
    {"cuda.attention.indexed.gather",json11::Json::object{{"backend","cuda"},{"operation","masked gather + cuBLAS QK/PV"},{"rows","arbitrary"}}},
    {"cuda.attention.indexed.split_pv",json11::Json::object{{"backend","cuda"},{"sm_min",75},{"operation","direct indexed QK + softmax + split PV"},{"rows","arbitrary, physical launch chunking"},{"numeric","FP16 scores/probabilities; FP32 PV reduction"}}},
    {"cuda.attention.indexed.cublas_qk",json11::Json::object{{"backend","cuda"},{"sm_min",75},{"operation","gather K + cuBLAS QK + direct indexed split PV"},{"rows","arbitrary, physical launch chunking"},{"numeric","reference QK rounding; FP32 PV reduction"}}}
}};
const bool sparseBatchRegistered=[] {fastllm::kernels::Register(&sparseBatchFamily);return true;}();
struct SparseBatchCase {const fastllm::Data *q,*k,*v,*ids;fastllm::Data *out;int groups;float scale;const int32_t *meta;};
std::string SparseBatchUnsupported(void *,int){return "";}
bool RunSparseBatch(void *opaque,int impl) {
    auto &c=*static_cast<SparseBatchCase *>(opaque);
    if(impl)return Qwen4SparseBatchDirect(*c.q,*c.k,*c.v,*c.ids,*c.out,c.groups,c.scale,c.meta,impl==2);
    using namespace fastllm;
    const int rows=c.q->dims[1],heads=c.q->dims[0],kh=c.k->dims[0],dim=c.q->dims[2],width=c.ids->dims[1];
    Data q(FLOAT16,{rows*heads,1,dim}),k(FLOAT16,{rows*kh,width,dim}),v(FLOAT16,k.dims),
        mask(FLOAT16,{rows,1,width}),out(FLOAT16,q.dims);
    for(Data *x:{&q,&k,&v,&mask,&out}){x->dataDevice=CUDA;x->dataDeviceIds=c.q->dataDeviceIds;x->Allocate(false);}
    return FastllmCudaQwen4PrepareSparseBatchGraph(*c.q,*c.k,*c.v,*c.ids,c.meta,rows,q,k,v,mask,0,rows) &&
        FastllmCudaHalfAttention(q,k,v,mask,out,c.groups,c.scale,1) &&
        FastllmCudaQwen4UnpackSparseBatch(out,*c.out,0,rows);
}
}
bool FastllmCudaQwen4SparseBatchGraph(const fastllm::Data &query,const fastllm::Data &key,
        const fastllm::Data &value,const fastllm::Data &indices,fastllm::Data &output,
        int groups,float scale,const int32_t *decodeMeta) {
#if defined(USE_ROCM) || defined(CUDA_NO_TENSOR_CORE)
    return false;
#else
    using namespace fastllm;
    if(!kernels::Enabled())return false;
    if(!Qwen4SparseBatchSupported(query,key,value,indices,groups,decodeMeta))return false;
    output.dataType=FLOAT16;output.UpdateUnitSize();output.Resize(query.dims);
    output.ToDevice(CUDA,query.dataDeviceIds,false);output.Allocate(false);
    SparseBatchCase operation{&query,&key,&value,&indices,&output,groups,scale,decodeMeta};
    uint32_t scaleBits;std::memcpy(&scaleBits,&scale,sizeof(scale));
    kernels::Signature sig{{8,FastllmCudaRuntimeArch(),FastllmCudaGetDevice(),query.dims[1],
        query.dims[2],indices.dims[1],groups,key.dims[0],(int64_t)key.strides[0],(int64_t)scaleBits,
        Qwen4GetKvMem(key)?1:key.isPagedKVCache?2:0,int(key.dataType)}};
    kernels::CudaOutputsCase c{{&operation,RunSparseBatch,SparseBatchUnsupported,nullptr,0,false},
        {{output.cudaData,output.Count(0),FLOAT16}}};
    const int selected = kernels::SelectCudaOutputs(sparseBatchFamily, sig, c, -1);
    return selected >= 0 && RunSparseBatch(&operation, selected);
#endif
}

bool FastllmCudaQwen4QSAAppendGraph(const fastllm::Data &key, const fastllm::Data &position,
        const int32_t *meta, int token, int ratio, fastllm::Data &tail, fastllm::Data &positions) {
    return FastllmCudaQwen4QSAAppendRaggedGraph(key, position, meta, token, ratio, tail, positions, nullptr);
}
bool FastllmCudaQwen4QSACommitGraph(const fastllm::Data &key, const int32_t *meta,
        int token, int ratio, fastllm::Data &blocks) {
    return FastllmCudaQwen4QSACommitRaggedGraph(key, meta, token, ratio, blocks, nullptr);
}
bool FastllmCudaQwen4QSAAppendCompress4Graph(const fastllm::Data &keys, const fastllm::Data &positions,
        const fastllm::Data &norm, float theta, const int32_t *meta, fastllm::Data &tail,
        fastllm::Data &tailPositions, fastllm::Data &blocks, float eps) {
    return FastllmCudaQwen4QSAAppendCompress4RaggedGraph(keys, positions, norm, theta, meta,
        tail, tailPositions, blocks, eps, nullptr);
}

namespace {
__global__ void Qwen4LastValidRowKernel(const uint8_t *input, uint8_t *output,
        const int32_t *validRows, size_t rowBytes) {
    const size_t offset = size_t(*validRows - 1) * rowBytes;
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < rowBytes;
         i += size_t(blockDim.x) * gridDim.x) output[i] = input[offset + i];
}
}
bool FastllmCudaQwen4LastValidRow(const fastllm::Data &input,
        const int32_t *validRows, fastllm::Data &output) {
    if (!validRows || input.dataDevice != fastllm::CUDA || !input.cudaData ||
        input.dims.size() != 3 || input.strides.size() != 3 || input.dims[0] != 1 ||
        input.dims[1] <= 0 || input.dims[2] <= 0 ||
        !Qwen4CudaActivationType(input.dataType) ||
        input.strides[1] != (uint64_t)input.dims[2]) return false;
    output.dataType = input.dataType; output.UpdateUnitSize();
    output.Resize({1, 1, input.dims[2]});
    output.ToDevice(fastllm::CUDA, input.dataDeviceIds, false); output.Allocate(false);
    const size_t bytes = size_t(input.dims[2]) * input.unitSize;
    Qwen4LastValidRowKernel<<<std::min<size_t>(1024, (bytes + 255) / 256), 256, 0, cudaStreamPerThread>>>(
        (const uint8_t*)input.cudaData, (uint8_t*)output.cudaData, validRows, bytes);
    return cudaGetLastError() == cudaSuccess;
}

#include "strata-hyper-read.cuh"
#include "qwen4-hyper-read.cuh"

#include "qwen4-qsa-batch.cuh"
#ifndef USE_ROCM
#include "qwen4-hc-prefill-sm89.cuh"
#endif


#if !defined(USE_ROCM)
namespace {
static constexpr __device__ int8_t kPleIq4NlValues[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

struct FastllmQwen4PinnedPleContext {
    int device = -1;
    int shardCount = 0;
    int rowsPerShard = 0;
    int ngramHeads = 0;
    int headsPerNgram = 0;
    int ngramHeadDim = 0;
    int eosToken = 0;
    int pleFormat = FASTLLM_QWEN4_PLE_FP8_E4M3;
    size_t rowBytes = 0;
    bool shardsAligned16 = true;
    bool shardsAligned8 = true;
    std::vector<void *> registeredHostPtrs;
    uint8_t **dShardPtrs = nullptr;
    uint64_t *dMultipliers = nullptr;
    int64_t *dHeadVocabSizes = nullptr;
    int64_t *dHeadOffsets = nullptr;
    float *dFp8Lut = nullptr;
    // Host copies of table metadata for zero-SM-contention CPU gather + Copy Engine DMA prefetch.
    std::vector<const uint8_t *> hShardPtrs;
    uint64_t hMultipliers[3] = {0, 0, 0};
    std::vector<int64_t> hHeadVocabSizes;
    std::vector<int64_t> hHeadOffsets;

    cudaStream_t asyncStream = nullptr;
    cudaEvent_t asyncDoneEvent = nullptr;
    cudaEvent_t dRawConsumedEvent = nullptr;
    bool hasConsumedEvent = false;
    bool hasDmaEvent = false;
    uint8_t *hRawPinned = nullptr;
    size_t hRawCap = 0;
    uint8_t *dRaw = nullptr;
    size_t dRawCap = 0;
    int32_t *hAsyncTokPinned = nullptr;
    int32_t *dAsyncTok = nullptr;
    size_t asyncTokCap = 0;

    std::vector<int32_t> asyncHostTokens;
    int32_t asyncP1 = 0, asyncP2 = 0;
    void *pendingOutHalf = nullptr;
    int pendingRows = 0;
    bool asyncInFlight = false;
    bool asyncDirectHalf = false;

    std::mutex poolMu;
    std::condition_variable poolCv;
    std::condition_variable doneCv;
    std::vector<std::thread> workers;
    uint64_t jobGen = 0;
    int workersRemaining = 0;
    bool dmaReady = true;
    bool dmaOk = false;
    bool stopPool = false;

    // Persistent staging for GatherPinnedPleFromHost (zero per-replay alloc/sync).
    static constexpr int kDirectRingSlots = 16;
    static constexpr int kDirectRingMaxInts = 64;
    std::mutex directMu;
    int32_t *hDirectRing = nullptr;
    int32_t *dDirectRing = nullptr;
    cudaEvent_t directRingEvents[kDirectRingSlots] = {};
    bool directRingArmed[kDirectRingSlots] = {};
    int directRingCursor = 0;
    int32_t *hDirectLarge = nullptr;
    int32_t *dDirectLarge = nullptr;
    size_t directLargeCap = 0;
    cudaEvent_t directLargeEvent = nullptr;
    bool directLargeArmed = false;
};

static __device__ __forceinline__ void decode_pinned_ple_row_generic(
        const uint8_t * __restrict__ srcRow,
        const float * __restrict__ fp8Lut,
        float * __restrict__ dstRow,
        int pleFormat, size_t rowBytes, int headDim, int tid) {
    if (pleFormat == FASTLLM_QWEN4_PLE_BF16) {
        for (int c = tid; c < headDim; c += blockDim.x) {
            const uint32_t bits = uint32_t(srcRow[2 * c]) | (uint32_t(srcRow[2 * c + 1]) << 8);
            dstRow[c] = __uint_as_float(bits << 16);
        }
        return;
    }
    if (pleFormat == FASTLLM_QWEN4_PLE_IQ4_NL) {
        if (headDim <= 512 && (reinterpret_cast<uintptr_t>(srcRow) & 1u) == 0u) {
            __shared__ uint16_t sRow[144]; // up to 288 bytes (headDim <= 512 -> 16 * 18 = 288B)
            const int nHalf = static_cast<int>(rowBytes >> 1);
            const uint16_t * __restrict__ src16 = reinterpret_cast<const uint16_t *>(srcRow);
            for (int i = tid; i < nHalf; i += blockDim.x) {
                sRow[i] = src16[i];
            }
            __syncthreads();
            const uint8_t *sBytes = reinterpret_cast<const uint8_t *>(sRow);
            for (int c = tid; c < headDim; c += blockDim.x) {
                const int blk = c >> 5;
                const int lane = c & 31;
                const float scale = __half2float(__ushort_as_half(sRow[blk * 9]));
                const uint8_t qb = sBytes[blk * 18 + 2 + (lane & 15)];
                const int nib = (lane < 16) ? (qb & 0x0Fu) : (qb >> 4);
                dstRow[c] = scale * static_cast<float>(kPleIq4NlValues[nib]);
            }
        } else {
            for (int c = tid; c < headDim; c += blockDim.x) {
                const int blk = c >> 5;
                const int lane = c & 31;
                const uint8_t *blkPtr = srcRow + static_cast<size_t>(blk) * 18u;
                float scale = 0.0f;
                if (lane == 0) {
                    const uint16_t raw = static_cast<uint16_t>(blkPtr[0]) | (static_cast<uint16_t>(blkPtr[1]) << 8);
                    scale = __half2float(__ushort_as_half(raw));
                }
                scale = __shfl_sync(0xffffffffu, scale, 0);
                const uint8_t qb = blkPtr[2 + (lane & 15)];
                const int nib = (lane < 16) ? (qb & 0x0Fu) : (qb >> 4);
                dstRow[c] = scale * static_cast<float>(kPleIq4NlValues[nib]);
            }
        }
        return;
    }
    if (pleFormat == FASTLLM_QWEN4_PLE_Q8_0) {
        if (headDim <= 256 && (reinterpret_cast<uintptr_t>(srcRow) & 1u) == 0u) {
            __shared__ uint16_t sRow[136]; // up to 272 bytes (headDim <= 256 -> 8 * 34 = 272B)
            const int nHalf = static_cast<int>(rowBytes >> 1);
            const uint16_t * __restrict__ src16 = reinterpret_cast<const uint16_t *>(srcRow);
            for (int i = tid; i < nHalf; i += blockDim.x) {
                sRow[i] = src16[i];
            }
            __syncthreads();
            const uint8_t *sBytes = reinterpret_cast<const uint8_t *>(sRow);
            for (int c = tid; c < headDim; c += blockDim.x) {
                const int blk = c >> 5;
                const int lane = c & 31;
                const uint16_t raw = sRow[blk * 17];
                const float scale = __half2float(__ushort_as_half(raw));
                const int8_t q = static_cast<int8_t>(sBytes[blk * 34 + 2 + lane]);
                dstRow[c] = scale * static_cast<float>(q);
            }
        } else {
            for (int c = tid; c < headDim; c += blockDim.x) {
                const int blk = c >> 5;
                const int lane = c & 31;
                const uint8_t *blkPtr = srcRow + static_cast<size_t>(blk) * 34u;
                float scale = 0.0f;
                if (lane == 0) {
                    const uint16_t raw = static_cast<uint16_t>(blkPtr[0]) | (static_cast<uint16_t>(blkPtr[1]) << 8);
                    scale = __half2float(__ushort_as_half(raw));
                }
                scale = __shfl_sync(0xffffffffu, scale, 0);
                const int8_t q = static_cast<int8_t>(blkPtr[2 + lane]);
                dstRow[c] = scale * static_cast<float>(q);
            }
        }
        return;
    }
    if (headDim == 256 && blockDim.x == 128 &&
        ((reinterpret_cast<uintptr_t>(srcRow) & 1u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(dstRow) & 7u) == 0u)) {
        const uint16_t pair = reinterpret_cast<const uint16_t *>(srcRow)[tid];
        reinterpret_cast<float2 *>(dstRow)[tid] = make_float2(fp8Lut[pair & 0xffu], fp8Lut[pair >> 8]);
    } else {
        for (int c = tid; c < headDim; c += blockDim.x) {
            dstRow[c] = fp8Lut[srcRow[c]];
        }
    }
}

__global__ __launch_bounds__(128)
void Qwen4GatherPinnedPleKernel(
        const int32_t * __restrict__ tokenIds,
        const int32_t * __restrict__ history,
        uint8_t *const * __restrict__ shardPtrs,
        const uint64_t * __restrict__ multipliers,
        const int64_t * __restrict__ headVocabSizes,
        const int64_t * __restrict__ headOffsets,
        const float * __restrict__ fp8Lut,
        float * __restrict__ output,
        int rows, int rowsPerShard, int shardCount,
        int ngramHeads, int headsPerNgram, int headDim, int eosToken,
        int pleFormat, size_t rowBytes) {
    const int head = blockIdx.x;
    const int row = blockIdx.y;
    const int tid = threadIdx.x;
    if (head >= ngramHeads || row >= rows) return;

    const int tok = tokenIds[row];
    const int p1 = (row >= 1) ? tokenIds[row - 1] : history[0];
    const int p2 = (row >= 1 && tokenIds[row - 1] == eosToken)
        ? eosToken
        : ((row >= 2) ? tokenIds[row - 2] : ((row == 1) ? history[0] : history[1]));
    const int shifted[3] = {tok, p1, p2};
    const int ngram = head / headsPerNgram + 2;
    uint64_t mixedBits = static_cast<uint64_t>(static_cast<int64_t>(shifted[0])) * multipliers[0];
    for (int pos = 1; pos < ngram; ++pos) {
        mixedBits ^= static_cast<uint64_t>(static_cast<int64_t>(shifted[pos])) * multipliers[pos];
    }
    const int64_t mixedSigned = static_cast<int64_t>(mixedBits);
    const int64_t vocab = headVocabSizes[head];
    int64_t rem = mixedSigned % vocab;
    if (rem < 0) rem += vocab;
    const int64_t hashRow = headOffsets[head] + rem;

    const int shardIdx = static_cast<int>(hashRow / rowsPerShard);
    const int localRow = static_cast<int>(hashRow % rowsPerShard);
    if (shardIdx < 0 || shardIdx >= shardCount || localRow < 0 || localRow >= rowsPerShard) return;

    const uint8_t * __restrict__ srcRow = shardPtrs[shardIdx] + static_cast<size_t>(localRow) * rowBytes;
    float * __restrict__ dstRow = output + (static_cast<size_t>(row) * ngramHeads + head) * headDim;
    decode_pinned_ple_row_generic(srcRow, fp8Lut, dstRow, pleFormat, rowBytes, headDim, tid);
}

// High-throughput coalesced PCIe pinned PLE gather for headDim==256, ngramHeads==8:
// 1 CTA (128 threads) handles all 8 heads of 1 token (8 subwarps x 16 lanes).
// Each 16-lane subwarp issues a single coalesced 256-byte (16 x uint4) PCIe read
// and decodes via __shared__ sLut[256] into 4 coalesced float4 HBM stores.
__global__ __launch_bounds__(128)
void Qwen4GatherPinnedPle256Kernel(
        const int32_t * __restrict__ tokenIds,
        const int32_t * __restrict__ history,
        uint8_t *const * __restrict__ shardPtrs,
        const uint64_t * __restrict__ multipliers,
        const int64_t * __restrict__ headVocabSizes,
        const int64_t * __restrict__ headOffsets,
        const float * __restrict__ fp8Lut,
        float * __restrict__ output,
        int rows, int rowsPerShard, int shardCount,
        int headsPerNgram, int eosToken) {
    __shared__ float sLut[256];
    __shared__ int sTok[3];
    const int tid = threadIdx.x;
    sLut[tid] = fp8Lut[tid];
    sLut[tid + 128] = fp8Lut[tid + 128];
    const int row = blockIdx.x;
    if (tid == 0 && row < rows) {
        const int tok = tokenIds[row];
        const int p1 = (row >= 1) ? tokenIds[row - 1] : history[0];
        const int p2 = (row >= 1 && tokenIds[row - 1] == eosToken)
            ? eosToken
            : ((row >= 2) ? tokenIds[row - 2] : ((row == 1) ? history[0] : history[1]));
        sTok[0] = tok;
        sTok[1] = p1;
        sTok[2] = p2;
    }
    __syncthreads();
    if (row >= rows) return;

    const int head = tid >> 4;     // 0..7
    const int lane16 = tid & 15;   // 0..15
    const int leader = (tid & 31) & ~15;
    const unsigned submask = 0xffffu << leader;

    uintptr_t srcPtrInt = 0;
    if (lane16 == 0) {
        const int ngram = head / headsPerNgram + 2;
        uint64_t mixedBits = static_cast<uint64_t>(static_cast<int64_t>(sTok[0])) * multipliers[0];
        for (int pos = 1; pos < ngram; ++pos) {
            mixedBits ^= static_cast<uint64_t>(static_cast<int64_t>(sTok[pos])) * multipliers[pos];
        }
        const int64_t mixedSigned = static_cast<int64_t>(mixedBits);
        const int64_t vocab = headVocabSizes[head];
        int64_t rem = mixedSigned % vocab;
        if (rem < 0) rem += vocab;
        const int64_t hashRow = headOffsets[head] + rem;
        const int shardIdx = static_cast<int>(hashRow / rowsPerShard);
        const int localRow = static_cast<int>(hashRow % rowsPerShard);
        if (shardIdx >= 0 && shardIdx < shardCount && localRow >= 0 && localRow < rowsPerShard) {
            srcPtrInt = reinterpret_cast<uintptr_t>(shardPtrs[shardIdx] + static_cast<size_t>(localRow) * 256u);
        }
    }
    const unsigned lo = __shfl_sync(submask, static_cast<unsigned>(srcPtrInt & 0xffffffffull), leader);
    const unsigned hi = __shfl_sync(submask, static_cast<unsigned>(srcPtrInt >> 32), leader);
    const uint4 *src4 = reinterpret_cast<const uint4 *>((static_cast<uintptr_t>(hi) << 32) | static_cast<uintptr_t>(lo));
    if (!src4) return;

    const uint4 packed = src4[lane16];
    float4 *dst4 = reinterpret_cast<float4 *>(output + (static_cast<size_t>(row) * 8 + head) * 256) + lane16 * 4;
    auto decode4 = [&](unsigned w) -> float4 {
        return make_float4(sLut[w & 0xffu], sLut[(w >> 8) & 0xffu], sLut[(w >> 16) & 0xffu], sLut[w >> 24]);
    };
    dst4[0] = decode4(packed.x);
    dst4[1] = decode4(packed.y);
    dst4[2] = decode4(packed.z);
    dst4[3] = decode4(packed.w);
}

// High-throughput coalesced PCIe pinned PLE gather for headDim==128, ngramHeads==16 (FP8_E4M3):
__global__ __launch_bounds__(128)
void Qwen4GatherPinnedPle128Kernel(
        const int32_t * __restrict__ tokenIds,
        const int32_t * __restrict__ history,
        uint8_t *const * __restrict__ shardPtrs,
        const uint64_t * __restrict__ multipliers,
        const int64_t * __restrict__ headVocabSizes,
        const int64_t * __restrict__ headOffsets,
        const float * __restrict__ fp8Lut,
        float * __restrict__ output,
        int rows, int rowsPerShard, int shardCount,
        int headsPerNgram, int eosToken) {
    // Each request owns a separate bigram/trigram history.
    tokenIds += size_t(blockIdx.y) * rows;
    history += size_t(blockIdx.y) * 2;
    output += size_t(blockIdx.y) * rows * 16 * 128;
    __shared__ float sLut[256];
    __shared__ int sTok[3];
    const int tid = threadIdx.x;
    sLut[tid] = fp8Lut[tid];
    sLut[tid + 128] = fp8Lut[tid + 128];
    const int row = blockIdx.x;
    if (tid == 0 && row < rows) {
        const int tok = tokenIds[row];
        const int p1 = (row >= 1) ? tokenIds[row - 1] : history[0];
        const int p2 = (row >= 1 && tokenIds[row - 1] == eosToken)
            ? eosToken
            : ((row >= 2) ? tokenIds[row - 2] : ((row == 1) ? history[0] : history[1]));
        sTok[0] = tok;
        sTok[1] = p1;
        sTok[2] = p2;
    }
    __syncthreads();
    if (row >= rows) return;

    const int head = tid >> 3;     // 0..15
    const int lane8 = tid & 7;     // 0..7
    const int leader = (tid & 31) & ~7;
    const unsigned submask = 0xffu << leader;

    uintptr_t srcPtrInt = 0;
    if (lane8 == 0) {
        const int ngram = head / headsPerNgram + 2;
        uint64_t mixedBits = static_cast<uint64_t>(static_cast<int64_t>(sTok[0])) * multipliers[0];
        for (int pos = 1; pos < ngram; ++pos) {
            mixedBits ^= static_cast<uint64_t>(static_cast<int64_t>(sTok[pos])) * multipliers[pos];
        }
        const int64_t mixedSigned = static_cast<int64_t>(mixedBits);
        const int64_t vocab = headVocabSizes[head];
        int64_t rem = mixedSigned % vocab;
        if (rem < 0) rem += vocab;
        const int64_t hashRow = headOffsets[head] + rem;
        const int shardIdx = static_cast<int>(hashRow / rowsPerShard);
        const int localRow = static_cast<int>(hashRow % rowsPerShard);
        if (shardIdx >= 0 && shardIdx < shardCount && localRow >= 0 && localRow < rowsPerShard) {
            srcPtrInt = reinterpret_cast<uintptr_t>(shardPtrs[shardIdx] + static_cast<size_t>(localRow) * 128u);
        }
    }
    const unsigned lo = __shfl_sync(submask, static_cast<unsigned>(srcPtrInt & 0xffffffffull), leader);
    const unsigned hi = __shfl_sync(submask, static_cast<unsigned>(srcPtrInt >> 32), leader);
    const uint4 *src4 = reinterpret_cast<const uint4 *>((static_cast<uintptr_t>(hi) << 32) | static_cast<uintptr_t>(lo));
    if (!src4) return;

    const uint4 packed = src4[lane8];
    float4 *dst4 = reinterpret_cast<float4 *>(output + (static_cast<size_t>(row) * 16 + head) * 128) + lane8 * 4;
    auto decode4 = [&](unsigned w) -> float4 {
        return make_float4(sLut[w & 0xffu], sLut[(w >> 8) & 0xffu], sLut[(w >> 16) & 0xffu], sLut[w >> 24]);
    };
    dst4[0] = decode4(packed.x);
    dst4[1] = decode4(packed.y);
    dst4[2] = decode4(packed.z);
    dst4[3] = decode4(packed.w);
}

// Fast HBM-to-HBM FP8 E4M3 -> FP16 LUT decode (16 bytes -> 32 bytes per thread).
__global__ __launch_bounds__(256)
void Qwen4DecodeRawFp8ToHalfKernel(
        const uint8_t * __restrict__ srcFp8,
        const float * __restrict__ fp8Lut,
        half * __restrict__ dstHalf,
        size_t totalVec16) {
    __shared__ half sLutH[256];
    const int tid = threadIdx.x;
    sLutH[tid] = __float2half_rn(fp8Lut[tid]);
    __syncthreads();

    const size_t idx = size_t(blockIdx.x) * blockDim.x + tid;
    if (idx >= totalVec16) return;
    const uint4 packed = reinterpret_cast<const uint4 *>(srcFp8)[idx];
    auto pack4 = [&](unsigned w) -> uint2 {
        half2 h0 = make_half2(sLutH[w & 0xffu], sLutH[(w >> 8) & 0xffu]);
        half2 h1 = make_half2(sLutH[(w >> 16) & 0xffu], sLutH[w >> 24]);
        return make_uint2(*reinterpret_cast<const unsigned *>(&h0), *reinterpret_cast<const unsigned *>(&h1));
    };
    const uint2 p0 = pack4(packed.x), p1 = pack4(packed.y);
    const uint2 p2 = pack4(packed.z), p3 = pack4(packed.w);
    uint4 *dst = reinterpret_cast<uint4 *>(dstHalf) + idx * 2;
    dst[0] = make_uint4(p0.x, p0.y, p1.x, p1.y);
    dst[1] = make_uint4(p2.x, p2.y, p3.x, p3.y);
}

// Fast HBM-to-HBM Q8_0 -> FP16 decode (34 bytes -> 32 halves per 8-lane group).
__global__ __launch_bounds__(256)
void Qwen4DecodeRawQ8ToHalfKernel(
        const uint8_t * __restrict__ srcQ8,
        half * __restrict__ dstHalf,
        size_t totalBlocks) {
    const size_t blk = (size_t(blockIdx.x) * blockDim.x + threadIdx.x) >> 3;
    if (blk >= totalBlocks) return;
    const int lane8 = threadIdx.x & 7;
    const uint8_t *bp = srcQ8 + blk * 34u;
    const uint16_t raw = static_cast<uint16_t>(bp[0]) | (static_cast<uint16_t>(bp[1]) << 8);
    const float scale = __half2float(__ushort_as_half(raw));
    const int8_t *q = reinterpret_cast<const int8_t *>(bp + 2 + lane8 * 4);
    const half2 h0 = __halves2half2(__float2half_rn(scale * static_cast<float>(q[0])),
                                    __float2half_rn(scale * static_cast<float>(q[1])));
    const half2 h1 = __halves2half2(__float2half_rn(scale * static_cast<float>(q[2])),
                                    __float2half_rn(scale * static_cast<float>(q[3])));
    reinterpret_cast<uint2 *>(dstHalf + blk * 32u)[lane8] =
        make_uint2(*reinterpret_cast<const unsigned *>(&h0), *reinterpret_cast<const unsigned *>(&h1));
}

// Fast HBM-to-HBM IQ4_NL -> FP16 decode (18 bytes -> 32 halves per 8-lane group).
__global__ __launch_bounds__(256)
void Qwen4DecodeRawIQ4NLToHalfKernel(
        const uint8_t * __restrict__ srcIq4,
        half * __restrict__ dstHalf,
        size_t totalBlocks) {
    const size_t blk = (size_t(blockIdx.x) * blockDim.x + threadIdx.x) >> 3;
    if (blk >= totalBlocks) return;
    const int lane8 = threadIdx.x & 7;
    const uint8_t *bp = srcIq4 + blk * 18u;
    const uint16_t raw = static_cast<uint16_t>(bp[0]) | (static_cast<uint16_t>(bp[1]) << 8);
    const float scale = __half2float(__ushort_as_half(raw));
    const uint8_t *q = bp + 2 + (lane8 & 3) * 4;
    half2 h0, h1;
    if (lane8 < 4) {
        h0 = __halves2half2(__float2half_rn(scale * static_cast<float>(kPleIq4NlValues[q[0] & 0x0Fu])),
                            __float2half_rn(scale * static_cast<float>(kPleIq4NlValues[q[1] & 0x0Fu])));
        h1 = __halves2half2(__float2half_rn(scale * static_cast<float>(kPleIq4NlValues[q[2] & 0x0Fu])),
                            __float2half_rn(scale * static_cast<float>(kPleIq4NlValues[q[3] & 0x0Fu])));
    } else {
        h0 = __halves2half2(__float2half_rn(scale * static_cast<float>(kPleIq4NlValues[q[0] >> 4])),
                            __float2half_rn(scale * static_cast<float>(kPleIq4NlValues[q[1] >> 4])));
        h1 = __halves2half2(__float2half_rn(scale * static_cast<float>(kPleIq4NlValues[q[2] >> 4])),
                            __float2half_rn(scale * static_cast<float>(kPleIq4NlValues[q[3] >> 4])));
    }
    reinterpret_cast<uint2 *>(dstHalf + blk * 32u)[lane8] =
        make_uint2(*reinterpret_cast<const unsigned *>(&h0), *reinterpret_cast<const unsigned *>(&h1));
}

// High-throughput coalesced PCIe pinned Q8_0 PLE gather for headDim==128, ngramHeads==16:
__global__ __launch_bounds__(128)
void Qwen4GatherPinnedPle128Q8Kernel(
        const int32_t * __restrict__ tokenIds,
        const int32_t * __restrict__ history,
        uint8_t *const * __restrict__ shardPtrs,
        const uint64_t * __restrict__ multipliers,
        const int64_t * __restrict__ headVocabSizes,
        const int64_t * __restrict__ headOffsets,
        float * __restrict__ output,
        int rows, int rowsPerShard, int shardCount,
        int headsPerNgram, int eosToken) {
    __shared__ int sTok[3];
    __shared__ uint64_t sRow[16][18];
    const int tid = threadIdx.x;
    const int row = blockIdx.x;
    if (tid == 0 && row < rows) {
        const int tok = tokenIds[row];
        const int p1 = (row >= 1) ? tokenIds[row - 1] : history[0];
        const int p2 = (row >= 1 && tokenIds[row - 1] == eosToken)
            ? eosToken
            : ((row >= 2) ? tokenIds[row - 2] : ((row == 1) ? history[0] : history[1]));
        sTok[0] = tok;
        sTok[1] = p1;
        sTok[2] = p2;
    }
    __syncthreads();
    if (row >= rows) return;

    const int head = tid >> 3;     // 0..15
    const int lane8 = tid & 7;     // 0..7
    const int leader = (tid & 31) & ~7;
    const unsigned submask = 0xffu << leader;

    uintptr_t srcPtrInt = 0;
    if (lane8 == 0) {
        const int ngram = head / headsPerNgram + 2;
        uint64_t mixedBits = static_cast<uint64_t>(static_cast<int64_t>(sTok[0])) * multipliers[0];
        for (int pos = 1; pos < ngram; ++pos) {
            mixedBits ^= static_cast<uint64_t>(static_cast<int64_t>(sTok[pos])) * multipliers[pos];
        }
        const int64_t mixedSigned = static_cast<int64_t>(mixedBits);
        const int64_t vocab = headVocabSizes[head];
        int64_t rem = mixedSigned % vocab;
        if (rem < 0) rem += vocab;
        const int64_t hashRow = headOffsets[head] + rem;
        const int shardIdx = static_cast<int>(hashRow / rowsPerShard);
        const int localRow = static_cast<int>(hashRow % rowsPerShard);
        if (shardIdx >= 0 && shardIdx < shardCount && localRow >= 0 && localRow < rowsPerShard) {
            srcPtrInt = reinterpret_cast<uintptr_t>(shardPtrs[shardIdx] + static_cast<size_t>(localRow) * 136u);
        }
    }
    const unsigned lo = __shfl_sync(submask, static_cast<unsigned>(srcPtrInt & 0xffffffffull), leader);
    const unsigned hi = __shfl_sync(submask, static_cast<unsigned>(srcPtrInt >> 32), leader);
    const uintptr_t ptr = (static_cast<uintptr_t>(hi) << 32) | static_cast<uintptr_t>(lo);
    if (!ptr) return;

    const int off8 = static_cast<int>((ptr >> 3) & 1u);
    const uint4 v128 = reinterpret_cast<const uint4 *>(ptr + static_cast<size_t>(off8) * 8u)[lane8];
    const uint64_t v8 = (lane8 == 0)
        ? *reinterpret_cast<const uint64_t *>(ptr + (off8 ? 0u : 128u))
        : 0ull;

    uint64_t *row64 = sRow[head];
    row64[off8 + lane8 * 2] = static_cast<uint64_t>(v128.x) | (static_cast<uint64_t>(v128.y) << 32);
    row64[off8 + lane8 * 2 + 1] = static_cast<uint64_t>(v128.z) | (static_cast<uint64_t>(v128.w) << 32);
    if (lane8 == 0) row64[off8 ? 0 : 16] = v8;
    __syncwarp(submask);

    const uint16_t *s16 = reinterpret_cast<const uint16_t *>(row64);
    const int8_t *s8 = reinterpret_cast<const int8_t *>(row64);
    float4 *dst4 = reinterpret_cast<float4 *>(output + (static_cast<size_t>(row) * 16 + head) * 128);
#pragma unroll
    for (int blk = 0; blk < 4; ++blk) {
        const float scale = __half2float(__ushort_as_half(s16[blk * 17]));
        const int8_t *q = s8 + blk * 34 + 2 + lane8 * 4;
        dst4[blk * 8 + lane8] = make_float4(
            scale * static_cast<float>(q[0]),
            scale * static_cast<float>(q[1]),
            scale * static_cast<float>(q[2]),
            scale * static_cast<float>(q[3]));
    }
}

// Coalesced PCIe pinned BF16 PLE gather for headDim==128, ngramHeads==16:
// 1 CTA (128 threads) handles all 16 heads of 1 token (16 subwarps x 8 lanes).
// Each 8-lane subwarp issues two coalesced 128-byte (8 x uint4) PCIe reads for
// the 256-byte BF16 row and writes 4 coalesced float4 HBM stores.
__global__ __launch_bounds__(128)
void Qwen4GatherPinnedPle128Bf16Kernel(
        const int32_t * __restrict__ tokenIds,
        const int32_t * __restrict__ history,
        uint8_t *const * __restrict__ shardPtrs,
        const uint64_t * __restrict__ multipliers,
        const int64_t * __restrict__ headVocabSizes,
        const int64_t * __restrict__ headOffsets,
        float * __restrict__ output,
        int rows, int rowsPerShard, int shardCount,
        int headsPerNgram, int eosToken) {
    __shared__ int sTok[3];
    const int tid = threadIdx.x;
    const int row = blockIdx.x;
    if (tid == 0 && row < rows) {
        const int tok = tokenIds[row];
        const int p1 = (row >= 1) ? tokenIds[row - 1] : history[0];
        const int p2 = (row >= 1 && tokenIds[row - 1] == eosToken)
            ? eosToken
            : ((row >= 2) ? tokenIds[row - 2] : ((row == 1) ? history[0] : history[1]));
        sTok[0] = tok; sTok[1] = p1; sTok[2] = p2;
    }
    __syncthreads();
    if (row >= rows) return;

    const int head = tid >> 3;     // 0..15
    const int lane8 = tid & 7;     // 0..7
    const int leader = (tid & 31) & ~7;
    const unsigned submask = 0xffu << leader;

    uintptr_t srcPtrInt = 0;
    if (lane8 == 0) {
        const int ngram = head / headsPerNgram + 2;
        uint64_t mixedBits = static_cast<uint64_t>(static_cast<int64_t>(sTok[0])) * multipliers[0];
        for (int pos = 1; pos < ngram; ++pos) {
            mixedBits ^= static_cast<uint64_t>(static_cast<int64_t>(sTok[pos])) * multipliers[pos];
        }
        const int64_t mixedSigned = static_cast<int64_t>(mixedBits);
        const int64_t vocab = headVocabSizes[head];
        int64_t rem = mixedSigned % vocab;
        if (rem < 0) rem += vocab;
        const int64_t hashRow = headOffsets[head] + rem;
        const int shardIdx = static_cast<int>(hashRow / rowsPerShard);
        const int localRow = static_cast<int>(hashRow % rowsPerShard);
        if (shardIdx >= 0 && shardIdx < shardCount && localRow >= 0 && localRow < rowsPerShard) {
            srcPtrInt = reinterpret_cast<uintptr_t>(shardPtrs[shardIdx] + static_cast<size_t>(localRow) * 256u);
        }
    }
    const unsigned lo = __shfl_sync(submask, static_cast<unsigned>(srcPtrInt & 0xffffffffull), leader);
    const unsigned hi = __shfl_sync(submask, static_cast<unsigned>(srcPtrInt >> 32), leader);
    const uintptr_t ptr = (static_cast<uintptr_t>(hi) << 32) | static_cast<uintptr_t>(lo);
    if (!ptr) return;

    const uint4 *src4 = reinterpret_cast<const uint4 *>(ptr);
    const uint4 v0 = src4[lane8];
    const uint4 v1 = src4[lane8 + 8];
    float4 *dst4 = reinterpret_cast<float4 *>(output + (static_cast<size_t>(row) * 16 + head) * 128);
    auto store8 = [&](const uint4 &v, int outPairIdx) {
        const __nv_bfloat162 *b2 = reinterpret_cast<const __nv_bfloat162 *>(&v);
        const float2 f0 = __bfloat1622float2(b2[0]);
        const float2 f1 = __bfloat1622float2(b2[1]);
        const float2 f2 = __bfloat1622float2(b2[2]);
        const float2 f3 = __bfloat1622float2(b2[3]);
        dst4[outPairIdx]     = make_float4(f0.x, f0.y, f1.x, f1.y);
        dst4[outPairIdx + 1] = make_float4(f2.x, f2.y, f3.x, f3.y);
    };
    store8(v0, lane8 * 2);
    store8(v1, (lane8 + 8) * 2);
}

// High-throughput coalesced PCIe pinned IQ4_NL PLE gather for headDim==128, ngramHeads==16:
// 1 CTA (128 threads) handles all 16 heads of 1 token (16 subwarps x 8 lanes).
// Each 72-byte IQ4_NL row (4 blocks x 18 bytes, 8-byte aligned) is fetched strictly within [0..71]
// via one 16B-aligned coalesced 64B PCIe read (lanes 0..3 uint4) + one 8B read (lane 4 uint64),
// then unpacked into 4 coalesced 128B float4 HBM stores per head.
template <typename Output>
__global__ __launch_bounds__(128)
void Qwen4GatherPinnedPle128IQ4NLKernel(
        const int32_t * __restrict__ tokenIds,
        const int32_t * __restrict__ history,
        uint8_t *const * __restrict__ shardPtrs,
        const uint64_t * __restrict__ multipliers,
        const int64_t * __restrict__ headVocabSizes,
        const int64_t * __restrict__ headOffsets,
        Output * __restrict__ output,
        int rows, int rowsPerShard, int shardCount,
        int headsPerNgram, int eosToken) {
    __shared__ int sTok[3];
    __shared__ uint64_t sRow[16][10];
    const int tid = threadIdx.x;
    const int row = blockIdx.x;
    if (tid == 0 && row < rows) {
        const int tok = tokenIds[row];
        const int p1 = (row >= 1) ? tokenIds[row - 1] : history[0];
        const int p2 = (row >= 1 && tokenIds[row - 1] == eosToken)
            ? eosToken
            : ((row >= 2) ? tokenIds[row - 2] : ((row == 1) ? history[0] : history[1]));
        sTok[0] = tok;
        sTok[1] = p1;
        sTok[2] = p2;
    }
    __syncthreads();
    if (row >= rows) return;

    const int head = tid >> 3;
    const int lane8 = tid & 7;
    const int leader = (tid & 31) & ~7;
    const unsigned submask = 0xffu << leader;

    uintptr_t srcPtrInt = 0;
    if (lane8 == 0) {
        const int ngram = head / headsPerNgram + 2;
        uint64_t mixedBits = static_cast<uint64_t>(static_cast<int64_t>(sTok[0])) * multipliers[0];
        for (int pos = 1; pos < ngram; ++pos) {
            mixedBits ^= static_cast<uint64_t>(static_cast<int64_t>(sTok[pos])) * multipliers[pos];
        }
        const int64_t mixedSigned = static_cast<int64_t>(mixedBits);
        const int64_t vocab = headVocabSizes[head];
        int64_t rem = mixedSigned % vocab;
        if (rem < 0) rem += vocab;
        const int64_t hashRow = headOffsets[head] + rem;
        const int shardIdx = static_cast<int>(hashRow / rowsPerShard);
        const int localRow = static_cast<int>(hashRow % rowsPerShard);
        if (shardIdx >= 0 && shardIdx < shardCount && localRow >= 0 && localRow < rowsPerShard) {
            srcPtrInt = reinterpret_cast<uintptr_t>(shardPtrs[shardIdx] + static_cast<size_t>(localRow) * 72u);
        }
    }
    const unsigned lo = __shfl_sync(submask, static_cast<unsigned>(srcPtrInt & 0xffffffffull), leader);
    const unsigned hi = __shfl_sync(submask, static_cast<unsigned>(srcPtrInt >> 32), leader);
    const uintptr_t ptr = (static_cast<uintptr_t>(hi) << 32) | static_cast<uintptr_t>(lo);
    if (!ptr) return;

    const int off8 = static_cast<int>((ptr >> 3) & 1u);
    uint64_t *row64 = sRow[head];
    if (lane8 < 4) {
        const uint4 v = reinterpret_cast<const uint4 *>(ptr + static_cast<size_t>(off8) * 8u)[lane8];
        row64[off8 + lane8 * 2] = static_cast<uint64_t>(v.x) | (static_cast<uint64_t>(v.y) << 32);
        row64[off8 + lane8 * 2 + 1] = static_cast<uint64_t>(v.z) | (static_cast<uint64_t>(v.w) << 32);
    } else if (lane8 == 4) {
        row64[off8 ? 0 : 8] = *reinterpret_cast<const uint64_t *>(ptr + (off8 ? 0u : 64u));
    }
    __syncwarp(submask);

    const uint16_t *s16 = reinterpret_cast<const uint16_t *>(row64);
    const uint8_t *s8 = reinterpret_cast<const uint8_t *>(row64);
    Output *dst = output + (static_cast<size_t>(row) * 16 + head) * 128;
    const int qOff = (lane8 & 3) * 4;
    const bool hiNib = (lane8 >= 4);
#pragma unroll
    for (int blk = 0; blk < 4; ++blk) {
        const float scale = __half2float(__ushort_as_half(s16[blk * 9]));
        const uint8_t *q = s8 + blk * 18 + 2 + qOff;
        const int i0 = hiNib ? (q[0] >> 4) : (q[0] & 0x0Fu);
        const int i1 = hiNib ? (q[1] >> 4) : (q[1] & 0x0Fu);
        const int i2 = hiNib ? (q[2] >> 4) : (q[2] & 0x0Fu);
        const int i3 = hiNib ? (q[3] >> 4) : (q[3] & 0x0Fu);
        const float4 v = make_float4(scale * kPleIq4NlValues[i0], scale * kPleIq4NlValues[i1],
                                     scale * kPleIq4NlValues[i2], scale * kPleIq4NlValues[i3]);
        if constexpr (std::is_same<Output, float>::value) {
            reinterpret_cast<float4 *>(dst)[blk * 8 + lane8] = v;
        } else {
            const half2 lo = __floats2half2_rn(v.x, v.y);
            const half2 hi = __floats2half2_rn(v.z, v.w);
            half2 *pairs = reinterpret_cast<half2 *>(dst) + 2 * (blk * 8 + lane8);
            pairs[0] = lo;
            pairs[1] = hi;
        }
    }
}

static std::mutex g_fastllmPinnedPleRegMutex;
} // namespace

void FastllmCudaQwen4DestroyPinnedPle(void *opaque) {
    auto *ctx = static_cast<FastllmQwen4PinnedPleContext *>(opaque);
    if (!ctx) return;
    int prevDev = -1;
    cudaGetDevice(&prevDev);
    if (ctx->device >= 0) cudaSetDevice(ctx->device);
    if (ctx->dShardPtrs) cudaFree(ctx->dShardPtrs);
    if (ctx->dMultipliers) cudaFree(ctx->dMultipliers);
    if (ctx->dHeadVocabSizes) cudaFree(ctx->dHeadVocabSizes);
    if (ctx->dHeadOffsets) cudaFree(ctx->dHeadOffsets);
    if (ctx->dFp8Lut) cudaFree(ctx->dFp8Lut);
    {
        std::unique_lock<std::mutex> lk(ctx->poolMu);
        ctx->doneCv.wait(lk, [&]() { return ctx->dmaReady; });
        ctx->stopPool = true;
        ctx->poolCv.notify_all();
    }
    for (auto &th : ctx->workers) {
        if (th.joinable()) th.join();
    }
    ctx->workers.clear();
    if (ctx->asyncStream) cudaStreamSynchronize(ctx->asyncStream);
    if (ctx->asyncDoneEvent) cudaEventDestroy(ctx->asyncDoneEvent);
    if (ctx->dRawConsumedEvent) cudaEventDestroy(ctx->dRawConsumedEvent);
    if (ctx->asyncStream) cudaStreamDestroy(ctx->asyncStream);
    if (ctx->dRaw) cudaFree(ctx->dRaw);
    if (ctx->hRawPinned) cudaFreeHost(ctx->hRawPinned);
    if (ctx->dAsyncTok) cudaFree(ctx->dAsyncTok);
    if (ctx->hAsyncTokPinned) cudaFreeHost(ctx->hAsyncTokPinned);
    for (int i = 0; i < FastllmQwen4PinnedPleContext::kDirectRingSlots; ++i) {
        if (ctx->directRingEvents[i]) {
            if (ctx->directRingArmed[i]) cudaEventSynchronize(ctx->directRingEvents[i]);
            cudaEventDestroy(ctx->directRingEvents[i]);
        }
    }
    if (ctx->directLargeEvent) {
        if (ctx->directLargeArmed) cudaEventSynchronize(ctx->directLargeEvent);
        cudaEventDestroy(ctx->directLargeEvent);
    }
    if (ctx->dDirectRing) cudaFree(ctx->dDirectRing);
    if (ctx->hDirectRing) cudaFreeHost(ctx->hDirectRing);
    if (ctx->dDirectLarge) cudaFree(ctx->dDirectLarge);
    if (ctx->hDirectLarge) cudaFreeHost(ctx->hDirectLarge);
    {
        std::lock_guard<std::mutex> regLock(g_fastllmPinnedPleRegMutex);
        for (void *p : ctx->registeredHostPtrs) {
            cudaHostUnregister(p);
        }
    }
    if (prevDev >= 0) cudaSetDevice(prevDev);
    delete ctx;
}

void *FastllmCudaQwen4CreatePinnedPle(
        int device,
        const void *const *hostShards, const size_t *shardBytes, int shardCount,
        int rowsPerShard, int ngramHeads, int headsPerNgram, int ngramHeadDim, int eosToken,
        const uint64_t *multipliers, int multCount,
        const int64_t *headVocabSizes, const int64_t *headOffsets,
        int pleFormat, size_t rowBytes, const float *fp8Lut256) {
    if (!hostShards || !shardBytes || shardCount <= 0 || rowsPerShard <= 0 ||
        ngramHeads <= 0 || headsPerNgram <= 0 || ngramHeadDim <= 0 ||
        !multipliers || multCount < 3 || !headVocabSizes || !headOffsets) {
        return nullptr;
    }
    size_t expectedRowBytes = 0;
    if (pleFormat == FASTLLM_QWEN4_PLE_BF16) {
        expectedRowBytes = size_t(ngramHeadDim) * sizeof(uint16_t);
    } else if (pleFormat == FASTLLM_QWEN4_PLE_FP8_E4M3) {
        if (!fp8Lut256) return nullptr;
        expectedRowBytes = static_cast<size_t>(ngramHeadDim);
    } else if (pleFormat == FASTLLM_QWEN4_PLE_Q8_0) {
        if ((ngramHeadDim % 32) != 0) return nullptr;
        expectedRowBytes = (static_cast<size_t>(ngramHeadDim) / 32u) * 34u;
    } else if (pleFormat == FASTLLM_QWEN4_PLE_IQ4_NL) {
        if ((ngramHeadDim % 32) != 0) return nullptr;
        expectedRowBytes = (static_cast<size_t>(ngramHeadDim) / 32u) * 18u;
    } else {
        return nullptr;
    }
    if (rowBytes != expectedRowBytes) return nullptr;
    const size_t minShardBytes = static_cast<size_t>(rowsPerShard) * rowBytes;
    for (int i = 0; i < shardCount; ++i) {
        if (!hostShards[i] || shardBytes[i] < minShardBytes) return nullptr;
    }

    int prevDev = -1;
    cudaGetDevice(&prevDev);
    if (cudaSetDevice(device) != cudaSuccess) return nullptr;
    int canMapHostMemory = 0, readOnlySupported = 0;
    if (cudaDeviceGetAttribute(&canMapHostMemory, cudaDevAttrCanMapHostMemory, device) != cudaSuccess ||
        !canMapHostMemory ||
        cudaDeviceGetAttribute(&readOnlySupported, cudaDevAttrHostRegisterReadOnlySupported, device) != cudaSuccess) {
        cudaGetLastError();
        if (prevDev >= 0) cudaSetDevice(prevDev);
        return nullptr;
    }
    // Mapped host memory and read-only registration are separate capabilities.
    const unsigned registerFlags = cudaHostRegisterMapped | (readOnlySupported ? cudaHostRegisterReadOnly : 0u);
    auto *ctx = new FastllmQwen4PinnedPleContext();
    ctx->device = device;
    ctx->shardCount = shardCount;
    ctx->rowsPerShard = rowsPerShard;
    ctx->ngramHeads = ngramHeads;
    ctx->headsPerNgram = headsPerNgram;
    ctx->ngramHeadDim = ngramHeadDim;
    ctx->eosToken = eosToken;
    ctx->pleFormat = pleFormat;
    ctx->rowBytes = rowBytes;
    ctx->hShardPtrs.resize(shardCount);
    for (int i = 0; i < shardCount; ++i) ctx->hShardPtrs[i] = static_cast<const uint8_t *>(hostShards[i]);
    ctx->hMultipliers[0] = multipliers[0];
    ctx->hMultipliers[1] = multipliers[1];
    ctx->hMultipliers[2] = multipliers[2];
    ctx->hHeadVocabSizes.assign(headVocabSizes, headVocabSizes + ngramHeads);
    ctx->hHeadOffsets.assign(headOffsets, headOffsets + ngramHeads);

    std::vector<uint8_t *> devPtrs(shardCount, nullptr);
    bool ok = true;
    {
    std::lock_guard<std::mutex> regLock(g_fastllmPinnedPleRegMutex);
    for (int i = 0; i < shardCount; ++i) {
        void *hPtr = const_cast<void *>(hostShards[i]);
        cudaError_t rc = cudaHostRegister(hPtr, shardBytes[i], registerFlags);
        if (rc == cudaSuccess) {
            ctx->registeredHostPtrs.push_back(hPtr);
        } else if (rc == cudaErrorHostMemoryAlreadyRegistered) {
            cudaGetLastError();
        } else {
            cudaGetLastError();
            ok = false;
            break;
        }
        void *dPtr = nullptr;
        if (cudaHostGetDevicePointer(&dPtr, hPtr, 0) != cudaSuccess || !dPtr) {
            cudaGetLastError();
            ok = false;
            break;
        }
        if ((reinterpret_cast<uintptr_t>(dPtr) & 15u) != 0u) {
            ctx->shardsAligned16 = false;
        }
        if ((reinterpret_cast<uintptr_t>(dPtr) & 7u) != 0u) {
            ctx->shardsAligned8 = false;
        }
        devPtrs[i] = static_cast<uint8_t *>(dPtr);
    }
    }
    const bool needLut = (pleFormat == FASTLLM_QWEN4_PLE_FP8_E4M3);
    if (ok) {
        if (cudaMalloc(&ctx->dShardPtrs, size_t(shardCount) * sizeof(uint8_t *)) != cudaSuccess ||
            cudaMalloc(&ctx->dMultipliers, size_t(multCount) * sizeof(uint64_t)) != cudaSuccess ||
            cudaMalloc(&ctx->dHeadVocabSizes, size_t(ngramHeads) * sizeof(int64_t)) != cudaSuccess ||
            cudaMalloc(&ctx->dHeadOffsets, size_t(ngramHeads) * sizeof(int64_t)) != cudaSuccess ||
            (needLut && cudaMalloc(&ctx->dFp8Lut, 256 * sizeof(float)) != cudaSuccess) ||
            cudaMemcpy(ctx->dShardPtrs, devPtrs.data(), size_t(shardCount) * sizeof(uint8_t *), cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(ctx->dMultipliers, multipliers, size_t(multCount) * sizeof(uint64_t), cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(ctx->dHeadVocabSizes, headVocabSizes, size_t(ngramHeads) * sizeof(int64_t), cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(ctx->dHeadOffsets, headOffsets, size_t(ngramHeads) * sizeof(int64_t), cudaMemcpyHostToDevice) != cudaSuccess ||
            (needLut && cudaMemcpy(ctx->dFp8Lut, fp8Lut256, 256 * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess)) {
            cudaGetLastError();
            ok = false;
        }
    }
    if (prevDev >= 0) cudaSetDevice(prevDev);
    if (!ok) {
        FastllmCudaQwen4DestroyPinnedPle(ctx);
        return nullptr;
    }
    return ctx;
}

bool FastllmCudaQwen4GatherPinnedPle(void *opaque, const void *tokenIdsDevice, const void *historyDevice,
                                     void *outputDevice, int rows, int requests) {
    auto *ctx = static_cast<FastllmQwen4PinnedPleContext *>(opaque);
    if (!ctx || !tokenIdsDevice || !historyDevice || !outputDevice || rows <= 0 || rows > 65535) return false;
    const bool outAligned16 = (reinterpret_cast<uintptr_t>(outputDevice) & 15u) == 0u;
    const bool allowSmallGridPle = (rows >= 32 || ((FastllmCudaRuntimeArch() == 70 || FastllmCudaRuntimeArch() == 120) && rows <= 16));
    if (requests < 1) return false;
    if (requests > 1 && !(ctx->pleFormat == FASTLLM_QWEN4_PLE_FP8_E4M3 &&
            ctx->shardsAligned16 && allowSmallGridPle && outAligned16 &&
            ctx->ngramHeadDim == 128 && ctx->ngramHeads == 16 && requests <= 65535)) {
        for (int i = 0; i < requests; ++i) {
            if (!FastllmCudaQwen4GatherPinnedPle(opaque,
                    static_cast<const int32_t *>(tokenIdsDevice) + size_t(i) * rows,
                    static_cast<const int32_t *>(historyDevice) + size_t(i) * 2,
                    static_cast<float *>(outputDevice) + size_t(i) * rows * ctx->ngramHeads * ctx->ngramHeadDim,
                    rows, 1)) return false;
        }
        return true;
    }
    if (ctx->pleFormat == FASTLLM_QWEN4_PLE_BF16 && ctx->shardsAligned16 &&
        ctx->ngramHeadDim == 128 && ctx->ngramHeads == 16 && outAligned16) {
        Qwen4GatherPinnedPle128Bf16Kernel<<<rows, 128, 0, cudaStreamPerThread>>>(
            static_cast<const int32_t *>(tokenIdsDevice),
            static_cast<const int32_t *>(historyDevice),
            ctx->dShardPtrs, ctx->dMultipliers, ctx->dHeadVocabSizes, ctx->dHeadOffsets,
            static_cast<float *>(outputDevice),
            rows, ctx->rowsPerShard, ctx->shardCount,
            ctx->headsPerNgram, ctx->eosToken);
        return cudaGetLastError() == cudaSuccess;
    }
    if (ctx->pleFormat == FASTLLM_QWEN4_PLE_IQ4_NL && ctx->shardsAligned8 && rows >= 8 &&
        ctx->ngramHeadDim == 128 && ctx->ngramHeads == 16 && outAligned16) {
        Qwen4GatherPinnedPle128IQ4NLKernel<<<rows, 128, 0, cudaStreamPerThread>>>(
            static_cast<const int32_t *>(tokenIdsDevice),
            static_cast<const int32_t *>(historyDevice),
            ctx->dShardPtrs, ctx->dMultipliers, ctx->dHeadVocabSizes, ctx->dHeadOffsets,
            static_cast<float *>(outputDevice),
            rows, ctx->rowsPerShard, ctx->shardCount,
            ctx->headsPerNgram, ctx->eosToken);
        return cudaGetLastError() == cudaSuccess;
    }
    if (ctx->pleFormat == FASTLLM_QWEN4_PLE_Q8_0 && ctx->shardsAligned16 && allowSmallGridPle &&
        ctx->ngramHeadDim == 128 && ctx->ngramHeads == 16 && outAligned16) {
        Qwen4GatherPinnedPle128Q8Kernel<<<rows, 128, 0, cudaStreamPerThread>>>(
            static_cast<const int32_t *>(tokenIdsDevice),
            static_cast<const int32_t *>(historyDevice),
            ctx->dShardPtrs, ctx->dMultipliers, ctx->dHeadVocabSizes, ctx->dHeadOffsets,
            static_cast<float *>(outputDevice),
            rows, ctx->rowsPerShard, ctx->shardCount,
            ctx->headsPerNgram, ctx->eosToken);
        return cudaGetLastError() == cudaSuccess;
    }
    if (ctx->pleFormat == FASTLLM_QWEN4_PLE_FP8_E4M3 && ctx->shardsAligned16 && allowSmallGridPle && outAligned16) {
        if (ctx->ngramHeadDim == 128 && ctx->ngramHeads == 16) {
            Qwen4GatherPinnedPle128Kernel<<<dim3(rows, requests), 128, 0, cudaStreamPerThread>>>(
                static_cast<const int32_t *>(tokenIdsDevice),
                static_cast<const int32_t *>(historyDevice),
                ctx->dShardPtrs, ctx->dMultipliers, ctx->dHeadVocabSizes, ctx->dHeadOffsets, ctx->dFp8Lut,
                static_cast<float *>(outputDevice),
                rows, ctx->rowsPerShard, ctx->shardCount,
                ctx->headsPerNgram, ctx->eosToken);
            return cudaGetLastError() == cudaSuccess;
        }
        if (ctx->ngramHeadDim == 256 && ctx->ngramHeads == 8) {
            Qwen4GatherPinnedPle256Kernel<<<rows, 128, 0, cudaStreamPerThread>>>(
                static_cast<const int32_t *>(tokenIdsDevice),
                static_cast<const int32_t *>(historyDevice),
                ctx->dShardPtrs, ctx->dMultipliers, ctx->dHeadVocabSizes, ctx->dHeadOffsets, ctx->dFp8Lut,
                static_cast<float *>(outputDevice),
                rows, ctx->rowsPerShard, ctx->shardCount,
                ctx->headsPerNgram, ctx->eosToken);
            return cudaGetLastError() == cudaSuccess;
        }
    }
    Qwen4GatherPinnedPleKernel<<<dim3(ctx->ngramHeads, rows), 128, 0, cudaStreamPerThread>>>(
        static_cast<const int32_t *>(tokenIdsDevice),
        static_cast<const int32_t *>(historyDevice),
        ctx->dShardPtrs, ctx->dMultipliers, ctx->dHeadVocabSizes, ctx->dHeadOffsets, ctx->dFp8Lut,
        static_cast<float *>(outputDevice),
        rows, ctx->rowsPerShard, ctx->shardCount,
        ctx->ngramHeads, ctx->headsPerNgram, ctx->ngramHeadDim, ctx->eosToken,
        ctx->pleFormat, ctx->rowBytes);
    return cudaGetLastError() == cudaSuccess;
}

bool FastllmCudaQwen4GatherPinnedPleFromHost(void *opaque, const int32_t *hostTokens, int32_t p1, int32_t p2,
                                             void *outputDevice, int rows) {
    auto *ctx = static_cast<FastllmQwen4PinnedPleContext *>(opaque);
    if (!ctx || !hostTokens || !outputDevice || rows <= 0 || rows > 65535) return false;
    const size_t totalInts = static_cast<size_t>(rows) + 2u;
    const size_t copyBytes = totalInts * sizeof(int32_t);
    std::lock_guard<std::mutex> lk(ctx->directMu);
    auto gather = [&](int32_t *host, int32_t *device, cudaEvent_t event, bool &armed) {
        host[0] = p1;
        host[1] = p2;
        std::memcpy(host + 2, hostTokens, size_t(rows) * sizeof(int32_t));
        if (cudaMemcpyAsync(device, host, copyBytes, cudaMemcpyHostToDevice, cudaStreamPerThread) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        const bool ok = FastllmCudaQwen4GatherPinnedPle(opaque, device + 2, device, outputDevice, rows);
        if (cudaEventRecord(event, cudaStreamPerThread) != cudaSuccess) {
            cudaGetLastError();
            cudaStreamSynchronize(cudaStreamPerThread);
            return false;
        }
        armed = true;
        return ok;
    };
    if (totalInts <= FastllmQwen4PinnedPleContext::kDirectRingMaxInts) {
        if (!ctx->hDirectRing) {
            const size_t ringBytes = static_cast<size_t>(FastllmQwen4PinnedPleContext::kDirectRingSlots) *
                FastllmQwen4PinnedPleContext::kDirectRingMaxInts * sizeof(int32_t);
            if (cudaHostAlloc(&ctx->hDirectRing, ringBytes, cudaHostAllocDefault) != cudaSuccess ||
                cudaMalloc(&ctx->dDirectRing, ringBytes) != cudaSuccess) {
                cudaGetLastError();
                if (ctx->dDirectRing) { cudaFree(ctx->dDirectRing); ctx->dDirectRing = nullptr; }
                if (ctx->hDirectRing) { cudaFreeHost(ctx->hDirectRing); ctx->hDirectRing = nullptr; }
                return false;
            }
            for (auto &event : ctx->directRingEvents) {
                if (cudaEventCreateWithFlags(&event, cudaEventDisableTiming) == cudaSuccess) continue;
                cudaGetLastError();
                for (auto &created : ctx->directRingEvents) {
                    if (created) cudaEventDestroy(created);
                    created = nullptr;
                }
                cudaFree(ctx->dDirectRing);
                cudaFreeHost(ctx->hDirectRing);
                ctx->dDirectRing = nullptr;
                ctx->hDirectRing = nullptr;
                return false;
            }
        }
        const int slot = ctx->directRingCursor;
        ctx->directRingCursor = (slot + 1) % FastllmQwen4PinnedPleContext::kDirectRingSlots;
        auto &event = ctx->directRingEvents[slot];
        if (ctx->directRingArmed[slot]) {
            if (cudaEventSynchronize(event) != cudaSuccess) return false;
            ctx->directRingArmed[slot] = false;
        }
        const size_t slotOff = static_cast<size_t>(slot) * FastllmQwen4PinnedPleContext::kDirectRingMaxInts;
        int32_t *hSlot = ctx->hDirectRing + slotOff;
        int32_t *dSlot = ctx->dDirectRing + slotOff;
        return gather(hSlot, dSlot, event, ctx->directRingArmed[slot]);
    }
    if (ctx->directLargeArmed) {
        if (cudaEventSynchronize(ctx->directLargeEvent) != cudaSuccess) return false;
        ctx->directLargeArmed = false;
    }
    if (totalInts > ctx->directLargeCap) {
        const size_t newCap = std::max<size_t>(totalInts, 1024u);
        if (ctx->dDirectLarge) { cudaFree(ctx->dDirectLarge); ctx->dDirectLarge = nullptr; }
        if (ctx->hDirectLarge) { cudaFreeHost(ctx->hDirectLarge); ctx->hDirectLarge = nullptr; }
        ctx->directLargeCap = 0;
        if (cudaHostAlloc(&ctx->hDirectLarge, newCap * sizeof(int32_t), cudaHostAllocDefault) != cudaSuccess ||
            cudaMalloc(&ctx->dDirectLarge, newCap * sizeof(int32_t)) != cudaSuccess) {
            cudaGetLastError();
            if (ctx->dDirectLarge) { cudaFree(ctx->dDirectLarge); ctx->dDirectLarge = nullptr; }
            if (ctx->hDirectLarge) { cudaFreeHost(ctx->hDirectLarge); ctx->hDirectLarge = nullptr; }
            return false;
        }
        if (!ctx->directLargeEvent &&
            cudaEventCreateWithFlags(&ctx->directLargeEvent, cudaEventDisableTiming) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        ctx->directLargeCap = newCap;
    }
    return gather(ctx->hDirectLarge, ctx->dDirectLarge, ctx->directLargeEvent, ctx->directLargeArmed);
}

namespace {
__global__ __launch_bounds__(128)
void Qwen4GatherPinnedPleIndependentKernel(
        const int32_t * __restrict__ tokenIds,
        const int32_t * __restrict__ history,
        uint8_t *const * __restrict__ shardPtrs,
        const uint64_t * __restrict__ multipliers,
        const int64_t * __restrict__ headVocabSizes,
        const int64_t * __restrict__ headOffsets,
        const float * __restrict__ fp8Lut,
        float * __restrict__ output,
        int rows, int rowsPerShard, int shardCount,
        int ngramHeads, int headsPerNgram, int headDim,
        int pleFormat, size_t rowBytes) {
    const int head = blockIdx.x;
    const int row = blockIdx.y;
    const int tid = threadIdx.x;
    if (head >= ngramHeads || row >= rows) return;

    const int shifted[3] = {tokenIds[row], history[2 * row], history[2 * row + 1]};
    const int ngram = head / headsPerNgram + 2;
    uint64_t mixedBits = static_cast<uint64_t>(static_cast<int64_t>(shifted[0])) * multipliers[0];
    for (int pos = 1; pos < ngram; ++pos) {
        mixedBits ^= static_cast<uint64_t>(static_cast<int64_t>(shifted[pos])) * multipliers[pos];
    }
    const int64_t mixedSigned = static_cast<int64_t>(mixedBits);
    const int64_t vocab = headVocabSizes[head];
    int64_t rem = mixedSigned % vocab;
    if (rem < 0) rem += vocab;
    const int64_t hashRow = headOffsets[head] + rem;

    const int shardIdx = static_cast<int>(hashRow / rowsPerShard);
    const int localRow = static_cast<int>(hashRow % rowsPerShard);
    if (shardIdx < 0 || shardIdx >= shardCount || localRow < 0 || localRow >= rowsPerShard) return;

    const uint8_t * __restrict__ srcRow = shardPtrs[shardIdx] + static_cast<size_t>(localRow) * rowBytes;
    float * __restrict__ dstRow = output + (static_cast<size_t>(row) * ngramHeads + head) * headDim;
    decode_pinned_ple_row_generic(srcRow, fp8Lut, dstRow, pleFormat, rowBytes, headDim, tid);
}
} // namespace

bool FastllmCudaQwen4GatherPinnedPleIndependent(void *opaque, const void *tokenIdsDevice, const void *historyDevice,
                                                void *outputDevice, int rows) {
    auto *ctx = static_cast<FastllmQwen4PinnedPleContext *>(opaque);
    if (!ctx || !tokenIdsDevice || !historyDevice || !outputDevice || rows <= 0 || rows > 65535) return false;
    Qwen4GatherPinnedPleIndependentKernel<<<dim3(ctx->ngramHeads, rows), 128, 0, cudaStreamPerThread>>>(
        static_cast<const int32_t *>(tokenIdsDevice),
        static_cast<const int32_t *>(historyDevice),
        ctx->dShardPtrs, ctx->dMultipliers, ctx->dHeadVocabSizes, ctx->dHeadOffsets, ctx->dFp8Lut,
        static_cast<float *>(outputDevice),
        rows, ctx->rowsPerShard, ctx->shardCount,
        ctx->ngramHeads, ctx->headsPerNgram, ctx->ngramHeadDim,
        ctx->pleFormat, ctx->rowBytes);
    return cudaGetLastError() == cudaSuccess;
}

namespace {
void PleGatherWorkerLoop(FastllmQwen4PinnedPleContext *ctx, int workerId, int numWorkers) {
    cudaSetDevice(ctx->device);
    uint64_t seenGen = 0;
    for (;;) {
        {
            std::unique_lock<std::mutex> lk(ctx->poolMu);
            ctx->poolCv.wait(lk, [&]() { return ctx->stopPool || ctx->jobGen != seenGen; });
            if (ctx->stopPool) return;
            seenGen = ctx->jobGen;
        }
        const int rows = ctx->pendingRows;
        const int rBeg = (rows * workerId) / numWorkers;
        const int rEnd = (rows * (workerId + 1)) / numWorkers;
        const int32_t *tokIds = ctx->asyncHostTokens.data();
        const int h0 = ctx->asyncP1;
        const int h1 = ctx->asyncP2;
        const int eos = ctx->eosToken;
        const int ngramHeads = ctx->ngramHeads;
        const int headsPerNgram = ctx->headsPerNgram;
        const int rowsPerShard = ctx->rowsPerShard;
        const int shardCount = ctx->shardCount;
        const size_t rowBytes = ctx->rowBytes;
        const size_t tokenBytes = static_cast<size_t>(ngramHeads) * rowBytes;
        const uint64_t m0 = ctx->hMultipliers[0], m1 = ctx->hMultipliers[1], m2 = ctx->hMultipliers[2];
        const int64_t *vocabs = ctx->hHeadVocabSizes.data();
        const int64_t *offs = ctx->hHeadOffsets.data();
        const uint8_t *const *shards = ctx->hShardPtrs.data();
        uint8_t *dstBase = ctx->hRawPinned;

        for (int row = rBeg; row < rEnd; ++row) {
            const int tok = tokIds[row];
            const int p1 = (row >= 1) ? tokIds[row - 1] : h0;
            const int p2 = (row >= 1 && tokIds[row - 1] == eos)
                ? eos
                : ((row >= 2) ? tokIds[row - 2] : ((row == 1) ? h0 : h1));
            const uint64_t b0 = static_cast<uint64_t>(static_cast<int64_t>(tok)) * m0;
            const uint64_t b1 = b0 ^ (static_cast<uint64_t>(static_cast<int64_t>(p1)) * m1);
            const uint64_t b2 = b1 ^ (static_cast<uint64_t>(static_cast<int64_t>(p2)) * m2);
            uint8_t *rowDst = dstBase + static_cast<size_t>(row) * tokenBytes;
            for (int head = 0; head < ngramHeads; ++head) {
                const uint64_t mixedBits = (head < headsPerNgram) ? b1 : b2;
                const int64_t mixedSigned = static_cast<int64_t>(mixedBits);
                const int64_t vocab = vocabs[head];
                int64_t rem = mixedSigned % vocab;
                if (rem < 0) rem += vocab;
                const int64_t hashRow = offs[head] + rem;
                const int shardIdx = static_cast<int>(hashRow / rowsPerShard);
                const int localRow = static_cast<int>(hashRow % rowsPerShard);
                uint8_t *dst = rowDst + static_cast<size_t>(head) * rowBytes;
                if (shardIdx >= 0 && shardIdx < shardCount && localRow >= 0 && localRow < rowsPerShard) {
                    std::memcpy(dst, shards[shardIdx] + static_cast<size_t>(localRow) * rowBytes, rowBytes);
                } else {
                    std::memset(dst, 0, rowBytes);
                }
            }
        }

        bool isLast = false;
        {
            std::lock_guard<std::mutex> lk(ctx->poolMu);
            if (--ctx->workersRemaining == 0) isLast = true;
        }
        if (isLast) {
            bool ok = true;
            if (ctx->hasConsumedEvent) {
                if (cudaStreamWaitEvent(ctx->asyncStream, ctx->dRawConsumedEvent, 0) != cudaSuccess) {
                    cudaGetLastError();
                    ok = false;
                }
            }
            if (ok) {
                if (cudaMemcpyAsync(ctx->dRaw, ctx->hRawPinned, static_cast<size_t>(rows) * tokenBytes,
                                    cudaMemcpyHostToDevice, ctx->asyncStream) != cudaSuccess ||
                    cudaEventRecord(ctx->asyncDoneEvent, ctx->asyncStream) != cudaSuccess) {
                    cudaGetLastError();
                    ok = false;
                }
            }
            {
                std::lock_guard<std::mutex> lk(ctx->poolMu);
                ctx->dmaOk = ok;
                if (ok) ctx->hasDmaEvent = true;
                ctx->dmaReady = true;
            }
            ctx->doneCv.notify_all();
        }
    }
}
} // namespace

bool FastllmCudaQwen4PrefetchPinnedPleHalfAsync(
        void *opaque, const int32_t *hostTokenIds, int32_t p1, int32_t p2,
        void *outputHalfDevice, int rows) {
    auto *ctx = static_cast<FastllmQwen4PinnedPleContext *>(opaque);
    if (!ctx || !hostTokenIds || !outputHalfDevice || rows < 32 || rows > 65535) return false;
    if (ctx->ngramHeadDim != 128 || ctx->ngramHeads != 16 ||
        ctx->ngramHeads != 2 * ctx->headsPerNgram ||
        (reinterpret_cast<uintptr_t>(outputHalfDevice) & 15u) != 0u) {
        return false;
    }
    if (ctx->pleFormat != FASTLLM_QWEN4_PLE_FP8_E4M3 &&
        ctx->pleFormat != FASTLLM_QWEN4_PLE_Q8_0 &&
        ctx->pleFormat != FASTLLM_QWEN4_PLE_IQ4_NL) {
        return false;
    }
    if (ctx->pleFormat == FASTLLM_QWEN4_PLE_FP8_E4M3 && !ctx->shardsAligned16) {
        return false;
    }

    if (!ctx->asyncStream) {
        if (cudaStreamCreateWithFlags(&ctx->asyncStream, cudaStreamNonBlocking) != cudaSuccess ||
            cudaEventCreateWithFlags(&ctx->asyncDoneEvent, cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&ctx->dRawConsumedEvent, cudaEventDisableTiming) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
    }
    // Wait for any previous background gather/DMA to complete before touching hRawPinned.
    {
        std::unique_lock<std::mutex> lk(ctx->poolMu);
        ctx->doneCv.wait(lk, [&]() { return ctx->dmaReady; });
    }
    if (ctx->hasDmaEvent) {
        cudaEventSynchronize(ctx->asyncDoneEvent);
        ctx->hasDmaEvent = false;
    }

    // For short/medium prefills (<= 2048 tokens) on aligned IQ4_NL, direct mapped-host
    // GPU gather on asyncStream (~0.30 ms at 1K) avoids host thread-pool wakeup (~1.5 ms)
    // and completes well inside Layer 0 (~2.0 ms). Larger chunks (e.g. 8K) use multi-thread
    // CPU compressed gather + Copy Engine DMA (~47 GB/s) overlapped behind Layer 0 (~11 ms)
    // with zero SM contention.
    if (ctx->pleFormat == FASTLLM_QWEN4_PLE_IQ4_NL && ctx->shardsAligned8 && rows <= 2048) {
        const size_t totalInts = static_cast<size_t>(rows) + 2u;
        if (totalInts > ctx->asyncTokCap) {
            const size_t newCap = std::max<size_t>(totalInts, 2050u);
            if (ctx->dAsyncTok) { cudaFree(ctx->dAsyncTok); ctx->dAsyncTok = nullptr; }
            if (ctx->hAsyncTokPinned) { cudaFreeHost(ctx->hAsyncTokPinned); ctx->hAsyncTokPinned = nullptr; }
            ctx->asyncTokCap = 0;
            if (cudaHostAlloc(&ctx->hAsyncTokPinned, newCap * sizeof(int32_t), cudaHostAllocDefault) != cudaSuccess ||
                cudaMalloc(&ctx->dAsyncTok, newCap * sizeof(int32_t)) != cudaSuccess) {
                cudaGetLastError();
                if (ctx->dAsyncTok) { cudaFree(ctx->dAsyncTok); ctx->dAsyncTok = nullptr; }
                if (ctx->hAsyncTokPinned) { cudaFreeHost(ctx->hAsyncTokPinned); ctx->hAsyncTokPinned = nullptr; }
                return false;
            }
            ctx->asyncTokCap = newCap;
        }
        ctx->hAsyncTokPinned[0] = p1;
        ctx->hAsyncTokPinned[1] = p2;
        std::memcpy(ctx->hAsyncTokPinned + 2, hostTokenIds, static_cast<size_t>(rows) * sizeof(int32_t));
        if (cudaMemcpyAsync(ctx->dAsyncTok, ctx->hAsyncTokPinned, totalInts * sizeof(int32_t),
                            cudaMemcpyHostToDevice, ctx->asyncStream) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        Qwen4GatherPinnedPle128IQ4NLKernel<<<rows, 128, 0, ctx->asyncStream>>>(
            ctx->dAsyncTok + 2, ctx->dAsyncTok,
            ctx->dShardPtrs, ctx->dMultipliers, ctx->dHeadVocabSizes, ctx->dHeadOffsets,
            static_cast<half *>(outputHalfDevice),
            rows, ctx->rowsPerShard, ctx->shardCount, ctx->headsPerNgram, ctx->eosToken);
        if (cudaGetLastError() != cudaSuccess ||
            cudaEventRecord(ctx->asyncDoneEvent, ctx->asyncStream) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        ctx->pendingOutHalf = outputHalfDevice;
        ctx->pendingRows = rows;
        ctx->asyncDirectHalf = true;
        ctx->hasDmaEvent = true;
        ctx->asyncInFlight = true;
        return true;
    }

    const size_t tokenBytes = static_cast<size_t>(ctx->ngramHeads) * ctx->rowBytes;
    const size_t needBytes = static_cast<size_t>(rows) * tokenBytes;
    if (needBytes > ctx->hRawCap) {
        if (ctx->hRawPinned) { cudaFreeHost(ctx->hRawPinned); ctx->hRawPinned = nullptr; }
        const size_t newCap = std::max<size_t>(needBytes, size_t(16384) * tokenBytes);
        if (cudaHostAlloc(&ctx->hRawPinned, newCap, cudaHostAllocDefault) != cudaSuccess) {
            cudaGetLastError();
            ctx->hRawCap = 0;
            return false;
        }
        ctx->hRawCap = newCap;
    }
    if (needBytes > ctx->dRawCap) {
        if (ctx->dRaw) { cudaFree(ctx->dRaw); ctx->dRaw = nullptr; }
        const size_t newCap = std::max<size_t>(needBytes, size_t(16384) * tokenBytes);
        if (cudaMalloc(&ctx->dRaw, newCap) != cudaSuccess) {
            cudaGetLastError();
            ctx->dRawCap = 0;
            return false;
        }
        ctx->dRawCap = newCap;
    }

    if (ctx->workers.empty()) {
        int hw = static_cast<int>(std::thread::hardware_concurrency());
        const int nThreads = std::min(16, std::max(1, hw / 4));
        ctx->workers.reserve(nThreads);
        for (int w = 0; w < nThreads; ++w) {
            ctx->workers.emplace_back(PleGatherWorkerLoop, ctx, w, nThreads);
        }
    }

    ctx->asyncHostTokens.assign(hostTokenIds, hostTokenIds + rows);
    ctx->asyncP1 = p1;
    ctx->asyncP2 = p2;
    ctx->pendingOutHalf = outputHalfDevice;
    ctx->pendingRows = rows;
    ctx->asyncDirectHalf = false;
    ctx->asyncInFlight = true;

    {
        std::lock_guard<std::mutex> lk(ctx->poolMu);
        ctx->workersRemaining = static_cast<int>(ctx->workers.size());
        ctx->dmaReady = false;
        ctx->dmaOk = false;
        ++ctx->jobGen;
    }
    ctx->poolCv.notify_all();
    return true;
}

bool FastllmCudaQwen4WaitPinnedPleAsync(void *opaque) {
    auto *ctx = static_cast<FastllmQwen4PinnedPleContext *>(opaque);
    if (!ctx || !ctx->asyncDoneEvent) return false;
    if (!ctx->asyncInFlight) return true;
    if (ctx->asyncDirectHalf) {
        ctx->asyncInFlight = false;
        ctx->asyncDirectHalf = false;
        if (cudaStreamWaitEvent(cudaStreamPerThread, ctx->asyncDoneEvent, 0) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        return true;
    }
    {
        std::unique_lock<std::mutex> lk(ctx->poolMu);
        ctx->doneCv.wait(lk, [&]() { return ctx->dmaReady; });
    }
    ctx->asyncInFlight = false;
    if (!ctx->dmaOk) return false;
    if (cudaStreamWaitEvent(cudaStreamPerThread, ctx->asyncDoneEvent, 0) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    if (ctx->pleFormat == FASTLLM_QWEN4_PLE_FP8_E4M3) {
        const size_t totalVec16 = (size_t(ctx->pendingRows) * size_t(ctx->ngramHeads) * size_t(ctx->ngramHeadDim)) >> 4;
        Qwen4DecodeRawFp8ToHalfKernel<<<(totalVec16 + 255) / 256, 256, 0, cudaStreamPerThread>>>(
            ctx->dRaw, ctx->dFp8Lut, static_cast<half *>(ctx->pendingOutHalf), totalVec16);
    } else if (ctx->pleFormat == FASTLLM_QWEN4_PLE_Q8_0) {
        const size_t totalBlocks = (size_t(ctx->pendingRows) * size_t(ctx->ngramHeads) * size_t(ctx->ngramHeadDim)) >> 5;
        Qwen4DecodeRawQ8ToHalfKernel<<<(totalBlocks * 8u + 255u) / 256u, 256, 0, cudaStreamPerThread>>>(
            ctx->dRaw, static_cast<half *>(ctx->pendingOutHalf), totalBlocks);
    } else if (ctx->pleFormat == FASTLLM_QWEN4_PLE_IQ4_NL) {
        const size_t totalBlocks = (size_t(ctx->pendingRows) * size_t(ctx->ngramHeads) * size_t(ctx->ngramHeadDim)) >> 5;
        Qwen4DecodeRawIQ4NLToHalfKernel<<<(totalBlocks * 8u + 255u) / 256u, 256, 0, cudaStreamPerThread>>>(
            ctx->dRaw, static_cast<half *>(ctx->pendingOutHalf), totalBlocks);
    } else {
        return false;
    }
    if (cudaEventRecord(ctx->dRawConsumedEvent, cudaStreamPerThread) != cudaSuccess ||
        cudaGetLastError() != cudaSuccess) {
        return false;
    }
    ctx->hasConsumedEvent = true;
    return true;
}

void FastllmCudaQwen4SyncPinnedPleAsync(void *opaque) {
    auto *ctx = static_cast<FastllmQwen4PinnedPleContext *>(opaque);
    if (!ctx) return;
    if (ctx->asyncInFlight) {
        std::unique_lock<std::mutex> lk(ctx->poolMu);
        ctx->doneCv.wait(lk, [&]() { return ctx->dmaReady; });
        ctx->asyncInFlight = false;
    }
    if (ctx->hasDmaEvent && ctx->asyncDoneEvent) {
        cudaEventSynchronize(ctx->asyncDoneEvent);
        ctx->hasDmaEvent = false;
    }
}
#endif

namespace {

// Fused CausalDepthwiseConv1D(kernel=4, silu=true) + GdnPostConvExactHalf128.
// Preserves exact FP16 SiluHalfRZ + FP32 RMSNorm + FP16 half2 rounding boundaries
// while eliminating the 67 MB intermediate convolved QKV buffer write + read per layer.
// Grid: dim3(keyHeads, batch * chunks), Block: 128 threads (4 warps x 16 tokens = 64 tokens/CTA).
template <bool WRITE_DEAD_OUTPUTS, bool INITIALIZE_STATE>
__global__ __launch_bounds__(128)
void FastllmQwen35GdnConvPostConvExactHalf128Kernel(
        const half * __restrict__ qkvInput,
        const float * __restrict__ convWeight,
        float * __restrict__ convState,
        const float * __restrict__ normWeight,
        const half * __restrict__ gInput,
        const half * __restrict__ betaInput,
        half * __restrict__ qOutput,
        half * __restrict__ kOutput,
        half * __restrict__ vOutput,
        half * __restrict__ gOutput,
        half * __restrict__ betaOutput,
        half * __restrict__ kBetaOutput,
        half * __restrict__ vBetaOutput,
        int seqLen, int paddedSeqLen, int chunks,
        int keyHeads, int valueHeads, float eps, half qScale) {
    constexpr int CHANNELS = 128;
    constexpr int WARP_TOKENS = 16;

    const int head = blockIdx.x;
    const int batchIndex = blockIdx.y / chunks;
    const int chunkIdx = blockIdx.y - batchIndex * chunks;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int begin = chunkIdx * 64 + warp * WARP_TOKENS;
    const int headGroup = valueHeads / keyHeads;

    const int totalChannels = (keyHeads * 2 + valueHeads) * CHANNELS;
    const size_t inputStride = static_cast<size_t>(totalChannels);
    const half *qkvBatch = qkvInput + static_cast<size_t>(batchIndex) * seqLen * inputStride;
    float *stateBatch = convState + static_cast<size_t>(batchIndex) * totalChannels * 4;
    const float4 *convW4 = reinterpret_cast<const float4 *>(convWeight);

    const int validEnd = max(0, min(WARP_TOKENS, seqLen - begin));

    auto loadTok4 = [&](int tok, int chHead) -> float4 {
        const half2 *row2 = reinterpret_cast<const half2 *>(
            qkvBatch + static_cast<size_t>(tok) * inputStride + chHead);
        const float2 lo = __half22float2(row2[lane]);
        const float2 hi = __half22float2(row2[lane + 32]);
        return make_float4(lo.x, lo.y, hi.x, hi.y);
    };
    auto loadHist4 = [&](int tap, int c0, int c1, int c2, int c3) -> float4 {
        if constexpr (INITIALIZE_STATE) {
            return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        } else {
            return make_float4(
                stateBatch[static_cast<size_t>(c0) * 4 + tap],
                stateBatch[static_cast<size_t>(c1) * 4 + tap],
                stateBatch[static_cast<size_t>(c2) * 4 + tap],
                stateBatch[static_cast<size_t>(c3) * 4 + tap]);
        }
    };
    auto updateState4 = [&](int chHead, int c0, int c1, int c2, int c3) {
        const int take = min(seqLen, 4);
        float4 nh[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) nh[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int i = 0; i < take; ++i) {
            nh[4 - take + i] = loadTok4(seqLen - take + i, chHead);
        }
        if (take < 4) {
            for (int i = 0; i < 4 - take; ++i) {
                nh[i] = loadHist4(i + take, c0, c1, c2, c3);
            }
        }
        float *h0 = stateBatch + static_cast<size_t>(c0) * 4;
        float *h1 = stateBatch + static_cast<size_t>(c1) * 4;
        float *h2 = stateBatch + static_cast<size_t>(c2) * 4;
        float *h3 = stateBatch + static_cast<size_t>(c3) * 4;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            h0[i] = nh[i].x;
            h1[i] = nh[i].y;
            h2[i] = nh[i].z;
            h3[i] = nh[i].w;
        }
    };

    // ==================== LOOP 1: Q & K Conv + RMSNorm + q/k/kBeta/g ====================
    if (validEnd > 0) {
        const int qChHead = head * CHANNELS;
        const int kChHead = (keyHeads + head) * CHANNELS;
        const int qc0 = qChHead + lane * 2, qc1 = qc0 + 1;
        const int qc2 = qChHead + (lane + 32) * 2, qc3 = qc2 + 1;
        const int kc0 = kChHead + lane * 2, kc1 = kc0 + 1;
        const int kc2 = kChHead + (lane + 32) * 2, kc3 = kc2 + 1;

        const float4 qw0 = convW4[qc0], qw1 = convW4[qc1], qw2 = convW4[qc2], qw3 = convW4[qc3];
        const float4 kw0 = convW4[kc0], kw1 = convW4[kc1], kw2 = convW4[kc2], kw3 = convW4[kc3];

        float4 qA = (begin < 3) ? loadHist4(begin + 1, qc0, qc1, qc2, qc3) : loadTok4(begin - 3, qChHead);
        float4 qB = (begin < 2) ? loadHist4(begin + 2, qc0, qc1, qc2, qc3) : loadTok4(begin - 2, qChHead);
        float4 qC = (begin < 1) ? loadHist4(begin + 3, qc0, qc1, qc2, qc3) : loadTok4(begin - 1, qChHead);
        float4 kA = (begin < 3) ? loadHist4(begin + 1, kc0, kc1, kc2, kc3) : loadTok4(begin - 3, kChHead);
        float4 kB = (begin < 2) ? loadHist4(begin + 2, kc0, kc1, kc2, kc3) : loadTok4(begin - 2, kChHead);
        float4 kC = (begin < 1) ? loadHist4(begin + 3, kc0, kc1, kc2, kc3) : loadTok4(begin - 1, kChHead);

        if (begin == 0) {
            updateState4(qChHead, qc0, qc1, qc2, qc3);
            updateState4(kChHead, kc0, kc1, kc2, kc3);
        }

        const float w0 = __ldg(normWeight + lane * 2);
        const float w1 = __ldg(normWeight + lane * 2 + 1);
        const float w2 = __ldg(normWeight + (lane + 32) * 2);
        const float w3 = __ldg(normWeight + (lane + 32) * 2 + 1);
        const half2 qScale2 = __halves2half2(qScale, qScale);

        for (int offset = 0; offset < validEnd; ++offset) {
            const int token = begin + offset;
            const int row = batchIndex * seqLen + token;

            const float4 qD = loadTok4(token, qChHead);
            const float qv0 = fmaf(qD.x, qw0.w, fmaf(qC.x, qw0.z, fmaf(qB.x, qw0.y, qA.x * qw0.x)));
            const float qv1 = fmaf(qD.y, qw1.w, fmaf(qC.y, qw1.z, fmaf(qB.y, qw1.y, qA.y * qw1.x)));
            const float qv2 = fmaf(qD.z, qw2.w, fmaf(qC.z, qw2.z, fmaf(qB.z, qw2.y, qA.z * qw2.x)));
            const float qv3 = fmaf(qD.w, qw3.w, fmaf(qC.w, qw3.z, fmaf(qB.w, qw3.y, qA.w * qw3.x)));
            qA = qB; qB = qC; qC = qD;

            const float4 kD = loadTok4(token, kChHead);
            const float kv0 = fmaf(kD.x, kw0.w, fmaf(kC.x, kw0.z, fmaf(kB.x, kw0.y, kA.x * kw0.x)));
            const float kv1 = fmaf(kD.y, kw1.w, fmaf(kC.y, kw1.z, fmaf(kB.y, kw1.y, kA.y * kw1.x)));
            const float kv2 = fmaf(kD.z, kw2.w, fmaf(kC.z, kw2.z, fmaf(kB.z, kw2.y, kA.z * kw2.x)));
            const float kv3 = fmaf(kD.w, kw3.w, fmaf(kC.w, kw3.z, fmaf(kB.w, kw3.y, kA.w * kw3.x)));
            kA = kB; kB = kC; kC = kD;

            // Preserve exact FP16 SiluHalfRZ rounding boundary before RMSNorm.
            const float2 qValue0 = make_float2(
                __half2float(fastllm::cuda_conv::SiluHalfRZ(qv0)),
                __half2float(fastllm::cuda_conv::SiluHalfRZ(qv1)));
            const float2 qValue1 = make_float2(
                __half2float(fastllm::cuda_conv::SiluHalfRZ(qv2)),
                __half2float(fastllm::cuda_conv::SiluHalfRZ(qv3)));
            const float2 kValue0 = make_float2(
                __half2float(fastllm::cuda_conv::SiluHalfRZ(kv0)),
                __half2float(fastllm::cuda_conv::SiluHalfRZ(kv1)));
            const float2 kValue1 = make_float2(
                __half2float(fastllm::cuda_conv::SiluHalfRZ(kv2)),
                __half2float(fastllm::cuda_conv::SiluHalfRZ(kv3)));

            float qSum0 = qValue0.x * qValue0.x + qValue0.y * qValue0.y;
            float qSum1 = qValue1.x * qValue1.x + qValue1.y * qValue1.y;
            float kSum0 = kValue0.x * kValue0.x + kValue0.y * kValue0.y;
            float kSum1 = kValue1.x * kValue1.x + kValue1.y * kValue1.y;
            #pragma unroll
            for (int sh = 16; sh > 0; sh >>= 1) {
                qSum0 += __shfl_down_sync(0xffffffffu, qSum0, sh);
                qSum1 += __shfl_down_sync(0xffffffffu, qSum1, sh);
                kSum0 += __shfl_down_sync(0xffffffffu, kSum0, sh);
                kSum1 += __shfl_down_sync(0xffffffffu, kSum1, sh);
            }
            float qNormScale = 0.0f;
            float kNormScale = 0.0f;
            if (lane == 0) {
                qNormScale = rsqrtf((qSum0 + qSum1) / CHANNELS + eps);
                kNormScale = rsqrtf((kSum0 + kSum1) / CHANNELS + eps);
            }
            qNormScale = __shfl_sync(0xffffffffu, qNormScale, 0);
            kNormScale = __shfl_sync(0xffffffffu, kNormScale, 0);

            const half2 qNormHalf0 = __float22half2_rn(make_float2(
                qValue0.x * qNormScale * w0, qValue0.y * qNormScale * w1));
            const half2 qNormHalf1 = __float22half2_rn(make_float2(
                qValue1.x * qNormScale * w2, qValue1.y * qNormScale * w3));
            const half2 kNormHalf0 = __float22half2_rn(make_float2(
                kValue0.x * kNormScale * w0, kValue0.y * kNormScale * w1));
            const half2 kNormHalf1 = __float22half2_rn(make_float2(
                kValue1.x * kNormScale * w2, kValue1.y * kNormScale * w3));
            const half2 qScaled0 = __hmul2(qNormHalf0, qScale2);
            const half2 qScaled1 = __hmul2(qNormHalf1, qScale2);

            for (int group = 0; group < headGroup; ++group) {
                const int valueHead = head * headGroup + group;
                const size_t scalarIdx = static_cast<size_t>(row) * valueHeads + valueHead;
                const half betaVal = betaInput[scalarIdx];
                const half2 beta2 = __halves2half2(betaVal, betaVal);
                const size_t outputRow =
                    (static_cast<size_t>(batchIndex) * valueHeads + valueHead) * paddedSeqLen + token;
                const size_t outputBase = outputRow * CHANNELS;
                half2 *qOut2 = reinterpret_cast<half2 *>(qOutput + outputBase);
                half2 *kOut2 = reinterpret_cast<half2 *>(kOutput + outputBase);
                half2 *kBetaOut2 = reinterpret_cast<half2 *>(kBetaOutput + outputBase);
                qOut2[lane] = qScaled0;
                qOut2[lane + 32] = qScaled1;
                kOut2[lane] = kNormHalf0;
                kOut2[lane + 32] = kNormHalf1;
                kBetaOut2[lane] = __hmul2(kNormHalf0, beta2);
                kBetaOut2[lane + 32] = __hmul2(kNormHalf1, beta2);
                if (lane == 0) {
                    gOutput[outputRow] = gInput[scalarIdx];
                    if constexpr (WRITE_DEAD_OUTPUTS) {
                        betaOutput[outputRow] = betaVal;
                    }
                }
            }
        }
    }

    // ==================== LOOP 2: Per-Group V Conv + vBeta ====================
    for (int group = 0; group < headGroup; ++group) {
        const int valueHead = head * headGroup + group;
        if (validEnd > 0) {
            const int vChHead = (keyHeads * 2 + valueHead) * CHANNELS;
            const int vc0 = vChHead + lane * 2, vc1 = vc0 + 1;
            const int vc2 = vChHead + (lane + 32) * 2, vc3 = vc2 + 1;
            const float4 vw0 = convW4[vc0], vw1 = convW4[vc1], vw2 = convW4[vc2], vw3 = convW4[vc3];

            float4 vA = (begin < 3) ? loadHist4(begin + 1, vc0, vc1, vc2, vc3) : loadTok4(begin - 3, vChHead);
            float4 vB = (begin < 2) ? loadHist4(begin + 2, vc0, vc1, vc2, vc3) : loadTok4(begin - 2, vChHead);
            float4 vC = (begin < 1) ? loadHist4(begin + 3, vc0, vc1, vc2, vc3) : loadTok4(begin - 1, vChHead);

            if (begin == 0) {
                updateState4(vChHead, vc0, vc1, vc2, vc3);
            }

            for (int offset = 0; offset < validEnd; ++offset) {
                const int token = begin + offset;
                const int row = batchIndex * seqLen + token;

                const float4 vD = loadTok4(token, vChHead);
                const float vv0 = fmaf(vD.x, vw0.w, fmaf(vC.x, vw0.z, fmaf(vB.x, vw0.y, vA.x * vw0.x)));
                const float vv1 = fmaf(vD.y, vw1.w, fmaf(vC.y, vw1.z, fmaf(vB.y, vw1.y, vA.y * vw1.x)));
                const float vv2 = fmaf(vD.z, vw2.w, fmaf(vC.z, vw2.z, fmaf(vB.z, vw2.y, vA.z * vw2.x)));
                const float vv3 = fmaf(vD.w, vw3.w, fmaf(vC.w, vw3.z, fmaf(vB.w, vw3.y, vA.w * vw3.x)));
                vA = vB; vB = vC; vC = vD;

                const half2 vVal0 = __halves2half2(
                    fastllm::cuda_conv::SiluHalfRZ(vv0),
                    fastllm::cuda_conv::SiluHalfRZ(vv1));
                const half2 vVal1 = __halves2half2(
                    fastllm::cuda_conv::SiluHalfRZ(vv2),
                    fastllm::cuda_conv::SiluHalfRZ(vv3));

                const size_t scalarIdx = static_cast<size_t>(row) * valueHeads + valueHead;
                const half betaVal = betaInput[scalarIdx];
                const half2 beta2 = __halves2half2(betaVal, betaVal);
                const size_t outputRow =
                    (static_cast<size_t>(batchIndex) * valueHeads + valueHead) * paddedSeqLen + token;
                const size_t outputBase = outputRow * CHANNELS;
                half2 *vBetaOut2 = reinterpret_cast<half2 *>(vBetaOutput + outputBase);
                if constexpr (WRITE_DEAD_OUTPUTS) {
                    half2 *vOut2 = reinterpret_cast<half2 *>(vOutput + outputBase);
                    vOut2[lane] = vVal0;
                    vOut2[lane + 32] = vVal1;
                }
                vBetaOut2[lane] = __hmul2(vVal0, beta2);
                vBetaOut2[lane + 32] = __hmul2(vVal1, beta2);
            }
        }
    }

    // ==================== PADDING ZERO-FILL (token >= seqLen) ====================
    if (validEnd < WARP_TOKENS) {
        const half2 zero2 = __float2half2_rn(0.0f);
        const half zero1 = __float2half(0.0f);
        for (int offset = validEnd; offset < WARP_TOKENS; ++offset) {
            const int token = begin + offset;
            if (token >= paddedSeqLen) break;
            for (int group = 0; group < headGroup; ++group) {
                const int valueHead = head * headGroup + group;
                const size_t outputRow =
                    (static_cast<size_t>(batchIndex) * valueHeads + valueHead) * paddedSeqLen + token;
                const size_t outputBase = outputRow * CHANNELS;
                half2 *qOut2 = reinterpret_cast<half2 *>(qOutput + outputBase);
                half2 *kOut2 = reinterpret_cast<half2 *>(kOutput + outputBase);
                half2 *kBetaOut2 = reinterpret_cast<half2 *>(kBetaOutput + outputBase);
                half2 *vBetaOut2 = reinterpret_cast<half2 *>(vBetaOutput + outputBase);
                qOut2[lane] = zero2;
                qOut2[lane + 32] = zero2;
                kOut2[lane] = zero2;
                kOut2[lane + 32] = zero2;
                kBetaOut2[lane] = zero2;
                kBetaOut2[lane + 32] = zero2;
                vBetaOut2[lane] = zero2;
                vBetaOut2[lane + 32] = zero2;
                if constexpr (WRITE_DEAD_OUTPUTS) {
                    half2 *vOut2 = reinterpret_cast<half2 *>(vOutput + outputBase);
                    vOut2[lane] = zero2;
                    vOut2[lane + 32] = zero2;
                }
                if (lane == 0) {
                    gOutput[outputRow] = zero1;
                    if constexpr (WRITE_DEAD_OUTPUTS) {
                        betaOutput[outputRow] = zero1;
                    }
                }
            }
        }
    }
}

} // namespace

bool FastllmCudaQwen35GdnConvPostConvExactFloat16(
        const fastllm::Data &qkvInput, const fastllm::Data &convWeight,
        fastllm::Data &convState, const fastllm::Data &normWeight,
        const fastllm::Data &gInput, const fastllm::Data &betaInput,
        int batch, int seqLen, int keyHeads, int valueHeads,
        int kDim, int vDim, float normEps, float qScale,
        fastllm::Data &q, fastllm::Data &k, fastllm::Data &v,
        fastllm::Data &g, fastllm::Data &beta,
        fastllm::Data &kBeta, fastllm::Data &vBeta) {
    auto isDenseCuda = [](const fastllm::Data &data) {
        if (data.dataDevice != fastllm::DataDevice::CUDA ||
            data.cudaData == nullptr || data.dims.empty() ||
            data.strides.size() != data.dims.size()) {
            return false;
        }
        uint64_t expected = 1;
        for (int i = (int)data.dims.size() - 1; i >= 0; i--) {
            if (data.strides[i] != expected) return false;
            expected *= (uint64_t)data.dims[i];
        }
        return true;
    };
    const int totalChannels = (keyHeads * 2 + valueHeads) * kDim;
    if (batch <= 0 || seqLen <= 0 ||
        keyHeads <= 0 || valueHeads < keyHeads ||
        valueHeads % keyHeads != 0 ||
        kDim != 128 || vDim != 128 ||
        !std::isfinite(normEps) || normEps < 0.0f ||
        !std::isfinite(qScale) ||
        qkvInput.dataType != fastllm::DataType::FLOAT16 ||
        convWeight.dataType != fastllm::DataType::FLOAT32 ||
        gInput.dataType != fastllm::DataType::FLOAT16 ||
        betaInput.dataType != fastllm::DataType::FLOAT16 ||
        normWeight.dataType != fastllm::DataType::FLOAT32 ||
        !isDenseCuda(qkvInput) || !isDenseCuda(convWeight) ||
        !isDenseCuda(gInput) || !isDenseCuda(betaInput) || !isDenseCuda(normWeight) ||
        qkvInput.Count(0) != static_cast<uint64_t>(batch) * seqLen * totalChannels ||
        convWeight.Count(0) != static_cast<uint64_t>(totalChannels) * 4 ||
        gInput.Count(0) != static_cast<uint64_t>(batch) * seqLen * valueHeads ||
        betaInput.Count(0) != static_cast<uint64_t>(batch) * seqLen * valueHeads ||
        normWeight.Count(0) != static_cast<uint64_t>(kDim)) {
        return false;
    }

    if (!convState.dims.empty() &&
        (convState.dims != std::vector<int>({batch, totalChannels, 4}) ||
         convState.dataType != fastllm::DataType::FLOAT32 ||
         convState.dataDevice != fastllm::DataDevice::CUDA)) {
        return false;
    }

    int prevDev = -1;
    const int targetDev = qkvInput.dataDeviceIds.empty() ? FastllmCudaGetDevice() : qkvInput.dataDeviceIds[0];
    cudaGetDevice(&prevDev);
    if (targetDev >= 0 && targetDev != prevDev) cudaSetDevice(targetDev);

    bool initializeState = false;
    if (convState.dims.empty()) {
        convState.dataType = fastllm::DataType::FLOAT32;
        convState.UpdateUnitSize();
        convState.Resize({batch, totalChannels, 4});
        convState.dataDevice = qkvInput.dataDevice;
        convState.dataDeviceIds = qkvInput.dataDeviceIds;
        convState.Allocate(false);
        initializeState = true;
    } else if (convState.cudaData == nullptr) {
        convState.Allocate(false);
        initializeState = true;
    }
    if (convState.cudaData == nullptr) {
        if (prevDev >= 0 && prevDev != targetDev) cudaSetDevice(prevDev);
        return false;
    }

    const int chunks = (seqLen + 63) / 64;
    const int paddedSeqLen = chunks * 64;
    const char *skipDeadOutputsEnv = std::getenv(
        "FASTLLM_CUDA_QWEN35_GDN_SKIP_DEAD_POSTCONV_OUTPUTS");
    const bool skipDeadOutputs =
        skipDeadOutputsEnv == nullptr || skipDeadOutputsEnv[0] == 0 ||
        std::strcmp(skipDeadOutputsEnv, "0") != 0;

    auto prepareOutput = [&](fastllm::Data &output, const std::vector<int> &dims) {
        output.dataType = fastllm::DataType::FLOAT16;
        output.dataDevice = qkvInput.dataDevice;
        output.dataDeviceIds = qkvInput.dataDeviceIds;
        output.Resize(dims);
        output.Allocate(false);
        return output.cudaData != nullptr;
    };
    bool ok =
        prepareOutput(q, {batch, valueHeads, paddedSeqLen, kDim}) &&
        prepareOutput(k, {batch, valueHeads, paddedSeqLen, kDim}) &&
        prepareOutput(g, {batch, valueHeads, paddedSeqLen}) &&
        prepareOutput(kBeta, {batch, valueHeads, paddedSeqLen, kDim}) &&
        prepareOutput(vBeta, {batch, valueHeads, paddedSeqLen, vDim});
    if (ok && !skipDeadOutputs) {
        ok = prepareOutput(v, {batch, valueHeads, paddedSeqLen, vDim}) &&
             prepareOutput(beta, {batch, valueHeads, paddedSeqLen});
    }
    if (!ok) {
        if (prevDev >= 0 && prevDev != targetDev) cudaSetDevice(prevDev);
        return false;
    }

    const dim3 grid(keyHeads, batch * chunks);
    const half qScaleH = __float2half(qScale);
    if (skipDeadOutputs) {
        if (initializeState) {
            FastllmQwen35GdnConvPostConvExactHalf128Kernel<false, true>
                <<<grid, 128, 0, cudaStreamPerThread>>>(
                static_cast<const half *>(qkvInput.cudaData),
                static_cast<const float *>(convWeight.cudaData),
                static_cast<float *>(convState.cudaData),
                static_cast<const float *>(normWeight.cudaData),
                static_cast<const half *>(gInput.cudaData),
                static_cast<const half *>(betaInput.cudaData),
                static_cast<half *>(q.cudaData), static_cast<half *>(k.cudaData),
                nullptr, static_cast<half *>(g.cudaData), nullptr,
                static_cast<half *>(kBeta.cudaData), static_cast<half *>(vBeta.cudaData),
                seqLen, paddedSeqLen, chunks, keyHeads, valueHeads, normEps, qScaleH);
        } else {
            FastllmQwen35GdnConvPostConvExactHalf128Kernel<false, false>
                <<<grid, 128, 0, cudaStreamPerThread>>>(
                static_cast<const half *>(qkvInput.cudaData),
                static_cast<const float *>(convWeight.cudaData),
                static_cast<float *>(convState.cudaData),
                static_cast<const float *>(normWeight.cudaData),
                static_cast<const half *>(gInput.cudaData),
                static_cast<const half *>(betaInput.cudaData),
                static_cast<half *>(q.cudaData), static_cast<half *>(k.cudaData),
                nullptr, static_cast<half *>(g.cudaData), nullptr,
                static_cast<half *>(kBeta.cudaData), static_cast<half *>(vBeta.cudaData),
                seqLen, paddedSeqLen, chunks, keyHeads, valueHeads, normEps, qScaleH);
        }
    } else {
        if (initializeState) {
            FastllmQwen35GdnConvPostConvExactHalf128Kernel<true, true>
                <<<grid, 128, 0, cudaStreamPerThread>>>(
                static_cast<const half *>(qkvInput.cudaData),
                static_cast<const float *>(convWeight.cudaData),
                static_cast<float *>(convState.cudaData),
                static_cast<const float *>(normWeight.cudaData),
                static_cast<const half *>(gInput.cudaData),
                static_cast<const half *>(betaInput.cudaData),
                static_cast<half *>(q.cudaData), static_cast<half *>(k.cudaData),
                static_cast<half *>(v.cudaData), static_cast<half *>(g.cudaData),
                static_cast<half *>(beta.cudaData),
                static_cast<half *>(kBeta.cudaData), static_cast<half *>(vBeta.cudaData),
                seqLen, paddedSeqLen, chunks, keyHeads, valueHeads, normEps, qScaleH);
        } else {
            FastllmQwen35GdnConvPostConvExactHalf128Kernel<true, false>
                <<<grid, 128, 0, cudaStreamPerThread>>>(
                static_cast<const half *>(qkvInput.cudaData),
                static_cast<const float *>(convWeight.cudaData),
                static_cast<float *>(convState.cudaData),
                static_cast<const float *>(normWeight.cudaData),
                static_cast<const half *>(gInput.cudaData),
                static_cast<const half *>(betaInput.cudaData),
                static_cast<half *>(q.cudaData), static_cast<half *>(k.cudaData),
                static_cast<half *>(v.cudaData), static_cast<half *>(g.cudaData),
                static_cast<half *>(beta.cudaData),
                static_cast<half *>(kBeta.cudaData), static_cast<half *>(vBeta.cudaData),
                seqLen, paddedSeqLen, chunks, keyHeads, valueHeads, normEps, qScaleH);
        }
    }
    const cudaError_t err = cudaGetLastError();
    if (prevDev >= 0 && prevDev != targetDev) cudaSetDevice(prevDev);
    return err == cudaSuccess;
}

namespace fastllm::qwen4 {

size_t BatchConv1DSpecBytes(int count) {
    const size_t raw = size_t(std::max(1, count)) * sizeof(Qwen4BatchConv1DItem);
    return (raw + 255u) & ~size_t(255u);
}

size_t BatchGdnSeqSpecBytes(int count) {
    const size_t raw = size_t(std::max(1, count)) * sizeof(Qwen4BatchGdnSeqItem);
    return (raw + 255u) & ~size_t(255u);
}

size_t BatchDecodePtrTableBytes(int count) {
    const size_t raw = size_t(std::max(1, count)) * sizeof(float *);
    return (raw + 255u) & ~size_t(255u);
}

bool FillBatchDecodeConv1DSpec(void *hostOut, const std::vector<Data*> &histories,
                               int channels, int taps, int device) {
    using namespace fastllm;
    const int count = int(histories.size());
    if (!hostOut || count <= 0 || count > 65535 || channels <= 0 || taps != 4) return false;
    auto **dst = static_cast<float **>(hostOut);
    const std::vector<int> shape{1, channels, taps};
    for (int i = 0; i < count; ++i) {
        const auto *st = histories[i];
        if (!st || !Qwen4DenseCudaTensor(*st, device) || st->dataType != FLOAT32 ||
            st->dims != shape || (reinterpret_cast<uintptr_t>(st->cudaData) & 15u) != 0u)
            return false;
        dst[i] = static_cast<float *>(st->cudaData);
    }
    return true;
}

bool FillBatchDecodeGdnSpec(void *hostOut, const std::vector<Data*> &states,
                            int valueHeads, int device) {
    using namespace fastllm;
    const int count = int(states.size());
    if (!hostOut || count <= 0 || count > 65535 || valueHeads <= 0) return false;
    auto **dst = static_cast<float **>(hostOut);
    const std::vector<int> shape{1, valueHeads, 128, 128};
    for (int i = 0; i < count; ++i) {
        const auto *st = states[i];
        if (!st || !Qwen4DenseCudaTensor(*st, device) || st->dataType != FLOAT32 || st->dims != shape)
            return false;
        dst[i] = static_cast<float *>(st->cudaData);
    }
    return true;
}

bool LaunchBatchGdnDecodeConv1DIndirect(const Data &qkv, const Data &weight,
                                        const void *deviceSpec, int count, int taps, Data &output) {
    using namespace fastllm;
    using namespace fastllm_causal_conv;
    if (!deviceSpec || count <= 0 || count > 65535 || taps != 4) return false;
    const int device = FastllmCudaGetDevice();
    if (!Qwen4DenseCudaTensor(qkv, device) || !Qwen4DenseCudaTensor(weight, device) ||
        !Qwen4DenseCudaTensor(output, device) || !Qwen4CudaActivationType(qkv.dataType) ||
        weight.dataType != FLOAT32 || output.dataType != FLOAT32 || qkv.dims.size() != 3 ||
        qkv.dims[0] != 1 || qkv.dims[1] != count || output.dims != qkv.dims) return false;
    const int channels = qkv.dims[2];
    if (channels <= 0 || weight.Count(0) != uint64_t(channels) * 4 ||
        (reinterpret_cast<uintptr_t>(weight.cudaData) & 15u) != 0u) return false;
    constexpr int threads = 128;
    const dim3 grid((unsigned(channels) - 1) / threads + 1, count);
    const HistoryRowsPtr hptr{static_cast<float *const *>(deviceSpec)};
    auto launch = [&](auto *typedInput) {
        using T = std::remove_cv_t<std::remove_pointer_t<decltype(typedInput)>>;
        const float *w = static_cast<const float *>(weight.cudaData);
        float *dst = static_cast<float *>(output.cudaData);
        bool launchedPdl = false;
#if !defined(USE_ROCM) && CUDART_VERSION >= 12000
        if (FastllmCudaRuntimeArch() >= 90) {
            cudaLaunchAttribute attr{};
            attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
            attr.val.programmaticStreamSerializationAllowed = 1;
            cudaLaunchConfig_t cfg{};
            cfg.gridDim = grid;
            cfg.blockDim = dim3(threads);
            cfg.dynamicSmemBytes = 0;
            cfg.stream = cudaStreamPerThread;
            cfg.attrs = &attr;
            cfg.numAttrs = 1;
            launchedPdl = (cudaLaunchKernelEx(&cfg,
                CausalDepthwiseConv1DDecodeRowsKernel<T, true, true, HistoryRowsPtr>,
                typedInput, w, hptr, dst, channels, 4, true) == cudaSuccess);
        }
#endif
        if (!launchedPdl) {
            CausalDepthwiseConv1DDecodeRowsKernel<T, true, false, HistoryRowsPtr>
                <<<grid, threads, 0, cudaStreamPerThread>>>(
                typedInput, w, hptr, dst, channels, 4, true);
        }
    };
    if (qkv.dataType == FLOAT16) launch(static_cast<const half *>(qkv.cudaData));
    else if (qkv.dataType == BFLOAT16) launch(static_cast<const __nv_bfloat16 *>(qkv.cudaData));
    else launch(static_cast<const float *>(qkv.cudaData));
    return cudaGetLastError() == cudaSuccess;
}

bool LaunchBatchGdnDecodeOutputIndirect(const Data &qkv, const Data &alpha, const Data &beta,
                                        const Data &z, const Data &aLog, const Data &dtBias,
                                        const Data &norm, const void *deviceSpec, int count,
                                        int keyHeads, int valueHeads, float recurrentEps,
                                        float normEps, Data &output, bool tiledOutput) {
    using namespace fastllm;
    if (!deviceSpec || count <= 0 || count > 65535 || keyHeads <= 0 || valueHeads <= 0 ||
        (valueHeads % keyHeads) != 0) return false;
    const int device = FastllmCudaGetDevice();
    for (const Data *d : {&qkv, &alpha, &beta, &z, &aLog, &dtBias, &norm, static_cast<const Data *>(&output)})
        if (!Qwen4DenseCudaTensor(*d, device)) return false;
    const int qkvChannels = (2 * keyHeads + valueHeads) * 128;
    const int gateChannels = valueHeads * 128;
    const DataType actType = alpha.dataType;
    if (qkv.dataType != FLOAT32 || (actType != FLOAT16 && actType != BFLOAT16) ||
        beta.dataType != actType || z.dataType != actType ||
        aLog.dataType != FLOAT32 || dtBias.dataType != FLOAT32 ||
        norm.dataType != FLOAT32 || output.dataType != actType ||
        qkv.dims != std::vector<int>({1, count, qkvChannels}) ||
        alpha.dims != std::vector<int>({1, count, valueHeads}) ||
        beta.dims != std::vector<int>({1, count, valueHeads}) ||
        z.dims != std::vector<int>({1, count, gateChannels}) ||
        output.dims != std::vector<int>({1, count, gateChannels})) return false;
    const float invHead = 1.f / std::sqrt(128.f);
    auto *const *statePtrs = static_cast<float *const *>(deviceSpec);
    auto runTyped = [&](auto tag) {
        using T = decltype(tag);
        fastllm_strata_gdn::IndirectRequestsT<T> batch{
            static_cast<const float *>(qkv.cudaData),
            static_cast<const T *>(alpha.cudaData),
            static_cast<const T *>(beta.cudaData),
            static_cast<const T *>(z.cudaData),
            statePtrs,
            static_cast<T *>(output.cudaData),
            size_t(qkvChannels), size_t(gateChannels), size_t(gateChannels),
            valueHeads
        };
        if (TryTiledGdn(batch, count, static_cast<const float *>(aLog.cudaData),
                        static_cast<const float *>(dtBias.cudaData), static_cast<const float *>(norm.cudaData),
                        keyHeads, valueHeads, recurrentEps, normEps, invHead, tiledOutput)) return true;
        fastllm_strata_gdn::step_norm_kernel<2, false, fastllm_strata_gdn::IndirectRequestsT<T>><<<
            dim3(valueHeads, count), dim3(128, 2), 0, cudaStreamPerThread>>>(
            batch, static_cast<const float *>(aLog.cudaData),
            static_cast<const float *>(dtBias.cudaData),
            static_cast<const float *>(norm.cudaData),
            keyHeads, valueHeads, recurrentEps, normEps, invHead, tiledOutput);
        return cudaGetLastError() == cudaSuccess;
    };
    return actType == BFLOAT16 ? runTyped(__nv_bfloat16{}) : runTyped(half{});
}

bool FillBatchConv1DSpec(void *hostOut, const std::vector<GdnSeqConvRow> &rows,
                         int totalRows, int channels, int device) {
    using namespace fastllm;
    const int count = int(rows.size());
    if (!hostOut || count <= 0 || count > 65535 || channels <= 0 || totalRows <= 0) return false;
    auto *dst = static_cast<Qwen4BatchConv1DItem *>(hostOut);
    for (int i = 0; i < count; ++i) {
        const auto &it = rows[i];
        if (!it.convState || !Qwen4DenseCudaTensor(*it.convState, device) ||
            it.convState->dataType != FLOAT32 || it.convState->Count(0) != uint64_t(channels) * 4 ||
            (reinterpret_cast<uintptr_t>(it.convState->cudaData) & 15u) != 0u ||
            it.seqLen <= 0 || it.startRow < 0 || it.startRow > totalRows - it.seqLen)
            return false;
        half *capPtr = nullptr;
        if (it.convCapture) {
            if (!Qwen4DenseCudaTensor(*it.convCapture, device) || (it.convCapture->dataType != FLOAT16 && it.convCapture->dataType != BFLOAT16) ||
                it.convCapture->dims != std::vector<int>({1, it.seqLen, channels})) return false;
            capPtr = static_cast<half *>(it.convCapture->cudaData);
        }
        dst[i] = {static_cast<float *>(it.convState->cudaData), capPtr, it.startRow, it.seqLen};
    }
    return true;
}

// A shape-keyed verification graph can only capture a kernel that reloads request pointers.
static bool SupportsIndirectGdnSequence(int count) {
    return count > 0 && count <= 65535 && FastllmCudaRuntimeArch() >= 70;
}

bool FillBatchGdnSeqSpec(void *hostOut, const std::vector<GdnSeqCaptureRow> &rows,
                         int totalRows, GdnHeads heads, DataType alphaType, int device) {
    using namespace fastllm;
    const int count = int(rows.size());
    if (!hostOut || !SupportsIndirectGdnSequence(count) ||
        heads.keyDim != 128 || heads.valueDim != 128) return false;
    auto *dst = static_cast<Qwen4BatchGdnSeqItem *>(hostOut);
    for (int i = 0; i < count; ++i) {
        const auto &it = rows[i];
        if (!it.state || !it.updates ||
            !Qwen4DenseCudaTensor(*it.state, device) ||
            !Qwen4DenseCudaTensor(*it.updates, device) ||
            it.state->dataType != FLOAT32 || it.updates->dataType != FLOAT32 ||
            it.state->dims != std::vector<int>({1, heads.values, 128, 128}) ||
            it.updates->dims != std::vector<int>({1, it.seqLen, heads.values, 257}) ||
            it.seqLen <= 0 || it.startRow < 0 || it.startRow + it.seqLen > totalRows) return false;
        float *nextPtr = nullptr;
        if (it.nextState) {
            if (!Qwen4DenseCudaTensor(*it.nextState, device) || it.nextState->dataType != FLOAT32 ||
                it.nextState->dims != std::vector<int>({1, heads.values, 128, 128})) return false;
            nextPtr = static_cast<float *>(it.nextState->cudaData);
        }
        const float *pendPtr = nullptr;
        int pendCount = 0;
        if (it.pendingCommitted > 0) {
            if (!it.pendingUpdates || !Qwen4DenseCudaTensor(*it.pendingUpdates, device) ||
                it.pendingUpdates->dataType != FLOAT32 || it.pendingUpdates->dims.size() != 4 ||
                it.pendingUpdates->dims[0] != 1 || it.pendingUpdates->dims[1] < it.pendingCommitted ||
                it.pendingUpdates->dims[2] != heads.values || it.pendingUpdates->dims[3] != 257 ||
                it.pendingUpdates->cudaData == it.updates->cudaData) return false;
            pendPtr = static_cast<const float *>(it.pendingUpdates->cudaData);
            pendCount = it.pendingCommitted;
        }
        void *aCap = nullptr, *bCap = nullptr;
        if (it.alphaCapture) {
            if (!Qwen4DenseCudaTensor(*it.alphaCapture, device) ||
                it.alphaCapture->dataType != alphaType ||
                it.alphaCapture->dims != std::vector<int>({1, it.seqLen, heads.values})) return false;
            aCap = it.alphaCapture->cudaData;
        }
        if (it.betaCapture) {
            if (!Qwen4DenseCudaTensor(*it.betaCapture, device) ||
                it.betaCapture->dataType != alphaType ||
                it.betaCapture->dims != std::vector<int>({1, it.seqLen, heads.values})) return false;
            bCap = it.betaCapture->cudaData;
        }
        dst[i] = {
            static_cast<float *>(it.state->cudaData),
            nextPtr,
            static_cast<float *>(it.updates->cudaData),
            aCap, bCap, pendPtr, it.startRow, it.seqLen, pendCount
        };
    }
    return true;
}

bool LaunchBatchGdnConv1DIndirect(const Data &qkv, const Data &weight,
                                  const void *deviceSpec, int count,
                                  Data &output) {
    using namespace fastllm;
    if (!deviceSpec || count <= 0 || count > 65535)
        return false;
    const int device = FastllmCudaGetDevice();
    if (!Qwen4DenseCudaTensor(qkv, device) || !Qwen4DenseCudaTensor(weight, device) ||
        !Qwen4DenseCudaTensor(output, device)) return false;
    if ((qkv.dataType != FLOAT16 && qkv.dataType != BFLOAT16) || weight.dataType != FLOAT32 || output.dataType != FLOAT32 ||
        qkv.dims.size() != 3 || qkv.dims[0] != 1 || output.dims != qkv.dims) return false;
    const int channels = qkv.dims[2];
    if (channels <= 0 || weight.Count(0) != uint64_t(channels) * 4 ||
        (reinterpret_cast<uintptr_t>(weight.cudaData) & 15u) != 0u) return false;

    const Qwen4BatchConv1DSpecPtr specPtr{static_cast<const Qwen4BatchConv1DItem *>(deviceSpec), count};
    const dim3 grid1((channels + 63) / 64, count);
    // Capture the original activation bits for rollback, and promote the
    // convolution to FP32 exactly as in the non-indirect path.
    if (qkv.dataType == BFLOAT16) {
        CausalDepthwiseConv1DPrefillBatchSingleTileKernel<false, Qwen4BatchConv1DSpecPtr, __nv_bfloat16>
            <<<grid1, 64, 0, cudaStreamPerThread>>>(
            static_cast<const __nv_bfloat16 *>(qkv.cudaData), static_cast<const float *>(weight.cudaData),
            specPtr, static_cast<float *>(output.cudaData), channels);
        return cudaGetLastError() == cudaSuccess;
    }
    bool launchedPdl1 = false;
#if !defined(USE_ROCM) && CUDART_VERSION >= 12000
    if (FastllmCudaRuntimeArch() >= 90) {
        cudaLaunchAttribute attr{};
        attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr.val.programmaticStreamSerializationAllowed = 1;
        cudaLaunchConfig_t cfg{};
        cfg.gridDim = grid1;
        cfg.blockDim = dim3(64);
        cfg.dynamicSmemBytes = 0;
        cfg.stream = cudaStreamPerThread;
        cfg.attrs = &attr;
        cfg.numAttrs = 1;
        launchedPdl1 = (cudaLaunchKernelEx(&cfg,
            CausalDepthwiseConv1DPrefillBatchSingleTileKernel<true, Qwen4BatchConv1DSpecPtr>,
            static_cast<const half *>(qkv.cudaData), static_cast<const float *>(weight.cudaData),
            specPtr, static_cast<float *>(output.cudaData), channels) == cudaSuccess);
    }
#endif
    if (!launchedPdl1) {
        CausalDepthwiseConv1DPrefillBatchSingleTileKernel<false, Qwen4BatchConv1DSpecPtr>
            <<<grid1, 64, 0, cudaStreamPerThread>>>(
            static_cast<const half *>(qkv.cudaData), static_cast<const float *>(weight.cudaData),
            specPtr, static_cast<float *>(output.cudaData), channels);
    }
    return cudaGetLastError() == cudaSuccess;
}

bool LaunchBatchGdnCaptureUpdatesIndirect(const Data &qkv, const Data &alpha, const Data &beta,
                                          const Data &aLog, const Data &dtBias,
                                          const void *deviceSpec, int count,
                                          Data &output, int keyHeads, int valueHeads, float recurrentEps) {
    using namespace fastllm;
    if (!deviceSpec || !SupportsIndirectGdnSequence(count))
        return false;
    const int device = FastllmCudaGetDevice();
    for (const Data *d : {&qkv, &alpha, &beta, &aLog, &dtBias, static_cast<const Data *>(&output)})
        if (!Qwen4DenseCudaTensor(*d, device)) return false;
    if (keyHeads <= 0 || valueHeads <= 0 || (valueHeads % keyHeads) != 0 ||
        qkv.dataType != FLOAT32 || aLog.dataType != FLOAT32 || dtBias.dataType != FLOAT32 ||
        output.dataType != FLOAT32 || alpha.dataType != beta.dataType ||
        (alpha.dataType != FLOAT32 && alpha.dataType != FLOAT16 && alpha.dataType != BFLOAT16))
        return false;
    const Qwen4BatchGdnSeqSpecPtr specPtr{static_cast<const Qwen4BatchGdnSeqItem *>(deviceSpec), count};
    const float inverseHead = 1.0f / std::sqrt(128.0f);
    auto launch = [&](auto *typedAlpha) {
        using T = std::remove_cv_t<std::remove_pointer_t<decltype(typedAlpha)>>;
        auto runV = [&](auto vtTag) {
            constexpr int VT = decltype(vtTag)::value;
            constexpr int KG = 128 / VT;
            const dim3 grid(valueHeads * (128 / VT), count);
            bool pdlOk = false;
#if !defined(USE_ROCM) && CUDART_VERSION >= 12000
            if (FastllmCudaRuntimeArch() >= 90) {
                cudaLaunchAttribute attr{};
                attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
                attr.val.programmaticStreamSerializationAllowed = 1;
                cudaLaunchConfig_t cfg{};
                cfg.gridDim = grid;
                cfg.blockDim = dim3(VT, KG);
                cfg.dynamicSmemBytes = 0;
                cfg.stream = cudaStreamPerThread;
                cfg.attrs = &attr;
                cfg.numAttrs = 1;
                pdlOk = (cudaLaunchKernelEx(&cfg,
                    Qwen4GatedDeltaRuleSequenceRegBatchKernel<T, VT, KG, true, Qwen4BatchGdnSeqSpecPtr>,
                    static_cast<const float *>(qkv.cudaData), typedAlpha,
                    static_cast<const T *>(beta.cudaData), static_cast<const float *>(aLog.cudaData),
                    static_cast<const float *>(dtBias.cudaData), specPtr, static_cast<float *>(output.cudaData),
                    keyHeads, valueHeads, recurrentEps, inverseHead,
                    static_cast<const half *>(nullptr), static_cast<const float *>(nullptr),
                    static_cast<half *>(nullptr), 0.0f, false, static_cast<int *>(nullptr)) == cudaSuccess);
            }
#endif
            if (!pdlOk) {
                Qwen4GatedDeltaRuleSequenceRegBatchKernel<T, VT, KG, false, Qwen4BatchGdnSeqSpecPtr>
                    <<<grid, dim3(VT, KG), 0, cudaStreamPerThread>>>(
                    static_cast<const float *>(qkv.cudaData), typedAlpha,
                    static_cast<const T *>(beta.cudaData), static_cast<const float *>(aLog.cudaData),
                    static_cast<const float *>(dtBias.cudaData), specPtr, static_cast<float *>(output.cudaData),
                    keyHeads, valueHeads, recurrentEps, inverseHead);
            }
        };
        if (count == 1 && FastllmCudaRuntimeArch() >= 120) {
            runV(std::integral_constant<int, 16>{});
        } else {
            runV(std::integral_constant<int, 32>{});
        }
    };
    if (alpha.dataType == FLOAT32) launch(static_cast<const float *>(alpha.cudaData));
    else if (alpha.dataType == FLOAT16) launch(static_cast<const half *>(alpha.cudaData));
    else launch(static_cast<const __nv_bfloat16 *>(alpha.cudaData));
    return cudaGetLastError() == cudaSuccess;
}

bool LaunchBatchGdnCaptureUpdatesFusedGateIndirect(
        const Data &qkv, const Data &alpha, const Data &beta,
        const Data &aLog, const Data &dtBias, const Data &z, const Data &normWeight,
        const void *deviceSpec, int count,
        Data &coreOut, int keyHeads, int valueHeads,
        float recurrentEps, float normEps, bool tiledOutput) {
    using namespace fastllm;
    const int arch = FastllmCudaRuntimeArch();
    if (!deviceSpec || !SupportsIndirectGdnSequence(count) || arch < 80 ||
        (count > 8 && arch != 120) || valueHeads < 1 || valueHeads > 64) {
        return false;
    }
    const int device = FastllmCudaGetDevice();
    for (const Data *d : {&qkv, &alpha, &beta, &aLog, &dtBias, &z, &normWeight, static_cast<const Data *>(&coreOut)})
        if (!Qwen4DenseCudaTensor(*d, device)) return false;
    if (keyHeads <= 0 || valueHeads <= 0 || (valueHeads % keyHeads) != 0 ||
        qkv.dataType != FLOAT32 || aLog.dataType != FLOAT32 || dtBias.dataType != FLOAT32 ||
        normWeight.dataType != FLOAT32 || z.dataType != FLOAT16 || coreOut.dataType != FLOAT16 ||
        alpha.dataType != beta.dataType ||
        (alpha.dataType != FLOAT32 && alpha.dataType != FLOAT16 && alpha.dataType != BFLOAT16) ||
        normWeight.Count(0) != 128 || !(normEps > 0.0f) ||
        (reinterpret_cast<uintptr_t>(normWeight.cudaData) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(z.cudaData) & 7u) != 0u ||
        (reinterpret_cast<uintptr_t>(coreOut.cudaData) & 7u) != 0u) {
        return false;
    }
    const int totalRows = qkv.dims[1];
    if (z.dims != std::vector<int>({1, totalRows, valueHeads * 128}) ||
        coreOut.dims != z.dims) return false;

    const size_t heads = size_t(count) * valueHeads;
    const size_t rawFloats = size_t(totalRows) * valueHeads * 128;
    int *counters = FastllmCudaSplitKGraphCounters::Scope::Take(heads);
    struct Workspace {
        void *ptr = nullptr;
        ~Workspace() { if (ptr) FastllmCudaFree(ptr); }
    } scratch;
    if (FastllmCudaTryMalloc(&scratch.ptr, rawFloats * sizeof(float) + (counters ? 0 : heads * sizeof(int))) !=
        FASTLLM_CUDA_TRY_MALLOC_SUCCESS) return false;
    auto *rawCore = static_cast<float *>(scratch.ptr);
    if (!counters) {
        counters = reinterpret_cast<int *>(rawCore + rawFloats);
        if (cudaMemsetAsync(counters, 0, heads * sizeof(int), cudaStreamPerThread) != cudaSuccess) return false;
    }

    const Qwen4BatchGdnSeqSpecPtr specPtr{static_cast<const Qwen4BatchGdnSeqItem *>(deviceSpec), count};
    const float inverseHead = 1.0f / std::sqrt(128.0f);
    auto launch = [&](auto *typedAlpha) {
        using T = std::remove_cv_t<std::remove_pointer_t<decltype(typedAlpha)>>;
        auto runV = [&](auto vtTag) {
            constexpr int VT = decltype(vtTag)::value;
            constexpr int KG = 128 / VT;
            const dim3 grid(valueHeads * (128 / VT), count);
            bool pdlOk = false;
#if !defined(USE_ROCM) && CUDART_VERSION >= 12000
            if (FastllmCudaRuntimeArch() >= 90) {
                cudaLaunchAttribute attr{};
                attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
                attr.val.programmaticStreamSerializationAllowed = 1;
                cudaLaunchConfig_t cfg{};
                cfg.gridDim = grid;
                cfg.blockDim = dim3(VT, KG);
                cfg.dynamicSmemBytes = 0;
                cfg.stream = cudaStreamPerThread;
                cfg.attrs = &attr;
                cfg.numAttrs = 1;
                pdlOk = (cudaLaunchKernelEx(&cfg,
                    Qwen4GatedDeltaRuleSequenceRegBatchKernel<T, VT, KG, true, Qwen4BatchGdnSeqSpecPtr, true>,
                    static_cast<const float *>(qkv.cudaData), typedAlpha,
                    static_cast<const T *>(beta.cudaData), static_cast<const float *>(aLog.cudaData),
                    static_cast<const float *>(dtBias.cudaData), specPtr, rawCore,
                    keyHeads, valueHeads, recurrentEps, inverseHead,
                    static_cast<const half *>(z.cudaData), static_cast<const float *>(normWeight.cudaData),
                    static_cast<half *>(coreOut.cudaData), normEps, tiledOutput, counters) == cudaSuccess);
            }
#endif
            if (!pdlOk) {
                Qwen4GatedDeltaRuleSequenceRegBatchKernel<T, VT, KG, false, Qwen4BatchGdnSeqSpecPtr, true>
                    <<<grid, dim3(VT, KG), 0, cudaStreamPerThread>>>(
                    static_cast<const float *>(qkv.cudaData), typedAlpha,
                    static_cast<const T *>(beta.cudaData), static_cast<const float *>(aLog.cudaData),
                    static_cast<const float *>(dtBias.cudaData), specPtr, rawCore,
                    keyHeads, valueHeads, recurrentEps, inverseHead,
                    static_cast<const half *>(z.cudaData), static_cast<const float *>(normWeight.cudaData),
                    static_cast<half *>(coreOut.cudaData), normEps, tiledOutput, counters);
            }
        };
        if (count == 1 && FastllmCudaRuntimeArch() >= 120) {
            runV(std::integral_constant<int, 16>{});
        } else {
            runV(std::integral_constant<int, 32>{});
        }
    };
    if (alpha.dataType == FLOAT32) launch(static_cast<const float *>(alpha.cudaData));
    else if (alpha.dataType == FLOAT16) launch(static_cast<const half *>(alpha.cudaData));
    else launch(static_cast<const __nv_bfloat16 *>(alpha.cudaData));
    return cudaGetLastError() == cudaSuccess;
}

} // namespace fastllm::qwen4

namespace {
__global__ void Qwen4MoeJoinFloat16VecKernel(const float4 *__restrict__ routed,
                                             const float4 *__restrict__ shared,
                                             uint2 *__restrict__ output, int vectors) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < vectors) {
        const float4 a = routed[i];
        const float4 b = shared[i];
        const half2 lo = __floats2half2_rn(a.x + b.x, a.y + b.y);
        const half2 hi = __floats2half2_rn(a.z + b.z, a.w + b.w);
        uint2 packed;
        packed.x = *reinterpret_cast<const unsigned int *>(&lo);
        packed.y = *reinterpret_cast<const unsigned int *>(&hi);
        output[i] = packed;
    }
}

__global__ void Qwen4MoeJoinFloat16Kernel(const float *__restrict__ routed,
                                          const float *__restrict__ shared,
                                          half *__restrict__ output, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        output[i] = __float2half_rn(routed[i] + shared[i]);
    }
}
} // namespace

bool FastllmCudaQwen4MoeJoinFloat16(const float *routed, const float *shared,
                                    void *output, int count) {
    if (!routed || !shared || !output || count <= 0 ||
        output == routed || output == shared) return false;
    if ((count & 3) == 0 &&
        (reinterpret_cast<uintptr_t>(routed) & 15) == 0 &&
        (reinterpret_cast<uintptr_t>(shared) & 15) == 0 &&
        (reinterpret_cast<uintptr_t>(output) & 7) == 0) {
        const int vectors = count >> 2;
        Qwen4MoeJoinFloat16VecKernel<<<(vectors + 255) / 256, 256, 0, cudaStreamPerThread>>>(
            reinterpret_cast<const float4 *>(routed),
            reinterpret_cast<const float4 *>(shared),
            reinterpret_cast<uint2 *>(output), vectors);
    } else {
        Qwen4MoeJoinFloat16Kernel<<<(count + 255) / 256, 256, 0, cudaStreamPerThread>>>(
            routed, shared, static_cast<half *>(output), count);
    }
    return cudaPeekAtLastError() == cudaSuccess;
}
