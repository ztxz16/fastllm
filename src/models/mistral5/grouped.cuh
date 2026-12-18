#pragma once
#include "experts.cuh"

namespace fastllm::mistral5 {

// W1 and W2 share the same route tiles. Tails have no padding reads.
constexpr int TensorGroup = 32, TuringColumns = 64;
struct Job {
    // Offset into the route permutation, valid on both TP ranks.
    int expert, count, first;
};

// The first row of each expert can start a job. Every additional job
// requires another full group of rows for that expert.
constexpr int maxJobs(int rows) {
    return rows <= Experts ? rows : Experts + (rows - Experts) / TensorGroup;
}

__device__ inline void appendJobs(Job *jobs, int *total, int expert, int first, int count) {
    int j = atomicAdd(total, (count + TensorGroup - 1) / TensorGroup);
    for (int i = 0; i < count; i += TensorGroup)
        jobs[j++] = {expert, min(TensorGroup, count - i), first + i};
}

// Keep each expert's tokens contiguous in both projections. Consume hits
// before admitting misses, so an early tile cannot evict a later tile's hits.
// All writes still use the original token and rank, including split batches.
__global__ void SortRoutes(Work w, int n, const int *keyToSlot) {
    __shared__ int offsets[Experts], hits, misses, total;
    int e = threadIdx.x;
    offsets[e] = 0;
    if (!e) hits = misses = total = 0;
    __syncthreads();
    for (int i = e; i < n; i += Experts) atomicAdd(offsets + w.routes[i], 1);
    __syncthreads();
    bool hit = !keyToSlot || keyToSlot[e] >= 0;
    int count = offsets[e];
    int at = count ? atomicAdd(hit ? &hits : &misses, count) : 0;
    __syncthreads();
    offsets[e] = at + (hit ? 0 : hits);
    if (!keyToSlot && count) appendJobs(w.jobs, &total, e, offsets[e], count);
    __syncthreads();
    if (!keyToSlot && !e) *w.numJobs = total;
    for (int i = e; i < n; i += Experts) {
        int id = w.routes[i];
        int j = atomicAdd(offsets + id, 1);
        w.order[j] = i;
        if (keyToSlot) w.sorted[j] = id;
    }
}

// Each tile is contiguous after SortRoutes. Cache replacement is one to
// one within each protected tile, so adjacent equal IDs stay together.
__global__ void GroupRoutes(const int *routes, int n, Job *jobs, int *numJobs, int first) {
    __shared__ int total;
    if (!threadIdx.x) total = 0;
    __syncthreads();
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        if (i && routes[i - 1] == routes[i]) continue;
        int end = i + 1;
        while (end < n && routes[end] == routes[i]) ++end;
        appendJobs(jobs, &total, routes[i], first + i, end - i);
    }
    __syncthreads();
    if (!threadIdx.x) *numJobs = total;
}

// Expand four checkpoint E2M1 values with their original E8M0 scale.
// The portable path looks up the magnitude and copies each sign bit.
__device__ inline uint2 unpack4(unsigned q, unsigned scale) {
#if CUDART_VERSION >= 13050 && defined(__CUDA_ARCH_FAMILY_SPECIFIC__) && __CUDA_ARCH__ / 10 == 120
    // Both nibbles use the same E8M0 exponent. Convert and scale in one instruction.
    uint2 v;
    unsigned short pair = scale * 0x101u;
    asm("{ .reg .b8 x,y,z,t; "
        "mov.b32 {x,y,z,t}, %2; "
        "cvt.rn.scaled::n2::ue8m0.bf16x2.e2m1x2 %0,x,%3; "
        "cvt.rn.scaled::n2::ue8m0.bf16x2.e2m1x2 %1,y,%3; }"
        : "=r"(v.x), "=r"(v.y) : "r"(q), "h"(pair));
    return v;
#else
    scale <<= 7;
    unsigned lo = __byte_perm(0xc0800000u, 0xc0804000u, q);
    unsigned hi = __byte_perm(0x3f3f3f00u, 0x40404040u, q);
    unsigned a = __byte_perm(lo, hi, 0x5140) | ((q & 8) << 12) | ((q & 128) << 24);
    unsigned b = __byte_perm(lo, hi, 0x7362) | ((q & 2048) << 4) | ((q & 32768) << 16);
    auto mul = [=](unsigned x) {
        __nv_bfloat162 pair(__ushort_as_bfloat16(x), __ushort_as_bfloat16(x >> 16));
        __nv_bfloat162_raw v = __hmul2(pair, __bfloat162bfloat162(__ushort_as_bfloat16(scale)));
        return unsigned(v.x) | (unsigned(v.y) << 16);
    };
    return make_uint2(mul(a), mul(b));
#endif
}

// A warp reuses 32 tokens across two 16-column fragments. Each lane
// reads a complete 32-value E8M0 group once, in checkpoint order.
constexpr int Fragments = 2, TensorColumns = 4 * 16 * Fragments;
static_assert((ExpertDim / 2) % TensorColumns == 0 && (Latent / 2) % TensorColumns == 0);

template<bool Up, int TileRows, class Record>
__device__ __forceinline__ void tensorTile(Work w, const Record &rec, const Job &job, int offset) {
    const int *order = w.order + job.first;
    const auto *weights = Up ? rec.w1 : rec.w2;
    const auto *scales = Up ? rec.s1 : rec.s2;
    constexpr int D = Up ? Latent : ExpertDim, Blocks = TileRows / 8;
    int lane = threadIdx.x % 32, r = lane / 4, sub = lane % 4;
    int first = rowId() * 16 * Fragments + r;
    int slots[2 * Blocks];
    #pragma unroll
    for (int i = 0; i < 2 * Blocks; ++i) {
        int t = 8 * (i / 2) + 2 * sub + i % 2;
        slots[i] = order[t < job.count ? t : 0];
    }
    const BF *input[Blocks];
    float acc[Fragments][Blocks][4] = {};
    #pragma unroll
    for (int t = 0; t < Blocks; ++t) {
        int i = 8 * t + r;
        int slot = order[i < job.count ? i : 0];
        input[t] = Up ? w.latent + (slot / Selected) * D : w.expertUp + slot * D;
    }
    #pragma unroll 1
    for (int base = sub * 32; base < D; base += 128) {
        uint4 weightsLo[Fragments], weightsHi[Fragments];
        unsigned scalesLo[Fragments], scalesHi[Fragments];
        #pragma unroll
        for (int col = 0; col < Fragments; ++col) {
            int row = first + col * 16;
            weightsLo[col] = *reinterpret_cast<const uint4 *>(weights + (row * D + base) / 2);
            weightsHi[col] = *reinterpret_cast<const uint4 *>(weights + ((row + 8) * D + base) / 2);
            scalesLo[col] = unsigned(scales[(row * D + base) / 32]);
            scalesHi[col] = unsigned(scales[((row + 8) * D + base) / 32]);
        }
        #pragma unroll
        for (int part = 0; part < 4; ++part) {
            int k = base + part * 8;
            uint4 x[Blocks];
            #pragma unroll
            for (int t = 0; t < Blocks; ++t) x[t] = *reinterpret_cast<const uint4 *>(input[t] + k);
            #pragma unroll
            for (int col = 0; col < Fragments; ++col) {
                unsigned lo = reinterpret_cast<const unsigned *>(&weightsLo[col])[part];
                unsigned hi = reinterpret_cast<const unsigned *>(&weightsHi[col])[part];
                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    uint2 a = unpack4(lo >> (j * 16), scalesLo[col]);
                    uint2 b = unpack4(hi >> (j * 16), scalesHi[col]);
                    #pragma unroll
                    for (int t = 0; t < Blocks; ++t)
                        mma16x8(acc[col][t], a, b, j ? x[t].z : x[t].x, j ? x[t].w : x[t].y);
                }
            }
        }
    }
    #pragma unroll
    for (int c = 0; c < Fragments; ++c) {
        #pragma unroll
        for (int i = 0; i < 4 * Blocks; ++i) {
            int t = (i / 4) * 8 + 2 * sub + i % 2;
            if (t >= job.count) continue;
            int dst = slots[2 * (i / 4) + i % 2];
            int col = offset + first + 16 * c + ((i / 2) % 2) * 8;
            float val = acc[c][i / 4][i % 4];
            if (Up) w.expertUp[dst * ExpertDim + col] = clampRelu2(val);
            else w.expertDown[dst * Latent + col] = BF(val);
        }
    }
}

// For W2, keep a lossless representation in the routed activation buffer.
// The common path stores exact shifted halves. Keep both the original BF16
// and column for every value that cannot round-trip through this conversion.
// Overflow rows remain in the original format for direct BF16 dot products.
constexpr int FixStride = 512;
constexpr int MaxFix = FixStride / 2 - 1;
static_assert(Selected * FixStride <= DenseDim);
__global__ void IndexTiny(Work w) {
    int id = blockIdx.x;
    if (id >= *w.numJobs) return;
    const auto &job = w.jobs[id];
    int lane = threadIdx.x % 32;
    for (int tok = threadIdx.x / 32; tok < job.count; tok += blockDim.x / 32) {
        int i = w.order[job.first + tok];
        auto fix = w.corrections + i * FixStride;
        auto src = w.expertUp + i * ExpertDim;
        int count = 0;
        for (int k = lane * 8; k < ExpertDim; k += 256) {
            Vec8 a = *reinterpret_cast<const Vec8 *>(src + k);
            unsigned mask = 0;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                float x = float(a.a[j]) * 128.f;
                if (x != float(__float2half_rn(x))) mask |= 1u << j;
            }
            int num = __popc(mask);
            int prefix = num;
#pragma unroll
            for (int d = 1; d < 32; d *= 2) {
                int tmp = __shfl_up_sync(0xffffffff, prefix, d);
                if (lane >= d) prefix += tmp;
            }
            int start = count + prefix - num;
            count += __shfl_sync(0xffffffff, prefix, 31);
            if (count > MaxFix) break;
            while (mask) {
                int col = k + __ffs(mask) - 1;
                ++start;
                fix[2 * start] = col;
                fix[2 * start + 1] = __bfloat16_as_ushort(src[col]);
                mask &= mask - 1;
            }
        }
        if (!lane) fix[0] = count <= MaxFix ? count : -1;
        if (count > MaxFix) continue;
        __syncwarp();
        // The register transpose exchanges four 32-bit pairs within
        // a four-lane group, with independent pairs for each MMA.
        for (int k = lane * 8; k < ExpertDim; k += 256) {
            Vec8 a = *reinterpret_cast<const Vec8 *>(src + k);
            unsigned v[4];
#pragma unroll
            for (int j = 0; j < 4; j++) {
                __half2_raw h = __floats2half2_rn(float(a.a[2 * j]) * 128.f, float(a.a[2 * j + 1]) * 128.f);
                v[j] = unsigned(h.x) | (unsigned(h.y) << 16);
            }
#pragma unroll
            for (int bit = 1; bit < 4; bit *= 2) {
#pragma unroll
                for (int j = 0; j < 4; j++) {
                    if (j & bit) continue;
                    unsigned other = __shfl_xor_sync(0xffffffff, (lane & bit) ? v[j] : v[j + bit], bit);
                    if (lane & bit)
                        v[j] = other;
                    else
                        v[j + bit] = other;
                }
            }
            *reinterpret_cast<uint4 *>(src + k) = make_uint4(v[0], v[1], v[2], v[3]);
        }
    }
}

constexpr int LatentStride = Latent + 8;
static_assert(LatentStride <= Selected * FixStride);

// Prepare one copy per input token for all its routed experts. The four
// consecutive half pairs of each lane map directly to four m16n8k8 ops.
// The BF16 latent is still intact for any row outside the exact range.
__global__ void PackLatent(Work w) {
    int n = blockIdx.x, i = threadIdx.x;
    static_assert(Latent == 96 * 8);
    auto src = reinterpret_cast<const __nv_bfloat162 *>(w.latent + n * Latent);
    unsigned pairs[4];
    bool bad = false;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        float2 x = __bfloat1622float2(src[(i & ~3) * 4 + (i & 3) + p * 4]);
        x.x *= 256.f;
        x.y *= 256.f;
        __half2 h = __floats2half2_rn(x.x, x.y);
        float2 y = __half22float2(h);
        bad |= x.x != y.x || x.y != y.y;
        __half2_raw a = h;
        pairs[p] = unsigned(a.x) | (unsigned(a.y) << 16);
    }
    int any = __syncthreads_or(bad);
    if (!i) w.corrections[n * LatentStride] = any;
    auto dst = reinterpret_cast<uint4 *>(w.corrections + n * LatentStride + 8);
    dst[i] = make_uint4(pairs[0], pairs[1], pairs[2], pairs[3]);
}

#if __CUDA_ARCH__ == 750
// Turing m16n8k8: one warp computes 16 output channels and up to 32 routes.
__device__ __forceinline__ unsigned e2half(unsigned q, int e) {
    unsigned mag = __byte_perm(0x3e3c3800u, 0x46444240u, q & 0x77u);
    unsigned xy = __byte_perm(0u, mag, 0x5040) | ((q & 8) << 12) | ((q & 128) << 24);
    __half2 a(__half2_raw{(unsigned short)xy, (unsigned short)(xy >> 16)});
    half2 f = __half2half2(__ushort_as_half((unsigned short)((unsigned(e) + 15u) << 10)));
    __half2_raw h = __hmul2(a, f);
    return unsigned(h.x) | (unsigned(h.y) << 16);
}

__device__ __forceinline__ void tc75(float *c, uint2 a, unsigned b) {
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5},{%6},{%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a.x), "r"(a.y), "r"(b));
}

template <bool Up, int Blocks, bool Packed, class Record>
__device__ __forceinline__ void expertMma(Work w, const Record &rec, const Job &job, int off, int width) {
    constexpr int D = Up ? Latent : ExpertDim;
    constexpr float XScale = Up ? 256.f : 128.f;
    int lane = threadIdx.x & 31, r = lane / 4, sub = lane % 4;
    int first = rowId() * 16;
    if (first >= width) return;
    int lower = first + r, upper = min(width - 1, lower + 8);
    const auto *q = Up ? rec.w1 : rec.w2;
    const auto *s = Up ? rec.s1 : rec.s2;
    int e0 = Up ? int(s[lower * (D / 32)]) : 112;
    int e1 = Up ? int(s[upper * (D / 32)]) : 112;
    const int *order = w.order + job.first;
    const BF *input[Blocks];
    float c[Blocks][4] = {};
#pragma unroll
    for (int t = 0; t < Blocks; ++t) {
        int j = order[t * 8 + r < job.count ? t * 8 + r : 0];
        input[t] = Up ? w.latent + j / Selected * D : w.expertUp + j * D;
    }
    bool badA = false, badB[Blocks] = {};
    const uint4 *packed[Blocks];
    if constexpr (Packed) {
#pragma unroll
        for (int t = 0; t < Blocks; ++t) {
            if constexpr (Up) {
                int j = order[t * 8 + r < job.count ? t * 8 + r : 0] / Selected;
                const auto *p = w.corrections + j * LatentStride;
                badB[t] = p[0] != 0;
                packed[t] = reinterpret_cast<const uint4 *>(p + 8);
            } else
                packed[t] = reinterpret_cast<const uint4 *>(input[t]);
        }
    }
#pragma unroll 1
    for (int k = 0; k < D; k += 32) {
        int a = int(s[(lower * D + k) / 32]) - e0, b = int(s[(upper * D + k) / 32]) - e1;
        badA |= (a < -14 || b < -14 || a > 13 || b > 13);
        if constexpr (Packed) {
            uint4 x[Blocks];
#pragma unroll
            for (int t = 0; t < Blocks; ++t) x[t] = packed[t][k / 8 + sub];
            // Read each 32-value MXFP4 group once per four lanes.
            unsigned u = reinterpret_cast<const unsigned *>(q + (lower * D + k) / 2)[sub];
            unsigned v = reinterpret_cast<const unsigned *>(q + (upper * D + k) / 2)[sub];
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                unsigned lo = __shfl_sync(0xffffffff, u, p, 4) >> (8 * sub);
                unsigned hi = __shfl_sync(0xffffffff, v, p, 4) >> (8 * sub);
                uint2 f = {e2half(lo, a), e2half(hi, b)};
#pragma unroll
                for (int t = 0; t < Blocks; ++t) {
                    const auto &v = x[t];
                    unsigned pairs = p == 0 ? v.x : p == 1 ? v.y : p == 2 ? v.z : v.w;
                    tc75(c[t], f, pairs);
                }
            }
        } else {
#pragma unroll
            for (int part = 0; part < 2; ++part) {
                int p = k / 2 + part * 8 + sub;
                const auto *u = q + lower * D / 2 + p, *v = q + upper * D / 2 + p;
                uint2 f = {e2half(u[0], a), e2half(v[0], b)};
                uint2 g = {e2half(u[4], a), e2half(v[4], b)};
#pragma unroll
                for (int t = 0; t < Blocks; ++t) {
                    auto x = reinterpret_cast<const __nv_bfloat162 *>(input[t] + k);
#pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        float2 fp = __bfloat1622float2(x[part * 8 + j * 4 + sub]);
                        fp.x *= XScale;
                        fp.y *= XScale;
                        __half2 h = __floats2half2_rn(fp.x, fp.y);
                        float2 bval = __half22float2(h);
                        if (Up || !w.corrections) badB[t] |= (bval.x != fp.x || bval.y != fp.y);
                        __half2_raw xy = h;
                        tc75(c[t], j ? g : f, unsigned(xy.x) | unsigned(xy.y) << 16);
                    }
                }
            }
        }
    }
    bool anyA = __any_sync(0xffffffff, badA);
#pragma unroll
    for (int t = 0; t < Blocks; ++t) {
        if (!Up && w.corrections && t * 8 + r < job.count)
            badB[t] = reinterpret_cast<const short *>(w.corrections)[order[t * 8 + r] * FixStride] < 0;
        unsigned bad = __ballot_sync(0xffffffff, badB[t]);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            int within = 2 * sub + (j & 1), idx = t * 8 + within;
            if (anyA || (bad & (15u << (within * 4)))) continue;
            if (idx >= job.count) continue;
            int row = first + r + (j / 2) * 8;
            if (row >= width) continue;
            int dst = order[idx];
            float val = c[t][j] * __uint_as_float(unsigned(j >= 2 ? e1 : e0) << 23) / XScale;
            if (!Up && w.corrections) {
                auto fix = reinterpret_cast<const short *>(w.corrections) + dst * FixStride;
                // clampRelu2 is in [0,256]. An inexact BF16 -> half conversion
                // after the x128 shift has at most 2^-32 unscaled error. The
                // representable W2 scale range caps |weight| at 6*2^-2.
                // Rounding each correction FMA can move the sum by at most
                // twice the exact correction (the old FP32 value is a candidate).
                // Use outward rounding to check the entire BF16 rounding cell.
                float eps = float(fix[0]) * 0x1p-30f;
                if (fix[0] && BF(__fsub_rd(val, eps)) != BF(__fadd_ru(val, eps)))
                    for (int f = 1; f <= fix[0]; ++f) {
                        int col = fix[2 * f];
                        float x = float(__ushort_as_bfloat16(fix[2 * f + 1]));
                        float residual = x - float(__float2half_rn(x * 128.f)) / 128.f;
                        int ix = row * ExpertDim + col;
                        float weight = e2m1(q[ix / 2] >> (4 * (col & 1))) * __uint_as_float(unsigned(s[ix / 32]) << 23);
                        val = fmaf(weight, residual, val);
                    }
            }
            if (Up)
                w.expertUp[dst * ExpertDim + off + row] = clampRelu2(val);
            else
                w.expertDown[dst * Latent + off + row] = BF(val);
        }
        if (anyA || bad) {
            for (int k = 0; k < 8 && t * 8 + k < job.count; ++k) {
                if (!anyA && !(bad & (15u << (4 * k)))) continue;
                int dst = order[t * 8 + k];
                auto src = Up ? w.latent + (dst / Selected) * D : w.expertUp + dst * D;
                for (int row = first; row < min(width, first + 16); row++) {
                    float v;
                    if constexpr (Packed && !Up) {
                        const BF *arr[] = {src};
                        float acc[] = {0.f};
                        auto fix = w.corrections + dst * FixStride;
                        if (bad & (15u << (4 * k)))
                            v = expertDot<D>(q, s, src, row);
                        else {
                            expertRows<D, 1, true>(q, s, arr, row, acc, fix);
                            v = acc[0];
                        }
                    } else
                        v = expertDot<D>(q, s, src, row);
                    if (!lane) {
                        if (Up)
                            w.expertUp[dst * ExpertDim + off + row] = clampRelu2(v);
                        else
                            w.expertDown[dst * Latent + off + row] = BF(v);
                    }
                }
            }
        }
    }
}
#endif

template <bool Up, class Record>
__device__ __forceinline__ void groupedTile(Work w, const Record &rec, const Job &job, int first = 0,
                                            int width = Up ? ExpertDim : Latent) {
#if __CUDA_ARCH__ >= 800
    if (job.count <= 16)
        tensorTile<Up, 16>(w, rec, job, first);
    else
        tensorTile<Up, TensorGroup>(w, rec, job, first);
#elif __CUDA_ARCH__ == 750
    // Keep the packed fast path separate so that all tile widths
    // return directly after the corresponding MMA kernel.
    if (w.corrections) {
        if (job.count <= 8) return expertMma<Up, 1, true>(w, rec, job, first, width);
        if (job.count <= 16) return expertMma<Up, 2, true>(w, rec, job, first, width);
        return expertMma<Up, 4, true>(w, rec, job, first, width);
    }
    if (job.count <= 8)
        expertMma<Up, 1, false>(w, rec, job, first, width);
    else if (job.count <= 16)
        expertMma<Up, 2, false>(w, rec, job, first, width);
    else
        expertMma<Up, 4, false>(w, rec, job, first, width);
#endif
}

template<bool Up>
__global__ void TensorExpert(Work w, Layer l) {
    if (blockIdx.y >= *w.numJobs) return;
    const auto &job = w.jobs[blockIdx.y];
    groupedTile<Up>(w, l.expert(job.expert), job);
}

} // namespace fastllm::mistral5
