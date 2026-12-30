#pragma once
#include "jobs.cuh"

namespace fastllm::mistral5 {

// Four warps per block. The wide prefill kernels and column-packed W2
// compute four 16-column fragments per warp. Other paths use two.
constexpr int PairColumns = 256;
#if FASTLLM_NANO_SM7X == 70
constexpr int TensorColumns = 4;
#elif FASTLLM_NANO_SM7X == 75
constexpr int TensorColumns = 64;
#else
constexpr int TensorColumns = 4 * 16 * 2;
#endif
static_assert(ExpertDim % TensorColumns == 0 && Latent % TensorColumns == 0);

// Within each 128-channel group, place the four lanes' first 16
// values together, then their second 16. W1 scatters directly into
// this order. W2 reads the same logical K sequence with closer loads.
__host__ __device__ constexpr int interleavedColumn(int k) {
    static_assert(ExpertDim % 128 == 0);
    return (k & ~127) + (k & 16) * 4 + (k & 96) / 2 + (k & 15);
}

template<bool Up, int TileRows, bool Pairs = false, int Fragments = Pairs ? 4 : 2, bool Interleave = false>
__device__ __forceinline__ void tensorTile(Work w, const Expert &rec, const Job &job) {
    const int *order = w.order + job.first;
    const auto *weights = Up ? rec.w1 : rec.w2;
    const auto *scales = Up ? rec.s1 : rec.s2;
    constexpr int D = Up ? Latent : ExpertDim, Blocks = TileRows / 8;
    int lane = threadIdx.x % 32, r = lane / 4, sub = lane % 4;
    // On wide W1, assign four consecutive output channels to each lane
    // across two M fragments. The K traversal and checkpoint stay unchanged.
    constexpr bool WideUp = Up && Fragments == 4;
    int first = rowId() * 16 * Fragments + (WideUp ? 4 * r : r);
    const BF *input[Blocks];
    float acc[Fragments][Blocks][4] = {};
    #pragma unroll
    for (int t = 0; t < Blocks; ++t) {
        int i = 8 * t + r;
        int slot = order[i < job.count ? i : 0];
        input[t] = Up ? w.latent + (slot / Selected) * D : w.expertUp + slot * D;
    }
#if __CUDA_ARCH__ >= 800 && __CUDA_ARCH__ < 1000
    #pragma unroll 2
#else
    #pragma unroll 1
#endif
    for (int base = sub * 32; base < D; base += 128) {
        uint4 weightsLo[Fragments], weightsHi[Fragments];
        unsigned scalesLo[Fragments], scalesHi[Fragments], data[32];
        uint2 pairScale;
        if constexpr (Pairs) {
            static_assert(!Up && Fragments == 4 && PairColumns == 4 * 16 * Fragments);
            int row = (first & ~63) + r * 8;
            pairScale = *reinterpret_cast<const uint2 *>(scales + downScaleOffset(base, row));
            #pragma unroll
            for (int j = 0; j < 32; ++j)
                data[j] = *reinterpret_cast<const unsigned *>(weights + downOffset(base + j, row));
        } else {
            #pragma unroll
            for (int col = 0; col < Fragments; ++col) {
                int row = first + (WideUp ? (col / 2) * 32 + (col % 2) * 2 : col * 16);
                int next = row + (WideUp ? 1 : 8);
                weightsLo[col] = *reinterpret_cast<const uint4 *>(weights + (row * D + base) / 2);
                weightsHi[col] = *reinterpret_cast<const uint4 *>(weights + (next * D + base) / 2);
                scalesLo[col] = unsigned(scales[(row * D + base) / 32]);
                scalesHi[col] = unsigned(scales[(next * D + base) / 32]);
            }
        }
        #pragma unroll
        for (int part = 0; part < 4; ++part) {
            int k = base + part * 8;
            if constexpr (!Up && Interleave) k = interleavedColumn(k);
            uint4 x[Blocks];
            #pragma unroll
            for (int t = 0; t < Blocks; ++t) x[t] = *reinterpret_cast<const uint4 *>(input[t] + k);
            #pragma unroll
            for (int col = 0; col < Fragments; ++col) {
                uint4 expandedLo, expandedHi;
                if constexpr (WideUp) {
                    expandedLo = unpack8(reinterpret_cast<const unsigned *>(&weightsLo[col])[part], scalesLo[col]);
                    expandedHi = unpack8(reinterpret_cast<const unsigned *>(&weightsHi[col])[part], scalesHi[col]);
                }
                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    uint2 a, b;
                    if constexpr (Pairs) {
                        // Four columns each contribute one nibble per output.
                        // Transpose their low and high halves in parallel.
                        int i = part * 8 + j * 4;
                        constexpr unsigned mask = 0x0f0f0f0f;
                        unsigned x0 = data[i], x1 = data[i + 1], y0 = data[i + 2], y1 = data[i + 3];
                        unsigned u = col % 2 ? ((x0 >> 4) & mask) | (x1 & ~mask) : (x0 & mask) | ((x1 & mask) << 4);
                        unsigned v = col % 2 ? ((y0 >> 4) & mask) | (y1 & ~mask) : (y0 & mask) | ((y1 & mask) << 4);
                        unsigned q = __byte_perm(u, v, col < 2 ? 0x5140 : 0x7362);
                        unsigned e = (col < 2 ? pairScale.x : pairScale.y) >> (8 * (col % 2));
                        a = unpack4(q, e & 255);
                        b = unpack4(q >> 16, (e >> 16) & 255);
                    } else if constexpr (WideUp) {
                        a = j ? make_uint2(expandedLo.z, expandedLo.w) : make_uint2(expandedLo.x, expandedLo.y);
                        b = j ? make_uint2(expandedHi.z, expandedHi.w) : make_uint2(expandedHi.x, expandedHi.y);
                    } else {
                        unsigned lo = reinterpret_cast<const unsigned *>(&weightsLo[col])[part];
                        unsigned hi = reinterpret_cast<const unsigned *>(&weightsHi[col])[part];
                        a = unpack4(lo >> (j * 16), scalesLo[col]);
                        b = unpack4(hi >> (j * 16), scalesHi[col]);
                    }
                    #pragma unroll
                    for (int t = 0; t < Blocks; ++t)
                        mma16x8(acc[col][t], a, b, j ? x[t].z : x[t].x, j ? x[t].w : x[t].y);
                }
            }
        }
    }
    // The output permutation is independent of the input gather. Load
    // it here so its indices do not stay live across the MMA loop.
    int slots[2 * Blocks];
    #pragma unroll
    for (int i = 0; i < 2 * Blocks; ++i) {
        int t = 8 * (i / 2) + 2 * sub + i % 2;
        slots[i] = order[t < job.count ? t : 0];
    }
    if constexpr (WideUp) {
        #pragma unroll
        for (int c = 0; c < Fragments; c += 2) {
            int col = first + 16 * c;
            if constexpr (Interleave) col = interleavedColumn(col);
            #pragma unroll
            for (int t = 0; t < 2 * Blocks; ++t) {
                if (8 * (t / 2) + 2 * sub + t % 2 >= job.count) continue;
                alignas(8) BF out[4];
                #pragma unroll
                for (int i = 0; i < 4; ++i)
                    out[i] = clampRelu2(acc[c + i / 2][t / 2][t % 2 + 2 * (i % 2)]);
                *reinterpret_cast<uint2 *>(w.expertUp + slots[t] * ExpertDim + col) =
                    *reinterpret_cast<const uint2 *>(out);
            }
        }
    } else {
        #pragma unroll
        for (int c = 0; c < Fragments; ++c) {
            #pragma unroll
            for (int i = 0; i < 4 * Blocks; ++i) {
                int t = (i / 4) * 8 + 2 * sub + i % 2;
                if (t >= job.count) continue;
                int dst = slots[2 * (i / 4) + i % 2];
                int col = first + 16 * c + ((i / 2) % 2) * 8;
                float val = acc[c][i / 4][i % 4];
                if (Up) w.expertUp[dst * ExpertDim + col] = clampRelu2(val);
                else w.expertDown[dst * Latent + col] = BF(val);
            }
        }
    }
}

#if FASTLLM_NANO_SM7X == 75
__global__ void IndexTiny(Work w, bool keepInexact = false) {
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
            if (keepInexact) {
                // Single-GPU W2 uses the same FP32 dot as the unpacked
                // path if any element of this activation would change.
                if (__any_sync(0xffffffff, mask != 0)) {
                    count = MaxFix + 1;
                    break;
                }
                continue;
            }
            if (!__any_sync(0xffffffff, mask != 0)) continue;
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
// Turing m16n8k8: one warp computes 16 output channels for a route tile.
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

template <bool Up, int Blocks, bool Packed>
__device__ __forceinline__ void expertMma(Work w, const Expert &rec, const Job &job) {
    constexpr int D = Up ? Latent : ExpertDim;
    constexpr float XScale = Up ? 256.f : 128.f;
    int lane = threadIdx.x & 31, r = lane / 4, sub = lane % 4;
    int first = rowId() * 16;
    int lower = first + r, upper = lower + 8;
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
    // Pipeline two groups so loads can issue while the previous MMA
    // group is consumed. Preserve the exact accumulation order.
#pragma unroll 2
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
                        badB[t] |= (bval.x != fp.x || bval.y != fp.y);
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
        if (t * 8 >= job.count) continue;
        if (Packed && !Up && t * 8 + r < job.count)
            badB[t] = w.corrections[order[t * 8 + r] * FixStride] < 0;
        unsigned bad = __ballot_sync(0xffffffff, badB[t]);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            int within = 2 * sub + (j & 1), idx = t * 8 + within;
            if (anyA || (bad & (15u << (within * 4)))) continue;
            if (idx >= job.count) continue;
            int row = first + r + (j / 2) * 8;
            int dst = order[idx];
            float val = c[t][j] * __uint_as_float(unsigned(j >= 2 ? e1 : e0) << 23) / XScale;
            if constexpr (Packed && !Up) {
                const auto *fix = w.corrections + dst * FixStride;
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
                w.expertUp[dst * ExpertDim + row] = clampRelu2(val);
            else
                w.expertDown[dst * Latent + row] = BF(val);
        }
        if constexpr (Packed && !Up) {
            // One bit per inexact BF16 row. Share each weight read among
            // up to four such rows without changing their reduction order.
            if (!anyA) {
                int valid = min(8, job.count - t * 8);
                unsigned mask = bad & 0x11111111u & (0xffffffffu >> (4 * (8 - valid)));
                while (mask) {
                    constexpr int Rows = 4;
                    int count = min(Rows, __popc(mask)), dst[Rows];
                    const BF *in[Rows];
#pragma unroll
                    for (int j = 0; j < Rows; ++j) {
                        int idx = max(0, __ffs(mask) - 1) / 4;
                        dst[j] = order[t * 8 + idx];
                        in[j] = w.expertUp + dst[j] * D;
                        mask &= mask - 1;
                    }
                    for (int row = first; row < first + 16; ++row) {
                        float sum[Rows] = {};
                        expertRows<D, Rows>(q, s, in, row, sum);
                        if (!lane) {
#pragma unroll
                            for (int j = 0; j < Rows; ++j)
                                if (j < count) w.expertDown[dst[j] * Latent + row] = BF(sum[j]);
                        }
                    }
                }
                continue;
            }
        }
        if (anyA || bad) {
            for (int k = 0; k < 8 && t * 8 + k < job.count; ++k) {
                if (!anyA && !(bad & (15u << (4 * k)))) continue;
                int dst = order[t * 8 + k];
                auto src = Up ? w.latent + (dst / Selected) * D : w.expertUp + dst * D;
                for (int row = first; row < first + 16; row++) {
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
                            w.expertUp[dst * ExpertDim + row] = clampRelu2(v);
                        else
                            w.expertDown[dst * Latent + row] = BF(v);
                    }
                }
            }
        }
    }
}

template<bool Up, bool Packed>
__device__ __forceinline__ void expertTile75(Work w, const Expert &rec, const Job &job) {
    if (job.count <= 8)
        expertMma<Up, 1, Packed>(w, rec, job);
    else if (job.count <= 16)
        expertMma<Up, 2, Packed>(w, rec, job);
    else if (job.count <= 32)
        expertMma<Up, 4, Packed>(w, rec, job);
    else
        expertMma<Up, TensorGroup / 8, Packed>(w, rec, job);
}
#endif
#endif

// On resident SM12 batches, reuse each W1 activation gather for twice
// as many columns. Budget registers for three blocks per SM on both
// projections. Each output retains its original FP32 accumulation order.
template<bool Up, bool Interleave = false>
__global__ __launch_bounds__(128, 3) void WideExpert(Work w, Layer l) {
#if __CUDA_ARCH__ >= 800
    if (blockIdx.y >= *w.numJobs) return;
    const auto &job = w.jobs[blockIdx.y];
    const auto &rec = l.expert(job.expert);
    if (Up && job.count == TensorGroup) {
        // Constant bounds remove the tail checks on full W1 tiles.
        tensorTile<Up, TensorGroup, !Up, 4, Interleave>(w, rec, {job.expert, TensorGroup, job.first});
    } else if (job.count <= 16) tensorTile<Up, 16, !Up, 4, Interleave>(w, rec, job);
    else tensorTile<Up, TensorGroup, !Up, 4, Interleave>(w, rec, job);
#endif
}

template<bool Up, bool Pairs = false>
__global__ void TensorExpert(Work w, Layer l, const Expert *stage = nullptr) {
    if (blockIdx.y >= *w.numJobs) return;
    const auto &job = w.jobs[blockIdx.y];
    // A TP rank addresses borrowed KV slots after its entire permanent
    // pool. Only the single-device staging path tags temporary IDs.
    const auto &rec = stage && job.expert >= Experts ? stage[job.expert - Experts] : l.expert(job.expert);
#if FASTLLM_NANO_SM7X == 70 && __CUDA_ARCH__ == 700
    // Volta has neither BF16 MMA nor Turing's m16n8k8. Reuse a weight
    // group across four routed tokens with the decode FP32 reduction.
    int row = rowId();
    constexpr int D = Up ? Latent : ExpertDim, Rows = 4;
    for (int i = 0; i < job.count; i += Rows) {
        int ids[Rows];
        const BF *x[Rows];
        float sums[Rows] = {};
#pragma unroll
        for (int j = 0; j < Rows; ++j) {
            ids[j] = w.order[job.first + min(i + j, job.count - 1)];
            x[j] = Up ? w.latent + ids[j] / Selected * D : w.expertUp + ids[j] * D;
        }
        expertRows<D, Rows>(Up ? rec.w1 : rec.w2, Up ? rec.s1 : rec.s2, x, row, sums);
        if (!(threadIdx.x & 31)) {
#pragma unroll
            for (int j = 0; j < Rows; ++j) if (i + j < job.count) {
                if (Up) w.expertUp[ids[j] * ExpertDim + row] = clampRelu2(sums[j]);
                else w.expertDown[ids[j] * Latent + row] = BF(sums[j]);
            }
        }
    }
#elif __CUDA_ARCH__ >= 800
    if (job.count <= 16)
        tensorTile<Up, 16, Pairs>(w, rec, job);
    else
        tensorTile<Up, TensorGroup, Pairs>(w, rec, job);
#elif FASTLLM_NANO_SM7X == 75 && __CUDA_ARCH__ == 750
    if (w.corrections) expertTile75<Up, true>(w, rec, job);
    else expertTile75<Up, false>(w, rec, job);
#endif
}


} // namespace fastllm::mistral5
