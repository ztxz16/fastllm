#pragma once

// Resident SM75 SoA prefill. A CTA produces 64 or 128 channels for one compact
// route tile. Long tiles reuse the same input loads across twice as many channels.
// The input is the same D4 Q8 tile used by the general MMQ path.
namespace soa_prefill {

template<ggml_type Type>
constexpr bool splitScale = Type == GGML_TYPE_IQ2_XS || Type == GGML_TYPE_IQ2_S || Type == GGML_TYPE_IQ1_M;

template<ggml_type Type>
__device__ __forceinline__ SoaSubblock ReadWeight(
        const char *base, int row, int part, int k, int group) {
    using namespace fastllm_moe_soa_sm75;
    if constexpr (Type == GGML_TYPE_IQ1_M) {
        // Each group of four scale words also carries one nibble of the FP16 base per word.
        const auto *tiles = reinterpret_cast<const GuTileIQ1M *>(base);
        const auto &tile = tiles[(row % kDFf / 64)*8 + (row / kDFf)*4 + (row / 16)%4];
        const int block = (row % 16)*kNbGU + k/2;
        const int pair = 4*block + group/2;
        const auto *sc = tile.sc + 4*block;
        const uint16_t bits = (sc[0] >> 12) | ((sc[1] >> 8) & 0xf0) |
                              ((sc[2] >> 4) & 0xf00) | (sc[3] & 0xf000);
        SoaSubblock b{};
        b.d = __half2float(__ushort_as_half(bits)) * 0.125f;
        b.qs.x = tile.qs[2*pair + group%2];
        b.high = tile.qh[pair] >> (16*(group%2));
        b.scale = tile.sc[pair] >> (6*(group%2));
        return b;
    } else {
        const int stride = (part ? kNbDown : kNbGU)*int(SoaMoeBlockBytes(Type));
        return ReadSoaExpert<Type>(base, stride, row, k/2, group);
    }
}

template<ggml_type Type>
__device__ __forceinline__ void Expand(const SoaSubblock &b, const uint64_t *grid,
                                      uint32_t (&q)[8], float *s) {
    if constexpr (Type == GGML_TYPE_IQ1_M) {
        s[0] = b.d * (2*(b.scale & 7)+1);
        s[1] = b.d * (2*((b.scale >> 3) & 7)+1);
    } else if constexpr (splitScale<Type>) {
        s[0] = ((b.scale & 15)*b.d + b.d*0.5f)*0.25f;
        s[1] = ((b.scale >> 4)*b.d + b.d*0.5f)*0.25f;
    } else if constexpr (Type == GGML_TYPE_IQ3_S) {
        s[0] = b.d * (1 + 2*b.scale);
    } else if constexpr (Type == GGML_TYPE_IQ3_XXS) {
        s[0] = b.d * (0.5f + (b.signs >> 28)) * 0.5f;
    } else {
        s[0] = ((b.qs.y >> 28)*b.d + b.d*0.5f)*0.25f;
    }
    const auto *grid32 = reinterpret_cast<const uint32_t *>(grid);
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const unsigned word = l < 2 ? b.qs.x : b.qs.y;
        const unsigned pair = (word >> (16*(l%2))) & 65535;
        const unsigned byte = (b.qs.x >> (8*l)) & 255;
        if constexpr (Type == GGML_TYPE_IQ1_M) {
            const unsigned h = b.high >> (4*l);
            const uint64_t v = iq1s_grid[byte | ((h & 7) << 8)];
            // The IQ1 grid is {-1,0,1}. Fold +/-1/8 into an exact signed byte.
            const unsigned delta = h & 8 ? 0xffffffffu : 0x01010101u;
            q[2*l]   = __vadd4((uint32_t(v) << 3) & 0xf8f8f8f8u, delta);
            q[2*l+1] = __vadd4((uint32_t(v >> 32) << 3) & 0xf8f8f8f8u, delta);
        } else {
            unsigned signs, lo, hi;
            if constexpr (Type == GGML_TYPE_IQ3_S) {
                signs = b.signs >> (8*l);
                lo = grid32[(pair & 255) | (((b.high >> (2*l)) & 1) << 8)];
                hi = grid32[(pair >> 8) | (((b.high >> (2*l+1)) & 1) << 8)];
            } else if constexpr (Type == GGML_TYPE_IQ3_XXS) {
                signs = ksigns_iq2xs[(b.signs >> (7*l)) & 127];
                lo = grid32[pair & 255];
                hi = grid32[pair >> 8];
            } else {
                uint64_t v;
                if constexpr (Type == GGML_TYPE_IQ2_S) {
                    signs = b.signs >> (8*l);
                    v = grid[byte | (((b.high >> (2*l)) & 3) << 8)];
                } else if constexpr (Type == GGML_TYPE_IQ2_XS) {
                    signs = ksigns_iq2xs[pair >> 9];
                    v = grid[pair & 511];
                } else {
                    signs = ksigns_iq2xs[(b.qs.y >> (7*l)) & 127];
                    v = grid[byte];
                }
                lo = uint32_t(v);
                hi = uint32_t(v >> 32);
            }
            const auto m0 = gguf_cache_q8::SignMask4(signs);
            const auto m1 = gguf_cache_q8::SignMask4(signs >> 4);
            q[2*l]   = (lo ^ m0) + (m0 & 0x01010101u);
            q[2*l+1] = (hi ^ m1) + (m1 & 0x01010101u);
        }
    }
}

__device__ __forceinline__ void Dot16(int &x, int &y, unsigned a, unsigned b) {
#ifdef INT8_MMA_AVAILABLE
    asm("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1},{%2},{%3},{%0,%1};"
        : "+r"(x), "+r"(y) : "r"(a), "r"(b));
#endif
}

template<ggml_type Type, int Rows>
__global__ void __launch_bounds__(Rows == 128 ? 512 : 256, Rows == 128 ? 1 : Rows == 32 ? 3 : 2)
SoaMma128(const uint8_t *const *weights, const block_q8_1_mmq *input, half *output,
          const int *counts, const int *offsets, const int *list, const int *tileMeta,
          int part, int capacity, const int *routes) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 750
    using namespace fastllm_moe_soa_sm75;
    constexpr int bucket = Rows == 128 ? 0 : Rows == 64 ? 1 : 2;
    if (int(blockIdx.y) >= tileMeta[bucket]) return;
    const unsigned task = list[Rows == 32 ? -int(blockIdx.y) : int(blockIdx.y)];
    const int e = task >> 16;
    const int start = int(task & 65535u) * kTile;
    const int first = offsets[e] + start;
    const int live = min(Rows, counts[e] - start);
    const char *base = reinterpret_cast<const char *>(weights[2*e+part]);
    constexpr int channels = Rows == 128 ? 128 : 64;
    constexpr int inputRows = channels / 2;
    constexpr int loads = Rows / inputRows;
    const int column = int(blockIdx.x)*channels;
    const int width = part ? kDModel : 2*kDFf;
    const int steps = part ? 2*kNbDown : 2*kNbGU;
    constexpr int slices = Rows / 32;
    constexpr int scales = splitScale<Type> ? 2 : 1;
    constexpr int pitch = scales == 2 ? 9 : 4;
    constexpr int gridSize = gguf_cache_q8::Format<Type>::gridSize;
    constexpr bool stageGrid = gridSize <= 1024;
    __shared__ uint64_t codebook[stageGrid ? gridSize : 1];
    __shared__ uint4 wTile[channels][8], xTile[Rows][8];
    __shared__ float weightScale[channels][pitch];
    __shared__ __align__(8) float xScale[4][Rows+4];
    const uint64_t *grid = codebook;
    if constexpr (stageGrid) gguf_cache_q8::StageGrid<Type>(codebook);
    const int tid = threadIdx.x;
    const int wr = tid / 4, wg = tid % 4;
    const int xr = tid / 8, xg = tid % 8;
    const int lane = tid % 32, warp = tid / 32;
    const int channel = (warp % (channels / 32))*32;
    const int token = (warp / (channels / 32))*8;
    float sum[slices][4][2] = {};
    SoaSubblock b;
    uint4 x[loads];
    // Each token participates in eight experts. Reuse one Q8 input tile
    // for all of them instead of materializing a copy per route.
    int activation[loads];
#pragma unroll
    for (int t = 0; t < loads; ++t) {
        const int r = first + (xr + inputRows*t < live ? xr + inputRows*t : 0);
        activation[t] = routes ? routes[r] / 8 : r;
    }
    float dx[loads];
    auto fetch = [&](int k) {
        b = ReadWeight<Type>(base, column + wr, part, k, 4*(k%2) + wg);
        const auto *src = input + size_t(k)*capacity;
#pragma unroll
        for (int t = 0; t < loads; ++t) {
            x[t] = reinterpret_cast<const uint4 *>(src[activation[t]].qs)[xg];
            dx[t] = src[activation[t]].d4[wg];
        }
    };
    fetch(0);
    if constexpr (stageGrid) __syncthreads();
#pragma unroll 1
    for (int k = 0; k < steps; ++k) {
        uint32_t q[8];
        Expand<Type>(b, grid, q, weightScale[wr] + scales*wg);
        wTile[wr][(2*wg) ^ (wr%8)] = make_uint4(q[0],q[1],q[2],q[3]);
        wTile[wr][(2*wg+1) ^ (wr%8)] = make_uint4(q[4],q[5],q[6],q[7]);
#pragma unroll
        for (int t = 0; t < loads; ++t) xTile[xr+inputRows*t][xg ^ (xr%8)] = x[t];
#pragma unroll
        for (int t = 0; t < loads; ++t)
            if (xg < 4) xScale[wg][xr + inputRows*t] = dx[t];
        __syncthreads();
        if (k+1 < steps) fetch(k+1);

#pragma unroll
        for (int g = 0; g < 4; ++g) {
            // Two 16-channel panels per warp. XOR the 16-byte columns by
            // row to keep ldmatrix accesses in distinct banks.
            unsigned a[2][4];
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const auto *p = &wTile[channel + 16*j + lane%16][(2*g + lane/16) ^ (lane%8)];
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                    : "=r"(a[j][0]), "=r"(a[j][1]), "=r"(a[j][2]), "=r"(a[j][3])
                    : "r"(unsigned(__cvta_generic_to_shared(p))) : "memory");
            }
#pragma unroll
            for (int t = 0; t < slices; ++t) {
                const int r = token + t*32;
                // BuildStreamKTiles guarantees more than half a tile for
                // 64/128-row buckets. Only the last slices can be partial.
                if (t * 32 >= Rows / 2 && r >= live) break;
                unsigned v[2];
                const auto *p = &xTile[r + lane%8][(2*g + (lane/8)%2) ^ (lane%8)];
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                    : "=r"(v[0]), "=r"(v[1]) : "r"(unsigned(__cvta_generic_to_shared(p))) : "memory");
                const float2 d = *reinterpret_cast<const float2 *>(&xScale[g][r + 2*wg]);
#pragma unroll
                for (int h = 0; h < scales; ++h) {
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        int u0 = 0, u1 = 0;
                        Dot16(u0, u1, a[j/2][j%2 + 2*h], v[h]);
                        if constexpr (scales == 1) Dot16(u0, u1, a[j/2][j%2 + 2], v[1]);
                        const float sw = weightScale[channel + 8*j + lane/4][g*scales+h];
                        sum[t][j][0] = fmaf(float(u0), sw*d.x, sum[t][j][0]);
                        sum[t][j][1] = fmaf(float(u1), sw*d.y, sum[t][j][1]);
                    }
                }
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int t = 0; t < slices; ++t) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int r = token + t*32 + 2*wg + i;
            if (r < live) {
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    output[size_t(first+r)*width + column + channel + 8*j + lane/4] = __float2half_rn(sum[t][j][i]);
            }
        }
    }
#endif
}

static void Matrix(int type, const uint8_t *const *weights, int part, Workspace &w,
                   half *out, int routes, cudaStream_t stream) {
    // BuildStreamKTiles puts 128-row tasks first and 32-row tasks at
    // the back. Each 128-row task owns at least 65 live routes.
    const int tiles = w.capacity / kTile;
    const int width = part ? fastllm_moe_soa_sm75::kDModel : 2*fastllm_moe_soa_sm75::kDFf;
    auto launch = [&](auto tag) {
        constexpr ggml_type ty = decltype(tag)::value;
        auto bucket = [&](auto size, const int *tasks, int blocks) {
            constexpr int rows = decltype(size)::value;
            constexpr int channels = rows == 128 ? 128 : 64;
            SoaMma128<ty, rows><<<dim3(width / channels, blocks), 4 * channels, 0, stream>>>(
                weights, w.quantized, out, w.counts, w.offsets, tasks, w.tileMeta, part,
                part ? w.capacity : w.inputRows, part ? nullptr : w.groupRoutes);
        };
        bucket(std::integral_constant<int,128>{}, w.tileExperts, (routes+64)/65);
        bucket(std::integral_constant<int,64>{}, w.cursors, fastllm_moe_soa_sm75::kMaxExperts);
        bucket(std::integral_constant<int,32>{}, w.tileExperts+tiles-1, fastllm_moe_soa_sm75::kMaxExperts);
    };
    switch (type) {
        case GGML_TYPE_IQ3_S:   return launch(std::integral_constant<ggml_type, GGML_TYPE_IQ3_S>{});
        case GGML_TYPE_IQ3_XXS: return launch(std::integral_constant<ggml_type, GGML_TYPE_IQ3_XXS>{});
        case GGML_TYPE_IQ2_XXS: return launch(std::integral_constant<ggml_type, GGML_TYPE_IQ2_XXS>{});
        case GGML_TYPE_IQ2_XS:  return launch(std::integral_constant<ggml_type, GGML_TYPE_IQ2_XS>{});
        case GGML_TYPE_IQ2_S:   return launch(std::integral_constant<ggml_type, GGML_TYPE_IQ2_S>{});
        case GGML_TYPE_IQ1_M:   return launch(std::integral_constant<ggml_type, GGML_TYPE_IQ1_M>{});
        default: GGML_ABORT("Unsupported SM75 packed expert type");
    }
}

// Called only for the resident top-8 layout. Keep the shared D4 and
// product buffers disjoint until the gate projection has consumed the input.
static void Run(const half *input, half *output, const uint8_t *const *weights, const float *scores,
                Workspace &w, int gateType, int downType, cudaStream_t stream) {
    using namespace fastllm_moe_soa_sm75;
    const int rows = w.inputRows;
    auto *products = reinterpret_cast<half *>(w.products);
    BuildStreamKTiles<<<1, 256, 0, stream>>>(
        w.counts, w.tileExperts, w.cursors, w.tileMeta, kMaxExperts, w.capacity / kTile);
    Quantize<RouteInput<half>><<<dim3(kDModel/256, rows), 256, 0, stream>>>(
        RouteInput<half>{input}, w.quantized, nullptr, nullptr, kDModel, rows);
    Matrix(gateType, weights, 0, w, products, rows*8, stream);
    ActivateAndQuantizeVecHalf<false><<<w.capacity, 128, 0, stream>>>(
        products, w.quantized, w.groupRoutes, w.offsets+kMaxExperts, kDFf, w.capacity);
    Matrix(downType, weights, 1, w, products, rows*8, stream);
    ReduceVec8<half><<<rows, 256, 0, stream>>>(products, output, w.routeGroups, scores, rows, kDModel, 8);
}

} // namespace soa_prefill
