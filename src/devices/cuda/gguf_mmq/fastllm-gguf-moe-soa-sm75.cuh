// Included in grouped_moe. The resident SM75 decode kernel interleaves
// gate/up in 64-row slices and stores down in 64-row tiles per K slice.
// Read the same bytes into the standard MMA tile, without staging a layer.
struct SoaSubblock {
    uint2 qs;
    uint32_t signs;
    unsigned high, scale;
    float d;
};

template<ggml_type Type, class Tile>
static __device__ __forceinline__ SoaSubblock ReadSoaSubblock(
        const Tile &t, int idx, int halfIdx, uint16_t d) {
    SoaSubblock b{};
    b.d = __half2float(__ushort_as_half(d));
    if constexpr (Type == GGML_TYPE_IQ2_S) {
        b.qs.x = t.qs[2*idx+halfIdx];
        b.signs = t.signs[2*idx+halfIdx];
    } else {
        b.qs = reinterpret_cast<const uint2 *>(t.qs)[2*idx+halfIdx];
    }
    if constexpr (Type == GGML_TYPE_IQ3_S) {
        b.signs = t.signs[2*idx+halfIdx];
        b.scale = (t.scales[idx] >> (4*halfIdx)) & 15;
    } else if constexpr (Type == GGML_TYPE_IQ3_XXS) {
        b.signs = t.ss[2*idx+halfIdx];
    } else if constexpr (Type == GGML_TYPE_IQ2_S || Type == GGML_TYPE_IQ2_XS) {
        b.scale = (t.scales[idx] >> (8*halfIdx)) & 255;
    }
    if constexpr (Type == GGML_TYPE_IQ3_S || Type == GGML_TYPE_IQ2_S)
        b.high = t.qh[idx] >> (8*halfIdx);
    return b;
}

template<ggml_type Type>
static __device__ __forceinline__ SoaSubblock ReadSoaExpert(
        const char *base, int stride, int row, int sb, int group) {
    using namespace fastllm_moe_soa_sm75;
    using Tiles = ExpertTiles<int(Type)>;
    if (stride == kNbGU * int(SoaMoeBlockBytes(Type))) {
        const int tile = (row % kDFf / 64)*8 + (row / kDFf)*4 + (row / 16)%4;
        const auto &t = reinterpret_cast<const typename Tiles::GuTile *>(base)[tile];
        const int block = (row % 16)*kNbGU + sb;
        return ReadSoaSubblock<Type>(t, 4*block + group/2, group%2, t.d[block]);
    }
    const auto *tiles = reinterpret_cast<const typename Tiles::DnTile *>(base);
    const auto *scales = reinterpret_cast<const uint16_t *>(tiles + kNbDown*4*(kDModel/64));
    const auto &t = tiles[(4*sb + group/2)*(kDModel/64) + row/64];
    return ReadSoaSubblock<Type>(t, row%64, group%2, scales[sb*kDModel + row]);
}

template<ggml_type Type, int Y, int Warps>
static __device__ __forceinline__ void LoadSoaTile(
        const char *x, int *tile, const int &sb, const int &last, const int &stride) {
#ifdef INT8_MMA_AVAILABLE
    constexpr bool twoScales = Type == GGML_TYPE_IQ2_XS || Type == GGML_TYPE_IQ2_S;
    constexpr int pitch = twoScales ? MMQ_MMA_TILE_X_K_Q3_K : MMQ_MMA_TILE_X_K_Q8_0;
    const int first = int(blockIdx.x) * Y;
    // The generic tile loop passes the start of the logical row range.
    const char *base = x - size_t(first)*stride;
    const int g = threadIdx.x % 8;
#pragma unroll
    for (int j = 0; j < Y; j += Warps*4) {
        const int i = min(last, j + int(threadIdx.y)*4 + int(threadIdx.x)/8);
        const SoaSubblock b = ReadSoaExpert<Type>(base, stride, first+i, sb, g);
        int *q = tile + i*pitch + g*8;
        float *d = reinterpret_cast<float *>(tile + i*pitch + 64);
        if constexpr (twoScales) {
            d[2*g]   = ((b.scale & 15)*b.d + b.d*0.5f)*0.25f;
            d[2*g+1] = ((b.scale >> 4)*b.d + b.d*0.5f)*0.25f;
        } else if constexpr (Type == GGML_TYPE_IQ3_S) {
            d[g] = b.d * (1 + 2*b.scale);
        } else if constexpr (Type == GGML_TYPE_IQ3_XXS) {
            d[g] = b.d * (0.5f + (b.signs >> 28)) * 0.5f;
        } else {
            d[g] = ((b.qs.y >> 28)*b.d + b.d*0.5f)*0.25f;
        }
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const unsigned word = l < 2 ? b.qs.x : b.qs.y;
            const unsigned pair = (word >> (16*(l%2))) & 65535;
            const unsigned byte = (b.qs.x >> (8*l)) & 255;
            unsigned signs;
            uint32_t lo, hi;
            if constexpr (Type == GGML_TYPE_IQ3_S) {
                signs = b.signs >> (8*l);
                lo = iq3s_grid[(pair & 255) | (((b.high >> (2*l)) & 1) << 8)];
                hi = iq3s_grid[(pair >> 8) | (((b.high >> (2*l+1)) & 1) << 8)];
            } else if constexpr (Type == GGML_TYPE_IQ3_XXS) {
                signs = ksigns_iq2xs[(b.signs >> (7*l)) & 127];
                lo = iq3xxs_grid[pair & 255];
                hi = iq3xxs_grid[pair >> 8];
            } else {
                uint64_t grid;
                if constexpr (Type == GGML_TYPE_IQ2_S) {
                    signs = b.signs >> (8*l);
                    grid = iq2s_grid[byte | (((b.high >> (2*l)) & 3) << 8)];
                } else if constexpr (Type == GGML_TYPE_IQ2_XS) {
                    signs = ksigns_iq2xs[pair >> 9];
                    grid = iq2xs_grid[pair & 511];
                } else {
                    signs = ksigns_iq2xs[(b.qs.y >> (7*l)) & 127];
                    grid = iq2xxs_grid[byte];
                }
                lo = uint32_t(grid);
                hi = uint32_t(grid >> 32);
            }
            const auto m0 = gguf_cache_q8::SignMask4(signs);
            const auto m1 = gguf_cache_q8::SignMask4(signs >> 4);
            q[2*l]   = int((lo ^ m0) + (m0 & 0x01010101u));
            q[2*l+1] = int((hi ^ m1) + (m1 & 0x01010101u));
        }
    }
#endif
}

template<int X, int Y, int Warps, bool Check, ggml_type Type>
struct SoaStreamTraits : GroupedStreamTraits<X, Y, Warps, Check, Type> {
    static constexpr load_tiles_mmq_t load_tiles = LoadSoaTile<Type, Y, Warps>;
};
