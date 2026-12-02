// A CTA handles one request or a tile of its query heads. All heads use the same BF16-rounded angles;
// each multiply, subtraction and final BF16 conversion matches RopeHeadTo.
#if !defined(USE_ROCM) && CUDART_VERSION >= 12080
__device__ __forceinline__ uint2 RopePackFp8x8(uint4 value) {
    const auto *pairs = reinterpret_cast<const __nv_bfloat162 *>(&value);
    uint2 bytes;
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        reinterpret_cast<unsigned short *>(&bytes)[i] =
            __nv_cvt_float2_to_fp8x2(__bfloat1622float2(pairs[i]), __NV_SATFINITE, __NV_E4M3);
    return bytes;
}
#endif
template<class Output>
__device__ __forceinline__ void RotateCachedPair(const BF16 *src, Output dst,
        int d, int rd, const float *cosine, const float *sine) {
    const float a = (float)src[d], b = (float)src[d + rd / 2];
    const float c = cosine[d], s = sine[d];
    dst[d] = __float2bfloat16(RoundBF16(a * c) - RoundBF16(b * s));
    dst[d + rd / 2] = __float2bfloat16(RoundBF16(b * c) + RoundBF16(a * s));
}

template<bool Packed, class Batch = RopeCacheBatch, int FixedKvHeads = 0, bool FP4 = false, int QueryTile = 0>
__global__ __launch_bounds__(128) void RequestRope(
#if CUDART_VERSION >= 12010
        const __grid_constant__
#endif
        Batch batch,
        int headsArg, int kvHeadsArg, int dimArg, int vdArg, int idArg, int rdArg,
        float theta, BF16 valueScale, int windowArg, bool ringArg) {
    static_assert(!FP4 || FixedKvHeads == 1, "FP4 compact RoPE requires one KV head");
    const int heads = FixedKvHeads ? 16 : headsArg;
    const int kvHeads = FixedKvHeads ? FixedKvHeads : kvHeadsArg;
    const int dim = FixedKvHeads || QueryTile ? 192 : dimArg, vd = FixedKvHeads || QueryTile ? 128 : vdArg;
    const int id = FixedKvHeads ? (FixedKvHeads == 2 ? 0 : 128) : idArg;
    const int rd = FixedKvHeads || QueryTile ? 64 : rdArg;
    const int window = FixedKvHeads ? (FixedKvHeads == 2 ? 128 : 0) : windowArg;
    const bool ring = FixedKvHeads ? FixedKvHeads == 2 : ringArg;
    RopeCacheRow r;
#if CUDART_VERSION >= 12010
    if constexpr (std::is_same_v<Batch, VerifyRopeBatch>)
        r = VerifyRopeRow(batch, blockIdx.x, heads, kvHeads, dim, vd);
    else
#endif
        r = RopeRequestRow(batch, blockIdx.x);
    const int firstHead = QueryTile ? blockIdx.y * QueryTile : 0;
    const int queryHeads = QueryTile ? min(QueryTile, heads - firstHead) : heads;
    const int t = threadIdx.x;
    const int past = r.length ? (window ? min(*r.length - 1, window - 1) : *r.length - 1) : r.cachePast;
    const int row = r.ringVerify ? kSwaWindow + r.verifyOffset : ring ? ((*r.length - 1) & (kSwaWindow - 1)) : past;
    if (past < 0) {
        for (int i = t; i < queryHeads * dim; i += 128) r.q[firstHead * dim + i] = __float2bfloat16(0.f);
        return;
    }
    if (row >= r.keyRows || row >= r.valueRows) return;
    __shared__ float cosine[96], sine[96];
    __shared__ BF16 rotatedIndex[128];
    if (t < rd / 2) {
        const float angle = r.positions[0] * powf(theta, -2.0f * t / rd);
        cosine[t] = RoundBF16(cosf(angle));
        sine[t] = RoundBF16(sinf(angle));
    }
    __syncthreads();
    for (int i = t; i < queryHeads * (rd / 2); i += 128) {
        const int h = firstHead + i / (rd / 2), d = i % (rd / 2);
        BF16 *dst = r.q + h * dim;
        const BF16 *src = Packed ? r.qkv + h * dim : dst;
        RotateCachedPair(src, dst, d, rd, cosine, sine);
    }
    if constexpr (Packed && QueryTile) {
        // Eight BF16 elements per lane; the packed 192/128 layout is vector aligned.
        constexpr int vectors = (192 - 64) / 8;
        for (int i = t; i < queryHeads * vectors; i += 128) {
            const int offset = (firstHead + i / vectors) * 192 + 64 + (i % vectors) * 8;
            *reinterpret_cast<uint4 *>(r.q + offset) = *reinterpret_cast<const uint4 *>(r.qkv + offset);
        }
    } else if constexpr (Packed) {
        for (int i = t; i < heads * (dim - rd); i += 128) {
            const int h = i / (dim - rd), d = rd + i % (dim - rd);
            r.q[h * dim + d] = r.qkv[h * dim + d];
        }
    }
    if constexpr (QueryTile) {
        // Split V write onto blockIdx.y == 1 (heads >= 32 guarantees gridDim.y >= 4)
        // so CTA 0 doesn't carry all K + V + Indexer work alone.
        if (blockIdx.y > 1) return;
        if (blockIdx.y == 1) {
            if constexpr (FP4) return;
            const int *vp = r.pageLen && r.cache ? (const int *)r.cache[3] : r.valuePages;
            const int physicalV = vp ? vp[row / r.pageLen] * r.pageLen + row % r.pageLen : row;
            FastllmNaiveKVWriteRow value{r.cache ? (void *)r.cache[1] : r.value, r.fp8};
            const BF16 *srcV = Packed ? r.qkv + (heads + kvHeads) * dim : r.v;
            if (!r.fp8 && (((uintptr_t)srcV | (uintptr_t)value.data) & 15) == 0 && (kvHeads * vd) % 8 == 0) {
                BF16 *dstV = static_cast<BF16 *>(value.data) + (size_t)physicalV * kvHeads * vd;
                const float scale = (float)valueScale;
                const int vecs = (kvHeads * vd) / 8;
                for (int i = t; i < vecs; i += 128) {
                    const uint4 in = reinterpret_cast<const uint4 *>(srcV)[i];
                    const auto *b2 = reinterpret_cast<const __nv_bfloat162 *>(&in);
                    uint4 out;
                    auto *o2 = reinterpret_cast<__nv_bfloat162 *>(&out);
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const float2 f = __bfloat1622float2(b2[k]);
                        o2[k] = __float22bfloat162_rn(make_float2(f.x * scale, f.y * scale));
                    }
                    reinterpret_cast<uint4 *>(dstV)[i] = out;
                }
#if !defined(USE_ROCM) && CUDART_VERSION >= 12080
            } else if (r.fp8 && (((uintptr_t)srcV & 15) == 0) && (((uintptr_t)value.data & 7) == 0) &&
                       (kvHeads * vd) % 8 == 0) {
                uint2 *dstV = reinterpret_cast<uint2 *>(value.data) + (size_t)physicalV * (kvHeads * vd / 8);
                const float scale = (float)valueScale;
                const int vecs = (kvHeads * vd) / 8;
                for (int i = t; i < vecs; i += 128) {
                    const uint4 in = reinterpret_cast<const uint4 *>(srcV)[i];
                    const auto *b2 = reinterpret_cast<const __nv_bfloat162 *>(&in);
                    uint4 out;
                    auto *o2 = reinterpret_cast<__nv_bfloat162 *>(&out);
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const float2 f = __bfloat1622float2(b2[k]);
                        o2[k] = __float22bfloat162_rn(make_float2(f.x * scale, f.y * scale));
                    }
                    dstV[i] = RopePackFp8x8(out);
                }
#endif
            } else {
                for (int i = t; i < kvHeads * vd; i += 128) {
                    (value + (size_t)physicalV * kvHeads * vd)[i] =
                        __float2bfloat16_rn((float)srcV[i] * (float)valueScale);
                }
            }
            return;
        }
    }
    const int *kp = r.pageLen && r.cache ? (const int *)r.cache[2] : r.keyPages;
    const int *vp = r.pageLen && r.cache ? (const int *)r.cache[3] : r.valuePages;
    const int physicalK = kp ? kp[row / r.pageLen] * r.pageLen + row % r.pageLen : row;
    const int physicalV = vp ? vp[row / r.pageLen] * r.pageLen + row % r.pageLen : row;
    const bool indexFp8 = FP4 ? r.indexFp8 : r.fp8;
    const int tail = r.scaledIndexer ? FastllmNaiveIndexerBytes / (indexFp8 ? 1 : 2) : id;
    FastllmNaiveKVWriteRow key{r.cache ? (void *)r.cache[0] : r.key, r.fp8};
    FastllmNaiveKVWriteRow value{r.cache ? (void *)r.cache[1] : r.value, r.fp8};
    const int keyStride = kvHeads * dim + (r.separateIndex ? 0 : tail);
    if constexpr (FP4) {
        // Share the existing Q/K/Indexer angles and preserve each BF16
        // rounding point before the unchanged block quantizer runs.
        __shared__ BF16 rotatedKey[192], scaledValue[128];
        const BF16 *srcK = Packed ? r.qkv + heads * dim : r.k;
        const BF16 *srcV = Packed ? r.qkv + (heads + kvHeads) * dim : r.v;
        if (t < rd / 2) RotateCachedPair(srcK, rotatedKey, t, rd, cosine, sine);
        for (int d = rd + t; d < dim; d += 128) rotatedKey[d] = srcK[d];
        for (int d = t; d < vd; d += 128)
            scaledValue[d] = __float2bfloat16_rn((float)srcV[d] * (float)valueScale);
        __syncthreads();
        if (t < (dim + vd) / 16) {
            const bool isKey = t < dim / 16;
            const int block = isKey ? t : t - dim / 16, width = isKey ? dim : vd;
            auto *destination = (uint8_t *)(isKey ? key.data : value.data) +
                (size_t)(isKey ? physicalK : physicalV) * (width / 16 * 9);
            FastllmWriteFP4KVBlock(destination, (isKey ? rotatedKey : scaledValue) + block * 16,
                block * 16, width);
        }
    } else {
        for (int i = t; i < kvHeads * (rd / 2); i += 128) {
            const int h = i / (rd / 2), d = i % (rd / 2);
            const BF16 *src = Packed ? r.qkv + (heads + h) * dim : r.k + h * dim;
            auto dst = key + (size_t)physicalK * keyStride + h * dim;
            RotateCachedPair(src, dst, d, rd, cosine, sine);
        }
        const BF16 *srcK = Packed ? r.qkv + heads * dim : r.k;
        if (QueryTile && !r.fp8 && keyStride % 8 == 0 && (((uintptr_t)srcK | (uintptr_t)key.data) & 15) == 0) {
            const int vectors = (dim - rd) / 8;
            BF16 *dstK = static_cast<BF16 *>(key.data) + (size_t)physicalK * keyStride;
            for (int i = t; i < kvHeads * vectors; i += 128) {
                const int offset = (i / vectors) * dim + rd + (i % vectors) * 8;
                *reinterpret_cast<uint4 *>(dstK + offset) = *reinterpret_cast<const uint4 *>(srcK + offset);
            }
#if !defined(USE_ROCM) && CUDART_VERSION >= 12080
        } else if (QueryTile && r.fp8 && keyStride % 8 == 0 && (dim - rd) % 8 == 0 &&
                   ((uintptr_t)srcK & 15) == 0 && ((uintptr_t)key.data & 7) == 0) {
            const int vectors = (dim - rd) / 8;
            uint2 *dstK = reinterpret_cast<uint2 *>(key.data) + (size_t)physicalK * (keyStride / 8);
            for (int i = t; i < kvHeads * vectors; i += 128) {
                const int h = i / vectors, v = i % vectors;
                const int srcOff = h * dim + rd + v * 8;
                dstK[srcOff / 8] = RopePackFp8x8(*reinterpret_cast<const uint4 *>(srcK + srcOff));
            }
#endif
        } else {
            for (int i = t; i < kvHeads * (dim - rd); i += 128) {
                const int h = i / (dim - rd), d = rd + i % (dim - rd);
                (key + (size_t)physicalK * keyStride + h * dim)[d] = srcK[h * dim + d];
            }
        }
        if constexpr (!QueryTile) {
            for (int i = t; i < kvHeads * vd; i += 128) {
                const BF16 *src = Packed ? r.qkv + (heads + kvHeads) * dim : r.v;
                (value + (size_t)physicalV * kvHeads * vd)[i] =
                    __float2bfloat16_rn((float)src[i] * (float)valueScale);
            }
        }
    }
    if (!id) return;
    auto dst = key + (size_t)physicalK * keyStride + kvHeads * dim;
    if (r.separateIndex) {
        int physical = physicalK;
        if (r.indexPageLen && r.indexPageLen != r.pageLen) {
            if (row % r.pageLen / r.indexPageLen != r.indexContextRank) return;
            physical = physical / r.pageLen * r.indexPageLen + row % r.indexPageLen;
        }
        dst = FastllmNaiveKVWriteRow{r.cache ? (void *)r.cache[r.pageLen ? 4 : 2] : r.indexCache, indexFp8} + (size_t)physical * tail;
    }
    if (r.scaledIndexer) {
        if (t < rd / 2) RotateCachedPair(r.indexKey, rotatedIndex, t, rd, cosine, sine);
        for (int i = rd + t; i < id; i += 128) rotatedIndex[i] = r.indexKey[i];
        __syncthreads();
        FastllmNaiveStoreIndexer((float)rotatedIndex[t], dst.data);
    } else {
        if (t < rd / 2) RotateCachedPair(r.indexKey, dst, t, rd, cosine, sine);
        for (int i = rd + t; i < id; i += 128) dst[i] = r.indexKey[i];
    }
}
