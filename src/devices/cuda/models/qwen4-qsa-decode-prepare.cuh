#pragma once

// Single-launch fused decode preparation: runs Q norm+RoPE, K norm+RoPE+KV cache store,
// Index Q norm+RoPE, and Index K tail/compress concurrently in one grid without stream fork/join.
template<class Batch>
__global__ __launch_bounds__(64) void PrepareDecodeFused(
        Batch batch, Geometry g, QsaInvFreq freqs,
        const half * __restrict__ qgate, const half * __restrict__ key,
        const half * __restrict__ value, const half * __restrict__ index,
        const float * __restrict__ qn, const float * __restrict__ kn,
        const float * __restrict__ iqn, const float * __restrict__ ikn,
        half * __restrict__ query, half * __restrict__ indexQuery, int firstRow) {
    const int row = firstRow + blockIdx.y;
    const Request &r = batch.Find(row);
    const int token = row - r.start;
    const int role = blockIdx.x;
    const int tid = threadIdx.x;
    const int valid = !r.valid || token < *r.valid;
    const int compressRole = g.heads + g.keyHeads + g.indexHeads;

    __shared__ float sRot[128];
    __shared__ float sums[2], scale;

    if (role == compressRole) {
        const int dim = g.indexDim;
        const half *raw = index + uint64_t(row) * (g.indexHeads + 1) * dim + g.indexHeads * dim;
        const int posIdx = r.meta[0] + token;
        const int tailSlot = posIdx % g.ratio;
        for (int d = tid * 2; d < dim; d += 128) {
            const half2 h2 = *reinterpret_cast<const half2*>(raw + d);
            const float2 f2 = __half22float2(h2);
            if (r.capture) *reinterpret_cast<float2*>(r.capture + uint64_t(token) * dim + d) = f2;
            if (valid) *reinterpret_cast<float2*>(r.tail + uint64_t(tailSlot) * dim + d) = f2;
        }
        if (!tid && valid) r.tailPositions[tailSlot] = r.positions[token];
        __syncthreads();
        if (!valid || (posIdx + 1) % g.ratio) return;
        const int block = posIdx / g.ratio;
        if (block >= r.capacity) return;
        float sum = 0.0f;
        // dim is 128 or 256 (multiple of 128)
        float vals[4];
        const int elemsPerThread = dim >> 6; // 2 for 128, 4 for 256
        const int dBase = tid * elemsPerThread;
        for (int e = 0; e < elemsPerThread; ++e) {
            const int d = dBase + e;
            float v = r.tail[d];
            for (int j = 1; j < g.ratio; ++j) v += r.tail[uint64_t(j) * dim + d];
            v /= float(g.ratio);
            vals[e] = v;
            sum += v * v;
        }
        sum = Sum(sum);
        if (!(tid & 31)) sums[tid >> 5] = sum;
        __syncthreads();
        if (!tid) scale = rsqrtf((sums[0] + sums[1]) / float(dim) + g.eps);
        __syncthreads();
        const float sc = scale;
        if (dim == 128 && r.indexPages.dtypeMode == 2) {
            for (int e = 0; e < elemsPerThread; ++e) {
                const int d = dBase + e;
                sRot[d] = vals[e] * sc * ikn[d];
            }
            __syncthreads();
            const int halfRot = g.rotary >> 1;
            float rot0 = 0.0f, rot1 = 0.0f;
            if (tid < halfRot) {
                const float angle = QsaRopeAngle(float(int(r.tailPositions[0])), tid, g.rotary, g.theta, freqs);
                float si, co;
                sincosf(angle, &si, &co);
                const float a = sRot[tid], b = sRot[tid + halfRot];
                rot0 = a * co - b * si;
                rot1 = a * si + b * co;
            }
            __syncthreads();
            if (tid < halfRot) {
                sRot[tid] = rot0;
                sRot[tid + halfRot] = rot1;
            }
            __syncthreads();
            r.indexPages.StoreRow128<64>(r.blocks, r.indexPages.Row(block), sRot, sums, tid);
        } else {
            const uint64_t dstBase = uint64_t(r.indexPages.Row(block)) * dim;
            for (int e = 0; e < elemsPerThread; ++e) {
                const int d = dBase + e;
                const float nv = vals[e] * sc * ikn[d];
                if (d < g.rotary) sRot[d] = nv;
                else r.indexPages.Store(r.blocks, dstBase + d, nv);
            }
            __syncthreads();
            const int halfRot = g.rotary >> 1;
            if (tid < halfRot) {
                const float angle = QsaRopeAngle(float(int(r.tailPositions[0])), tid, g.rotary, g.theta, freqs);
                float si, co;
                sincosf(angle, &si, &co);
                const float a = sRot[tid], b = sRot[tid + halfRot];
                r.indexPages.Store(r.blocks, dstBase + tid, a * co - b * si);
                r.indexPages.Store(r.blocks, dstBase + tid + halfRot, a * si + b * co);
            }
        }
        return;
    }

    if (!valid) return;
    const bool isQ = role < g.heads;
    const bool isK = !isQ && role < g.heads + g.keyHeads;
    const int h = isQ ? role : isK ? (role - g.heads) : (role - g.heads - g.keyHeads);
    const int dim = (!isQ && !isK) ? g.indexDim : g.dim;
    const half *src = isQ ? qgate + (uint64_t(row) * g.heads + h) * 2 * dim :
        isK ? key + (uint64_t(row) * g.keyHeads + h) * dim :
        index + uint64_t(row) * (g.indexHeads + 1) * dim + h * dim;
    const float *weight = isQ ? qn : isK ? kn : iqn;
    const int cachePos = r.meta[0] + token;
    if (isK && !r.address.OwnsToken(cachePos)) return;
    half *dst = isQ ? query + (uint64_t(row) * g.heads + h) * dim :
        (!isK) ? indexQuery + (uint64_t(row) * g.indexHeads + h) * dim :
        (!r.address.residentSlots ? r.key + r.address.Offset(false, h, cachePos, r.keyStride) : nullptr);

    if (dim == 256) {
        const uint2 raw = *reinterpret_cast<const uint2*>(src + tid * 4);
        const half2 *h2 = reinterpret_cast<const half2*>(&raw);
        const float2 f0 = __half22float2(h2[0]);
        const float2 f1 = __half22float2(h2[1]);
        const float4 w = *reinterpret_cast<const float4*>(weight + tid * 4);
        float sum = f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y;
        sum = Sum(sum);
        if (!(tid & 31)) sums[tid >> 5] = sum;
        __syncthreads();
        if (!tid) scale = rsqrtf((sums[0] + sums[1]) * (1.0f / 256.0f) + g.eps);
        __syncthreads();
        const float sc = scale;
        const half2 n0 = __float22half2_rn(make_float2(f0.x * sc * w.x, f0.y * sc * w.y));
        const half2 n1 = __float22half2_rn(make_float2(f1.x * sc * w.z, f1.y * sc * w.w));
        const int dBase = tid * 4;
        if (dBase < g.rotary) {
            const float2 r0 = __half22float2(n0);
            const float2 r1 = __half22float2(n1);
            sRot[dBase] = r0.x; sRot[dBase + 1] = r0.y;
            sRot[dBase + 2] = r1.x; sRot[dBase + 3] = r1.y;
        } else {
            uint2 pack;
            pack.x = *reinterpret_cast<const uint32_t*>(&n0);
            pack.y = *reinterpret_cast<const uint32_t*>(&n1);
            if (dst) {
                *reinterpret_cast<uint2*>(dst + dBase) = pack;
            } else {
                const half *hp = reinterpret_cast<const half*>(&pack);
                for (int e = 0; e < 4; ++e) r.address.Store(false, r.key, h, cachePos, r.keyStride, dBase + e, hp[e]);
            }
        }
        if (isK) {
            const uint2 vRaw = *reinterpret_cast<const uint2*>(value + (uint64_t(row) * g.keyHeads + h) * 256 + dBase);
            if (!r.address.residentSlots) {
                half *vDst = r.value + r.address.Offset(true, h, cachePos, r.valueStride);
                *reinterpret_cast<uint2*>(vDst + dBase) = vRaw;
            } else {
                const half *vp = reinterpret_cast<const half*>(&vRaw);
                for (int e = 0; e < 4; ++e) r.address.Store(true, r.value, h, cachePos, r.valueStride, dBase + e, vp[e]);
            }
        }
    } else {
        // dim == 128: 2 elements per thread
        const half2 h2 = *reinterpret_cast<const half2*>(src + tid * 2);
        const float2 f0 = __half22float2(h2);
        const float2 w = *reinterpret_cast<const float2*>(weight + tid * 2);
        float sum = f0.x * f0.x + f0.y * f0.y;
        sum = Sum(sum);
        if (!(tid & 31)) sums[tid >> 5] = sum;
        __syncthreads();
        if (!tid) scale = rsqrtf((sums[0] + sums[1]) * (1.0f / 128.0f) + g.eps);
        __syncthreads();
        const float sc = scale;
        const half2 n0 = __float22half2_rn(make_float2(f0.x * sc * w.x, f0.y * sc * w.y));
        const int dBase = tid * 2;
        if (dBase < g.rotary) {
            const float2 r0 = __half22float2(n0);
            sRot[dBase] = r0.x; sRot[dBase + 1] = r0.y;
        } else {
            if (dst) {
                *reinterpret_cast<half2*>(dst + dBase) = n0;
            } else {
                r.address.Store(false, r.key, h, cachePos, r.keyStride, dBase, __low2half(n0));
                r.address.Store(false, r.key, h, cachePos, r.keyStride, dBase + 1, __high2half(n0));
            }
        }
        if (isK) {
            const half2 vRaw = *reinterpret_cast<const half2*>(value + (uint64_t(row) * g.keyHeads + h) * 128 + dBase);
            if (!r.address.residentSlots) {
                half *vDst = r.value + r.address.Offset(true, h, cachePos, r.valueStride);
                *reinterpret_cast<half2*>(vDst + dBase) = vRaw;
            } else {
                r.address.Store(true, r.value, h, cachePos, r.valueStride, dBase, __low2half(vRaw));
                r.address.Store(true, r.value, h, cachePos, r.valueStride, dBase + 1, __high2half(vRaw));
            }
        }
    }

    __syncthreads();
    const int halfRot = g.rotary >> 1;
    if (tid < halfRot) {
        const float angle = QsaRopeAngle(float(int(r.positions[token])), tid, g.rotary, g.theta, freqs);
        float si, co;
        sincosf(angle, &si, &co);
        const float a = sRot[tid], b = sRot[tid + halfRot];
        const half outA = __float2half_rn(a * co - b * si);
        const half outB = __float2half_rn(a * si + b * co);
        if (dst) {
            dst[tid] = outA;
            dst[tid + halfRot] = outB;
        } else {
            r.address.Store(false, r.key, h, cachePos, r.keyStride, tid, outA);
            r.address.Store(false, r.key, h, cachePos, r.keyStride, tid + halfRot, outB);
        }
    }
}
