// Each CTA evaluates the 16 local heads of one token. The scores fit on chip
// for a 128-token window and up to 128 compressed keys.
template<bool batchedDecode = false>
__global__ void HcaPrefill(const __nv_bfloat16 *query, const __nv_bfloat16 *kv, const float *sink,
                           __nv_bfloat16 *out, int rows, int prefix, int position, int compressed,
                           float scale, float base, int original, float factor, int fast, int slow,
                           const fastllm::ernie55::GraphStep *steps = nullptr, int layer = 0) {
#if __CUDA_ARCH__ >= 800
    using BF = __nv_bfloat16;
    using namespace flashinfer::mma;
    constexpr int dim = 512, heads = 16, maxKeys = 256, warps = 8, width = dim / warps;
    __shared__ __align__(16) BF sharedQ[heads * dim];
    __shared__ __align__(16) BF tiles[warps][16 * width];
    __shared__ float scores[heads][maxKeys];
    const int row = blockIdx.x, tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    const int group = lane / 4, pair = lane % 4;
    int pos = position + row, raw, window;
    const BF *windowKV = kv, *compressedKV;
    if constexpr (batchedDecode) {
        const auto &cache = steps[row].layers[layer];
        pos = steps[row].position;
        window = min(128, pos + 1);
        raw = (pos + 1 - window - cache.windowOrigin) & 127;
        compressed = (pos + 1) / 128;
        windowKV = static_cast<const BF *>(cache.ptr[0]);
        compressedKV = static_cast<const BF *>(cache.ptr[1]);
    } else {
        window = min(128, prefix + row + 1);
        raw = prefix + row + 1 - window;
        compressed = min(compressed, (pos + 1) / 128);
        compressedKV = kv + size_t(prefix + rows) * dim;
    }
    const int count = window + compressed;
    auto windowKey = [&](int i) {
        return windowKV + size_t(batchedDecode ? i & 127 : i) * dim;
    };
    auto key = [&](int i) {
        return i >= count ? windowKV : i < window ? windowKey(raw + i) : compressedKV + size_t(i - window) * dim;
    };
    auto tile = [&](int r, int d) { return tiles[warp] + r * width + ((d / 8) ^ (r & 7)) * 8; };
    auto qtile = [&](int r, int d) { return sharedQ + r * dim + ((d / 8) ^ (r & 7)) * 8; };
    const BF *q = query + size_t(row) * heads * dim;
    for (int v = tid; v < heads * dim / 8; v += warps * 32) {
        *reinterpret_cast<uint4 *>(qtile(v / 64, v % 64 * 8)) = reinterpret_cast<const uint4 *>(q)[v];
    }
    __syncthreads();

    for (int first = warp * 16; first < count; first += warps * 16) {
        float c[8] = {};
        for (int d = 0; d < dim; d += 64) {
            #pragma unroll
            for (int v = lane; v < 16 * 8; v += 32) {
                const BF *values = key(first + v / 8);
                *reinterpret_cast<uint4 *>(tile(v / 8, v % 8 * 8)) =
                    *reinterpret_cast<const uint4 *>(values + d + v % 8 * 8);
            }
            __syncwarp();
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                unsigned a[4], b[4];
                ldmatrix_m8n8x4(a, qtile(lane % 16, d + k * 16 + lane / 16 * 8));
                ldmatrix_m8n8x4(b, tile(lane % 8 + lane / 16 * 8, k * 16 + ((lane / 8) & 1) * 8));
                mma_sync_m16n16k16_row_col_f16f16f32<BF>(c, a, b);
            }
            __syncwarp();
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int col = first + i / 4 * 8 + pair * 2 + (i & 1);
            scores[group + ((i / 2) & 1) * 8][col] = c[i] * scale;
        }
    }
    __syncthreads();
    // Align the window to a 16-key MMA tile. Keep the two banks separate
    // through PV so each FP32 sum starts at zero, as in the two GEMMs.
    const int rawPad = raw % 16, compressedOffset = (rawPad + window + 15) / 16 * 16;
    const int compressedKeys = count - window;
    const int paddedCount = compressedOffset + (compressedKeys + 15) / 16 * 16;
    // Q is no longer live. Reuse it for the normalized BF16 probabilities.
    for (int h = warp; h < heads; h += warps) {
        float mx = sink[h], sum = 0.f;
        for (int j = lane; j < count; j += 32) mx = fmaxf(mx, scores[h][j]);
        #pragma unroll
        for (int d = 16; d; d /= 2) mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, d));
        for (int j = lane; j < count; j += 32) {
            scores[h][j] = expf(scores[h][j] - mx);
            sum += scores[h][j];
        }
        #pragma unroll
        for (int d = 16; d; d /= 2) sum += __shfl_down_sync(0xffffffff, sum, d);
        const float denom = __shfl_sync(0xffffffff, sum, 0) + expf(sink[h] - mx);
        __syncwarp();  // Padding shifts the probability reads across lanes.
        for (int j = lane; j < paddedCount; j += 32) {
            const int slot = j < compressedOffset ? j - rawPad : window + j - compressedOffset;
            const bool visible = j < compressedOffset ? slot >= 0 && slot < window : slot < count;
            sharedQ[h * dim + j] = BF(visible ? scores[h][slot] / denom : 0.f);
        }
    }
    __syncthreads();
    float result[width / 16][8] = {}, windowResult[width / 16][8];
    for (int first = 0; first < paddedCount; first += 16) {
        if (first == compressedOffset) {
            #pragma unroll
            for (int n = 0; n < width / 16; ++n) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    windowResult[n][i] = result[n][i];
                    result[n][i] = 0.f;
                }
            }
        }
        #pragma unroll
        for (int v = lane; v < 16 * width / 8; v += 32) {
            const int r = v / (width / 8), d = v % (width / 8) * 8;
            const BF *values = first < compressedOffset ? windowKey(min(raw + first + r - rawPad, raw + window - 1)) :
                compressedKV + size_t(min(first + r - compressedOffset, compressedKeys - 1)) * dim;
            *reinterpret_cast<uint4 *>(tile(r, d)) = *reinterpret_cast<const uint4 *>(
                values + warp * width + d);
        }
        __syncwarp();
        unsigned a[4];
        ldmatrix_m8n8x4(a, sharedQ + lane % 16 * dim + first + lane / 16 * 8);
        #pragma unroll
        for (int n = 0; n < width / 16; ++n) {
            unsigned b[4];
            ldmatrix_m8n8x4_trans(b, tile(lane % 16, n * 16 + lane / 16 * 8));
            mma_sync_m16n16k16_row_col_f16f16f32<BF>(result[n], a, b);
        }
        __syncwarp();
    }
    BF *dst = out + size_t(row) * heads * dim;
    #pragma unroll
    for (int n = 0; n < width / 16; ++n) {
        #pragma unroll
        for (int i = 0; i < 8; i += 2) {
            const int h = group + ((i / 2) & 1) * 8, d = warp * width + n * 16 + i / 4 * 8 + pair * 2;
            float x = result[n][i], y = result[n][i + 1];
            if (compressedKeys) {
                x += windowResult[n][i];
                y += windowResult[n][i + 1];
            }
            if (d >= dim - 64) {
                const float frequency = DeepSeekV4InvFreq((d - (dim - 64)) / 2, 64, base, original, factor, fast, slow);
                const float angle = pos * frequency;
                float s, c;
                sincosf(angle, &s, &c);
                const float rx = x * c + y * s;
                y = -x * s + y * c;
                x = rx;
            }
            *reinterpret_cast<__nv_bfloat162 *>(dst + h * dim + d) = __floats2bfloat162_rn(x, y);
        }
    }
#endif
}
