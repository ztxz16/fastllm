#pragma once

#include <math_constants.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

namespace fastllm::mistral5 {

using BF = __nv_bfloat16;
constexpr int Hidden = 3072, Streams = 3;
constexpr int Heads = 24, K = 128, V = 64, Steps = 3;
constexpr int Q = Heads * K, Keys = Steps * Q, Values = Steps * Heads * V;
constexpr int Conv = Q + Keys + Values, Gated = Conv + Heads * V;
constexpr int GDP = Gated + Heads * (1 + Steps);
constexpr int AttnHeads = 16, Head = 256, Index = 128, Top = 2048;
constexpr int Queries = AttnHeads * Head, QKV = Queries + 2 * Head;
constexpr int CacheRow = 2 * Head + Index;
constexpr int Sparse = QKV + Index * 5 + 4;
constexpr int Latent = 768, Experts = 512, Selected = 10, ExpertDim = 4096;
constexpr int Splits = 32, Tile = Top / Splits;
constexpr int ProjectionRows = 64;
constexpr int MaxPrefill = 512;
static_assert(MaxPrefill * Heads * V <= ProjectionRows * AttnHeads * Splits * (Head + 2));
constexpr size_t MatrixSize = ExpertDim * Latent;
constexpr size_t ExpertBytes = MatrixSize + MatrixSize / 16;
constexpr float Eps = 1.0e-5f;

struct Connection {
    BF *read = nullptr, *norm = nullptr, *write = nullptr, *retain = nullptr;
};

template<int Parts>
struct ExpertRecord {
    unsigned char w1[MatrixSize / (2 * Parts)], w2[MatrixSize / (2 * Parts)];
    unsigned char s1[MatrixSize / (32 * Parts)], s2[MatrixSize / (32 * Parts)];
};
using Expert = ExpertRecord<1>;
using Shard = ExpertRecord<2>;
static_assert(sizeof(Expert) == ExpertBytes);
static_assert(2 * sizeof(Shard) == ExpertBytes);

struct Layer {
    bool draft = false;
    Connection mixer, shortcut, ffn;
    BF *project, *output, *filter, *aLog, *bias, *oNorm;
    BF *indexQNorm, *indexQBias, *indexKNorm, *indexKBias;
    BF *gateDown, *raise, *latentNorm, *up, *down;
    float *routerBias;
    Expert *records;
    Shard *localShard, *peerShard;
    const Expert *backing;
    int expertStride;
    float *state;
    BF *history, *kv;
    BF *cold, *index;
    int hot, kvStride;
    __device__ BF *kvRow(int pos) const {
        return pos < hot ? kv - size_t(pos) * kvStride : cold + size_t(pos - hot) * 2 * Head;
    }
    __host__ __device__ Expert &expert(int id) const { return records[id * expertStride]; }
};

struct Job;
struct Work {
    // Indirection keeps captured graphs independent of each request's image buffer.
    const BF **images;
    BF *stage;
    Job *jobs;
    int *numJobs, *order, *sorted;
    int *tokens, *position, *routes, *indices;
    BF *residual, *input, *shortcut, *indexQ, *projected, *mix, *update, *extra;
    BF *latent, *expertUp, *expertDown, *sharedUp;
    float *router, *weights, *parts, *logits;
    unsigned *scores;
    int capacity;

    // One row of the chunk workspace. The recurrent and KV state is stored
    // once per layer, while projections and routing scratch are per token.
    __host__ __device__ __forceinline__ Work row(int i) const {
        if (!i) return *this;
        Work r = *this;
        r.routes += i * Selected;
        r.indices += i * Top;
        r.residual += i * Streams * Hidden;
        r.input += i * Hidden;
        r.shortcut += i * Hidden * 2;
        r.indexQ += i * Hidden;
        r.projected += i * GDP;
        r.mix += i * Queries;
        r.update += i * Hidden;
        r.extra += i * Hidden;
        r.latent += i * Latent;
        r.expertUp += i * Selected * ExpertDim;
        r.expertDown += i * Selected * Latent;
        r.sharedUp += i * 12288;
        r.router += i * Experts;
        r.weights += i * Selected;
        // Attention scratch is recycled between sequential projection tiles.
        r.scores += (i % ProjectionRows) * capacity;
        r.parts += (i % ProjectionRows) * AttnHeads * Splits * (Head + 2);
        return r;
    }
};

__device__ inline float warpSum(float x) {
    #pragma unroll
    for (int d = 16; d; d >>= 1) x += __shfl_xor_sync(0xffffffff, x, d);
    return x;
}

__device__ inline float warpMax(float x) {
    #pragma unroll
    for (int d = 16; d; d >>= 1) x = fmaxf(x, __shfl_xor_sync(0xffffffff, x, d));
    return x;
}

// Every thread sees the same result. Independent reductions may reuse the storage.
__device__ inline float blockSum(float x) {
    __shared__ float partial[32];
    x = warpSum(x);
    __syncthreads();
    if (!(threadIdx.x & 31)) partial[threadIdx.x >> 5] = x;
    __syncthreads();
    return warpSum((threadIdx.x & 31) < blockDim.x / 32 ? partial[threadIdx.x & 31] : 0.f);
}

__device__ inline float sigmoid(float x) { return 1.f / (1.f + expf(-x)); }
__device__ inline float rounded(float x) { return float(BF(x)); }

__device__ inline float scale8(float maximum) {
    unsigned bits = __float_as_uint(maximum / 448.f);
    return __uint_as_float((bits + 0x7fffff) & 0x7f800000);
}

__device__ inline BF fp8(float x, float scale) {
    return scale == 0.f ? BF(0.f) : BF(float(__nv_fp8_e4m3(x / scale)) * scale);
}

// Store weight-only GEMV input as BF16, with the same E4M3 rounding as the checkpoint.
__global__ void ConvertMX8(BF *w, const float *scale, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) w[i] = fp8(float(w[i]), scale[i / 32]);
}

__device__ inline BF activation8(float x) {
    return fp8(x, scale8(warpMax(fabsf(x))));
}

// The previous branch's residual write and the next branch's two reads share the
// same three streams. In particular the router reads the PRE-mixer shortcut.
template <bool Embed, bool Quant, bool IndexNorm>
__global__ void WideRead(Work batch, Connection prev, Connection read, Connection shortcut,
                         const BF *embedding, const BF *qw, const BF *qb, bool addExtra) {
    const Work w = batch.row(blockIdx.z);
    constexpr int N = 768;
    float x[Hidden / N], y[Hidden / N];
    float ss = 0, sy = 0;
    int id = Embed ? w.tokens[*w.position + blockIdx.z] : 0;
    float keep[Streams], write[Streams], readA[Streams], readB[Streams];
    #pragma unroll
    for (int s = 0; s < Streams; ++s) {
        if (!Embed) {
            keep[s] = fmaf(-.1f, sigmoid(-float(prev.retain[s])), 1.f);
            write[s] = 2.f * sigmoid(float(prev.write[s]));
        }
        readA[s] = rounded(sigmoid(float(read.read[s])));
        if (shortcut.read) readB[s] = rounded(sigmoid(float(shortcut.read[s])));
    }
    #pragma unroll
    for (int t = 0; t < Hidden / N; ++t) {
        int i = t * N + threadIdx.x;
        float u = Embed ? 0.f : float(w.update[i]) + (addExtra ? float(w.extra[i]) : 0.f);
        float a = 0, b = 0;
        #pragma unroll
        for (int s = 0; s < Streams; ++s) {
            BF &r = w.residual[s * Hidden + i];
            if (Embed) {
                r = id < 0 ? (*w.images)[size_t(-id - 1) * Hidden + i] : embedding[id * Hidden + i];
            } else {
                r = BF(fmaf(u, write[s], float(r) * keep[s]));
            }
            a = fmaf(readA[s], float(r), a);
            if (shortcut.read) b = fmaf(readB[s], float(r), b);
        }
        x[t] = rounded(a);
        ss += x[t] * x[t];
        if (shortcut.read) {
            y[t] = rounded(b);
            sy += y[t] * y[t];
        }
    }
    float inv = rsqrtf(blockSum(ss) / Hidden + Eps);
    float invY = shortcut.read ? rsqrtf(blockSum(sy) / Hidden + Eps) : 0.f;
    float sum = 0.f;
    #pragma unroll
    for (int t = 0; t < Hidden / N; ++t) {
        int i = t * N + threadIdx.x;
        x[t] = rounded(x[t] * inv * float(read.norm[i]));
        if (IndexNorm) {
            sum += x[t];
            w.shortcut[Hidden + i] = BF(x[t]);
        }
        w.input[i] = Quant ? activation8(x[t]) : BF(x[t]);
        if (shortcut.read) w.shortcut[i] = BF(y[t] * invY * float(shortcut.norm[i]));
    }
    if (IndexNorm) {
        float mean = blockSum(sum) / Hidden;
        ss = 0;
        for (float &v : x) {
            v -= mean;
            ss += v * v;
        }
        float norm = rsqrtf(blockSum(ss) / Hidden + 1.e-6f);
        #pragma unroll
        for (int t = 0; t < Hidden / N; ++t) {
            int i = t * N + threadIdx.x;
            w.indexQ[i] = activation8(rounded(x[t] * norm * float(qw[i]) + float(qb[i])));
        }
    }
    if (!read.write && !threadIdx.x && !blockIdx.z) *w.position += gridDim.z;
}

struct alignas(16) Vec8 { BF a[8]; };

template<int Dim>
__device__ inline float dot(const BF *weight, const BF *input) {
    float sum = 0;
    #pragma unroll 4
    for (int i = (threadIdx.x & 31) * 8; i < Dim; i += 256) {
        Vec8 a = *reinterpret_cast<const Vec8 *>(weight + i);
        Vec8 b = *reinterpret_cast<const Vec8 *>(input + i);
        #pragma unroll
        for (int j = 0; j < 8; ++j) sum = fmaf(float(a.a[j]), float(b.a[j]), sum);
    }
    return warpSum(sum);
}

__device__ inline int rowId() { return (blockIdx.x * blockDim.x + threadIdx.x) >> 5; }

template<bool IsGDP>
__global__ void Project(Work w, Layer l) {
    constexpr int rows = IsGDP ? GDP : Sparse;
    int row = rowId();
    if (row >= rows) {
        row -= rows;
        if (!l.gateDown || row >= Experts + Latent) return;
        float x = dot<Hidden>(l.gateDown + row * Hidden, w.shortcut);
        if (!(threadIdx.x & 31)) {
            if (row < Experts) w.router[row] = x;
            else w.latent[row - Experts] = BF(x);
        }
        return;
    }
    const BF *input = w.input;
    if (!IsGDP && row >= QKV) {
        input = row < QKV + 4 * Index ? w.indexQ : w.shortcut + Hidden;
    }
    float x = rounded(dot<Hidden>(l.project + row * Hidden, input));
    if (!(threadIdx.x & 31)) {
        if (IsGDP && row < Conv) {
            BF *h = l.history + row * 3;
            const BF *f = l.filter + row * 4;
            float v = float(h[0]) * float(f[0]) + float(h[1]) * float(f[1])
                    + float(h[2]) * float(f[2]) + x * float(f[3]);
            h[0] = h[1];
            h[1] = h[2];
            h[2] = BF(x);
            x = v * sigmoid(v);
        }
        w.projected[row] = BF(x);
    }
}

// Dedicated CTA of the recurrent/cache launch. Sort by corrected probability,
// then normalize the *uncorrected* probabilities of the ten winners.
__device__ inline void route(Work w, const float *bias) {
    __shared__ int bestId[32];
    __shared__ float bestScore[32];
    int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    float prob = sigmoid(w.router[t]);
    float key = prob + bias[t];
    if (!isfinite(key)) key = -CUDART_INF_F;
    for (int n = 0; n < Selected; ++n) {
        float maxKey = warpMax(key);
        int id = __ffs(__ballot_sync(0xffffffff, key == maxKey)) - 1;
        if (!lane) {
            bestId[warp] = 32 * warp + id;
            bestScore[warp] = maxKey;
        }
        __syncthreads();
        float candidate = lane < Experts / 32 ? bestScore[lane] : -CUDART_INF_F;
        float top = warpMax(candidate);
        int winner = bestId[__ffs(__ballot_sync(0xffffffff, candidate == top)) - 1];
        if (winner == t) {
            w.routes[n] = t;
            w.weights[n] = prob;
            key = -CUDART_INF_F;
        }
        __syncthreads();
    }
    if (!warp) {
        float p = lane < Selected ? w.weights[lane] : 0.f;
        float total = warpSum(p);
        if (lane < Selected) w.weights[lane] = total > 0.f ? p * (3.16f / total) : 0.f;
    }
}

__device__ inline void finishHead(BF *mix, const BF *norm, const float *gated, int lane) {
    float a = gated[lane], b = gated[lane + 32];
    float inv = rsqrtf(warpSum(a * a + b * b) / V + Eps);
    mix[lane] = BF(a * inv * float(norm[lane]));
    mix[lane + 32] = BF(b * inv * float(norm[lane + 32]));
}

// Every V row uses the same normalized keys, query and decay. Prepare them
// once per head in the expert workspace, which is idle until the FFN.
struct alignas(16) GdpInputs {
    float4 vectors[Steps + 1][K / 4];
    float beta[Steps], decay;
};
static_assert(Heads * sizeof(GdpInputs) <= Selected * ExpertDim * sizeof(BF));

__device__ inline float4 gdpVector(const BF *p, int h, int j, int lane) {
    bool read = j == Steps;
    const BF *src = p + (read ? h * K : Q + (h * Steps + j) * K) + lane * 4;
    float key[4], ss = 0;
    #pragma unroll
    for (int z = 0; z < 4; ++z) {
        key[z] = float(src[z]);
        ss += key[z] * key[z];
    }
    float inv = rsqrtf(warpSum(ss) + 1.e-6f) * (read ? 0.0883883476483f : 1.f);
    return make_float4(key[0] * inv, key[1] * inv, key[2] * inv, key[3] * inv);
}

__device__ inline float gdpDecay(const BF *p, Layer l, int h) {
    float x = float(p[Gated + h]) + float(l.bias[h]);
    return expf(-expf(float(l.aLog[h])) * (x > 20.f ? x : log1pf(expf(x))));
}

__global__ void PrepareGDP(Work w, Layer l) {
    int h = blockIdx.x, token = blockIdx.y;
    int j = threadIdx.x / 32, lane = threadIdx.x % 32;
    const BF *p = w.projected + token * GDP;
    auto &out = reinterpret_cast<GdpInputs *>(w.expertUp)[token * Heads + h];
    out.vectors[j][lane] = gdpVector(p, h, j, lane);
    if (!lane) {
        if (j == Steps) out.decay = gdpDecay(p, l, h);
        else out.beta[j] = sigmoid(float(p[Gated + Heads + h * Steps + j]));
    }
}

// Decode fuses a whole head and router. In Prefill each V row is an
// independent recurrence. Split heads and reuse the idle attention scratch
// until the separate normalization pass, preserving FP32 gated values.
constexpr int RowsPerBlock = 4;
template<bool Split = false, bool Verify = false, bool Prepared = false>
__global__ void DeltaProduct(Work batch, Layer l, int count, float *saved = nullptr) {
    int h = blockIdx.x;
    if (h == Heads) {
        route(batch.row(blockIdx.y), l.routerBias);
        return;
    }
    __shared__ float local[V];
    constexpr int Rows = Split ? 1 : 4;
    int lane = threadIdx.x & 31, warp = threadIdx.x / 32;
    int firstRow = (Split ? blockIdx.y * RowsPerBlock : 0) + warp;
    float state[Rows][4];
    float *base = l.state + h * V * K + firstRow * K + lane * 4;
    #pragma unroll
    for (int i = 0; i < Rows; ++i) {
        float4 a = *reinterpret_cast<float4 *>(base + i * 16 * K);
        state[i][0] = a.x;
        state[i][1] = a.y;
        state[i][2] = a.z;
        state[i][3] = a.w;
    }
    for (int token = 0; token < count; ++token) {
        const BF *p = batch.projected + token * GDP;
        float *gated = Split ? batch.parts + (token * Heads + h) * V : local;
        const auto *inputs = Prepared ? reinterpret_cast<const GdpInputs *>(batch.expertUp) + token * Heads + h : nullptr;
        float decay = Prepared ? inputs->decay : gdpDecay(p, l, h);
        #pragma unroll
        for (auto &v : state) {
            #pragma unroll
            for (float &u : v) u *= decay;
        }
        #pragma unroll
        for (int j = 0; j <= Steps; ++j) {
            bool read = j == Steps;
            float4 v = Prepared ? inputs->vectors[j][lane] : gdpVector(p, h, j, lane);
            float key[4] = {v.x, v.y, v.z, v.w};
            #pragma unroll
            for (int i = 0; i < Rows; ++i) {
                int r = firstRow + i * 16;
                float dot = 0;
                #pragma unroll
                for (int z = 0; z < 4; ++z) dot += state[i][z] * key[z];
                dot = warpSum(dot);
                if (read) {
                    float gate = float(p[Conv + h * V + r]);
                    if (!lane) gated[r] = rounded(dot) * gate * sigmoid(gate);
                } else {
                    float beta = Prepared ? inputs->beta[j] : sigmoid(float(p[Gated + Heads + h * Steps + j]));
                    float delta = (float(p[Q + Keys + (h * Steps + j) * V + r]) - dot) * beta;
                    #pragma unroll
                    for (int z = 0; z < 4; ++z) state[i][z] += key[z] * delta;
                }
            }
        }
        if constexpr (Verify) {
            auto offset = (token * Heads + h) * V * K + firstRow * K + lane * 4;
            *reinterpret_cast<float4 *>(saved + offset) =
                make_float4(state[0][0], state[0][1], state[0][2], state[0][3]);
        }
        if constexpr (!Split) {
            __syncthreads();
            if (!warp) finishHead(batch.mix + token * Queries + h * V, l.oNorm + h * V, gated, lane);
            __syncthreads();
        }
    }
    #pragma unroll
    for (int i = 0; i < Rows; ++i) {
        *reinterpret_cast<float4 *>(base + i * 16 * K) =
            make_float4(state[i][0], state[i][1], state[i][2], state[i][3]);
    }
}

__global__ void NormalizeHeads(Work w, const BF *norm) {
    int h = rowId(), token = blockIdx.y;
    finishHead(w.mix + token * Queries + h * V, norm + h * V,
               w.parts + (token * Heads + h) * V, threadIdx.x & 31);
}

} // namespace fastllm::mistral5
