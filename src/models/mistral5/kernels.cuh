#pragma once
#include "packing.cuh"
#include "dot.cuh"

namespace fastllm::mistral5 {

struct LaneData {
    struct Row { int *tokens, *position; BF *hidden; } rows[MaxDecodeBatch];
};

// The previous branch's residual write and the next branch's two reads share the
// same three streams. In particular the router reads the PRE-mixer shortcut.
template <bool Embed, bool Quant, bool IndexNorm>
__global__ void WideRead(Work batch, Connection prev, Connection read, Connection shortcut,
                         const BF *embedding, const BF *qw, const BF *qb, bool addExtra,
                         const VerifyPlan *plan = nullptr, int seq = 0,
                         const __grid_constant__ LaneData data = {}) {
    bool packed = plan && data.rows[0].position;
    int count = plan && !packed ? plan->size(seq) : gridDim.z;
    if (blockIdx.z >= count) return;
    const Work w = batch.row((plan && !packed ? plan->offsets[seq] : 0) + blockIdx.z);
    constexpr int N = 768;
    float x[Hidden / N], y[Hidden / N];
    float ss = 0, sy = 0;
    int id = 0;
    if constexpr (Embed) {
        if (data.rows[0].position) {
            int j = packed ? plan->owner[blockIdx.z] : int(blockIdx.z);
            const auto &lane = data.rows[j];
            int offset = packed ? int(blockIdx.z) - plan->offsets[j] : 0;
            id = lane.tokens[*lane.position + offset];
        } else id = w.tokens[*w.position + blockIdx.z];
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
                r = BF(fmaf(u, prev.gains.write[s], float(r) * prev.gains.keep[s]));
            }
            a = fmaf(read.gains.read[s], float(r), a);
            if (shortcut.read) b = fmaf(shortcut.gains.read[s], float(r), b);
        }
        x[t] = rounded(a);
        ss += x[t] * x[t];
        if (shortcut.read) {
            y[t] = rounded(b);
            sy += y[t] * y[t];
        }
    }
    // Both norms use the same reduction tree. Publish both warp sums
    // before the barrier so the shortcut needs no extra block sync.
    __shared__ float sums[2][N / 32];
    int lane = threadIdx.x & 31;
    ss = warpSum(ss);
    if (shortcut.read) sy = warpSum(sy);
    if (!lane) {
        sums[0][threadIdx.x / 32] = ss;
        if (shortcut.read) sums[1][threadIdx.x / 32] = sy;
    }
    __syncthreads();
    ss = warpSum(lane < N / 32 ? sums[0][lane] : 0.f);
    if (shortcut.read) sy = warpSum(lane < N / 32 ? sums[1][lane] : 0.f);
    float inv = rsqrtf(ss / Hidden + Eps);
    float invY = shortcut.read ? rsqrtf(sy / Hidden + Eps) : 0.f;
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
    if (!read.write && !threadIdx.x) {
        if (packed) {
            int j = plan->owner[blockIdx.z];
            if (blockIdx.z == plan->offsets[j]) *data.rows[j].position += plan->size(j);
        } else if (data.rows[0].position) ++*data.rows[blockIdx.z].position;
        else if (!blockIdx.z) *w.position += count;
    }
}

__device__ inline void unpackBlock(PackedRows head, PackedRows::Row meta, int b, int lane, float *weight) {
    uint4 pairs = rowPairs(head, meta, b, lane);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        unsigned p = reinterpret_cast<const unsigned *>(&pairs)[j];
        weight[2 * j] = __uint_as_float(p << 16);
        weight[2 * j + 1] = __uint_as_float(p & 0xffff0000u);
    }
}

template<bool InPlace = false>
__global__ void ExpandRows(PackedRows packed, int first, BF *dst) {
    int b = threadIdx.x / 32, lane = threadIdx.x & 31;
    uint4 values = rowPairs(packed, packed.rows[first + blockIdx.x], b, lane);
    if constexpr (InPlace) __syncthreads();
    reinterpret_cast<uint4 *>(dst + blockIdx.x * Hidden)[threadIdx.x] = values;
}

template<int N, int Dim = Hidden, int Pitch = Dim, class T>
__device__ inline void packedDot(const BF *input, PackedRows head, int row, T *out, int stride) {
    static_assert(Hidden % Dim == 0 && Dim % 256 == 0 && Pitch >= Dim);
    // Narrow matrix rows share a layout entry but never a 256-value block.
    constexpr int RowsPerSpan = Hidden / Dim;
    int lane = threadIdx.x & 31;
    auto meta = head.rows[row / RowsPerSpan];
    int offset = row % RowsPerSpan * (Dim / 256);
    float sum[N] = {};
    // Larger verification blocks already have enough independent sums.
    #pragma unroll (N >= 8 ? 1 : 4)
    for (int b = 0; b < Dim / 256; ++b) {
        float weight[8];
        unpackBlock(head, meta, b + offset, lane, weight);
        #pragma unroll
        for (int j = 0; j < N; ++j) {
            Vec8 x = reinterpret_cast<const Vec8 *>(input + j * Pitch)[b * 32 + lane];
            #pragma unroll
            for (int k = 0; k < 8; ++k) sum[j] = fmaf(weight[k], float(x.a[k]), sum[j]);
        }
    }
    #pragma unroll
    for (int j = 0; j < N; ++j) {
        float result = warpSum(sum[j]);
        if (!lane) out[j * stride] = T(result);
    }
}

__device__ inline BF convolve4(const BF *f, float a, float b, float c, float d) {
    float y = a * float(f[0]) + b * float(f[1]) + c * float(f[2]) + d * float(f[3]);
    return BF(y * sigmoid(y));
}

template<bool IsGDP>
__global__ void Project(Work w, Layer l, int first = 0) {
    constexpr int rows = IsGDP ? GDP : Sparse;
    int row = first + rowId();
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
    float value = 0.f;
    if (IsGDP && l.packedProject.data) packedDot<1>(input, l.packedProject, row, &value, 1);
    else value = dot<Hidden>(l.project + row * Hidden, input);
    float x = rounded(value);
    if (!(threadIdx.x & 31)) {
        if (IsGDP && row < Conv) {
            BF *h = l.history + row * 3;
            w.projected[row] = convolve4(l.filter + row * 4, h[0], h[1], h[2], x);
            h[0] = h[1];
            h[1] = h[2];
            h[2] = BF(x);
        } else w.projected[row] = BF(x);
    }
}

__device__ inline void finishHead(BF *mix, const BF *norm, float a, float b, int lane) {
    float inv = rsqrtf(warpSum(a * a + b * b) / V + Eps);
    mix[lane] = BF(a * inv * float(norm[lane]));
    mix[lane + 32] = BF(b * inv * float(norm[lane + 32]));
}

// Every V row uses the same normalized keys, query and decay. Prepare them
// once per head. The expert workspace can be reused for serial execution.
struct alignas(16) GdpInputs {
    float4 vectors[Steps + 1][K / 4];
    BF values[Steps][V];
    float4 factors;
};
static_assert(Heads * sizeof(GdpInputs) <= Selected * ExpertDim * sizeof(BF));

// AdvanceHistory updates the three samples only after the entire chunk.
// Read neighboring BF16 channels together. History is channel-major,
// so only the first three tokens need scalar gathers across channels.
template<int Width>
struct alignas(Width * sizeof(BF)) ConvChannels {
    BF data[Width];
};

template<int Width>
__device__ inline ConvChannels<Width> convolved(const BF *p, const Layer &l, int token, int i) {
    static_assert(GDP % Width == 0 && (Width == 2 || Width == 4));
    ConvChannels<Width> samples[4], out;
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        if (token + t < 3) {
            #pragma unroll
            for (int j = 0; j < Width; ++j) samples[t].data[j] = l.history[(i + j) * 3 + token + t];
        } else {
            samples[t] = *reinterpret_cast<const ConvChannels<Width> *>(p + (t - 3) * GDP + i);
        }
    }
    #pragma unroll
    for (int j = 0; j < Width; ++j)
        out.data[j] = convolve4(l.filter + (i + j) * 4, samples[0].data[j], samples[1].data[j],
                                samples[2].data[j], samples[3].data[j]);
    return out;
}

__device__ inline float4 gdpVector(const BF *p, int h, int j, int lane, const Layer *l = nullptr, int token = 0) {
    bool read = j == Steps;
    int base = (read ? h * K : Q + (h * Steps + j) * K) + lane * 4;
    ConvChannels<4> channels;
    if (l) channels = convolved<4>(p, *l, token, base);
    float key[4], ss = 0;
    #pragma unroll
    for (int z = 0; z < 4; ++z) {
        key[z] = float(l ? channels.data[z] : p[base + z]);
        ss += key[z] * key[z];
    }
    float inv = rsqrtf(warpSum(ss) + 1.e-6f) * (read ? 0.0883883476483f : 1.f);
    return make_float4(key[0] * inv, key[1] * inv, key[2] * inv, key[3] * inv);
}

__device__ inline float gdpDecay(const BF *p, Layer l, int h) {
    float x = float(p[Gated + h]) + float(l.bias[h]);
    return expf(-expf(float(l.aLog[h])) * (x > 20.f ? x : log1pf(expf(x))));
}

__global__ void AdvanceHistory(Work w, Layer l, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= Conv) return;
    BF *h = l.history + i * 3;
    #pragma unroll
    for (int j = 0; j < 3; ++j)
        h[j] = n + j < 3 ? h[n + j] : w.projected[(n + j - 3) * GDP + i];
}

__global__ void PrepareGDP(Work w, Layer l) {
    int h = blockIdx.x, token = blockIdx.y;
    int j = threadIdx.x / 32, lane = threadIdx.x % 32;
    const BF *p = w.projected + token * GDP;
    auto &out = reinterpret_cast<GdpInputs *>(w.expertUp)[h * gridDim.y + token];
    out.vectors[j][lane] = gdpVector(p, h, j, lane, &l, token);
    if (j < Steps) {
        static_assert(V == 2 * 32);
        auto pair = convolved<2>(p, l, token, Q + Keys + (h * Steps + j) * V + 2 * lane);
        out.values[j][2 * lane] = pair.data[0];
        out.values[j][2 * lane + 1] = pair.data[1];
    }
    if (!lane) {
        if (j == Steps) out.factors.w = gdpDecay(p, l, h);
        else {
            float beta = sigmoid(float(p[Gated + Heads + h * Steps + j]));
            if (j == 0) out.factors.x = beta;
            if (j == 1) out.factors.y = beta;
            if (j == 2) out.factors.z = beta;
        }
    }
}

// A z slice owns one lane. The pitch is the configured depth for
// uniform batches and one for single-proposal verification.
struct DecodeState {
    const VerifyPlan *plan;
    float *state[MaxDecodeBatch];
    BF *history[MaxDecodeBatch];
    int pitch;

    __device__ int snapshot(int seq) const { return plan ? plan->snapshot(seq) : seq; }
};

constexpr int RowsPerBlock = 4;
template<bool Verify, bool Split = Verify>
__global__ void DeltaProduct(Work batch, Layer l, int count, const __grid_constant__ DecodeState lanes = {}, float *saved = nullptr) {
    int seq = blockIdx.z, first = seq * count;
    if (Verify && lanes.plan) {
        first = lanes.plan->offsets[seq];
        count = lanes.plan->size(seq);
    }
    int h = blockIdx.x;
    if (h == Heads) {
        route(batch.row(first), l.routerBias);
        return;
    }
    __shared__ float local[V];
    constexpr int Rows = Split ? 1 : 4;
    int lane = threadIdx.x & 31, warp = threadIdx.x / 32;
    int firstRow = (Split ? blockIdx.y * RowsPerBlock : 0) + warp;
    float state[Rows][4];
    float *stateBase = lanes.state[seq] ? lanes.state[seq] : l.state;
    float *base = stateBase + h * V * K + firstRow * K + lane * 4;
    #pragma unroll
    for (int i = 0; i < Rows; ++i) {
        float4 a = *reinterpret_cast<float4 *>(base + i * 16 * K);
        state[i][0] = a.x;
        state[i][1] = a.y;
        state[i][2] = a.z;
        state[i][3] = a.w;
    }
    for (int token = 0; token < count; ++token) {
        const BF *p = batch.projected + (first + token) * GDP;
        float *gated = Split ? batch.parts + ((first + token) * Heads + h) * V : local;
        float decay = gdpDecay(p, l, h);
        #pragma unroll
        for (auto &v : state) {
            #pragma unroll
            for (float &u : v) u *= decay;
        }
        #pragma unroll
        for (int j = 0; j <= Steps; ++j) {
            bool read = j == Steps;
            float4 v = gdpVector(p, h, j, lane);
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
                    float beta = sigmoid(float(p[Gated + Heads + h * Steps + j]));
                    float delta = (float(p[Q + Keys + (h * Steps + j) * V + r]) - dot) * beta;
                    #pragma unroll
                    for (int z = 0; z < 4; ++z) state[i][z] += key[z] * delta;
                }
            }
        }
        if constexpr (Verify) {
            // The final state is committed in place on full acceptance.
            if (token + 1 < count) {
                auto slot = lanes.snapshot(seq) * lanes.pitch + token;
                auto offset = (slot * Heads + h) * V * K + firstRow * K + lane * 4;
                #pragma unroll
                for (int i = 0; i < Rows; ++i)
                    *reinterpret_cast<float4 *>(saved + offset + i * 16 * K) =
                        make_float4(state[i][0], state[i][1], state[i][2], state[i][3]);
            }
        }
        if constexpr (!Split) {
            __syncthreads();
            if (!warp) finishHead(batch.mix + (first + token) * Queries + h * V, l.oNorm + h * V, gated[lane], gated[lane + 32], lane);
            __syncthreads();
        }
    }
    #pragma unroll
    for (int i = 0; i < Rows; ++i) {
        *reinterpret_cast<float4 *>(base + i * 16 * K) =
            make_float4(state[i][0], state[i][1], state[i][2], state[i][3]);
    }
}

// Each eight-lane group updates one value row. Fold the two high
// butterfly stages locally, retaining the FP32 reduction order of Decode.
// The prefetch depth and number of independent rows per group trade
// register pressure against key reuse and instruction parallelism.
constexpr int GdpLanes = 8, GdpGroups = 32 / GdpLanes;
static_assert(Steps == 3 && K == 128 && RowsPerBlock * GdpLanes == 32);
template<int Rows>
struct GdpRow {
    float4 vectors[Steps + 1][GdpGroups], factors;
    float values[Steps][Rows];

    __device__ void load(const GdpInputs &src, int lane, int r) {
        #pragma unroll
        for (int j = 0; j <= Steps; ++j) {
            #pragma unroll
            for (int i = 0; i < GdpGroups; ++i) vectors[j][i] = src.vectors[j][lane + i * GdpLanes];
            if (j < Steps) {
                #pragma unroll
                for (int z = 0; z < Rows; ++z) values[j][z] = float(src.values[j][r + z * (V / Rows)]);
            }
        }
        factors = src.factors;
    }
};

// Each z slice scans a separate sequence. GdpInputs are head-major
// within a sequence, while outputs stay token-major across the batch.
struct GdpBatch {
    struct Span { float *state; int first, count; } spans[4];
};

// For wide batches, share the normalized keys between two independent
// value rows. Each dot keeps the original eight-lane reduction tree.
template<int Ahead = 2, int Rows = 1>
__global__ void RecurrentGDP(const __grid_constant__ Work w, const __grid_constant__ Layer l, int count,
                             const __grid_constant__ GdpBatch batch = {}) {
    // Keep the large argument structs in parameter memory. Mutating the
    // per-lane pointers in those structs forces a local copy per thread.
    auto *stateBase = l.state;
    auto *output = w.parts;
    auto *inputs = reinterpret_cast<const GdpInputs *>(w.expertUp);
    if (gridDim.z > 1) {
        auto span = batch.spans[blockIdx.z];
        stateBase = span.state;
        inputs += span.first * Heads;
        output += span.first * Heads * V;
        count = span.count;
    }
    int h = blockIdx.x, r = blockIdx.y * RowsPerBlock + threadIdx.x / GdpLanes;
    int lane = threadIdx.x % GdpLanes;
    float4 *base = reinterpret_cast<float4 *>(stateBase + (h * V + r) * K) + lane;
    static_assert(V % (Rows * RowsPerBlock) == 0);
    constexpr int RowStride = (V / Rows) * (K / 4);
    float4 state[Rows][GdpGroups];
    #pragma unroll
    for (int z = 0; z < Rows; ++z) {
        #pragma unroll
        for (int i = 0; i < GdpGroups; ++i) state[z][i] = base[z * RowStride + i * GdpLanes];
    }
    const auto *seq = inputs + h * count;
    GdpRow<Rows> next[Ahead];
    next[0].load(seq[0], lane, r);
    if constexpr (Ahead == 2) next[1].load(seq[min(1, count - 1)], lane, r);
    #pragma unroll 2
    for (int token = 0; token < count; ++token) {
        GdpRow<Rows> cur = next[0];
        if constexpr (Ahead == 2) next[0] = next[1];
        next[Ahead - 1].load(seq[min(token + Ahead, count - 1)], lane, r);
        #pragma unroll
        for (int z = 0; z < Rows; ++z) {
            #pragma unroll
            for (auto &v : state[z]) {
                v.x *= cur.factors.w;
                v.y *= cur.factors.w;
                v.z *= cur.factors.w;
                v.w *= cur.factors.w;
            }
        }
        #pragma unroll
        for (int j = 0; j <= Steps; ++j) {
            #pragma unroll
            for (int z = 0; z < Rows; ++z) {
                float part[GdpGroups];
                #pragma unroll
                for (int i = 0; i < GdpGroups; ++i) {
                    float4 key = cur.vectors[j][i];
                    float x = __fmul_rn(state[z][i].x, key.x);
                    x = __fmaf_rn(state[z][i].y, key.y, x);
                    x = __fmaf_rn(state[z][i].z, key.z, x);
                    part[i] = __fmaf_rn(state[z][i].w, key.w, x);
                }
                float dot = (part[0] + part[2]) + (part[1] + part[3]);
                #pragma unroll
                for (int d = GdpLanes / 2; d; d >>= 1) dot += __shfl_xor_sync(0xffffffff, dot, d);
                if (j == Steps) {
                    if (!lane) output[(token * Heads + h) * V + r + z * (V / Rows)] = rounded(dot);
                } else {
                    float beta = j == 0 ? cur.factors.x : j == 1 ? cur.factors.y : cur.factors.z;
                    float delta = (cur.values[j][z] - dot) * beta;
                    #pragma unroll
                    for (int i = 0; i < GdpGroups; ++i) {
                        float4 key = cur.vectors[j][i];
                        state[z][i].x += key.x * delta;
                        state[z][i].y += key.y * delta;
                        state[z][i].z += key.z * delta;
                        state[z][i].w += key.w * delta;
                    }
                }
            }
        }
    }
    #pragma unroll
    for (int z = 0; z < Rows; ++z) {
        #pragma unroll
        for (int i = 0; i < GdpGroups; ++i) base[z * RowStride + i * GdpLanes] = state[z][i];
    }
}

// Move the gate off the recurrent dependency chain. The MTP verifier
// already applied it while saving intermediate states for rollback.
template<bool ApplyGate = false>
__global__ void NormalizeHeads(Work w, const BF *norm) {
    int h = rowId(), token = blockIdx.y, lane = threadIdx.x & 31;
    float x[2];
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        int t = h * V + i * 32 + lane;
        x[i] = w.parts[token * Heads * V + t];
        if constexpr (ApplyGate) {
            float gate = float(w.projected[token * GDP + Conv + t]);
            x[i] = __fmul_rn(x[i], gate) * sigmoid(gate);
        }
    }
    finishHead(w.mix + token * Queries + h * V, norm + h * V, x[0], x[1], lane);
}

} // namespace fastllm::mistral5
