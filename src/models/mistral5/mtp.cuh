#pragma once

#include "prefill.cuh"
#include "batch.cuh"
#include "adaptive_draft.h"

namespace fastllm::mistral5 {

// One copy kernel restores all independent recurrent layers of a rejected lane.
constexpr int Recurrent = 32;
struct Rollback {
    float *state[Recurrent];
    BF *history[Recurrent];
};

// Only the draft attention state and last target activation persist between
// rounds. Draft rows after the first are speculative and will be overwritten.
struct Draft {
    Layer layer{};
    BF *embeddingNorm, *hiddenNorm, *linear, *norm;
    BF *hidden, *verified;
    int *position, *proposal, *choices;
    VerifyPlan *plan;
    float *peaks;
    Candidates *candidates;
    float *states;
    BF *histories;

    // Return the number of lanes with proposal storage.
    int load(Checkpoint &ckpt, Storage &gpu, int capacity, int batch, int depth, int slots) {
        layer = ckpt.load(-1, capacity, capacity, 0, batch);
        layer.draft = true;
        layer.records = gpu.make<Expert>(slots);
        layer.expertStride = 1;
        if (slots < Experts) layer.residentSlots = slots;
        ckpt.experts(layer, -1, slots < Experts);
        embeddingNorm = ckpt.bf("mtp_norm_e.weight", Hidden);
        hiddenNorm = ckpt.bf("mtp_norm_h.weight", Hidden);
        norm = ckpt.bf("mtp_norm.weight", Hidden);
        linear = ckpt.draftProjection();
        const int lanes = std::min(batch, slots == Experts ? MaxDecodeBatch : BatchDraft::SmallLanes);
        position = gpu.make<int>(std::min(batch, MaxDecodeBatch));
        proposal = gpu.make<int>((depth + 1) * lanes);
        choices = gpu.make<int>((depth + 1) * lanes);
        peaks = gpu.make<float>(lanes);
        plan = gpu.make<VerifyPlan>(1);
        candidates = gpu.make<Candidates>(lanes);
        hidden = gpu.make<BF>(batch * Hidden);
        verified = gpu.make<BF>(std::min(lanes, MaxUniformDraftBatch) * (depth + 1) * Hidden);
        layer.kvStride = 2 * Head;
        layer.kv = gpu.make<BF>(size_t(capacity) * batch * 2 * Head) + size_t(capacity - 1) * 2 * Head;
        return lanes;
    }
};

constexpr int StateVectors = Heads * V * K / 4, HistoryVectors = 3 * Conv / 8;
static_assert(Heads * V * K % 4 == 0 && 3 * Conv % 8 == 0);

__global__ void RestoreDraft(Rollback dst, const float *states, const BF *histories, int pitch) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int layer = blockIdx.y;
    if (i < StateVectors) {
        reinterpret_cast<float4 *>(dst.state[layer])[i] =
            reinterpret_cast<const float4 *>(states)[layer * pitch * StateVectors + i];
    } else if (i < StateVectors + HistoryVectors) {
        i -= StateVectors;
        reinterpret_cast<uint4 *>(dst.history[layer])[i] =
            reinterpret_cast<const uint4 *>(histories)[layer * pitch * HistoryVectors + i];
    }
}

__global__ void DraftInput(Work batch, Draft d, const BF *embedding, const BF *hidden,
                           int *proposal = nullptr, int tail = 0, const __grid_constant__ LaneData data = {}) {
    Work w = batch.row(blockIdx.z);
    int lane = threadIdx.x;
    int token;
    if (data.rows[0].position) {
        auto &input = data.rows[blockIdx.z];
        token = input.tokens[*input.position];
        hidden = input.hidden;
        if (proposal && !lane && !blockIdx.x) {
            // A batched first draft takes its input directly from each
            // lane. Retain that token for the packed target pass.
            proposal[blockIdx.z] = token;
            d.position[blockIdx.z] = *input.position - 1;
        }
    } else {
        token = proposal ? *proposal : batch.tokens[*batch.position - tail - gridDim.z + blockIdx.z + 1];
        hidden += blockIdx.z * Hidden;
    }
    const BF *src = blockIdx.x ? hidden :
                    token < 0 ? (*w.images) + size_t(-token - 1) * Hidden : embedding + token * Hidden;
    const BF *norm = blockIdx.x ? d.hiddenNorm : d.embeddingNorm;
    float x[4], ss = 0;
    for (int i = 0; i < 4; ++i) {
        x[i] = float(src[lane + i * 768]);
        ss += x[i] * x[i];
    }
    float inv = rsqrtf(blockSum(ss) / Hidden + Eps);
    for (int i = 0; i < 4; ++i) {
        int j = lane + i * 768;
        w.shortcut[blockIdx.x * Hidden + j] = activation8(rounded(x[i] * inv * float(norm[j])));
    }
}

__device__ inline void storeHidden(BF *dst, const BF *src) {
    for (int i = threadIdx.x; i < Hidden / 8; i += blockDim.x)
        reinterpret_cast<uint4 *>(dst)[i] = reinterpret_cast<const uint4 *>(src)[i];
}

__global__ void StoreLanes(Work w, const int *choices, const __grid_constant__ LaneData data) {
    int j = blockIdx.x;
    const auto &lane = data.rows[j];
    if (!threadIdx.x) lane.tokens[*lane.position] = choices[j];
    if (lane.hidden) storeHidden(lane.hidden, w.input + j * Hidden);
}

template<int N>
__global__ void DraftLinear(Work w, const BF *matrix) {
    int row = rowId();
    dotRows<N, 2 * Hidden>(matrix + row * 2 * Hidden, w.shortcut, 2 * Hidden, w.residual + row, Hidden);
}

template<int N>
__global__ void PairedDraft(Work w, const BF *matrix) {
    int row = 2 * rowId();
    pairedRows<N, 2 * Hidden, 2 * Hidden>(matrix, nullptr, row, Hidden, w.shortcut, w.residual + row, Hidden);
}

// On an ordinary step only the shifted KV and index key are committed.
// Keep the projection layout used by SparseCache, skipping query and router rows.
template<int N>
__global__ void DraftKeys(Work w, const BF *matrix) {
    int i = rowId();
    bool index = i >= 2 * Head;
    int row = Queries + i + (index ? 4 * Index : 0);
    dotRows<N, Hidden>(matrix + row * Hidden, index ? w.shortcut + Hidden : w.input,
                       index ? 2 * Hidden : Hidden, w.projected + row, GDP);
}

// The draft block has a single residual stream. Both routing and the
// latent projection read the shortcut before attention.
template<int Stage, bool KeysOnly = false>
__global__ void DraftNorm(Work batch, Layer l, const BF *norm) {
    Work w = batch.row(blockIdx.z);
    // DraftLinear writes one packed residual stream, unlike the target's three.
    BF *residual = batch.residual + blockIdx.z * Hidden;
    float x[4], ss = 0;
    for (int j = 0; j < 4; ++j) {
        int i = threadIdx.x + j * 768;
        float v = float(residual[i]);
        if (Stage == 1) v += float(w.update[i]);
        if (Stage == 2) v += rounded(float(w.update[i]) + float(w.extra[i]));
        x[j] = rounded(v);
        ss += x[j] * x[j];
        if (Stage == 1) residual[i] = BF(x[j]);
    }
    float inv = rsqrtf(blockSum(ss) / Hidden + Eps);
    float sum = 0.f;
    for (int j = 0; j < 4; ++j) {
        int i = threadIdx.x + j * 768;
        if (Stage == 0 && !KeysOnly) w.shortcut[i] = BF(x[j] * inv * float(l.shortcut.norm[i]));
        x[j] = rounded(x[j] * inv * float(norm[i]));
        w.input[i] = Stage == 2 ? BF(x[j]) : activation8(x[j]);
        if (Stage == 0) {
            w.shortcut[Hidden + i] = BF(x[j]);
            sum += x[j];
        }
    }
    if (Stage == 0 && !KeysOnly) {
        float mean = blockSum(sum) / Hidden;
        ss = 0.f;
        for (float &v : x) {
            v -= mean;
            ss += v * v;
        }
        float r = rsqrtf(blockSum(ss) / Hidden + 1.e-6f);
        for (int j = 0; j < 4; ++j) {
            int i = threadIdx.x + j * 768;
            w.indexQ[i] = activation8(rounded(x[j] * r * float(l.indexQNorm[i]) + float(l.indexQBias[i])));
        }
    }
}

// Each wide lane has a required target input and at most one proposal.
struct DraftCommit {
    struct Row { int position, choice; } rows[MaxDecodeBatch];
};

__global__ void PackDraftLanes(const int *proposal, const VerifyPlan *plan, const __grid_constant__ LaneData lanes) {
    int j = threadIdx.x;
    int *dst = lanes.rows[j].tokens + *lanes.rows[j].position;
    dst[0] = proposal[j];
    if (plan->size(j) == 2) dst[1] = proposal[blockDim.x + j];
}

__global__ void CommitDraftLanes(const BF *input, const int *choices, int *positions,
                                 const __grid_constant__ LaneData lanes, const __grid_constant__ DraftCommit commit) {
    int j = blockIdx.x;
    const auto &lane = lanes.rows[j];
    auto row = commit.rows[j];
    if (!threadIdx.x) {
        *lane.position = row.position;
        lane.tokens[row.position] = choices[row.choice];
        // A shifted history row uses the preceding token and writes KV
        // one position earlier still (SparseCache's batched draft path).
        positions[j] = row.position - 1;
    }
    storeHidden(lane.hidden, input + row.choice * Hidden);
}

__global__ void PackProposal(int *dst, const int *src, int stride, int count) {
    int i = threadIdx.x;
    if (i < count) dst[i] = src[i * stride];
}

__global__ void DraftPosition(int *position, int value) {
    *position = value;
}

__global__ void DraftCachePosition(int *position, const int *target, int rows) {
    *position = *target - rows;
}

} // namespace fastllm::mistral5
