#pragma once

#include "prefill.cuh"

namespace fastllm::mistral5 {

constexpr int RecurrentLayers = 32;

// Only the draft attention state and last target activation persist between
// rounds. Draft rows after the first are speculative and will be overwritten.
struct Draft {
    Layer layer{};
    BF *embeddingNorm, *hiddenNorm, *linear, *norm;
    BF *hidden;
    int *position, *proposal, *choices;
    float *peaks;
    float *states;
    BF *histories;

    void load(Checkpoint &ckpt, Storage &gpu, int capacity, int batch, int depth) {
        layer = ckpt.load(-1, capacity, capacity, 0, batch);
        layer.draft = true;
        layer.records = gpu.make<Expert>(Experts);
        layer.expertStride = 1;
        ckpt.experts(layer, -1, false);
        embeddingNorm = ckpt.bf("mtp_norm_e.weight", Hidden);
        hiddenNorm = ckpt.bf("mtp_norm_h.weight", Hidden);
        norm = ckpt.bf("mtp_norm.weight", Hidden);
        linear = ckpt.draftProjection();
        int lanes = std::min(batch, 4);
        position = gpu.make<int>(lanes);
        proposal = gpu.make<int>((depth + 1) * lanes);
        choices = gpu.make<int>((depth + 1) * lanes);
        peaks = gpu.make<float>(lanes);
        // Only a rejected prefix needs a checkpoint. Full acceptance
        // leaves the final row in the sequence's own state buffers.
        states = gpu.make<float>(size_t(RecurrentLayers) * lanes * depth * Heads * V * K);
        histories = gpu.make<BF>(size_t(RecurrentLayers) * lanes * depth * Conv * 3);
        hidden = gpu.make<BF>(batch * Hidden);
        layer.kvStride = 2 * Head;
        layer.kv = gpu.make<BF>(size_t(capacity) * batch * 2 * Head) + size_t(capacity - 1) * 2 * Head;
    }
};

struct RecurrentRows {
    float *state[RecurrentLayers];
    BF *history[RecurrentLayers];
};

// Copy the accepted checkpoint of every recurrent layer in one launch.
__global__ void RestoreDraft(RecurrentRows dst, const float *states, const BF *histories, int stride) {
    constexpr int stateWords = Heads * V * K * sizeof(float) / sizeof(uint4);
    constexpr int historyWords = Conv * 3 * sizeof(BF) / sizeof(uint4);
    static_assert(stateWords >= historyWords && stateWords % 256 == 0);
    int layer = blockIdx.y, row = layer * stride;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    reinterpret_cast<uint4 *>(dst.state[layer])[i] = reinterpret_cast<const uint4 *>(states)[row * stateWords + i];
    if (i < historyWords)
        reinterpret_cast<uint4 *>(dst.history[layer])[i] = reinterpret_cast<const uint4 *>(histories)[row * historyWords + i];
}

__global__ void DraftInput(Work batch, Draft d, const BF *embedding, const BF *hidden,
                           const int *proposal = nullptr, int tail = 0) {
    Work w = batch.row(blockIdx.z);
    int lane = threadIdx.x;
    int token = proposal ? *proposal : batch.tokens[*batch.position - tail - gridDim.z + blockIdx.z + 1];
    const BF *src = blockIdx.x ? hidden + blockIdx.z * Hidden :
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

__global__ void DraftLinear(Work w, const BF *matrix) {
    int row = rowId();
    auto value = dot<2 * Hidden>(matrix + row * 2 * Hidden, w.row(blockIdx.y).shortcut);
    if (!(threadIdx.x & 31)) w.residual[blockIdx.y * Hidden + row] = BF(value);
}

// The draft block has a single residual stream. Both routing and the
// latent projection read the shortcut before attention.
template<int Stage>
__global__ void DraftNorm(Work batch, Layer l, const BF *norm) {
    Work w = batch.row(blockIdx.z);
    float x[4], ss = 0;
    for (int j = 0; j < 4; ++j) {
        int i = threadIdx.x + j * 768;
        float v = float(Stage == 0 ? batch.residual[blockIdx.z * Hidden + i] : w.residual[i]);
        if (Stage == 1) v += float(w.update[i]);
        if (Stage == 2) v += rounded(float(w.update[i]) + float(w.extra[i]));
        x[j] = rounded(v);
        ss += x[j] * x[j];
        if (Stage == 1) w.residual[i] = BF(x[j]);
    }
    float inv = rsqrtf(blockSum(ss) / Hidden + Eps);
    float sum = 0.f;
    for (int j = 0; j < 4; ++j) {
        int i = threadIdx.x + j * 768;
        if (Stage == 0) w.shortcut[i] = BF(x[j] * inv * float(l.shortcut.norm[i]));
        x[j] = rounded(x[j] * inv * float(norm[i]));
        w.input[i] = Stage == 2 ? BF(x[j]) : activation8(x[j]);
        if (Stage == 0) {
            w.shortcut[Hidden + i] = BF(x[j]);
            sum += x[j];
        }
    }
    if (Stage == 0) {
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
