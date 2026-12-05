#pragma once
namespace fastllm_causal_conv {
__device__ __forceinline__ float ShiftDot4(float x, const float4 &old, const float4 &w, float4 &next) {
    const float4 h = make_float4(old.y, old.z, old.w, x);
    float sum = fmaf(h.x, w.x, 0.f);
    sum = fmaf(h.y, w.y, sum);
    sum = fmaf(h.z, w.z, sum);
    next = h;
    return fmaf(h.w, w.w, sum);
}

// Four-tap depthwise decode. One vector load of history and weights per
// channel; history input/output may alias. The last tap reads the new token.
template<typename T,int THREADS>
__global__ __launch_bounds__(THREADS) void Decode4(
        const T *input,const float4 *weight,const float4 *history,
        float4 *next,float *output,size_t total,int channels,bool silu) {
    const size_t item=size_t(blockIdx.x)*THREADS+threadIdx.x;
    if(item>=total)return;
    const float4 old=history[item],w=weight[item%channels];
    float value = ShiftDot4(float(input[item]), old, w, next[item]);
    if(silu)value=value/(1.f+expf(-value));
    output[item]=value;
}

// Independent request histories are passed by value so a captured launch needs
// neither a device pointer-table allocation nor a host upload on replay.
struct HistoryRows {
    static constexpr int capacity = 256;
    float *state[capacity];
};

struct HistoryRowsPtr {
    float *const *state;
};

template<typename T, bool VectorFour, bool PDL = false, class Histories = HistoryRows>
__global__ void CausalDepthwiseConv1DDecodeRowsKernel(const T *input, const float *weight, Histories histories,
                           float *output, int channels, int taps, bool silu) {
    const unsigned channel = blockIdx.x * blockDim.x + threadIdx.x;
    if (channel >= channels) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
        if constexpr (PDL) cudaTriggerProgrammaticLaunchCompletion();
#endif
        return;
    }
    const size_t item = size_t(blockIdx.y) * channels + channel;
    float *state = histories.state[blockIdx.y] + size_t(channel) * taps;
    const float *w = weight + size_t(channel) * taps;
    float4 oldH, w4;
    if constexpr (VectorFour) {
        oldH = *reinterpret_cast<const float4 *>(state);
        w4 = *reinterpret_cast<const float4 *>(w);
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
    if constexpr (PDL) {
        cudaGridDependencySynchronize();
        // Allow downstream GDN step_norm to launch and pre-load its 2.1 MB recurrent state
        // in parallel with Conv1D compute & writeback.
        cudaTriggerProgrammaticLaunchCompletion();
    }
#endif
    const float x = float(input[item]);
    float sum;
    if constexpr (VectorFour) {
        auto &history = *reinterpret_cast<float4 *>(state);
        sum = ShiftDot4(x, oldH, w4, history);
    } else {
        for (int tap = 1; tap < taps; ++tap) state[tap - 1] = state[tap];
        state[taps - 1] = x;
        sum = fastllm::cuda_conv::Dot<float, float, false>(state, w, taps);
    }
    output[item] = silu ? sum / (1.0 + expf(-sum)) : sum;
}
}
