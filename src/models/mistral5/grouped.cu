#include "grouped.cuh"
#include "storage.cuh"

namespace fastllm::mistral5 {

void checkExpertTarget(int sm) {
    // SM7x changes host-side weight packing and the dense GEMM planner.
    // A mixed binary can contain a 7.x image without those host paths.
#ifdef FASTLLM_NANO_SM7X
    constexpr int target = FASTLLM_NANO_SM7X;
    require(sm >= target && sm < 80, "Nano SM7x build does not match the selected GPU");
#else
    constexpr int target = 80;
    require(sm >= target, "Nano on SM70 or SM75 requires a single-architecture CUDA 12 build");
#endif
    cudaFuncAttributes attr{};
    check(cudaFuncGetAttributes(&attr, TensorExpert<true>));
    require(attr.binaryVersion >= target && attr.ptxVersion >= target, "incompatible Nano CUDA build");
}

#if FASTLLM_NANO_SM7X == 75
void packLatent(Work w, int rows, cudaStream_t s) {
    PackLatent<<<rows, Latent / 8, 0, s>>>(w);
}
#endif

void runWideExperts(Work w, Layer l, int jobs, cudaStream_t s) {
    if (l.pairDown) {
        WideExpert<true, true><<<dim3(ExpertDim / PairColumns, jobs), 128, 0, s>>>(w, l);
        WideExpert<false, true><<<dim3(Latent / PairColumns, jobs), 128, 0, s>>>(w, l);
    } else {
        WideExpert<true><<<dim3(ExpertDim / PairColumns, jobs), 128, 0, s>>>(w, l);
        TensorExpert<false><<<dim3(Latent / TensorColumns, jobs), 128, 0, s>>>(w, l);
    }
}

void runExperts(Work w, Layer l, int jobs, cudaStream_t s, const Expert *stage, bool keepInexact, short *packed) {
    Work up = w;
    up.corrections = packed;
    TensorExpert<true><<<dim3(ExpertDim / TensorColumns, jobs), 128, 0, s>>>(up, l, stage);
#if FASTLLM_NANO_SM7X == 75
    if (w.corrections) IndexTiny<<<jobs, 256, 0, s>>>(w, keepInexact);
#endif
    dim3 grid(Latent / (l.pairDown ? PairColumns : TensorColumns), jobs);
    if (l.pairDown) TensorExpert<false, true><<<grid, 128, 0, s>>>(w, l, stage);
    else TensorExpert<false><<<grid, 128, 0, s>>>(w, l, stage);
}

} // namespace fastllm::mistral5
