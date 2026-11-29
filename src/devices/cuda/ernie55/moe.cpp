#include "backend.h"
#include "kernels.h"
#include "utils/utils.h"
#include "devices/cuda/fastllm-cuda-graph-workspace.h"

namespace fastllm::ernie55 {
CudaLayerBackend::~CudaLayerBackend() {
    if (!prefillComm) return;
    const int previous = FastllmCudaGetDevice();
    FastllmCudaSetDevice(device);
    if (routedReady) FastllmCudaEventDestroy(routedReady);
    if (routedReduced) FastllmCudaEventDestroy(routedReduced);
    FastllmCudaStreamDestroy(prefillComm);
    FastllmCudaSetDevice(previous);
}

void CudaLayerBackend::FeedForward(Data &x, int layer, FeedForwardKind kind, Data &out, bool verifying) {
    const int rows = x.Count(0) / 4096;
    x.Reshape({rows, 4096});
    const std::string p = "model.layers." + std::to_string(layer) + ".";
    Data gate, up, act;
    auto mlp = [&](const std::string &prefix, bool shared, Data &y) {
        Project(x, prefix + (shared ? "w1.weight" : "gate_proj.weight"), gate);
        Project(x, prefix + (shared ? "w3.weight" : "up_proj.weight"), up);
        KimiK3SiTUAndMul(gate, up, 4.f, 25.f, act);
        Project(act, prefix + (shared ? "w2.weight" : "down_proj.weight"), y);
    };
    if (kind == FeedForwardKind::Dense) {
        mlp(p + "mlp.", false, out);
        Reduce(out);
        return;
    }
    const auto moe = p + "block_sparse_moe.";
    Data a, b, ids, score, latent, mid, routed, norm, shared;
    const bool overlap = rows >= 512 && ReplicateSharedExperts() && !FastllmCudaGetNcclForceSync();
    auto sharedMlp = [&] { mlp(moe + "shared_experts.", true, shared); };
    auto fork = rows == 1 ? CaptureTail() : nullptr;
    // The shared FP8 MLP and routed latent linears use the same CUTLASS scratch.
    // Fork only after fc1 and rejoin before fc2. Marlin owns separate scratch.
    const bool batchGraph = ParallelDecodeBranches(rows) && ReplicateSharedExperts() &&
                            (FastllmCudaGraphIsCapturingFast() || FastllmCudaGraphPreparationActive());
    if (!overlap && !batchGraph) sharedMlp();
    auto sharedTail = fork ? CaptureTail() : nullptr;
    if (sharedTail)
        SetCaptureTail(fork, false);
    ProjectPair(x, W(moe + "gate.weight"), W(moe + "gate.weight_1"), a, b);
    Route(a, b, W(moe + "e_score_correction_bias"), W(moe + "gate.routed_scaling_factor_param"), ids, score);
    Project(x, moe + "fc1_latent_proj.weight", latent);
    const int region = batchGraph ? FastllmCudaGraphBeginIndependentRegion() : 0;
    if (batchGraph) {
        sharedMlp();
        if (region) {
            FastllmCudaGraphMarkParallelFirstDone(region);
            FastllmCudaGraphMarkParallelSecondBegin(region);
        }
    }
    bool reduced = false;
#ifdef FASTLLM_ENABLE_DSV4_MOE_DEEPGEMM_SM120
    if (groupedMoe) {
        routed.dataDevice = latent.dataDevice;
        routed.dataDeviceIds = latent.dataDeviceIds;
        routed.dataType = BFLOAT16;
        routed.UpdateUnitSize();
        routed.Resize(latent.dims);
        routed.Allocate(false);
        FastllmRunMxfp4GroupedTp(*groupedMoe, layer, latent.cudaData, static_cast<const int32_t *>(ids.cudaData),
                                 static_cast<const float *>(score.cudaData), routed.cudaData, rows, 4.f, 25.f);
    } else
#endif
    {
        const Mxfp4MarlinSiTU situ{4.f, 25.f};
        AssertInFastLLM(
            RunMxfp4MarlinTP(*marlin, layer, latent, ids, score, mid, routed, &reduced, nullptr, false, &situ, verifying),
            "ERNIE MXFP4 routed projections failed");
    }
    if (overlap && !reduced) {
        if (!prefillComm) {
            prefillComm = FastllmCudaStreamCreate(true);
            routedReady = FastllmCudaEventCreate();
            routedReduced = FastllmCudaEventCreate();
        }
        FastllmCudaEventRecordCurrentThread(routedReady);
        FastllmCudaStreamWaitEvent(prefillComm, routedReady);
        FastllmNcclAllReduceInPlaceOnStream(routed.cudaData, routed.Count(0), routed.dataType, device, prefillComm);
        FastllmCudaEventRecord(routedReduced, prefillComm);
        // Rejoin before latent_norm or before returning routed to the allocator on an exception.
        struct Join {
            void *event;
            ~Join() { FastllmCudaCurrentThreadStreamWaitEvent(event); }
        } join{routedReduced};
        sharedMlp();
    } else if (overlap) {
        sharedMlp();
    } else if (!reduced) {
        Reduce(routed);
    }
    if (region) FastllmCudaGraphMarkParallelJoin(region);
    ToDataType(routed, BFLOAT16);
    RMSNorm(routed, W(moe + "latent_norm.weight"), 1e-6f, norm);
    Project(norm, moe + "fc2_latent_proj.weight", out);
    if (sharedTail)
        SetCaptureTail(sharedTail, true);
    if (!ReplicateSharedExperts()) Reduce(shared);
    AddTo(out, shared);
}
} // namespace fastllm::ernie55
