// Expert execution plans are separate from the model-wide forward policy.
#include "qwen4_exp_execution.h"
#include "qwen4_exp_tp.h"
#include "utils.h"
#include "executor.h"
#ifdef USE_CUDA
#include "devices/cuda/qwen4-fusion-backend.h"
#endif

#ifdef USE_CUDA
bool FastllmCudaFp32HalfMatMulFloat32(const void *input, const void *weight, void *output, int n, int m, int k);
#endif
namespace fastllm {
    void Qwen4ExpModel::PrepareMoEExecutionPlans() {
        auto prepare = [&](int layer, const std::string &prefix, std::vector<Data *> &weights,
                           std::vector<Data *> &bias) {
            auto device =
                SelectSpecialWeightDevice(prefix + "experts.0.gateup_proj.weight", layer);
            if (device.empty()) device = ((Executor *)GetExecutor())->GetFirstDeviceType();
            const bool gpu = ExecutionDeviceIsGpu(device);
            return MoEExecutionPlan{gpu ? ExecutionMode::Gpu : ExecutionMode::Hybrid, layer, prefix,
                                    &weights, &bias};
        };
        targetMoePlans.clear();
        targetMoePlans.reserve(block_cnt);
        for (int layer = 0; layer < block_cnt; ++layer) {
            targetMoePlans.push_back(
                prepare(layer, languagePrefix + "layers." + std::to_string(layer) + ".mlp.",
                        weights[layer], biass[layer]));
        }
        draftMoePlan = prepare(block_cnt - 1, "mtp.layers.0.mlp.", mtpMoeWeights, mtpMoeBiass);
    }

    bool Qwen4ExpModel::UsesGpuMoE(const MoEExecutionPlan &plan) {
        return plan.backend == ExecutionMode::Gpu ||
               (plan.weights != draftMoePlan.weights && Qwen4ResidentExperts::Get(this));
    }

    void Qwen4ExpModel::RunMoE(int layer, const Data &input, Data &output, bool reduceOutput,
                               PrefillStageContext *prefill, MoEPrepared *prepared,
                               const std::function<void()> &sharedGraph, HybridMoeBatch *batchWorkspace,
                               const Data *precomputedHalfInput) {
        if (attentionDpRank >= 0) {
            RunDpExperts(layer, &input, output);
            return;
        }
        RunMoE(targetMoePlans[layer], input, output, reduceOutput, prefill, prepared, sharedGraph, batchWorkspace, precomputedHalfInput);
    }

    void Qwen4ExpModel::RunMoE(const MoEExecutionPlan &plan, const Data &input, Data &output,
                               bool reduceOutput, PrefillStageContext *prefill,
                               MoEPrepared *prepared, const std::function<void()> &sharedGraph, HybridMoeBatch *batchWorkspace,
                               const Data *precomputedHalfInput) {
        if (UsesGpuMoE(plan)) {
            RunGpuMoE(plan, input, output, reduceOutput, prefill, prepared, sharedGraph, precomputedHalfInput);
        } else {
            RunHybridMoE(plan, input, output, reduceOutput, prefill, prepared, sharedGraph, batchWorkspace);
        }
    }
    void Qwen4ExpModel::SelectMoEExperts(Data &routerLogits, Data &expertIndex, Data &expertScore) {
        bool selected = false;
#ifdef USE_CUDA
        if (qwen4::TrySelectExperts(routerLogits, num_experts_per_tok, norm_topk_prob,
                                    routed_scaling_factor, expertIndex, expertScore)) selected = true;
#endif
        if (!selected) {
            Softmax(routerLogits, routerLogits, -1);
            SelectExpert(routerLogits, expertIndex, expertScore, this->num_experts_per_tok,
                         this->norm_topk_prob, this->routed_scaling_factor, nullptr);
        }
#ifdef USE_CUDA
        if (hybridEpWorld > 1 && !Qwen4ResidentExperts::Get(this) && expertIndex.dataDevice == DataDevice::CUDA && expertIndex.cudaData) {
            FastllmCudaFilterExpertParallelRoutes(
                reinterpret_cast<int32_t *>(expertIndex.cudaData),
                (int)expertIndex.Count(0), hybridEpRank, hybridEpWorld);
        }
#endif
    }
    void Qwen4ExpModel::RunSharedExpert(const std::string &mlp, Data &flattened, Data &sharedGateUp,
                                        Data &sharedHidden, Data &sharedGate, Data &sharedResult,
                                        bool deferGate) {
#ifdef USE_CUDA
        if (!deferGate && FastllmCudaQwen4SharedExpert(flattened,
                                         this->weight[mlp + "shared_expert.gateup_proj.weight"],
                                         this->weight[mlp + "shared_expert.down_proj.weight"],
                                         this->weight[mlp + "shared_expert_gate.weight"],
                                         sharedGateUp, sharedHidden, sharedGate, sharedResult)) {
            return;
        }
#endif
        Linear(flattened, this->weight[mlp + "shared_expert.gateup_proj.weight"], Data(),
               sharedGateUp);
        Swiglu(sharedGateUp, sharedHidden);
        Linear(sharedHidden, this->weight[mlp + "shared_expert.down_proj.weight"], Data(),
               sharedResult);
        bool gatedFast = false;
#ifdef USE_CUDA
        auto &gateW = this->weight[mlp + "shared_expert_gate.weight"];
        if (flattened.dataDevice == CUDA && gateW.dataDevice == CUDA &&
            flattened.dataType == FLOAT32 && gateW.dataType == FLOAT16 &&
            flattened.dims.size() == 2 && gateW.dims.size() == 2 && gateW.dims[0] == 1 &&
            flattened.dims[1] == gateW.dims[1] && flattened.dims[0] >= 1 && flattened.dims[0] <= 256 &&
            flattened.dataDeviceIds.size() == 1 && flattened.dataDeviceIds == gateW.dataDeviceIds &&
            flattened.dataDeviceIds.front() == FastllmCudaGetDevice()) {
            sharedGate.dataType = FLOAT32;
            sharedGate.dataDevice = CUDA;
            sharedGate.dataDeviceIds = flattened.dataDeviceIds;
            sharedGate.Resize({flattened.dims[0], 1});
            sharedGate.Allocate(false);
            gatedFast = FastllmCudaFp32HalfMatMulFloat32(
                flattened.cudaData, gateW.cudaData, sharedGate.cudaData,
                flattened.dims[0], flattened.dims[1], 1);
        }
#endif
        if (!gatedFast) {
            Linear(flattened, this->weight[mlp + "shared_expert_gate.weight"], Data(), sharedGate);
        }
        if (!deferGate) SigmoidMulTo(sharedResult, sharedGate);
    }
    void Qwen4ExpModel::PrepareMoERouting(int layer, const Data &input, MoEPrepared &prepared) {
        const std::string mlp = languagePrefix + "layers." + std::to_string(layer) + ".mlp.";
        Data flattened;
        flattened.FakeFrom(input, 0);
        flattened.Resize(input.dims);
        flattened.Reshape({input.dims[0] * input.dims[1], input.dims.back()});
        const bool hostMoe = threadTpRank >= 0 && threadTpOwner->hybrid.hostMoeLayers[layer];
        if (!hostMoe || threadTpRank == 0 || hybridEpWorld > 1) {
            Data routerLogits;
            Linear(flattened, this->weight[mlp + "gate.weight"], Data(), routerLogits);
            ToDataType(routerLogits, DataType::FLOAT32);
            SelectMoEExperts(routerLogits, prepared.index, prepared.score);
        }
    }
} // namespace fastllm
