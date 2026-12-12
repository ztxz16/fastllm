// Shared CUDA graph storage, capture/replay, attention math and state publication.
#include "qwen4_exp_tp.h"
#include "qwen4_exp_qsa.h"
#include "executor.h"
#include <cmath>
#include <cstdio>
#include <cstring>
#include "qwen4_exp_graph.h"
#include "qwen4_exp_execution.h"
#include "models/qwen4_paged_cache.h"
#include "utils.h"
#ifdef USE_CUDA
#include "devices/cuda/qwen4-fusion-backend.h"
#include "devices/cuda/qwen4-decode-fusion.h"
#include "fastllm-cuda.cuh"
#include "devices/cuda/fastllm-cuda-graph-workspace.h"
#include "fastllm-cuda-mtp.cuh"
#endif
#if !defined(USE_ROCM)
extern bool FastllmCudaHasDualFp16Cache(int dev);
#endif

namespace fastllm {
#ifdef USE_CUDA
    void FastllmCudaMergeMOEClearGraphUnsafeFallbackFlag();
    bool FastllmCudaMergeMOEUsedGraphUnsafeFallback();
#endif
#ifdef USE_CUDA
    static void Qwen4GraphRMSNormRope(Data &input, Data &weight,
            const Data &positions, float eps, int rotateDim, float theta) {
        weight.ToDevice(DataDevice::CUDA, input.dataDeviceIds);
        if (!FastllmCudaRMSNormRope(input, weight, positions,
                eps, rotateDim, theta, 1.0f, true)) {
            RMSNorm(input, weight, eps, input);
            RopeEncoding(input, positions, rotateDim, theta, 1.0f, true);
        }
    }
#endif
    void Qwen4ExpModel::DecodeCudaGraphState::DestroyGraphs() {
#ifdef USE_CUDA
        const int previousDevice = FastllmCudaGetDevice();
        if (device >= 0) {
            FastllmCudaSetDevice(device);
        }
        hybridFullGraphs.clear();
#ifndef USE_ROCM
        hostExperts.reset();
#endif
        for (auto &item : segments) {
            Segment &segment = item.second;
            if (segment.exec != nullptr) {
                FastllmCudaGraphExecDestroy(segment.exec);
                segment.exec = nullptr;
            }
            if (segment.graph != nullptr) {
                FastllmCudaGraphDestroy(segment.graph);
                segment.graph = nullptr;
            }
            if (!segment.reservedPointers.empty()) {
                FastllmCudaGraphMemoryPoolRelease(segment.reservedPointers);
                segment.reservedPointers.clear();
            }
            segment.captured = false;
        }
        // Release per-segment CUDA storage on the graph's device, after all
        // parent graphs and the child executables that reference it are gone.
        segments.clear();
        if (previousDevice >= 0) {
            FastllmCudaSetDevice(previousDevice);
        }
#else
        segments.clear();
#endif
    }

    void Qwen4ExpModel::DecodeCudaGraphState::Reset(int newDevice) {
        DestroyGraphs();
#ifdef USE_CUDA
        const int previousDevice = FastllmCudaGetDevice();
        if (device >= 0) {
            FastllmCudaSetDevice(device);
        }
#endif
        pleEmbedding.FreeSpace();
        hiddenStates[0].FreeSpace();
        hiddenStates[1].FreeSpace();
        hybridBoundaries.clear();
        hybridDenseMode = false;
        attentionInput.FreeSpace();
        attentionInjection.FreeSpace();
        attentionOutput.FreeSpace();
        positionIds.FreeSpace();
        decodeMeta.FreeSpace();
        for (auto &item : denseIndices) {
            item.second.FreeSpace();
        }
        denseIndices.clear();
        logits.FreeSpace();
        for (auto &item : qsaScoreWorkspaces) {
            item.second.FreeSpace();
        }
        for (auto &item : qsaSelectedWorkspaces) {
            item.second.FreeSpace();
        }
        for (auto &item : qsaTailKeySnapshots) {
            item.second.FreeSpace();
        }
        for (auto &item : qsaTailPositionSnapshots) {
            item.second.FreeSpace();
        }
#ifdef USE_CUDA
        if (previousDevice >= 0) {
            FastllmCudaSetDevice(previousDevice);
        }
#endif
        linearCachePointers.clear();
        fullCacheSignature.clear();
        qsaScoreWorkspaces.clear();
        qsaSelectedWorkspaces.clear();
        qsaTailKeySnapshots.clear();
        qsaTailPositionSnapshots.clear();
        wholeGraphMode = false;
        graphStartLayer = -1;
        startBeforeAttention = false;
        device = newDevice;
    }

    Qwen4ExpModel::DecodeCudaGraphState::~DecodeCudaGraphState() {
        DestroyGraphs();
#ifdef USE_CUDA
        if (pinnedDecodeMeta != nullptr) {
            FastllmCudaHostFree(pinnedDecodeMeta);
            pinnedDecodeMeta = nullptr;
        }
#endif
    }


#ifdef USE_CUDA
    bool Qwen4ExpModel::RunFullAttentionBatchGraph(int layer, const std::string &attention,
            const Data &input, const std::vector<FullAttentionGraphRequest> &requests,
            FullAttentionProjections projections, Data &unprojected, bool projectionsReady, Data *pagedBatchMeta,
            const void *indirectQsaPack, int indirectQsaMaxCap) {
        if (requests.empty() || (kvMemConfig.enabled && executionMode != ExecutionMode::Gpu) || threadTpState ||
            !qwen4::CanBatchQsa(input, dataType, indexerKvHeads, head_dim))
            return false;
        std::vector<FastllmCudaQwen4QSARequest> batch;
        for (const auto &r : requests) {
            if (!r.state || !r.graph || !r.key || !r.value ||
                (r.key->dataType != FLOAT16 && r.key->dataType != BFLOAT16 && r.key->dataType != FP8_E4M3 && r.key->dataType != FP4_E2M1) || r.value->dataType != r.key->dataType) return false;
            auto &state = *r.state;
            auto &graph = *r.graph;
            auto tail = state.indexerTailKeyTensors.find(layer);
            auto positions = state.indexerTailPositionTensors.find(layer);
            auto blocks = state.indexerBlockKeyTensors.find(layer);
            auto scores = graph.qsaScoreWorkspaces.find(layer);
            auto selected = graph.qsaSelectedWorkspaces.find(layer);
            if (tail == state.indexerTailKeyTensors.end() || !tail->second ||
                positions == state.indexerTailPositionTensors.end() || !positions->second ||
                blocks == state.indexerBlockKeyTensors.end() || !blocks->second ||
                scores == graph.qsaScoreWorkspaces.end() || selected == graph.qsaSelectedWorkspaces.end())
                return false;
            Data *capture = nullptr;
            if (r.capture) {
                auto found = r.capture->qsaRawKeys.find(layer);
                if (found == r.capture->qsaRawKeys.end()) return false;
                capture = &found->second;
            }
            batch.push_back({r.key,r.value,tail->second.get(),positions->second.get(),blocks->second.get(),
                &graph.positionIds,&graph.decodeMeta,&scores->second,&selected->second,capture,r.rows});
        }
        const std::string indexer = attention + "indexer.";
        Data typed, projected;
        Qwen4AttentionInput(input, typed, dataType);
        auto &qn = weight[attention + "q_norm.weight"];
        auto &kn = weight[attention + "k_norm.weight"];
        auto &iqn = weight[indexer + "q_layernorm.weight"];
        auto &ikn = weight[indexer + "k_layernorm.weight"];
        for (Data *norm : {&qn,&kn,&iqn,&ikn}) norm->ToDevice(CUDA, input.dataDeviceIds);
        if (pagedBatchMeta && batch.size() > 1 && std::all_of(batch.begin(), batch.end(), [](const auto &r) {
                return r.meta->Count(0) == FastllmQwen4PagedDecodeMeta::words;
            })) {
            if (!Qwen4PrepareDecodeGraphWorkspace(*pagedBatchMeta, INT32, {int(batch.size()), FastllmQwen4PagedDecodeMeta::batchStride},
                    FastllmCudaGetDevice())) return false;
        } else pagedBatchMeta = nullptr;
        const int layerQHeads = (layer == block_cnt && qsaLayerSplitTp4)
            ? (num_attention_heads / 2) : num_attention_heads;
        auto runProjected = [&] {
            if (indirectQsaPack) {
                return qwen4::RunQsaBatchGraphIndirect(batch, *projections.queryGate, *projections.key,
                    *projections.value, projected, qn, kn, iqn, ikn, unprojected,
                    layerQHeads, num_key_value_heads, head_dim, indexerHeads, indexerHeadDim,
                    indexerCompressRatio, indexerBudget, rotary_dim, rope_base, rms_norm_eps, pagedBatchMeta,
                    indirectQsaPack, indirectQsaMaxCap);
            }
            return FastllmCudaQwen4QSABatchGraph(batch, *projections.queryGate, *projections.key,
                *projections.value, projected, qn, kn, iqn, ikn, unprojected,
                layerQHeads, num_key_value_heads, head_dim, indexerHeads, indexerHeadDim,
                indexerCompressRatio, indexerBudget, rotary_dim, rope_base, rms_norm_eps, pagedBatchMeta);
        };
        bool fusedQsa4 = false;
#if !defined(USE_ROCM)
        static const bool enableQsaFuse4 = []() {
            const char *e = std::getenv("FASTLLM_SM75_QSA_FUSE4_PREP");
            return !(e && e[0] == '0');
        }();
        if (enableQsaFuse4 && !projectionsReady && FastllmCudaRuntimeArch() == 75 &&
            typed.dataDevice == DataDevice::CUDA && typed.dataType == DataType::FLOAT16 &&
            typed.cudaData != nullptr && !typed.multiDeviceData &&
            typed.dims.size() >= 2) {
            const int qsaRows = int(typed.Count(0) / typed.dims.back());
            const int dev = typed.dataDeviceIds.empty() ? FastllmCudaGetDevice() : typed.dataDeviceIds[0];
            const int maxFusedQsaRows = FastllmCudaHasDualFp16Cache(dev) ? 64 : 8;
            if (qsaRows >= 1 && qsaRows <= maxFusedQsaRows) {
                Data &qW = weight[attention + "q_proj.weight"];
                Data &kW = weight[attention + "k_proj.weight"];
                Data &vW = weight[attention + "v_proj.weight"];
                Data &iW = weight[indexer + "index_qk_proj.weight"];
                const Data *ws[4] = {&qW, &kW, &vW, &iW};
                Data *os[4] = {projections.queryGate, projections.key, projections.value, &projected};
                bool okPrep = true;
                for (int wi = 0; wi < 4; ++wi) {
                    if (ws[wi]->dataDevice != DataDevice::CUDA || ws[wi]->cudaData == nullptr ||
                        ws[wi]->dims.size() != 2 || ws[wi]->dims[1] != typed.dims.back() ||
                        (ws[wi]->dataType != DataType::FLOAT16 && ws[wi]->dataType != DataType::FP8_E4M3_BLOCK_128)) {
                        okPrep = false; break;
                    }
                    auto od = typed.dims; od.back() = ws[wi]->dims[0];
                    if (!qwen4::PrepareOutput(*os[wi], DataType::FLOAT16, od, dev)) {
                        okPrep = false; break;
                    }
                }
                if (okPrep) {
                    fusedQsa4 = FastllmCudaHalfMultiLinear(typed, ws, os, 4);
                }
            }
        }
        if (!fusedQsa4 && !projectionsReady && (indirectQsaPack || Qwen4GetKvMem(*batch.front().key))) {
            const Data *qsaWeights[4] = {
                &weight[attention + "q_proj.weight"],
                &weight[attention + "k_proj.weight"],
                &weight[attention + "v_proj.weight"],
                &weight[indexer + "index_qk_proj.weight"]
            };
            Data *qsaOutputs[4] = {
                projections.queryGate, projections.key, projections.value, &projected
            };
            if (qwen4::TryFusedDecodeProjections(typed, qsaWeights, qsaOutputs, 4)) {
                return runProjected();
            }
        }
#endif
        if (!fusedQsa4 && indirectQsaPack && !projectionsReady) {
            return qwen4::RunQsaBatchGraphIndirect(batch, *projections.queryGate, *projections.key,
                *projections.value, projected, qn, kn, iqn, ikn, unprojected,
                layerQHeads, num_key_value_heads, head_dim, indexerHeads, indexerHeadDim,
                indexerCompressRatio, indexerBudget, rotary_dim, rope_base, rms_norm_eps, pagedBatchMeta,
                indirectQsaPack, indirectQsaMaxCap,
                [&]() { Linear(typed, weight[indexer + "index_qk_proj.weight"], Data(), projected); },
                [&]() { ProjectFullAttention(attention, typed, projections); });
        }
        if (!fusedQsa4) {
            // The two projections read the same packed input and have disjoint outputs.
            // Their scratch lifetimes are recorded by the common graph scheduler.
            const int projectionRegion = projectionsReady ? 0 : FastllmCudaGraphBeginIndependentRegion();
            Linear(typed, weight[indexer + "index_qk_proj.weight"], Data(), projected);
            if (projectionRegion) {
                FastllmCudaGraphMarkParallelFirstDone(projectionRegion);
                FastllmCudaGraphMarkParallelSecondBegin(projectionRegion);
            }
            if (!projectionsReady) ProjectFullAttention(attention, typed, projections);
            if (projectionRegion) FastllmCudaGraphMarkParallelJoin(projectionRegion);
        }
        return runProjected();
    }

    bool Qwen4ExpModel::RunFullAttentionGraph(
            int layer, const std::string &attention, const Data &input,
            Data &pastKey, Data &pastValue, RequestState &requestState,
            DecodeCudaGraphState *graphState, int device, int wholeGraphSparseWidth,
            bool wholeDenseGraph, bool mtpTargetGraph,
            TargetVerificationCapture *verificationCapture, Data &output,
            const FullAttentionProjections *projections, Data *outputProjectionInput) {
        if (!IsActiveFullAttentionLayer(layer)) {
            if (!outputProjectionInput) {
                AssertInFastLLM(qwen4::PrepareOutput(output, dataType, {1, input.dims[1], embed_dim}, device),
                    "Qwen4 QSA Layer-Split graph zero stub allocation failed.");
                FastllmCudaMemset0(output.cudaData, output.GetBytes());
                if (threadTpOwner && !FastllmCudaGraphIsCapturingFast()) threadTpOwner->AttnBarrier();
                ThreadTpAllReduce(output);
            }
            return true;
        }
        // The same operator handles one request, concurrent target verification
        // and the draft. Unsupported storage/geometry keeps the original path.
        const bool pairSplitKv = Qwen4IsPagedKV(pastKey) && pastKey.pagedKVCacheData &&
            pastKey.pagedKVCacheData->kvShardHalf >= 0;
        if (pairSplitKv || (!wholeDenseGraph && threadTpRank < 0)) {
            Data q, k, v, localContext;
            Data &context = outputProjectionInput ? *outputProjectionInput : localContext;
            FullAttentionProjections prepared{&q,&k,&v};
            if (RunFullAttentionBatchGraph(layer, attention, input,
                    {{&pastKey,&pastValue,&requestState,graphState,verificationCapture,input.dims[1]}},
                    projections ? *projections : prepared, context, projections != nullptr)) {
                if (!outputProjectionInput) {
                    Linear(context, weight[attention + "o_proj.weight"], Data(), output);
                    if (qsaLayerSplitTp4 && threadTpOwner && !FastllmCudaGraphIsCapturingFast()) threadTpOwner->AttnBarrier();
                    ThreadTpAllReduce(output);
                }
                return true;
            }
            AssertInFastLLM(!pairSplitKv, "Qwen4 Pair-Split-KV graph attention failed.");
        }
        const std::string indexer = attention + "indexer.";
        constexpr int batch = 1;
        const int sequence = input.dims[1];
        const int ratio = this->indexerCompressRatio;
        const int32_t *decodeMeta =
            reinterpret_cast<const int32_t *>(graphState->decodeMeta.cudaData);
        const int32_t *validRows = graphState->decodeMeta.Count(0) > 1 ? decodeMeta + 1 : nullptr;

        auto tailKeysIt = requestState.indexerTailKeyTensors.find(layer);
        auto tailPositionsIt = requestState.indexerTailPositionTensors.find(layer);
        auto blockCacheIt = requestState.indexerBlockKeyTensors.find(layer);
        auto scoreWorkspaceIt = graphState->qsaScoreWorkspaces.find(layer);
        auto selectedWorkspaceIt = graphState->qsaSelectedWorkspaces.find(layer);
        if (decodeMeta == nullptr || tailKeysIt == requestState.indexerTailKeyTensors.end() ||
            tailPositionsIt == requestState.indexerTailPositionTensors.end() ||
            blockCacheIt == requestState.indexerBlockKeyTensors.end() ||
            scoreWorkspaceIt == graphState->qsaScoreWorkspaces.end() ||
            selectedWorkspaceIt == graphState->qsaSelectedWorkspaces.end() ||
            tailKeysIt->second == nullptr || tailPositionsIt->second == nullptr ||
            blockCacheIt->second == nullptr) {
            return false;
        }
        Data &tailKeys = *tailKeysIt->second;
        Data &tailPositions = *tailPositionsIt->second;
        Data &blockCache = *blockCacheIt->second;
        Data &scoreWorkspace = scoreWorkspaceIt->second;
        Data &selectedWorkspace = selectedWorkspaceIt->second;

        Data typedInput, projected, indexQuery, currentRawKeys;
        ToDataType(input, typedInput, this->dataType);
        // Index selection and Q/K/V preparation read the same input but own
        // disjoint state. This applies to ordinary decode, verifier and draft;
        // capture-scoped ids also distinguish repeated layers across requests.
        const int qsaParallelRegion = threadTpRank < 0 && !threadTpState
            ? FastllmCudaGraphBeginIndependentRegion() : 0;
        const bool parallelQsa = qsaParallelRegion != 0;
        Linear(typedInput, this->weight[indexer + "index_qk_proj.weight"], Data(), projected);
        const int queryColumns = this->indexerHeads * this->indexerHeadDim;
        Split(projected, -1, 0, queryColumns, indexQuery);
        Split(projected, -1, queryColumns,
              queryColumns + this->indexerKvHeads * this->indexerHeadDim, currentRawKeys);
        indexQuery.Reshape({batch, sequence, this->indexerHeads, this->indexerHeadDim});
        currentRawKeys.Reshape({batch, sequence, this->indexerHeadDim});
        Qwen4GraphRMSNormRope(indexQuery, this->weight[indexer + "q_layernorm.weight"],
            graphState->positionIds, this->rms_norm_eps, this->rotary_dim, this->rope_base);

        Data currentKeysFloat;
        ToDataType(currentRawKeys, currentKeysFloat, DataType::FLOAT32);
        currentKeysFloat.Reshape({sequence, this->indexerHeadDim});
        if (verificationCapture != nullptr) {
            Data &rawKeyCapture = verificationCapture->qsaRawKeys[layer];
            if (rawKeyCapture.dataDevice != DataDevice::CUDA ||
                rawKeyCapture.cudaData == nullptr ||
                rawKeyCapture.dataType != DataType::FLOAT32 ||
                rawKeyCapture.dims != currentKeysFloat.dims ||
                !FastllmCudaCopyFromDeviceToDeviceAsyncCurrentThread(
                    rawKeyCapture.cudaData, currentKeysFloat.cudaData,
                    currentKeysFloat.GetBytes())) {
                return false;
            }
        }

        Data tailKeysFixed, tailPositionsFixed;
        Qwen4BorrowCudaStorage(tailKeysFixed, tailKeys);
        Qwen4BorrowCudaStorage(tailPositionsFixed, tailPositions);
        tailKeysFixed.Resize({ratio, this->indexerHeadDim});
        tailPositionsFixed.Resize({ratio});

        // Append each graph row in causal order. The graph topology is
        // fixed; the device-side base length selects the tail slot and
        // conditionally commits completed groups. Keep all per-row views
        // and work tensors alive until the QSA/attention join below.
        const bool fusedCompress = qwen4::CanCompressQsa(sequence, ratio, indexerHeadDim, rotary_dim);
        if (fusedCompress) {
            // Short draft warmup may not have completed its first QSA group;
            // eager attention has therefore never uploaded this norm yet.
            this->weight[indexer + "k_layernorm.weight"].ToDevice(CUDA, std::vector<int>{device});
            const bool compressed = FastllmCudaQwen4QSAAppendCompress4RaggedGraph(
                currentKeysFloat, graphState->positionIds,
                this->weight[indexer + "k_layernorm.weight"], this->rope_base, decodeMeta,
                tailKeys, tailPositions, blockCache, this->rms_norm_eps, validRows);
            if (!compressed) {
                return false;
            }
        } else {
            std::vector<Data> tokenKeys(sequence);
            std::vector<Data> tokenPositions(sequence);
            std::vector<Data> pooledKeys(sequence);
            std::vector<Data> averagedKeys(sequence);
            std::vector<Data> normalizedKeys(sequence);
            std::vector<Data> firstPositions(sequence);
            std::vector<Data> memberKeys(sequence * std::max(0, ratio - 1));
            for (int token = 0; token < sequence; token++) {
                Data &tokenKey = tokenKeys[token];
                Data &tokenPosition = tokenPositions[token];
                Split(currentKeysFloat, 0, token, token + 1, tokenKey);
                Split(graphState->positionIds, 1, token, token + 1, tokenPosition);
                tokenKey.Reshape({1, this->indexerHeadDim});
                tokenPosition.Reshape({1});
                if (!FastllmCudaQwen4QSAAppendRaggedGraph(tokenKey, tokenPosition, decodeMeta, token,
                                                    ratio, tailKeys, tailPositions, validRows)) {
                    return false;
                }
                // Preserve the established float32 pooling/RMSNorm/RoPE
                // arithmetic.
                Data &pooled = pooledKeys[token];
                Split(tailKeysFixed, 0, 0, 1, pooled);
                pooled.Reshape({1, this->indexerHeadDim});
                for (int member = 1; member < ratio; member++) {
                    Data &memberKey = memberKeys[token * (ratio - 1) + member - 1];
                    Split(tailKeysFixed, 0, member, member + 1, memberKey);
                    memberKey.Reshape({1, this->indexerHeadDim});
                    AddTo(pooled, memberKey);
                }
                Data &averaged = averagedKeys[token];
                Data &normalized = normalizedKeys[token];
                Mul(pooled, 1.0f / (float)ratio, averaged);
                RMSNorm(averaged, this->weight[indexer + "k_layernorm.weight"],
                        this->rms_norm_eps, normalized);
                Data &firstPosition = firstPositions[token];
                Split(tailPositionsFixed, 0, 0, 1, firstPosition);
                firstPosition.Reshape({1, 1});
                normalized.Reshape({1, 1, 1, this->indexerHeadDim});
                RopeEncoding(normalized, firstPosition, this->rotary_dim, this->rope_base, 1.0f,
                             true);
                normalized.Reshape({1, this->indexerHeadDim});
                if (!FastllmCudaQwen4QSACommitRaggedGraph(normalized, decodeMeta, token, ratio,
                                                    blockCache, validRows)) {
                    return false;
                }
            }
        }

        Data qsaIndices(DataType::INT32, {sequence, wholeGraphSparseWidth});
        if (wholeDenseGraph) {
            // The graph uses fixed-capacity storage and masks positions
            // beyond the device-side logical length. Preserve dense key
            // order; padding must never become a visible zero key.
            Qwen4BorrowCudaStorage(qsaIndices,
                                   graphState->denseIndices.at(wholeGraphSparseWidth));
        } else {
            qsaIndices.ToDevice(DataDevice::CUDA, std::vector<int>({device}));
            qsaIndices.Allocate(false);
        }
        if (!wholeDenseGraph &&
            !FastllmCudaQwen4QSASelectGraph(indexQuery, blockCache, decodeMeta, scoreWorkspace,
                                            selectedWorkspace, qsaIndices, this->indexerHeads,
                                            this->indexerHeadDim, this->indexerBudget, ratio)) {
            return false;
        }
        if (parallelQsa) {
            FastllmCudaGraphMarkParallelFirstDone(qsaParallelRegion);
            FastllmCudaGraphMarkParallelSecondBegin(qsaParallelRegion);
        }

        Data qGate, query, key, value, gate;
        if (projections) {
            qGate.CopyFrom(*projections->queryGate); key.CopyFrom(*projections->key); value.CopyFrom(*projections->value);
        } else {
            FullAttentionProjections prepared{&qGate, &key, &value};
            ProjectFullAttention(attention, typedInput, prepared);
        }
        qGate.Reshape({batch, sequence, -1, this->head_dim * 2});
        Split(qGate, -1, 0, this->head_dim, query);
        Split(qGate, -1, this->head_dim, this->head_dim * 2, gate);
        gate.Reshape({batch, sequence, -1});
        key.Reshape({batch, sequence, -1, this->head_dim});
        value.Reshape({batch, sequence, -1, this->head_dim});
        Qwen4GraphRMSNormRope(query, this->weight[attention + "q_norm.weight"],
            graphState->positionIds, this->rms_norm_eps, this->rotary_dim, this->rope_base);
        Qwen4GraphRMSNormRope(key, this->weight[attention + "k_norm.weight"],
            graphState->positionIds, this->rms_norm_eps, this->rotary_dim, this->rope_base);
        PermuteSelf(query, {0, 2, 1, 3});
        PermuteSelf(key, {0, 2, 1, 3});
        PermuteSelf(value, {0, 2, 1, 3});
        query.Reshape({-1, sequence, this->head_dim});
        key.Reshape({-1, sequence, this->head_dim});
        value.Reshape({-1, sequence, this->head_dim});
        if (!FastllmCudaQwen4KVAppendGraph(key, value, decodeMeta, pastKey, pastValue)) {
            return false;
        }
        if (parallelQsa) {
            FastllmCudaGraphMarkParallelJoin(qsaParallelRegion);
        }

        Data context;
        const int attentionGroup = query.dims[0] / pastKey.dims[0];
        const float attentionScale = 1.0f / std::sqrt((float)this->head_dim);
        const bool sparseDecode = !wholeDenseGraph && (sequence == 1
            ? FastllmCudaQwen4SparseDecode(query, pastKey, pastValue, qsaIndices, context,
                                          attentionGroup, attentionScale, decodeMeta)
            : FastllmCudaQwen4SparseBatchGraph(query, pastKey, pastValue, qsaIndices, context,
                                              attentionGroup, attentionScale, decodeMeta));
        if (!sparseDecode) {
            // Fixed-width sparse selections include invalid padding even for
            // one row. Mask it on every fallback; zero K/V values alone still
            // change the softmax denominator when the fused kernel is absent.
            const int queryHeads = query.dims[0];
            const int keyHeads = pastKey.dims[0];
            Data packedQuery(query.dataType, {sequence * queryHeads, 1, this->head_dim});
            Data compactKey(key.dataType,
                            {sequence * keyHeads, wholeGraphSparseWidth, this->head_dim});
            Data compactValue(value.dataType,
                              {sequence * keyHeads, wholeGraphSparseWidth, this->head_dim});
            Data paddingMask(query.dataType, {sequence, 1, wholeGraphSparseWidth});
            Data packedOutput(query.dataType, {sequence * queryHeads, 1, this->head_dim});
            context.dataType = query.dataType;
            context.UpdateUnitSize();
            context.Resize({queryHeads, sequence, this->head_dim});
            for (Data *workspace :
                 std::vector<Data *>({&packedQuery, &compactKey, &compactValue, &paddingMask,
                                      &packedOutput, &context})) {
                workspace->ToDevice(DataDevice::CUDA, std::vector<int>({device}), false);
                workspace->Allocate(false);
            }
            if (!FastllmCudaQwen4PrepareSparseBatchGraph(
                    query, pastKey, pastValue, qsaIndices, decodeMeta, sequence, packedQuery,
                    compactKey, compactValue, paddingMask, 0, sequence)) {
                return false;
            }
            Attention(packedQuery, compactKey, compactValue, paddingMask, packedOutput,
                      attentionGroup, attentionScale, 1);
            if (!FastllmCudaQwen4UnpackSparseBatch(packedOutput, context, 0, sequence)) {
                return false;
            }
        }
        Data gatedContext;
        const bool fusedOutput = FastllmCudaQwen4AttentionOutput(context, gate, gatedContext);
        if (!fusedOutput) {
            PermuteSelf(context, {1, 0, 2});
            context.Reshape({sequence, batch, -1});
            PermuteSelf(context, {1, 0, 2});
            SigmoidMulTo(context, gate);
        }
        if (outputProjectionInput) {
            outputProjectionInput->CopyFrom(fusedOutput ? gatedContext : context);
            return true;
        }
        Linear(fusedOutput ? gatedContext : context, this->weight[attention + "o_proj.weight"],
               Data(), output);
        if (qsaLayerSplitTp4 && threadTpOwner && !FastllmCudaGraphIsCapturingFast()) threadTpOwner->AttnBarrier();
        ThreadTpAllReduce(output);
        return true;
    }

    bool Qwen4ExpModel::PrepareFullAttentionGraphStorage(
            int layer, Data &pastKey, Data &pastValue, RequestState &requestState,
            int graphSequence, int device, TargetVerificationCapture *verificationCapture,
            std::vector<uint64_t> &fullCacheSignature, Qwen4PageTableBatch *pageTables) {
        auto appendSignature = [&](const void *pointer, int capacity, uint64_t stride) {
            fullCacheSignature.push_back((uint64_t)(uintptr_t)pointer);
            fullCacheSignature.push_back((uint64_t)capacity);
            fullCacheSignature.push_back(stride);
        };
        auto sameCudaDevice = [&](const Data &data) {
            return data.dataDevice == DataDevice::CUDA && data.cudaData != nullptr &&
                   (data.dataDeviceIds.empty() || data.dataDeviceIds[0] == device);
        };
        auto prepareFixedTail = [&](std::shared_ptr<Data> &cache,
                                    const std::vector<int> &logicalDims,
                                    const std::vector<int> &capacityDims) {
            if (cache == nullptr) {
                cache = std::make_shared<Data>(DataType::FLOAT32, logicalDims);
                cache->ToDevice(DataDevice::CUDA, std::vector<int>({device}));
            }
            const bool cudaMetadataMatches =
                cache->dataDevice == DataDevice::CUDA &&
                (cache->dataDeviceIds.empty() || cache->dataDeviceIds[0] == device);
            if (!cudaMetadataMatches || cache->dataType != DataType::FLOAT32 ||
                cache->dims != logicalDims) {
                return false;
            }
            bool needsGrowth =
                cache->cudaData == nullptr || cache->expansionDims.size() != capacityDims.size();
            if (!needsGrowth) {
                for (int axis = 0; axis < (int)capacityDims.size(); axis++) {
                    if (cache->expansionDims[axis] < capacityDims[axis]) {
                        needsGrowth = true;
                        break;
                    }
                }
            }
            if (needsGrowth) {
                if (logicalDims[0] == 0) {
                    // A restored empty tail may own compact storage. There
                    // are no rows to preserve; avoid the strided copy used
                    // when growing a nonempty cache.
                    cache->FreeSpace();
                }
                cache->Expansion(capacityDims);
            }
            return sameCudaDevice(*cache);
        };

        if (!sameCudaDevice(pastKey) || !sameCudaDevice(pastValue) ||
            pastKey.dims.size() != 3 || pastValue.dims != pastKey.dims ||
            pastKey.dataType != pastValue.dataType || pastKey.dims[0] <= 0 ||
            pastKey.dims[2] != this->head_dim || pastKey.strides.size() != 3 ||
            pastValue.strides.size() != 3) {
            return false;
        }
        const int previousLength = pastKey.dims[1];

        Data appendShape(pastKey.dataType,
                         {pastKey.dims[0], graphSequence, pastKey.dims[2]});
        const bool geometricGrowth =
            requestState.geometricCacheGrowthReadyLayers.count(layer) != 0;
        for (Data *cache : {&pastKey, &pastValue}) {
            if (pageTables && Qwen4IsPagedKV(*cache) && !cache->kvMemConfig)
                Qwen4ReservePagedAppend(*cache, previousLength + graphSequence, pageTables);
            else
                Qwen4EnsureAppendCapacity(*cache, appendShape, 1, 128, kQwen4DenseCacheMaxGrowth,
                                          geometricGrowth);
        }
        if (!sameCudaDevice(pastKey) || !sameCudaDevice(pastValue)) {
            return false;
        }

        const int ratio = this->indexerCompressRatio;
        const int oldTailCount = previousLength % ratio;
        const int oldBlocks = previousLength / ratio;
        std::shared_ptr<Data> &tailKeys = requestState.indexerTailKeyTensors[layer];
        std::shared_ptr<Data> &tailPositions =
            requestState.indexerTailPositionTensors[layer];
        std::shared_ptr<Data> &blockCache = requestState.indexerBlockKeyTensors[layer];
        if (!prepareFixedTail(tailKeys, {oldTailCount, this->indexerHeadDim},
                              {ratio, this->indexerHeadDim}) ||
            !prepareFixedTail(tailPositions, {oldTailCount}, {ratio}) ||
            blockCache == nullptr || !sameCudaDevice(*blockCache) ||
            (blockCache->dataType != DataType::FLOAT32 &&
             !(Qwen4IsPagedIndex(*blockCache) &&
               (blockCache->dataType == DataType::FLOAT16 || blockCache->dataType == DataType::INT8))) ||
            blockCache->dims != std::vector<int>({oldBlocks, this->indexerHeadDim})) {
            return false;
        }

        if (Qwen4IsPagedIndex(*blockCache)) {
            // The view points to a page table. Its auxiliary rows are already reserved.
            if (int64_t(previousLength) + graphSequence > int64_t(Qwen4AxisCapacity(*blockCache, 0)) * ratio)
                return false;
        } else {
            int kvCapacity =
                std::min(Qwen4AxisCapacity(pastKey, 1), Qwen4AxisCapacity(pastValue, 1));
            // A reused single-slot KV allocation can span the entire pool.
            // Its request-private index and graph need only the reserved rows.
            if (pastKey.kvMemCache && requestState.kvMemTokens > 0)
                kvCapacity = std::min(kvCapacity, requestState.kvMemTokens + KvMemLookahead());
            // Paged KV advertises the pool for all serving slots. This index is
            // private to one request; its address only needs to cover one context.
            if (Qwen4IsPagedKV(pastKey) && max_positions > 0) {
                kvCapacity = std::min(kvCapacity, std::max(max_positions, previousLength + graphSequence));
            }
            // The fixed-width graph selector pads short KVMem requests up to TopK.
            const int minBlocks = pastKey.kvMemCache ? std::max(oldBlocks, indexerBudget / ratio) : oldBlocks;
            const int blockCapacity = std::max(minBlocks, kvCapacity / ratio + int(kvCapacity % ratio != 0));
            if (Qwen4AxisCapacity(*blockCache, 0) < blockCapacity) {
                blockCache->Expansion({blockCapacity, this->indexerHeadDim});
            }

            std::vector<float> &rawKeys = requestState.indexerRawKeys[layer];
            std::vector<float> &positions = requestState.indexerPositions[layer];
            std::shared_ptr<QsaHostMirrorTransfer> &hostTransfer =
                GetQsaHostMirror(requestState, layer);
            hostTransfer->Prepare(rawKeys, positions, previousLength - oldTailCount,
                                  this->indexerHeadDim);
        }

        if (verificationCapture) {
            Data &rawKeyCapture = verificationCapture->qsaRawKeys[layer];
            if (!Qwen4PrepareDecodeGraphWorkspace(rawKeyCapture, DataType::FLOAT32,
                                                  {graphSequence, this->indexerHeadDim},
                                                  device)) {
                return false;
            }
            // Reservation is not a captured QSA append. Keep the
            // logical history empty until the whole graph is chosen;
            // segmented/eager attention appends its own rows.
            rawKeyCapture.expansionDims = rawKeyCapture.dims;
            rawKeyCapture.Resize({0, this->indexerHeadDim});
            appendSignature(rawKeyCapture.cudaData, graphSequence,
                            rawKeyCapture.strides[0]);
        }

        appendSignature(pastKey.cudaData, Qwen4AxisCapacity(pastKey, 1),
                        pastKey.strides[0]);
        appendSignature(pastValue.cudaData, Qwen4AxisCapacity(pastValue, 1),
                        pastValue.strides[0]);
        if (auto *tiered = Qwen4GetKvMem(pastKey)) {
            // Direct graphs also capture mapped backing and the refill tables.
            appendSignature(tiered->mappedKey, tiered->capacity, 0);
            appendSignature(tiered->mappedValue, tiered->resident, 0);
            appendSignature(tiered->pageSlots, 0, 0);
        }
        if (Qwen4IsPagedKV(pastKey)) {
            appendSignature(pastKey.pagedKVCacheData->cudaData, pastKey.pageLen, 0);
            appendSignature(pastValue.pagedKVCacheData->cudaData, pastValue.pageLen, 0);
        }
        appendSignature(tailKeys->cudaData, Qwen4AxisCapacity(*tailKeys, 0),
                        tailKeys->strides[0]);
        appendSignature(tailPositions->cudaData, Qwen4AxisCapacity(*tailPositions, 0),
                        tailPositions->strides[0]);
        appendSignature(blockCache->cudaData, Qwen4AxisCapacity(*blockCache, 0),
                        blockCache->strides[0]);
        return true;
    }
#endif

    bool Qwen4ExpModel::TryRunDecodeCudaGraphBackbone(
        ExecutionMode graphMode, int graphStartLayer, bool startBeforeAttention,
        const Data &hiddenStates, const Data &attentionOutput, const Data &attentionInjection,
        const Data &attentionMask, const Data &positionIds, bool qsaDeviceCompatibleMask,
        std::vector<std::pair<Data, Data>> &pastKeyValues, RequestState &requestState, Data &logits,
        Data *targetMultiHidden, TargetVerificationCapture *verificationCapture, int graphEndLayer,
        Data *stageOutput, Data *pleEmbedding) {
#ifndef USE_CUDA
        return false;
#else
        // Native TP verification uses the batched target with rank-owned KV and
        // recurrent state. Scalar calls before admission must run the ordinary layers.
        if (threadTpOwner && !threadTpOwner->hasDFlash && Qwen4MtpDraftsPerStep() > 0 &&
            graphMode == ExecutionMode::Gpu) return false;
        const bool boundedStage = graphEndLayer >= 0;
        if (!boundedStage)
            graphEndLayer = this->block_cnt;
        if (graphStartLayer < 0 || graphStartLayer >= graphEndLayer ||
            graphEndLayer > this->block_cnt ||
            (boundedStage &&
             (!startBeforeAttention || stageOutput == nullptr ||
              (graphStartLayer < this->pleLayer && graphEndLayer > this->pleLayer && !pleEmbedding)))) {
            return false;
        }
        int firstFullAttentionLayer = this->FirstGlobalFullAttentionLayer();
        if (boundedStage) {
            firstFullAttentionLayer = graphStartLayer;
            while (firstFullAttentionLayer < graphEndLayer &&
                   this->IsLinearAttentionLayer(firstFullAttentionLayer)) {
                ++firstFullAttentionLayer;
            }
        }
        const bool supportedStart =
            boundedStage || (!startBeforeAttention && graphStartLayer == firstFullAttentionLayer) ||
            (startBeforeAttention && graphStartLayer == this->pleLayer &&
             graphStartLayer < firstFullAttentionLayer &&
             this->IsLinearAttentionLayer(graphStartLayer));
        const bool mtpTargetGraph = verificationCapture != nullptr &&
                                    qwen4MtpDecodeEquivalentTarget &&
                                    hiddenStates.dims.size() == 3 && hiddenStates.dims[1] > 1 &&
                                    hiddenStates.dims[1] <= this->indexerCompressRatio;
        const auto policy = graphMode == ExecutionMode::Gpu
                                ? GpuDecodeGraphPolicy()
                                : HybridDecodeGraphPolicy(hiddenStates, mtpTargetGraph);
        const bool hybridDenseGraph = policy.hybridDense;
        // Hybrid policy selects CUDA dense segments plus mailbox graph nodes
        // for NUMA experts, including multi-row MTP verification.
        if (!GetFastllmEnv().cudaGraph || (boundedStage && !hybridDenseGraph) ||
            (hybridDenseGraph && !startBeforeAttention) || !supportedStart ||
            hiddenStates.dims.size() != 3 || hiddenStates.dims[0] != 1 ||
            (hiddenStates.dims[1] != 1 && !mtpTargetGraph) ||
            hiddenStates.dataDevice != DataDevice::CUDA || hiddenStates.cudaData == nullptr ||
            (!startBeforeAttention && (attentionOutput.dataDevice != DataDevice::CUDA ||
                                       attentionOutput.cudaData == nullptr ||
                                       attentionInjection.dataDevice != DataDevice::CUDA ||
                                       attentionInjection.cudaData == nullptr)) ||
            GetKVCacheInCPU() || (!boundedStage && this->pleLayer >= firstFullAttentionLayer) ||
            Qwen4TensorDumpDirectory() != nullptr ||
            !Qwen4CudaOnlyDeviceMap(this->deviceMap) || !policy.eligible) {
            return false;
        }

        int device = hiddenStates.dataDeviceIds.empty() ? FastllmCudaGetDevice()
                                                        : hiddenStates.dataDeviceIds[0];
        if (device < 0 || (int)pastKeyValues.size() < this->block_cnt) {
            return false;
        }

        const int mutableLayerStart =
            startBeforeAttention ? graphStartLayer : firstFullAttentionLayer + 1;
        const int fullAttentionCacheStartLayer =
            startBeforeAttention ? firstFullAttentionLayer : firstFullAttentionLayer + 1;
        std::vector<void *> linearCachePointers;
        for (int layer = mutableLayerStart; layer < graphEndLayer; layer++) {
            if (!this->IsLinearAttentionLayer(layer)) {
                continue;
            }
            Data &pastConv = pastKeyValues[layer].first;
            Data &pastRecurrent = pastKeyValues[layer].second;
            if (pastConv.dims.empty() || pastRecurrent.dims.empty() ||
                pastConv.dataDevice != DataDevice::CUDA ||
                pastRecurrent.dataDevice != DataDevice::CUDA || pastConv.cudaData == nullptr ||
                pastRecurrent.cudaData == nullptr ||
                (!pastConv.dataDeviceIds.empty() && pastConv.dataDeviceIds[0] != device) ||
                (!pastRecurrent.dataDeviceIds.empty() &&
                 pastRecurrent.dataDeviceIds[0] != device)) {
                return false;
            }
            linearCachePointers.push_back(pastConv.cudaData);
            linearCachePointers.push_back(pastRecurrent.cudaData);
        }

        const Data *requestKey = &pastKeyValues[0].first;
        // Every nested capture in this backbone uses the FastLLM wrappers.
        // Match TP's scope so PP eager MoE boundaries do not repeatedly query
        // the CUDA runtime while no capture is active.
        struct ManagedCaptureScope {
            bool previous = FastllmCudaGraphSetManagedCaptureOnly(true);
            ~ManagedCaptureScope() { FastllmCudaGraphSetManagedCaptureOnly(previous); }
        } managedCaptureScope;
        DecodeCudaGraphState *graphState = nullptr;
        bool preserveVerifierAttention = false;
        {
            std::lock_guard<std::mutex> guard(this->stateMutex);
            std::unique_ptr<DecodeCudaGraphState> &entry = this->decodeCudaGraphStates[requestKey];
            if (entry == nullptr) {
                entry.reset(new DecodeCudaGraphState());
            }
            if (hybridDenseGraph && Qwen4MtpDraftsPerStep() > 0) {
                const Data &key = pastKeyValues[this->kvCacheId].first;
                entry->verifierEagerAttention |=
                    key.dims.size() == 3 && key.dims[1] < this->indexerBudget;
                preserveVerifierAttention = entry->verifierEagerAttention;
            }
            if (boundedStage) {
                auto &stage = entry->stages[{graphStartLayer, graphEndLayer}];
                if (!stage)
                    stage.reset(new DecodeCudaGraphState());
                graphState = stage.get();
            } else {
                graphState = entry.get();
            }
            if (pleEmbedding) {
                auto &variant = graphState->pleHistories[requestState.pleConvHistoryIndex];
                if (!variant) variant = std::make_unique<DecodeCudaGraphState>();
                graphState = variant.get();
            }
            if (mtpTargetGraph) {
                auto &variant = graphState->verifierLengths[hiddenStates.dims[1]];
                if (!variant)
                    variant.reset(new DecodeCudaGraphState());
                graphState = variant.get();
            }
        }
        std::lock_guard<std::mutex> graphGuard(graphState->mutex);
        TargetVerificationCapture *callerVerification = verificationCapture;
        if (mtpTargetGraph && hybridDenseGraph) {
            // Replaying one length must not depend on buffers overwritten by
            // another length or an eager fallback. Publish these captures to
            // the caller only after this stage has executed.
            verificationCapture = &graphState->verification;
            verificationCapture->linearConvInputs.resize(this->block_cnt);
            verificationCapture->linearAlphas.resize(this->block_cnt);
            verificationCapture->linearBetas.resize(this->block_cnt);
            verificationCapture->linearUpdates.resize(this->block_cnt);
            verificationCapture->runtimeCheckpoint = callerVerification->runtimeCheckpoint;
        }

        // Full-attention layers used to sit between independently captured
        // graph segments because their QSA and K/V cache metadata changed on
        // the host every token.  Prepare fixed-capacity storage here; the
        // graph-safe kernels below consume the logical length from one stable
        // device scalar.  A cache growth changes this signature and causes a
        // single recapture, while ordinary decode tokens keep one graph.
        const int graphSequence = hiddenStates.dims[1];
        bool wholeGraphReady = (graphSequence == 1 || mtpTargetGraph) && qsaDeviceCompatibleMask &&
                               this->indexerCompressRatio > 0 && this->indexerBudget > 0 &&
                               this->indexerBudget % this->indexerCompressRatio == 0 &&
                               positionIds.dataDevice == DataDevice::CUDA &&
                               positionIds.dataType == DataType::FLOAT32 &&
                               positionIds.cudaData != nullptr;
        int decodePreviousLength = -1;
        int graphFullLayerCount = 0;
        std::vector<uint64_t> fullCacheSignature;
        auto appendSignature = [&](const void *pointer, int capacity, uint64_t stride) {
            fullCacheSignature.push_back((uint64_t)(uintptr_t)pointer);
            fullCacheSignature.push_back((uint64_t)capacity);
            fullCacheSignature.push_back(stride);
        };

        if (wholeGraphReady) {
            for (int layer = fullAttentionCacheStartLayer; layer < graphEndLayer; layer++) {
                if (this->IsLinearAttentionLayer(layer) || !this->IsActiveFullAttentionLayer(layer)) {
                    continue;
                }
                graphFullLayerCount++;
                Data &pastKey = pastKeyValues[layer].first;
                Data &pastValue = pastKeyValues[layer].second;
                if (!PrepareFullAttentionGraphStorage(layer, pastKey, pastValue,
                        requestState, graphSequence, device, mtpTargetGraph ? verificationCapture : nullptr,
                        fullCacheSignature)) {
                    wholeGraphReady = false;
                    break;
                }
                const int previousLength = pastKey.dims[1];
                if (decodePreviousLength >= 0 && decodePreviousLength != previousLength) {
                    wholeGraphReady = false;
                    break;
                }
                decodePreviousLength = previousLength;
            }
        }
        const bool linearOnlyStage =
            boundedStage && graphFullLayerCount == 0 && firstFullAttentionLayer == graphEndLayer;
        const bool fullHybrid = hybridDenseGraph && UseFullHybridGraph();
        const bool wholeDenseGraph = (threadTpRank >= 0 || boundedStage || fullHybrid) && !linearOnlyStage &&
                                     (graphSequence == 1 || mtpTargetGraph) &&
                                     decodePreviousLength < this->indexerBudget;
        const int denseWidth = !wholeDenseGraph ? 0 : fullHybrid
            ? Qwen4DenseGraphWidth(decodePreviousLength + graphSequence,
                                  indexerBudget + indexerCompressRatio - 1)
            : requestState.denseGraphWidth > 0 ? requestState.denseGraphWidth
            : Qwen4AxisCapacity(pastKeyValues[this->kvCacheId].first, 1);
        const bool hybridEagerAttention =
            hybridDenseGraph && !fullHybrid && (wholeDenseGraph || preserveVerifierAttention);
        wholeGraphReady =
            wholeGraphReady &&
            (linearOnlyStage || (graphFullLayerCount > 0 &&
                                 (decodePreviousLength >= this->indexerBudget || wholeDenseGraph)));
        if (mtpTargetGraph && attentionMask.dims.empty() && !wholeGraphReady) {
            // A verifier may defer construction of its dense causal mask
            // when the whole graph can encode causality from decodeMeta.
            // Segmented/eager attention still consumes an explicit mask, so
            // return before mutating caches and let the caller materialize it.
            return false;
        }

        // Dense padding and sparse selection use different kernels/widths.
        // A request crossing the QSA threshold must invalidate its children.
        if (fullHybrid) {
            fullCacheSignature.push_back(wholeDenseGraph);
            if (wholeDenseGraph)
                fullCacheSignature.push_back(denseWidth);
        }

        // Keep a request on its original graph topology. Switching a live
        // request from segmented graphs to the whole-backbone graph changes
        // the full-attention execution path at the sparse threshold and can
        // perturb a close boundary logit. Short prompts that cross the
        // threshold during generation therefore retain the established
        // segmented path; requests that start at or above it use the whole
        // graph from their first decode token.
        if (!fullHybrid && threadTpRank < 0 && !boundedStage && wholeGraphReady && !graphState->segments.empty() &&
            !graphState->wholeGraphMode) {
            wholeGraphReady = false;
        }

        // Hybrid graphs must use dynamic full-attention metadata; the old
        // segmented body includes MoE and cannot capture host experts.
        if (hybridDenseGraph && !ThreadTpAllTrue(wholeGraphReady)) {
            return false;
        }

        const bool workspaceShapeChanged =
            graphState->hiddenStates[0].cudaData != nullptr &&
            (graphState->hiddenStates[0].dataType != hiddenStates.dataType ||
             graphState->hiddenStates[0].dims != hiddenStates.dims);
        if (mtpTargetGraph && verificationCapture->runtimeCheckpoint) {
            for (int layer = mutableLayerStart; layer < graphEndLayer; ++layer) {
                if (this->IsLinearAttentionLayer(layer)) {
                    appendSignature(
                        verificationCapture->runtimeCheckpoint->linearSecond[layer].cudaData, 0, 0);
                }
            }
        }
        fullCacheSignature.push_back(pleEmbedding != nullptr);
        if (pleEmbedding) {
            for (auto &history : requestState.pleConvHistoryTensors) {
                if (!history || history->dataDevice != CUDA || !history->cudaData ||
                    history->dataDeviceIds != std::vector<int>{device}) return false;
                appendSignature(history->cudaData, history->Count(0), requestState.pleConvHistoryIndex);
            }
        }
        const bool resetGraph =
            graphState->device != device || workspaceShapeChanged ||
            graphState->hybridDenseMode != hybridDenseGraph ||
            graphState->graphStartLayer != graphStartLayer ||
            graphState->startBeforeAttention != startBeforeAttention ||
            (!graphState->linearCachePointers.empty() &&
             graphState->linearCachePointers != linearCachePointers) ||
            (!graphState->segments.empty() && graphState->wholeGraphMode != wholeGraphReady) ||
            (wholeGraphReady && !graphState->fullCacheSignature.empty() &&
             graphState->fullCacheSignature != fullCacheSignature);
        // A reused collective graph must be invalidated on all ranks together,
        // even if only one rank's allocator changed an address or capacity.
        if (!ThreadTpAllTrue(!resetGraph)) {
            graphState->Reset(device);
        }
        graphState->device = device;
        graphState->graphStartLayer = graphStartLayer;
        graphState->startBeforeAttention = startBeforeAttention;
        graphState->linearCachePointers = linearCachePointers;
        graphState->wholeGraphMode = wholeGraphReady;
        graphState->hybridDenseMode = hybridDenseGraph;
        graphState->fullCacheSignature = fullCacheSignature;
        if (!Qwen4PrepareDecodeGraphTensor(graphState->hiddenStates[0], hiddenStates, device) ||
            (!startBeforeAttention &&
             (!Qwen4PrepareDecodeGraphTensor(graphState->attentionOutput, attentionOutput,
                                             device) ||
              !Qwen4PrepareDecodeGraphTensor(graphState->attentionInjection, attentionInjection,
                                             device))) ||
            (wholeGraphReady &&
             !Qwen4PrepareDecodeGraphTensor(graphState->positionIds, positionIds, device))) {
            return false;
        }
        if (pleEmbedding) {
            pleEmbedding->ToDevice(CUDA, std::vector<int>{device});
            if (!Qwen4PrepareDecodeGraphTensor(graphState->pleEmbedding, *pleEmbedding, device)) return false;
        }
        if (mtpTargetGraph) {
            // PLE may finish its CPU-offloaded ngram result on a transfer
            // stream.  The first verifier segment consumes the staged
            // residual immediately, so retire that producer and its staging
            // copy before entering/replaying the capture domain.
            FastllmCudaSyncCurrentThreadStream();
        }
        if (wholeGraphReady) {
            std::vector<void *> tailSnapshotDestinations;
            std::vector<const void *> tailSnapshotSources;
            std::vector<size_t> tailSnapshotSizes;
            if (graphState->decodeMeta.cudaData == nullptr) {
                graphState->decodeMeta.dataType = DataType::INT32;
                graphState->decodeMeta.Resize({1});
                graphState->decodeMeta.dataDevice = DataDevice::CUDA;
                graphState->decodeMeta.dataDeviceIds = {device};
                graphState->decodeMeta.Allocate(false);
            }
            if (graphState->pinnedDecodeMeta == nullptr) {
                graphState->pinnedDecodeMeta =
                    reinterpret_cast<int32_t *>(FastllmCudaHostMalloc(sizeof(int32_t)));
            }
            if (graphState->decodeMeta.cudaData == nullptr ||
                graphState->pinnedDecodeMeta == nullptr) {
                return false;
            }
            graphState->pinnedDecodeMeta[0] = decodePreviousLength;
            if (!FastllmCudaCopyFromPinnedHostToDeviceAsyncCurrentThread(
                    graphState->decodeMeta.cudaData, graphState->pinnedDecodeMeta,
                    sizeof(int32_t))) {
                return false;
            }

            const int selectedBlocks =
                wholeDenseGraph ? 1 : this->indexerBudget / this->indexerCompressRatio;
            if (wholeDenseGraph) {
                const int width = denseWidth;
                Data &indicesData = graphState->denseIndices[width];
                if (indicesData.cudaData == nullptr) {
                    if (!Qwen4PrepareDecodeGraphWorkspace(indicesData, DataType::INT32,
                                                          {graphSequence, width}, device))
                        return false;
                    std::vector<int32_t> indices((size_t)graphSequence * width);
                    for (size_t i = 0; i < indices.size(); ++i)
                        indices[i] = i % width;
                    FastllmCudaCopyFromHostToDevice(indicesData.cudaData, indices.data(),
                                                    indices.size() * sizeof(int32_t));
                }
            }
            for (int layer = fullAttentionCacheStartLayer; layer < graphEndLayer; layer++) {
                if (this->IsLinearAttentionLayer(layer) || !this->IsActiveFullAttentionLayer(layer)) {
                    continue;
                }
                auto blockCacheIt = requestState.indexerBlockKeyTensors.find(layer);
                if (blockCacheIt == requestState.indexerBlockKeyTensors.end() ||
                    blockCacheIt->second == nullptr) {
                    return false;
                }
                const int blockCapacity = Qwen4AxisCapacity(*blockCacheIt->second, 0);
                if (blockCapacity < selectedBlocks ||
                    !Qwen4PrepareDecodeGraphWorkspace(graphState->qsaScoreWorkspaces[layer],
                                                      DataType::FLOAT32,
                                                      {graphSequence, blockCapacity}, device) ||
                    !Qwen4PrepareDecodeGraphWorkspace(graphState->qsaSelectedWorkspaces[layer],
                                                      DataType::INT32,
                                                      {graphSequence, selectedBlocks}, device) ||
                    (mtpTargetGraph &&
                     (!Qwen4PrepareDecodeGraphWorkspace(
                          graphState->qsaTailKeySnapshots[layer], DataType::FLOAT32,
                          {this->indexerCompressRatio, this->indexerHeadDim}, device) ||
                      !Qwen4PrepareDecodeGraphWorkspace(graphState->qsaTailPositionSnapshots[layer],
                                                        DataType::FLOAT32,
                                                        {this->indexerCompressRatio}, device)))) {
                    return false;
                }
                const int oldTailCount = decodePreviousLength % this->indexerCompressRatio;
                if (mtpTargetGraph && oldTailCount > 0 &&
                    graphSequence >= this->indexerCompressRatio - oldTailCount) {
                    const Data &tailKeys = *requestState.indexerTailKeyTensors[layer];
                    const Data &tailPositions = *requestState.indexerTailPositionTensors[layer];
                    tailSnapshotDestinations.push_back(
                        graphState->qsaTailKeySnapshots[layer].cudaData);
                    tailSnapshotSources.push_back(tailKeys.cudaData);
                    tailSnapshotSizes.push_back((size_t)oldTailCount * this->indexerHeadDim *
                                                sizeof(float));
                    tailSnapshotDestinations.push_back(
                        graphState->qsaTailPositionSnapshots[layer].cudaData);
                    tailSnapshotSources.push_back(tailPositions.cudaData);
                    tailSnapshotSizes.push_back((size_t)oldTailCount * sizeof(float));
                }
            }
            if (mtpTargetGraph && !tailSnapshotDestinations.empty() &&
                !FastllmCudaBatchCopyFromDeviceToDeviceAsyncCurrentThread(
                    tailSnapshotDestinations.data(), tailSnapshotSources.data(),
                    tailSnapshotSizes.data(), (int)tailSnapshotDestinations.size())) {
                return false;
            }
        }

        auto destroySegment = [&](DecodeCudaGraphState::Segment &segment) {
            FastllmCudaSetDevice(device);
            if (segment.exec != nullptr) {
                FastllmCudaGraphExecDestroy(segment.exec);
                segment.exec = nullptr;
            }
            if (segment.graph != nullptr) {
                FastllmCudaGraphDestroy(segment.graph);
                segment.graph = nullptr;
            }
            if (!segment.reservedPointers.empty()) {
                FastllmCudaGraphMemoryPoolRelease(segment.reservedPointers);
                segment.reservedPointers.clear();
            }
            segment.captured = false;
        };

        const int wholeGraphRemainder =
            wholeGraphReady ? (decodePreviousLength + graphSequence) % this->indexerCompressRatio
                            : 0;
        const int wholeGraphSparseWidth =
            wholeDenseGraph && wholeGraphReady
                ? denseWidth
                : this->indexerBudget +
                      (mtpTargetGraph ? this->indexerCompressRatio - 1 : wholeGraphRemainder);

        auto runFullAttentionGraph = [&](int layer, const Data &input, Data &pastKey,
                                         Data &pastValue, Data &output) -> bool {
            return RunFullAttentionGraph(layer,
                languagePrefix + "layers." + std::to_string(layer) + ".self_attn.",
                input, pastKey, pastValue, requestState, graphState, device,
                wholeGraphSparseWidth, wholeDenseGraph, mtpTargetGraph,
                verificationCapture, output);
        };

        int capturesAttempted = 0;
        const char *captureBudgetEnv = std::getenv("FASTLLM_CUDA_GRAPH_CAPTURE_BUDGET");
        // TP ranks already commit each capture together below. Limiting TP
        // to one segment per forward leaves rare verifier lengths only
        // partially captured when the first reusable request is frozen.
        // Honor the same startup budget on every rank; serving requests
        // still take the frozen/eager branch before attempting any capture.
        const bool prepareReusableTp = threadTpRank >= 0 && requestState.reusableGraphRequest;
        // A hybrid backbone has a dense and a shared segment per layer,
        // plus QSA remainders. One capture per token can outlast an entire
        // response; allow a full hybrid stage to capture within a few tokens.
        const bool prepareReusableHybrid = threadTpRank < 0 && hybridDenseGraph &&
                                           requestState.reusableGraphRequest;
        const int captureBudget = threadTpRank >= 0 && !prepareReusableTp ? 1 :
            (captureBudgetEnv ? std::max(1, std::min(128, std::atoi(captureBudgetEnv)))
                              : (fullHybrid ? 128 : prepareReusableTp || prepareReusableHybrid ? 8 : 1));
        auto runCapturedSegment = [&](int segmentKey, const auto &runBody) {
            DecodeCudaGraphState::Segment &segment = graphState->segments[segmentKey];
            FastllmCudaSetDevice(device);

            if (segment.captured) {
                const bool launched = FastllmCudaGraphLaunch(segment.exec);
                if (threadTpRank >= 0) {
                    // Replay failure already aborts the process; successful
                    // launches need no host vote. Capture/commit decisions
                    // below still rendezvous before choosing eager fallback.
                    AssertInFastLLM(launched, "Qwen4 TP decode CUDA graph replay failed.");
                }
                if (launched)
                    return;
                std::fprintf(stderr,
                             "[Fastllm] Qwen4 decode CUDA graph replay failed "
                             "on GPU %d segment %d: %s; using eager fallback.\n",
                             device, segmentKey, FastllmCudaGraphLastError());
                destroySegment(segment);
                segment.disabled = true;
                FastllmCudaClearThreadError();
                FastllmCudaClearGraphError();
                runBody();
                return;
            }

            // Frozen serving strategies only replay their first request's
            // shapes. Single-device hybrid slots can complete partial captures
            // across requests; pointer/capacity changes still reset them above.
            if (requestState.decodeGraphsFrozen) {
                runBody();
                return;
            }
            FastllmCudaMergeMOEClearGraphUnsafeFallbackFlag();
            if (!segment.warmed || segment.disabled) {
                segment.allocationRequests.clear();
                FastllmCudaAllocationRecorder record(
                    (threadTpRank < 0 || prepareReusableTp) ? &segment.allocationRequests : nullptr);
#ifndef USE_ROCM
                FastllmCudaSplitKGraphCounters::Scope counters(
                    segment.splitKCounters, FastllmCudaSplitKGraphCounters::Scope::Measure);
#endif
                runBody();
                segment.warmed = true;
                if (FastllmCudaMergeMOEUsedGraphUnsafeFallback()) {
                    segment.disabled = true;
                }
                return;
            }
            if (capturesAttempted >= captureBudget) {
                runBody();
                return;
            }
            ++capturesAttempted;

            FastllmCudaGraphScratchGroup scratchGroup(
                threadTpOwner
                    ? static_cast<const void *>(threadTpOwner)
                    : static_cast<const void *>(graphState));
            void *capturedGraph = nullptr;
            void *capturedExec = nullptr;
            bool poolActive = false;
            bool captureActive = false;
            bool recaptureWithoutParallelMarkers = false;
            const bool enableParallelRegions =
                threadTpRank < 0 && !segment.parallelRegionsUnavailable;
            bool captureOk = FastllmCudaGraphPrepareCaptureDevice();
            captureOk = ThreadTpAllTrue(captureOk);
            if (captureOk) {
                // The capture pool may reuse deferred frees without querying
                // their events. Retire every producer on this device before
                // entering capture; graph replay needs no such synchronization.
                ForceDeviceSync();
#ifndef USE_ROCM
                segment.splitKCounters.Reserve();
#endif
                captureOk = ThreadTpAllTrue(!FastllmCudaGetThreadError());
            }
            if (captureOk && (threadTpRank < 0 || prepareReusableTp)) {
                // Earlier segments pin their temporary allocations. Reserve
                // each rank's recorded demand before opening the shared pool,
                // then rendezvous so no peer allocates during capture.
                captureOk = ThreadTpAllTrue(
                    FastllmCudaReserveGraphWorkspace(segment.allocationRequests));
            }
            if (captureOk) {
                if (threadTpRank <= 0) {
                    poolActive = FastllmCudaGraphMemoryPoolBegin();
                    captureOk = poolActive;
                }
                captureOk = ThreadTpAllTrue(captureOk);
            }
            if (captureOk) {
                FastllmCudaClearThreadError();
                FastllmCudaClearGraphError();
                captureActive = FastllmCudaGraphBeginCapture();
                captureOk = captureActive;
            }
            captureOk = ThreadTpAllTrue(captureOk);

            bool bodyThrew = false;
            if (captureOk) {
                FastllmCudaMergeMOEClearGraphUnsafeFallbackFlag();
                const bool previousParallelMarkers =
                    FastllmCudaGraphSetParallelMarkersEnabled(enableParallelRegions);
                try {
#ifndef USE_ROCM
                    FastllmCudaSplitKGraphCounters::Scope counters(
                        segment.splitKCounters, FastllmCudaSplitKGraphCounters::Scope::Capture);
#endif
                    runBody();
                } catch (...) {
                    bodyThrew = true;
                }
                FastllmCudaGraphSetParallelMarkersEnabled(previousParallelMarkers);
                const bool unsafeMoe = FastllmCudaMergeMOEUsedGraphUnsafeFallback();
                const bool bodyFailed = bodyThrew || unsafeMoe || FastllmCudaGetThreadError() ||
                                        FastllmCudaGetGraphError() ||
                                        FastllmCudaGraphCaptureInvalidated();
                bool endOk = FastllmCudaGraphEndCapture(&capturedGraph);
                captureActive = false;
                captureOk = !bodyFailed && endOk && capturedGraph != nullptr;
                if (unsafeMoe) {
                    segment.disabled = true;
                }
            }
            if (captureActive) {
                void *discardedGraph = nullptr;
                FastllmCudaGraphEndCapture(&discardedGraph);
                if (discardedGraph != nullptr) {
                    FastllmCudaGraphDestroy(discardedGraph);
                }
            }

            // The allocator capture pool is process-wide. Rank 0 owns one
            // transaction containing all device captures and their pointers.
            captureOk = ThreadTpAllTrue(captureOk);
            if (captureOk && threadTpRank <= 0) {
                captureOk = FastllmCudaGraphMemoryPoolEnd(segment.reservedPointers);
                poolActive = false;
            }
            captureOk = ThreadTpAllTrue(captureOk);
            if (poolActive) {
                FastllmCudaGraphMemoryPoolAbort();
            }
            ThreadTpAllTrue(true);
            if (captureOk && enableParallelRegions) {
                const int parallelRegions = FastllmCudaGraphOptimizeParallelRegions(capturedGraph);
                if (parallelRegions == FASTLLM_CUDA_GRAPH_RECAPTURE_WITHOUT_PARALLEL_MARKERS) {
                    // Some CUDA graph node types forbid marker removal. Keep
                    // the segment usable: discard this graph and capture the
                    // original serial topology without markers next token.
                    segment.parallelRegionsUnavailable = true;
                    recaptureWithoutParallelMarkers = true;
                    captureOk = false;
                } else if (parallelRegions < 0) {
                    captureOk = false;
                }
            }
            if (captureOk) {
                captureOk = FastllmCudaGraphInstantiate(capturedGraph, &capturedExec) &&
                            capturedExec != nullptr;
            }

            // A collective graph is committed by every rank together. One
            // failed capture must not leave peers replaying while it falls
            // back to the eager host submission rendezvous.
            captureOk = ThreadTpAllTrue(captureOk);
            if (!captureOk) {
                if (capturedExec != nullptr) {
                    FastllmCudaGraphExecDestroy(capturedExec);
                }
                if (capturedGraph != nullptr) {
                    FastllmCudaGraphDestroy(capturedGraph);
                }
                if (!segment.reservedPointers.empty()) {
                    FastllmCudaGraphMemoryPoolRelease(segment.reservedPointers);
                    segment.reservedPointers.clear();
                }
                if (!recaptureWithoutParallelMarkers) {
                    segment.captureFailures++;
                }
                if (!recaptureWithoutParallelMarkers && segment.captureFailures >= 3) {
                    segment.disabled = true;
                    std::fprintf(stderr,
                                 "[Fastllm] Qwen4 decode CUDA graph disabled "
                                 "on GPU %d segment %d after capture failure: %s\n",
                                 device, segmentKey, FastllmCudaGraphLastError());
                }
                FastllmCudaClearThreadError();
                FastllmCudaClearGraphError();
                FastllmCudaMergeMOEClearGraphUnsafeFallbackFlag();
                runBody();
                if (FastllmCudaMergeMOEUsedGraphUnsafeFallback()) {
                    segment.disabled = true;
                }
                return;
            }

            segment.graph = capturedGraph;
            segment.exec = capturedExec;
            segment.captured = true;
            segment.captureFailures = 0;
            const bool launched = FastllmCudaGraphLaunch(segment.exec);
            if (threadTpRank >= 0) {
                AssertInFastLLM(ThreadTpAllTrue(launched),
                                "Qwen4 TP decode CUDA graph first launch failed.");
            }
            if (!launched) {
                std::fprintf(stderr,
                             "[Fastllm] Qwen4 decode CUDA graph first launch "
                             "failed on GPU %d segment %d: %s; using eager fallback.\n",
                             device, segmentKey, FastllmCudaGraphLastError());
                destroySegment(segment);
                segment.disabled = true;
                FastllmCudaClearThreadError();
                FastllmCudaClearGraphError();
                runBody();
                return;
            }
        };

        DecodeGraphExecution execution{*this,
                                       graphState,
                                       graphStartLayer,
                                       graphEndLayer,
                                       graphSequence,
                                       device,
                                       decodePreviousLength,
                                       wholeGraphRemainder,
                                       wholeGraphSparseWidth,
                                       startBeforeAttention,
                                       mtpTargetGraph,
                                       wholeDenseGraph,
                                       hybridDenseGraph,
                                       hybridEagerAttention,
                                       linearOnlyStage,
                                       wholeGraphReady,
                                       qsaDeviceCompatibleMask,
                                       attentionMask,
                                       positionIds,
                                       pastKeyValues,
                                       requestState,
                                       verificationCapture,
                                       runFullAttentionGraph,
                                       runCapturedSegment};
        if (graphMode != ExecutionMode::Gpu)
            execution.PrepareHybridMask();

        if (wholeGraphReady) {
            if (mtpTargetGraph && !hybridEagerAttention) {
                for (int layer = fullAttentionCacheStartLayer; layer < graphEndLayer; layer++) {
                    if (!this->IsLinearAttentionLayer(layer) && this->IsActiveFullAttentionLayer(layer)) {
                        verificationCapture->qsaRawKeys[layer].Resize(
                            {graphSequence, this->indexerHeadDim});
                    }
                }
            }
            if (graphMode == ExecutionMode::Gpu)
                execution.RunGpu();
            else
                execution.RunHybrid();

            QsaHostMirrorTransfer::Batch mirrorBatch;
            const int keyLength = decodePreviousLength + graphSequence;
            const int tailCount = keyLength % this->indexerCompressRatio;
            const int blockCount = keyLength / this->indexerCompressRatio;
            const int oldTailCount = decodePreviousLength % this->indexerCompressRatio;
            const int newlyCompletedRows =
                ((oldTailCount + graphSequence) / this->indexerCompressRatio) *
                this->indexerCompressRatio;
            for (int layer = fullAttentionCacheStartLayer; layer < graphEndLayer; layer++) {
                if (this->IsLinearAttentionLayer(layer) || !this->IsActiveFullAttentionLayer(layer) || hybridEagerAttention) {
                    continue;
                }
                Data &pastKey = pastKeyValues[layer].first;
                Data &pastValue = pastKeyValues[layer].second;
                Qwen4ResizeKVCache(pastKey, keyLength);
                Qwen4ResizeKVCache(pastValue, keyLength);
                requestState.geometricCacheGrowthReadyLayers.insert(layer);

                std::shared_ptr<Data> &tailKeys = requestState.indexerTailKeyTensors[layer];
                std::shared_ptr<Data> &tailPositions =
                    requestState.indexerTailPositionTensors[layer];
                std::shared_ptr<Data> &blockCache = requestState.indexerBlockKeyTensors[layer];
                if (!Qwen4IsPagedIndex(*blockCache) && mtpTargetGraph && newlyCompletedRows > 0) {
                    AssertInFastLLM(verificationCapture != nullptr,
                                    "Qwen4-Exp target graph lost its QSA capture state.");
                    std::shared_ptr<QsaHostMirrorTransfer> &transfer =
                        requestState.indexerHostMirrorTransfers[layer];
                    int queuedRows = decodePreviousLength - oldTailCount;
                    if (oldTailCount > 0) {
                        Data oldKeys, oldPositions;
                        oldKeys.FakeFrom(graphState->qsaTailKeySnapshots[layer], 0);
                        oldKeys.Resize({oldTailCount, this->indexerHeadDim});
                        oldPositions.FakeFrom(graphState->qsaTailPositionSnapshots[layer], 0);
                        oldPositions.Resize({oldTailCount});
                        transfer->Queue(oldKeys, oldPositions, queuedRows, oldTailCount,
                                        this->indexerHeadDim, &mirrorBatch);
                        queuedRows += oldTailCount;
                    }
                    const int candidateRows = newlyCompletedRows - oldTailCount;
                    if (candidateRows > 0) {
                        Data rawKeys, candidatePositions;
                        rawKeys.FakeFrom(verificationCapture->qsaRawKeys[layer], 0);
                        rawKeys.Resize({candidateRows, this->indexerHeadDim});
                        candidatePositions.FakeFrom(graphState->positionIds, 0);
                        candidatePositions.Resize({candidateRows});
                        transfer->Queue(rawKeys, candidatePositions, queuedRows, candidateRows,
                                        this->indexerHeadDim, &mirrorBatch);
                    }
                } else if (!Qwen4IsPagedIndex(*blockCache) && !mtpTargetGraph && tailCount == 0) {
                    const int previousRows = keyLength - this->indexerCompressRatio;
                    requestState.indexerHostMirrorTransfers[layer]->Queue(
                        *tailKeys, *tailPositions, previousRows, this->indexerCompressRatio,
                        this->indexerHeadDim, &mirrorBatch);
                }
                tailKeys->Resize({tailCount, this->indexerHeadDim});
                tailPositions->Resize({tailCount});
                blockCache->Resize({blockCount, this->indexerHeadDim});
            }
        } else {
            execution.RunGpu();
        }

        if (mtpTargetGraph && hybridDenseGraph) {
            // Prefix commit consumes these outputs before the next forward.
            // The length-specific graph owns them throughout that interval.
            auto publish = [](Data &destination, const Data &source) {
                destination.FreeSpace();
                Qwen4BorrowCudaStorage(destination, source);
            };
            if (pleEmbedding) {
                publish(callerVerification->pleInput, verificationCapture->pleInput);
                publish(callerVerification->pleNormalized, verificationCapture->pleNormalized);
            }
            for (int layer = graphStartLayer; layer < graphEndLayer; ++layer) {
                if (this->IsLinearAttentionLayer(layer)) {
                    publish(callerVerification->linearConvInputs[layer],
                            verificationCapture->linearConvInputs[layer]);
                    publish(callerVerification->linearAlphas[layer],
                            verificationCapture->linearAlphas[layer]);
                    publish(callerVerification->linearBetas[layer],
                            verificationCapture->linearBetas[layer]);
                    if (verificationCapture->linearUpdates[layer].dims.size() == 4)
                        publish(callerVerification->linearUpdates[layer], verificationCapture->linearUpdates[layer]);
                    else callerVerification->linearUpdates[layer].Resize({0});
                } else if (this->IsActiveFullAttentionLayer(layer)) {
                    publish(callerVerification->qsaRawKeys[layer],
                            verificationCapture->qsaRawKeys[layer]);
                }
            }
        }
        if (boundedStage && graphEndLayer < this->block_cnt) {
            stageOutput->CopyFrom(graphState->hiddenStates[0]);
            return true;
        }
        if (graphState->logits.dataDevice != DataDevice::CUDA ||
            graphState->logits.cudaData == nullptr || graphState->logits.dims.empty()) {
            return false;
        }
        if (targetMultiHidden != nullptr) {
            targetMultiHidden->CopyFrom(graphState->hiddenStates[0]);
        }
        Qwen4BorrowCudaStorage(logits, graphState->logits);
        return true;
#endif
    }
} // namespace fastllm
