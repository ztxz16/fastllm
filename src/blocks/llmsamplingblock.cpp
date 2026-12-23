#include "baseblock.h"
#include "models/basellm.h"

#include <algorithm>
#include <climits>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <iomanip>
#include <map>
#include <memory>
#include <string>
#include <cmath>
#include <limits>

#ifdef USE_CUDA
#include "fastllm-cuda.cuh"
#include "utils/cuda_row_sampling.h"
#include "devices/cuda/fastllm-cuda-sampling.h"
#include "devices/multicuda/fastllm-multicuda.cuh"
#endif

namespace fastllm {
#ifdef USE_CUDA
    void SampleCudaLogitsRows(Data &logits, const GenerationConfig *configs, int rows,
                             const LastTokensUnit *histories, int historyCount, int *tokens) {
        const int vocab = logits.dims.back();
        std::vector<float> temperatures(rows), topPs(rows);
        std::vector<int> topKs(rows, vocab);
        for (int row = 0; row < rows; ++row) {
            temperatures[row] = configs[row].top_k <= 1 ? 1.0f : configs[row].temperature;
            topPs[row] = configs[row].top_p;
            topKs[row] = std::max(1, configs[row].top_k);
        }
        // Combine explicit allow-lists with grammar masks before GPU selection.
        // An empty standalone allow-list intersection keeps the established
        // unconstrained fallback; an impossible grammar remains an error.
        std::vector<GenerationConfig> masked(configs, configs + rows);
        for (int row = 0; row < rows; ++row) if (!configs[row].tool_call_allowed_token_ids.empty()) {
            auto mask = std::make_shared<std::vector<uint32_t>>((vocab + 31) / 32, 0);
            bool any = false;
            for (int id : configs[row].tool_call_allowed_token_ids)
                if (id >= 0 && id < vocab && configs[row].AllowsToolToken(id)) {
                    (*mask)[id / 32] |= uint32_t(1) << (id % 32); any = true;
                }
            AssertInFastLLM(any || !configs[row].tool_call_token_mask, "Empty tool grammar sampling support.");
            if (any) masked[row].tool_call_token_mask = std::move(mask);
        }
        ApplyToolTokenMasks(logits, masked);
        std::vector<std::vector<std::pair<int, float>>> penalties(rows);
        size_t maxPenalty = 0;
        for (int row = 0; row < historyCount; ++row) {
            if (std::abs(configs[row].repeat_penalty - 1.0f) <= 1e-8f) continue;
            std::map<int, int> counts;
            for (int id : histories[row].tokenSet) if (id >= 0 && id < vocab) ++counts[id];
            for (auto entry : counts) penalties[row].push_back({entry.first,
                std::pow(configs[row].repeat_penalty, configs[row].last_n <= 0 ? 1 : entry.second)});
            maxPenalty = std::max(maxPenalty, penalties[row].size());
        }
        if (maxPenalty) {
            // Reuse GPU buffers; only small request parameters cross from the CPU.
            struct Workspace { Data probs, params, output, floatOutput, topK; };
            static thread_local std::map<int, Workspace> workspaces;
            const int device = logits.dataDeviceIds.front(); FastllmCudaSetDevice(device);
            auto &w = workspaces[device];
            const size_t fields = size_t(rows) * (3 + 2 * maxPenalty);
            AssertInFastLLM(fields <= INT_MAX, "Sampling parameter buffer too large.");
            auto prepare = [&](Data &data, DataType type, std::vector<int> dims) {
                data.dataType = type; data.UpdateUnitSize(); data.Resize(dims);
                data.ToDevice(CUDA, {device}, false); data.Allocate();
            };
            prepare(w.probs, FLOAT32, {rows, vocab}); prepare(w.params, INT32, {int(fields)});
            prepare(w.output, INT32, {rows}); prepare(w.floatOutput, FLOAT32, {rows});
            prepare(w.topK, INT8, {int(FastllmCudaTopKFirstSamplingWorkspaceBytes(rows))});
            std::vector<uint32_t> params(fields, 0);
            std::memcpy(params.data(), temperatures.data(), rows * sizeof(float));
            std::memcpy(params.data() + rows, topKs.data(), rows * sizeof(int));
            std::memcpy(params.data() + 2 * rows, topPs.data(), rows * sizeof(float));
            int *ids = (int *)(params.data() + 3 * rows);
            float *factors = (float *)(ids + rows * maxPenalty);
            std::fill(ids, ids + rows * maxPenalty, -1);
            std::fill(factors, factors + rows * maxPenalty, 1.f);
            for (int row = 0; row < rows; ++row) for (size_t j = 0; j < penalties[row].size(); ++j) {
                ids[row * maxPenalty + j] = penalties[row][j].first;
                factors[row * maxPenalty + j] = penalties[row][j].second;
            }
            FastllmCudaCopyFromHostToDevice(w.params.cudaData, params.data(), fields * sizeof(uint32_t));
            auto *gpu = (uint32_t *)w.params.cudaData;
            AssertInFastLLM(FastllmCudaTopKFirstSamplingToDeviceWithRng((float *)logits.cudaData,
                (float *)w.probs.cudaData, (float *)gpu, (int *)gpu + rows, (float *)gpu + 2 * rows,
                (int *)gpu + 3 * rows, (float *)gpu + 3 * rows + rows * maxPenalty, int(maxPenalty),
                (int *)w.output.cudaData, (float *)w.floatOutput.cudaData, rows, vocab,
                nullptr, nullptr, w.topK.cudaData, w.topK.GetBytes()), "GPU penalized sampling failed.");
            FastllmCudaCopyFromDeviceToHost(tokens, w.output.cudaData, rows * sizeof(int));
        } else {
            AssertInFastLLM(FastllmCudaTopKFirstSampling((float *)logits.cudaData,
                temperatures.data(), topKs.data(), topPs.data(), tokens, rows, vocab),
                "CUDA top-p sampling failed.");
        }
        for (int row = 0; row < rows; ++row) {
            if (masked[row].tool_call_token_mask)
                AssertInFastLLM(masked[row].AllowsToolToken(tokens[row]), "Empty tool grammar sampling support.");
        }
    }
#endif

    namespace {
        static bool NeedRepeatPenalty(const GenerationConfig &config) {
            float diff = config.repeat_penalty - 1.0f;
            return diff > 1e-6f || diff < -1e-6f;
        }

#ifdef USE_CUDA
        // The caller opts in only for pure GPU execution. All buffers belong to
        // this inference thread/device; no logits or request masks are retained.
        static bool SampleToolConstrainedCuda(Data &logits, int batch,
                const std::vector<GenerationConfig> &configs,
                const LastTokensManager &lastTokens, std::vector<int> &result) {
            if (logits.dataDevice != DataDevice::CUDA || logits.dataType != FLOAT32 ||
                logits.dims.empty() || batch <= 0) return false;
            const int vocab = logits.dims.back();
            if (vocab <= 0 || logits.Count(0) != uint64_t(batch) * vocab) return false;
            const int device = logits.dataDeviceIds.empty() ? FastllmCudaGetDevice() : logits.dataDeviceIds[0];
            FastllmCudaSetDevice(device);
            size_t bytes = FastllmCudaSampleLogitsWorkspaceBytes(batch, vocab);
            if (!bytes || (bytes + 3) / 4 > size_t(std::numeric_limits<int>::max())) return false;
            std::vector<FastllmCudaSamplingRow> rows(batch);
            std::vector<int> ids;
            std::vector<size_t> allowedOffsets(batch), repeatOffsets(batch);
            for (int b = 0; b < batch; ++b) {
                const auto &c = configs[b];
                if (!std::isfinite(c.temperature) || c.temperature <= 0.f ||
                    !std::isfinite(c.top_p) || c.top_p <= 0.f || c.top_p > 1.f ||
                    !std::isfinite(c.repeat_penalty) || c.repeat_penalty <= 0.f) return false;
                auto &row = rows[b];
                row.logits = (const float *)logits.cudaData + size_t(b) * vocab;
                row.temperature = c.temperature;
                row.topP = c.top_p;
                row.topK = std::max(1, std::min(vocab, c.top_k));
                row.policy = FastllmCudaSamplingPolicy::LLMSampling;
                allowedOffsets[b] = ids.size();
                const auto &allowed = c.tool_call_allowed_token_ids;
                // Constraint preparation already sorts the IDs; reuse that order.
                if (!std::is_sorted(allowed.begin(), allowed.end())) return false;
                ids.insert(ids.end(), std::lower_bound(allowed.begin(), allowed.end(), 0),
                           std::lower_bound(allowed.begin(), allowed.end(), vocab));
                row.allowedCount = ids.size() - allowedOffsets[b];
                // Preserve the legacy empty-candidate fallback, including its penalties.
                if (!c.tool_call_allowed_token_ids.empty() && !row.allowedCount) return false;
                repeatOffsets[b] = ids.size();
                if (NeedRepeatPenalty(c) && b < (int)lastTokens.units.size()) {
                    row.repeatPenalty = c.repeat_penalty;
                    for (int id : lastTokens.units[b].tokenSet) {
                        if (id < 0 || id >= vocab) return false;
                        if (c.last_n > 0 || ids.size() == repeatOffsets[b] || ids.back() != id)
                            ids.push_back(id);
                    }
                }
                row.repeatCount = ids.size() - repeatOffsets[b];
            }
            if (ids.size() > size_t(std::numeric_limits<int>::max())) return false;
            struct Workspace { Data ids, output, scratch; };
            static thread_local std::map<int, Workspace> workspaces;
            auto &work = workspaces[device];
            auto allocate = [&](Data &data, size_t count) {
                data.dataType = INT32;
                data.Resize({int(count)});
                data.ToDevice(DataDevice::CUDA, {device}, false);
                data.Allocate();
            };
            allocate(work.ids, std::max(size_t(1), ids.size()));
            allocate(work.output, size_t(batch) * 2);
            allocate(work.scratch, (bytes + 3) / 4);
            if (!ids.empty()) FastllmCudaCopyFromHostToDevice(work.ids.cudaData, ids.data(), ids.size() * sizeof(int));
            for (int b = 0; b < batch; ++b) {
                rows[b].allowedTokens = (int *)work.ids.cudaData + allowedOffsets[b];
                rows[b].repeatTokens = (int *)work.ids.cudaData + repeatOffsets[b];
                // Preserve the existing sampler's RNG grid; the GPU API takes [0, 1).
                rows[b].uniform = std::min(double(float(std::rand() % 10001) * .0001f),
                                           std::nextafter(1., 0.));
            }
            if (!FastllmCudaSampleLogits(rows.data(), batch, vocab,
                    (FastllmCudaSamplingResult *)work.output.cudaData,
                    work.scratch.cudaData, bytes)) return false;
            std::vector<FastllmCudaSamplingResult> sampled(batch);
            FastllmCudaCopyFromDeviceToHost(sampled.data(), work.output.cudaData,
                                           sampled.size() * sizeof(sampled[0]));
            for (const auto &sample : sampled) if (sample.error) return false;
            for (const auto &sample : sampled) result.push_back(sample.token);
            return true;
        }

        struct TensorParallelGreedyDeviceWorkspace {
            Data cudaIds;
            Data cudaScores;
            Data cudaGather;
            int *hostIds = nullptr;
            float *hostScores = nullptr;
            uint8_t *hostGather = nullptr;
            int hostCapacity = 0;
            int gatherCapacity = 0;
            void *gatherGraphExec = nullptr;
            bool gatherGraphCreateFailed = false;
            int gatherGraphRootDevice = -1;
            int gatherGraphBatch = 0;
            void *gatherGraphCudaBuffer = nullptr;
            void *gatherGraphHostBuffer = nullptr;
            std::vector<int> gatherGraphDevices;
            std::vector<const void*> gatherGraphIds;
            std::vector<const void*> gatherGraphScores;

            void ResetGatherGraph() {
                if (gatherGraphExec != nullptr) {
                    if (gatherGraphRootDevice >= 0) {
                        FastllmCudaSetDevice(gatherGraphRootDevice);
                    }
                    FastllmCudaGraphExecDestroy(gatherGraphExec);
                    gatherGraphExec = nullptr;
                }
                gatherGraphRootDevice = -1;
                gatherGraphBatch = 0;
                gatherGraphCudaBuffer = nullptr;
                gatherGraphHostBuffer = nullptr;
                gatherGraphDevices.clear();
                gatherGraphIds.clear();
                gatherGraphScores.clear();
            }

            bool GatherGraphMatches(
                    int rootDevice, int batch, void *cudaBuffer,
                    void *hostBuffer, const std::vector<int> &devices,
                    const std::vector<Data*> &ids,
                    const std::vector<Data*> &scores) const {
                if (gatherGraphExec == nullptr ||
                    gatherGraphRootDevice != rootDevice ||
                    gatherGraphBatch != batch ||
                    gatherGraphCudaBuffer != cudaBuffer ||
                    gatherGraphHostBuffer != hostBuffer ||
                    gatherGraphDevices != devices ||
                    gatherGraphIds.size() != ids.size() ||
                    gatherGraphScores.size() != scores.size()) {
                    return false;
                }
                for (size_t i = 0; i < ids.size(); ++i) {
                    if (ids[i] == nullptr || scores[i] == nullptr ||
                        gatherGraphIds[i] != ids[i]->cudaData ||
                        gatherGraphScores[i] != scores[i]->cudaData) {
                        return false;
                    }
                }
                return true;
            }

            void SetGatherGraphSignature(
                    int rootDevice, int batch, void *cudaBuffer,
                    void *hostBuffer, const std::vector<int> &devices,
                    const std::vector<Data*> &ids,
                    const std::vector<Data*> &scores) {
                gatherGraphRootDevice = rootDevice;
                gatherGraphBatch = batch;
                gatherGraphCudaBuffer = cudaBuffer;
                gatherGraphHostBuffer = hostBuffer;
                gatherGraphDevices = devices;
                gatherGraphIds.resize(ids.size());
                gatherGraphScores.resize(scores.size());
                for (size_t i = 0; i < ids.size(); ++i) {
                    gatherGraphIds[i] = ids[i]->cudaData;
                    gatherGraphScores[i] = scores[i]->cudaData;
                }
            }

            void EnsureHostCapacity(int batch) {
                if (batch <= hostCapacity && hostIds != nullptr && hostScores != nullptr) {
                    return;
                }
                if (hostIds != nullptr) {
                    FastllmCudaHostFree(hostIds);
                }
                if (hostScores != nullptr) {
                    FastllmCudaHostFree(hostScores);
                }
                hostIds = (int*)FastllmCudaHostMalloc((size_t)batch * sizeof(int));
                hostScores = (float*)FastllmCudaHostMalloc((size_t)batch * sizeof(float));
                hostCapacity = batch;
            }

            void EnsureCudaCapacity(int device, int batch) {
                FastllmCudaSetDevice(device);
                cudaIds.dataType = DataType::INT32;
                cudaIds.UpdateUnitSize();
                cudaIds.Resize({batch});
                cudaIds.dataDevice = DataDevice::CUDA;
                cudaIds.dataDeviceIds = {device};
                cudaIds.Allocate(false);
                cudaScores.dataType = DataType::FLOAT32;
                cudaScores.UpdateUnitSize();
                cudaScores.Resize({batch});
                cudaScores.dataDevice = DataDevice::CUDA;
                cudaScores.dataDeviceIds = {device};
                cudaScores.Allocate(false);
            }

            void EnsureGatherCapacity(int device, int candidates) {
                if (candidates <= gatherCapacity && cudaGather.cudaData != nullptr &&
                    hostGather != nullptr) {
                    return;
                }
                ResetGatherGraph();
                if (hostGather != nullptr) {
                    FastllmCudaHostFree(hostGather);
                    hostGather = nullptr;
                }
                FastllmCudaSetDevice(device);
                cudaGather.dataType = DataType::INT32;
                cudaGather.UpdateUnitSize();
                cudaGather.Resize({2 * candidates});
                cudaGather.dataDevice = DataDevice::CUDA;
                cudaGather.dataDeviceIds = {device};
                cudaGather.Allocate(false);
                hostGather = (uint8_t*)FastllmCudaHostMalloc(
                    (size_t)2 * candidates * sizeof(int));
                gatherCapacity = candidates;
            }
        };

        struct TensorParallelGreedyWorkspace {
            std::map<int, std::unique_ptr<TensorParallelGreedyDeviceWorkspace> > devices;

            TensorParallelGreedyDeviceWorkspace *Get(int device) {
                auto &slot = devices[device];
                if (!slot) {
                    slot.reset(new TensorParallelGreedyDeviceWorkspace());
                }
                return slot.get();
            }
        };

        static TensorParallelGreedyWorkspace &GetTensorParallelGreedyWorkspace() {
            // The scheduler thread can outlive CUDA's static teardown.  Keep this
            // tiny workspace process-lifetime, like the MultiCUDA worker pool.
            static thread_local auto *workspace = new TensorParallelGreedyWorkspace();
            return *workspace;
        }

        static void GatherTensorParallelLogitsToRoot(Data &logits) {
            if (!logits.multiDeviceData || !logits.IsTensorParallelSharded() ||
                logits.multiDeviceDatas.empty()) {
                return;
            }

            int axis = (logits.tpAxis % (int)logits.dims.size() + (int)logits.dims.size()) %
                       (int)logits.dims.size();
            AssertInFastLLM(axis == (int)logits.dims.size() - 1,
                            "Tensor-parallel logits must be sharded on the vocabulary axis.\n");
            int vocabSize = logits.dims.back();
            long long rows = logits.Count(0) / vocabSize;
            AssertInFastLLM(vocabSize > 0 && rows > 0,
                            "Tensor-parallel logits have an invalid shape.\n");

            int rootDevice = logits.multiDeviceDatas.begin()->first;
            FastllmCudaSetDevice(rootDevice);
            if (logits.cudaData != nullptr) {
                logits.FreeSpace();
            }
            logits.dataDevice = DataDevice::CUDA;
            logits.dataDeviceIds = {rootDevice};
            logits.expansionSize = 0;
            logits.expansionBytes = 0;
            logits.Allocate();

            size_t elementBytes = logits.unitSize / logits.unitSizeDiv;
            AssertInFastLLM(logits.unitSizeDiv == 1 && elementBytes > 0,
                            "Tensor-parallel logits must use a byte-aligned data type.\n");
            // Worker completion is ordered on each device's caller stream.
            // A peer copy on the root stream does not inherit the other
            // device's waits. Join those producers before reading their shards.
            static thread_local auto *sourceReady = new std::map<int, void*>();
            for (const auto &deviceData : logits.multiDeviceDatas) {
                FastllmCudaSetDevice(deviceData.first);
                void *&event = (*sourceReady)[deviceData.first];
                if (event == nullptr) event = FastllmCudaEventCreate();
                AssertInFastLLM(event != nullptr, "Cannot create TP logits readiness event.\n");
                FastllmCudaEventRecordCurrentThread(event);
            }
            FastllmCudaSetDevice(rootDevice);
            for (const auto &deviceData : logits.multiDeviceDatas) {
                FastllmCudaCurrentThreadStreamWaitEvent(sourceReady->at(deviceData.first));
            }
            std::vector<int> devices;
            for (const auto &entry : logits.multiDeviceDatas) devices.push_back(entry.first);
            const bool peerGather = FastllmCudaPeerAccessInit(devices);
            std::vector<void*> destinations, sources;
            std::vector<size_t> destPitches, sourcePitches, widths, heights;
            for (auto &deviceData : logits.multiDeviceDatas) {
                int device = deviceData.first;
                Data *local = deviceData.second;
                auto rangesIt = logits.tpRanges.find(device);
                AssertInFastLLM(local != nullptr && local->cudaData != nullptr &&
                                local->dims.size() == logits.dims.size() &&
                                rangesIt != logits.tpRanges.end(),
                                "Tensor-parallel logits are missing a local CUDA shard.\n");

                int localVocab = local->dims.back();
                int localOffset = 0;
                for (auto &range : rangesIt->second) {
                    int len = range.second - range.first;
                    AssertInFastLLM(range.first >= 0 && range.second <= vocabSize && len >= 0 &&
                                    localOffset + len <= localVocab,
                                    "Tensor-parallel logits have an invalid shard range.\n");
                    if (len > 0) {
                        auto *dest = (uint8_t*)logits.cudaData + (size_t)range.first * elementBytes;
                        auto *source = (uint8_t*)local->cudaData + (size_t)localOffset * elementBytes;
                        if (peerGather) {
                            destinations.push_back(dest); sources.push_back(source);
                            destPitches.push_back((size_t)vocabSize * elementBytes);
                            sourcePitches.push_back((size_t)localVocab * elementBytes);
                            widths.push_back((size_t)len * elementBytes); heights.push_back(rows);
                        } else {
                            FastllmCudaMemcpy2DDeviceToDeviceAuto(dest, (size_t)vocabSize * elementBytes,
                                source, (size_t)localVocab * elementBytes, (size_t)len * elementBytes,
                                rows, rootDevice, device);
                        }
                    }
                    localOffset += len;
                }
                AssertInFastLLM(localOffset == localVocab,
                                "Tensor-parallel logits shard size mismatch.\n");
            }
            // Reuse the batched copy kernel for direct peer reads. CUDA's
            // copy-engine path can crash for valid logits buffers on H20;
            // the kernel stays ordered after all shard readiness events.
            if (!destinations.empty()) {
                FastllmCudaMemcpy2DDeviceToDeviceBatch(destinations.data(), destPitches.data(),
                    sources.data(), sourcePitches.data(), widths.data(), heights.data(), destinations.size());
            }

            // Reset returns source shards to their device memory pools. Keep
            // them alive until all root-stream peer reads have completed.
            FastllmCudaSetDevice(rootDevice);
            FastllmCudaSyncCurrentThreadStream();
            logits.ResetMultiDeviceState();
            logits.dataDevice = DataDevice::CUDA;
            logits.dataDeviceIds = {rootDevice};
        }

        static bool MergeGreedyShard(const std::vector<std::pair<int, int>> &ranges,
                const int *ids, const float *scores, int vocabSize, int batch,
                std::vector<float> &bestScores, std::vector<int> &tokens) {
            for (int b = 0; b < batch; ++b) {
                int localId = ids[b];
                int localOffset = 0;
                int globalId = -1;
                for (const auto &range : ranges) {
                    int len = range.second - range.first;
                    if (localId >= localOffset && localId < localOffset + len) {
                        globalId = range.first + localId - localOffset;
                        break;
                    }
                    localOffset += len;
                }
                if (globalId < 0 || globalId >= vocabSize) {
                    return false;
                }
                if (scores[b] > bestScores[b] ||
                    (scores[b] == bestScores[b] && globalId < tokens[b])) {
                    bestScores[b] = scores[b];
                    tokens[b] = globalId;
                }
            }
            return true;
        }

        static bool SampleTensorParallelGreedyLogits(
                Data &logits, int batch, std::vector<int> &tokens,
                Data *precomputedIds, Data *precomputedScores,
                const std::map<int, void*> *precomputedReadyEvents) {
            if (!logits.multiDeviceData || !logits.IsTensorParallelSharded() ||
                logits.dataType != DataType::FLOAT32 || logits.dims.empty() ||
                batch <= 0 || logits.multiDeviceDatas.empty()) {
                return false;
            }
            int axis = (logits.tpAxis % (int)logits.dims.size() +
                        (int)logits.dims.size()) % (int)logits.dims.size();
            if (axis != (int)logits.dims.size() - 1) {
                return false;
            }

            int vocabSize = logits.dims.back();
            tokens.assign(batch, 0);
            std::vector<float> bestScores(batch, -1.0e30f);
            std::vector<int> devices;
            std::vector<Data*> locals;
            std::vector<Data*> cudaIds;
            std::vector<Data*> cudaScores;
            std::vector<int*> localIds;
            std::vector<float*> localScores;
            std::vector<TensorParallelGreedyDeviceWorkspace*> workspaces;
            bool usePrecomputed = precomputedIds != nullptr &&
                precomputedScores != nullptr &&
                precomputedIds->multiDeviceData &&
                precomputedScores->multiDeviceData;
            cudaIds.reserve(logits.multiDeviceDatas.size());
            cudaScores.reserve(logits.multiDeviceDatas.size());
            localIds.reserve(logits.multiDeviceDatas.size());
            localScores.reserve(logits.multiDeviceDatas.size());
            workspaces.reserve(logits.multiDeviceDatas.size());
            int rank = 0;
            for (const auto &deviceData : logits.multiDeviceDatas) {
                int device = deviceData.first;
                Data *local = deviceData.second;
                auto rangesIt = logits.tpRanges.find(device);
                if (local == nullptr || local->cudaData == nullptr ||
                    local->dataType != DataType::FLOAT32 || local->dims.empty() ||
                    rangesIt == logits.tpRanges.end()) {
                    return false;
                }
                int localVocab = local->dims.back();
                if (localVocab <= 0 ||
                    local->Count(0) / localVocab != (unsigned long long)batch) {
                    return false;
                }

                devices.push_back(device);
                locals.push_back(local);
                TensorParallelGreedyDeviceWorkspace *workspace =
                    GetTensorParallelGreedyWorkspace().Get(device);
                workspace->EnsureHostCapacity(batch);
                Data *candidateIds = nullptr;
                Data *candidateScores = nullptr;
                if (usePrecomputed) {
                    auto idIt = precomputedIds->multiDeviceDatas.find(device);
                    auto scoreIt = precomputedScores->multiDeviceDatas.find(device);
                    if (idIt == precomputedIds->multiDeviceDatas.end() ||
                        scoreIt == precomputedScores->multiDeviceDatas.end() ||
                        idIt->second == nullptr || scoreIt->second == nullptr ||
                        idIt->second->dataType != DataType::INT32 ||
                        scoreIt->second->dataType != DataType::FLOAT32 ||
                        idIt->second->Count(0) < (unsigned long long)batch ||
                        scoreIt->second->Count(0) < (unsigned long long)batch) {
                        usePrecomputed = false;
                    } else {
                        candidateIds = idIt->second;
                        candidateScores = scoreIt->second;
                    }
                }
                if (!usePrecomputed) {
                    workspace->EnsureCudaCapacity(device, batch);
                    candidateIds = &workspace->cudaIds;
                    candidateScores = &workspace->cudaScores;
                }
                cudaIds.push_back(candidateIds);
                cudaScores.push_back(candidateScores);
                localIds.push_back(workspace->hostIds);
                localScores.push_back(workspace->hostScores);
                workspaces.push_back(workspace);
                rank++;
            }

            // If a malformed precomputed set was detected after earlier ranks were
            // accepted, rebuild every candidate pointer from the persistent fallback.
            if (!usePrecomputed) {
                for (int r = 0; r < (int)devices.size(); ++r) {
                    workspaces[r]->EnsureCudaCapacity(devices[r], batch);
                    cudaIds[r] = &workspaces[r]->cudaIds;
                    cudaScores[r] = &workspaces[r]->cudaScores;
                }
            }

            std::vector<int> sampled(devices.size(), 0);
            bool rootGathered = usePrecomputed && precomputedReadyEvents != nullptr &&
                precomputedReadyEvents->size() >= devices.size();
            if (rootGathered) {
                for (int device : devices) {
                    auto eventIt = precomputedReadyEvents->find(device);
                    if (eventIt == precomputedReadyEvents->end() ||
                        eventIt->second == nullptr) {
                        rootGathered = false;
                        break;
                    }
                }
            }
            if (rootGathered) {
                const int rootDevice = devices.front();
                const int candidates = (int)devices.size() * batch;
                TensorParallelGreedyDeviceWorkspace *rootWorkspace = workspaces.front();
                rootWorkspace->EnsureGatherCapacity(rootDevice, candidates);
                uint8_t *cudaGather = (uint8_t*)rootWorkspace->cudaGather.cudaData;
                const size_t rankBytes = (size_t)batch * sizeof(int);
                const size_t scoreBase = (size_t)candidates * sizeof(int);
                FastllmCudaSetDevice(rootDevice);
                for (int r = 0; r < (int)devices.size(); ++r) {
                    FastllmCudaCurrentThreadStreamWaitEvent(
                        precomputedReadyEvents->at(devices[r]));
                }

                auto enqueueGatherCopies = [&]() {
                    bool ok = true;
                    for (int r = 0; r < (int)devices.size(); ++r) {
                        ok = FastllmCudaMemcpyPeerAsyncCurrentThread(
                            rootDevice, cudaGather + (size_t)r * rankBytes,
                            devices[r], cudaIds[r]->cudaData, rankBytes) && ok;
                        ok = FastllmCudaMemcpyPeerAsyncCurrentThread(
                            rootDevice,
                            cudaGather + scoreBase + (size_t)r * rankBytes,
                            devices[r], cudaScores[r]->cudaData, rankBytes) && ok;
                    }
                    if (ok) {
                        ok = FastllmCudaCopyFromDeviceToHostAsyncCurrentThread(
                            rootWorkspace->hostGather, cudaGather,
                            (size_t)2 * candidates * sizeof(int));
                    }
                    return ok;
                };

                bool gatherGraphLaunched = false;
                bool useGatherGraph = !rootWorkspace->gatherGraphCreateFailed;
                if (useGatherGraph &&
                    !rootWorkspace->GatherGraphMatches(
                        rootDevice, batch, cudaGather,
                        rootWorkspace->hostGather, devices,
                        cudaIds, cudaScores)) {
                    rootWorkspace->ResetGatherGraph();
                    void *exec = nullptr;
                    std::vector<const void*> idPointers(cudaIds.size());
                    std::vector<const void*> scorePointers(cudaScores.size());
                    for (size_t i = 0; i < cudaIds.size(); ++i) {
                        idPointers[i] = cudaIds[i]->cudaData;
                        scorePointers[i] = cudaScores[i]->cudaData;
                    }
                    // cudaMemcpyPeerAsync is not stream-capturable on every
                    // CUDA/PCIe topology.  Build explicit memcpy graph nodes
                    // instead.  Replay completion waits remain outside the
                    // graph, so this graph is only pointer-specific.
                    bool created =
                        FastllmCudaTensorParallelGreedyGatherGraphCreate(
                            rootDevice, (int)devices.size(),
                            idPointers.data(), scorePointers.data(),
                            cudaGather, rootWorkspace->hostGather,
                            rankBytes, scoreBase,
                            (size_t)2 * candidates * sizeof(int), &exec);
                    if (created && exec != nullptr) {
                        rootWorkspace->gatherGraphExec = exec;
                        rootWorkspace->SetGatherGraphSignature(
                            rootDevice, batch, cudaGather,
                            rootWorkspace->hostGather, devices,
                            cudaIds, cudaScores);
                    } else {
                        FastllmCudaGraphExecDestroy(exec);
                        rootWorkspace->gatherGraphCreateFailed = true;
                        std::fprintf(stderr,
                            "[Fastllm] TP greedy gather CUDA graph unavailable; "
                            "using async-copy fallback (%s).\n",
                            FastllmCudaGraphLastError());
                        std::fflush(stderr);
                    }
                }
                if (useGatherGraph && rootWorkspace->gatherGraphExec != nullptr) {
                    gatherGraphLaunched =
                        FastllmCudaGraphLaunch(rootWorkspace->gatherGraphExec);
                    if (!gatherGraphLaunched) {
                        rootWorkspace->ResetGatherGraph();
                        rootWorkspace->gatherGraphCreateFailed = true;
                    }
                }
                if (!gatherGraphLaunched) {
                    rootGathered = enqueueGatherCopies();
                }
                FastllmCudaSyncCurrentThreadStream();
                rootGathered = gatherGraphLaunched || rootGathered;
                if (rootGathered) {
                    int *gatheredIds = (int*)rootWorkspace->hostGather;
                    float *gatheredScores = (float*)(
                        rootWorkspace->hostGather + scoreBase);
                    for (int r = 0; r < (int)devices.size(); ++r) {
                        localIds[r] = gatheredIds + (size_t)r * batch;
                        localScores[r] = gatheredScores + (size_t)r * batch;
                        sampled[r] = 1;
                    }
                }
            }
            std::function<void(int, int)> sampleLocal = [&](int rank, int device) {
                Data *local = locals[rank];
                int localVocab = local->dims.back();
                sampled[rank] = usePrecomputed || FastllmCudaGreedySamplingWithScores(
                    (float*)local->cudaData, (int*)cudaIds[rank]->cudaData,
                    (float*)cudaScores[rank]->cudaData, batch, localVocab);
                if (!sampled[rank]) {
                    return;
                }
                FastllmCudaCopyFromDeviceToHost(
                    localIds[rank], cudaIds[rank]->cudaData,
                    (size_t)batch * sizeof(int));
                FastllmCudaCopyFromDeviceToHost(
                    localScores[rank], cudaScores[rank]->cudaData,
                    (size_t)batch * sizeof(float));
            };
            if (!rootGathered) {
                if (!MultiCudaRunDeviceCallbacks(devices, sampleLocal)) {
                    for (int r = 0; r < (int)devices.size(); ++r) {
                        FastllmCudaSetDevice(devices[r]);
                        sampleLocal(r, devices[r]);
                    }
                }
            }
            if (!std::all_of(sampled.begin(), sampled.end(),
                             [](int state) { return state != 0; })) {
                return false;
            }

            for (int r = 0; r < (int)devices.size(); ++r)
                if (!MergeGreedyShard(logits.tpRanges.at(devices[r]), localIds[r], localScores[r],
                                     vocabSize, batch, bestScores, tokens)) return false;
            return true;
        }
#endif
    }

    struct LogitsDebugOptions {
        bool printLogits = false;
        std::string dumpPath;
    };

    static bool IsLogitsEnvEnabled(const char *v) {
        return v != nullptr && v[0] != '\0' && !(v[0] == '0' && v[1] == '\0');
    }

    static const LogitsDebugOptions &GetLogitsDebugOptions() {
        static const LogitsDebugOptions options = []() {
            LogitsDebugOptions ret;
            ret.printLogits = GetFastllmEnv().printLogits ||
                              IsLogitsEnvEnabled(std::getenv("FASTLLM_PRINT_LOGITS"));
            const char *path = std::getenv("FASTLLM_DSV4_DUMP_LOGITS");
            if (path != nullptr) {
                ret.dumpPath = path;
            }
            return ret;
        }();
        return options;
    }

    static bool ShouldPrintLogits() {
        return GetLogitsDebugOptions().printLogits;
    }

    static const std::string &LogitsDumpPath() {
        return GetLogitsDebugOptions().dumpPath;
    }

    static void DumpLogitsIfNeeded(Data &logits) {
        bool needPrint = ShouldPrintLogits();
        if (!needPrint) {
            return;
        }
        logits.ToDevice(DataDevice::CPU);
        float *p = (float*)logits.cpuData;
        uint64_t count = logits.Count(0);
    }

#ifdef USE_CUDA
    static bool CanSampleShardedGreedy(const Data &logits, int batch,
            const std::vector<GenerationConfig> &configs) {
        if (!logits.IsTensorParallelSharded() || ShouldPrintLogits() || int(configs.size()) != batch) return false;
        return std::all_of(configs.begin(), configs.end(), [](const GenerationConfig &config) {
            return config.IsSimpleGreedy() && config.output_token_least <= 0 && !config.output_logits;
        });
    }

    bool TrySamplePublishedGreedy(Data &logits, int batch,
            const std::vector<GenerationConfig> &configs, const std::map<int, void *> &published,
            const std::map<int, void *> &events, std::vector<int> &tokens) {
        // Each mapped row is published by the original per-rank argmax kernel.
        // Completion also makes full logits safe for a non-greedy fallback.
        for (const auto &entry : events) FastllmCudaEventSynchronize(entry.second);
        if (!CanSampleShardedGreedy(logits, batch, configs) || logits.dims.empty() ||
            published.size() != logits.multiDeviceDatas.size() || events.size() != published.size())
            return false;
        tokens.assign(batch, 0);
        std::vector<float> best(batch, -1.0e30f);
        for (const auto &entry : published) {
            auto ranges = logits.tpRanges.find(entry.first);
            if (ranges == logits.tpRanges.end() || !entry.second || !events.count(entry.first)) return false;
            const auto *ids = static_cast<const int *>(entry.second);
            if (!MergeGreedyShard(ranges->second, ids, reinterpret_cast<const float *>(ids + batch),
                                  logits.dims.back(), batch, best, tokens)) return false;
        }
        return true;
    }
#endif

    void LLMSamplingBlock (
        basellm *model,
        Data *hiddenStates,
        Data *normWeight,
        Data *lmHeadWeight,
        float rms_norm_eps,
        int batch,
        bool all1,
        const std::vector<int> &seqLens,
        std::vector<std::pair<Data*, Data*>> &pastKeyValues,
        const std::vector<GenerationConfig> &generationConfigs,
        const LastTokensManager &lastTokens,
        std::vector<std::vector<float>*> *retLogits,
        std::vector<int> &lastRet,
        Data *precomputedLogits,
        Data *precomputedGreedyIds,
        Data *precomputedGreedyScores,
        const std::map<int, void*> *precomputedReadyEvents,
        bool preservePrecomputedLogits,
        float logitMultiplier, float softcap
    ) {
        Data ownedLogits;
        Data &sourceLogits = precomputedLogits == nullptr ? ownedLogits : *precomputedLogits;
        std::vector<Data> curLogits;
        curLogits.resize(batch);

        if (precomputedLogits == nullptr) {
            if (!all1) {
                hiddenStates->ResetMultiDeviceState();
                int total = 0;
                std::vector<Data> lastToks;
                std::vector<Data*> lastTokPointers;
                lastToks.resize(seqLens.size());
                for (int b = 0; b < (int)seqLens.size(); b++) {
                    Split(*hiddenStates, 1, total + seqLens[b] - 1, total + seqLens[b], lastToks[b]);
                    total += seqLens[b];
                    lastTokPointers.push_back(&lastToks[b]);
                }
                CatBatch(lastTokPointers, 1, *hiddenStates);
            }

            RMSNorm(*hiddenStates, *normWeight, rms_norm_eps, *hiddenStates);
            Linear(*hiddenStates, *lmHeadWeight, *GetEmptyData(), sourceLogits);
            ToDataType(sourceLogits, DataType::FLOAT32);
            if (softcap > 0) {
#ifdef USE_CUDA
                if (sourceLogits.dataDevice == DataDevice::CUDA) {
                    FastllmCudaSoftcapLogits((float *)sourceLogits.cudaData, sourceLogits.Count(0), logitMultiplier, softcap);
                } else
#endif
                {
                    float *p = (float *)sourceLogits.cpuData;
                    for (size_t i = 0; i < sourceLogits.Count(0); ++i)
                        p[i] = softcap * std::tanh(p[i] * logitMultiplier / softcap);
                }
            }
        } else {
            AssertInFastLLM(sourceLogits.dataType == DataType::FLOAT32,
                            "Precomputed sampling logits must use FLOAT32.\n");
        }
#ifdef USE_CUDA
        if (CanSampleShardedGreedy(sourceLogits, batch, generationConfigs) &&
            SampleTensorParallelGreedyLogits(
                sourceLogits, batch, lastRet,
                precomputedGreedyIds, precomputedGreedyScores,
                precomputedReadyEvents)) {
            return;
        }
#endif
        Data *mutableLogits = &sourceLogits;
        if (preservePrecomputedLogits && precomputedLogits != nullptr) {
#ifdef USE_CUDA
            if (sourceLogits.multiDeviceData && sourceLogits.IsTensorParallelSharded()) {
                std::vector<int> devices;
                for (const auto &entry : sourceLogits.multiDeviceDatas) devices.push_back(entry.first);
                AssertInFastLLM(MultiCudaCopyShardedActivation(ownedLogits,
                    sourceLogits, devices, true), "Cannot copy preserved sampling logits.\n");
            } else
#endif
            {
                ownedLogits.CopyFrom(sourceLogits);
            }
            mutableLogits = &ownedLogits;
        }
        Data &logits = *mutableLogits;
#ifdef USE_CUDA
        GatherTensorParallelLogitsToRoot(logits);
#endif

        bool allSimple = true, needLogits = false, needRepeatPenalty = false, needToolNameMask = false;
        int maxTopK = 1;
        for (int b = 0; b < batch; b++) {
            if (!generationConfigs[b].IsSimpleGreedy()) {
                allSimple = false;
                break;
            }
        }
        for (int b = 0; b < batch; b++) {
            needLogits |= generationConfigs[b].output_logits;
            needRepeatPenalty |= NeedRepeatPenalty(generationConfigs[b]);
            needToolNameMask |= !generationConfigs[b].tool_call_allowed_token_ids.empty();
            maxTopK = std::max(maxTopK, generationConfigs[b].top_k);
        }

        model->ResetLogitsOfEOS(batch, &logits, pastKeyValues, generationConfigs);
        DumpLogitsIfNeeded(logits);
        if (ShouldPrintLogits()) {
            printf("LLMSamplingBlock logits:\n");
            logits.Print();
        }

#ifdef USE_CUDA
        if (needToolNameMask && !needLogits && model->UseGpuToolCallConstraints() &&
            SampleToolConstrainedCuda(logits, batch, generationConfigs, lastTokens, lastRet)) {
            return;
        }
#endif

        if (allSimple && !needLogits) {
            Data topk;
            TopK(logits, topk, 1);
            topk.ToDevice(DataDevice::CPU);
            float *topkData = (float*)topk.cpuData;
            for (int b = 0; b < batch; b++) {
                lastRet.push_back((int) (topkData[0] + 1e-3));
                topkData += topk.Count(2);
            }
        } else if (!needLogits && !needToolNameMask) {
            if (needRepeatPenalty) {
                int maxTokenSetSize = 0;
                for (int b = 0; b < batch; b++) {
                    maxTokenSetSize = std::max(maxTokenSetSize, (int)lastTokens.units[b].tokenSet.size());
                }
                std::vector<float> penaltyData(batch * maxTokenSetSize, -100.0f);
                std::vector<float> penaltyScaleData(batch, 1.0f);
                for (int b = 0; b < batch; b++) {
                    int curId = 0;
                    for (int i : lastTokens.units[b].tokenSet) {
                        penaltyData[b * maxTokenSetSize + curId] = i;
                        curId++;
                    }
                    penaltyScaleData[b] = generationConfigs[b].repeat_penalty;
                }
                Data penalty, penaltyScale;
                penalty.CopyFrom(Data(DataType::FLOAT32, {batch, maxTokenSetSize}, penaltyData));
                penaltyScale.CopyFrom(Data(DataType::FLOAT32, {batch}, penaltyScaleData));
                RepeatPenalty(logits, penalty, penaltyScale);
            }
#ifdef USE_CUDA
            if (logits.dataDevice == DataDevice::CUDA) {
                int vocabSize = logits.dims.back();
                std::vector<int> topKArr(batch);
                std::vector<float> topPArr(batch), tempArr(batch);
                std::vector<int> outputIds(batch);
                for (int b = 0; b < batch; b++) {
                    topKArr[b] = generationConfigs[b].top_k;
                    topPArr[b] = generationConfigs[b].top_p;
                    tempArr[b] = generationConfigs[b].temperature;
                }
                FastllmCudaTopKTopPSampling(
                    (float *)logits.cudaData, tempArr.data(),
                    topKArr.data(), topPArr.data(),
                    outputIds.data(),
                    batch, vocabSize);
                for (int b = 0; b < batch; b++) {
                    lastRet.push_back(outputIds[b]);
                }
            } else
#endif
            {
                Data topk;
                TopK(logits, topk, maxTopK);
                topk.ToDevice(DataDevice::CPU);
                for (int b = 0; b < batch; b++) {
                    lastRet.push_back(LLMSamplingOnly(topk, b, generationConfigs[b]));
                }
            }
        } else {
            std::vector<Data*> pointersK(batch);
            for (int b = 0; b < batch; b++) {
                pointersK[b] = &curLogits[b];
            }
            SplitBatch(logits, 1, batch, pointersK);

            for (int b = 0; b < batch; b++) {
                Data &curLogit = curLogits[b];
                if (generationConfigs[b].output_logits && retLogits != nullptr && (*retLogits)[b] != nullptr) {
                    curLogit.ToDevice(DataDevice::CPU);
                    (*retLogits)[b]->resize(curLogit.Count(0));
                    memcpy((float*)(*retLogits)[b]->data(), (float*)curLogit.cpuData, curLogit.GetBytes());
                }
                if (generationConfigs[b].IsSimpleGreedy()) {
                    Data topk;
                    TopK(curLogit, topk, 1);
                    topk.ToDevice(DataDevice::CPU);
                    lastRet.push_back((int) (((float *) topk.cpuData)[0] + 1e-3));
                } else {
                    LastTokensUnit emptyUnit;
                    const LastTokensUnit &unit =
                            b < (int)lastTokens.units.size() ? lastTokens.units[b] : emptyUnit;
                    lastRet.push_back(LLMSampling(curLogit, 0, generationConfigs[b], unit));
                }
            }
        }
    }
}
