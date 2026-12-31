#include "qwen_dflash_runtime.h"
#include <random>
#include "utils/qwen38_hybrid.h"
#include <climits>
//
// Qwen4-Exp / Qwen3.8-Flash-Next text model.
//
// The implementation intentionally lives outside qwen3_next.cpp.  Qwen4-Exp
// changes the residual topology (four hyper-connection streams), uses separate
// GDN projections, and adds a very large sharded per-layer embedding (PLE).
// Keeping those rules here prevents checkpoint-specific branches from leaking
// into the established Qwen3-Next path.
//

#include "qwen4_exp.h"
#ifdef USE_CUDA
#include "devices/cuda/qwen4-decode-fusion.h"
#include "devices/cuda/fastllm-cuda-gguf-projections.h"
#endif
#include "utils/dflash_sampling.h"
#include "utils/adaptive_draft.h"
#include "qwen4_exp_execution.h"
#include "qwen4_exp_graph.h"
#include "qwen4_exp_qsa.h"
#include "qwen4_exp_tp.h"
#include "qwen4_exp_hybrid.h"
#include "models/qwen4_paged_cache.h"

#include "devices/cpu/alivethreadpool.h"
#include "devices/disk/diskdevice.h"
#include "executor.h"
#include "gguf.h"
#include "json11.hpp"
#include "utils.h"
#include "moe_cache_config.h"
#include "utils/cuda_cache_budget.h"
#include "utils/recurrent_prefix_cache.h"

#ifdef USE_CUDA
#include "devices/cuda/qwen4-fusion-backend.h"
#include "devices/cuda/fastllm-moe-exchange.h"
#include "devices/cuda/qwen4-qsa-workspace.h"
#include "devices/cuda/cudaworkspace.h"
#include "fastllm-cuda.cuh"
#include "devices/cuda/fastllm-cuda-graph-workspace.h"
#include "devices/cuda/fastllm-splitk-workspace.h"
#include "devices/cuda/fastllm-prefill-workspace.h"
#include "fastllm-cuda-mtp.cuh"
#include "devices/cuda/fastllm-cuda-sampling.h"
#ifndef USE_ROCM
#include "devices/cuda/fastllm-cuda-vision.h"
#include "devices/cuda/fastllm-cuda-moe-policy.h"
#include "devices/cuda/fastllm-cuda-moe-activation.h"
#include "devices/cuda/fastllm-cuda-device-scope.h"
#include "devices/cuda/fastllm-cuda-moe-prefill.h"
#include "devices/cuda/fastllm-moe-prefetch.h"
#endif
#include "fastllm-multicuda.cuh"
#endif
#ifdef USE_NUMAS
#include "devices/numas/numasdevice.h"
#endif
#ifdef USE_TFACC
#include "fastllm-tfacc.h"
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstring>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <limits>
#include <numeric>
#include <optional>
#include <set>
#include <sstream>
#include <stdexcept>
#include <tuple>
#include <utility>
#if defined(__GLIBC__)
#include <malloc.h>
#endif

#ifdef USE_CUDA
bool FastllmCudaQwen4MaskEosLogits(
    float *logits, int rows, int vocab, const int *eosIds, int count, uint32_t rowMask);
#endif

namespace fastllm {
#ifdef USE_NUMAS
    void RegisterNumas(fastllm::Data *data, std::string weightType);
#endif
#ifdef USE_CUDA
    void FastllmCudaMergeMOEClearGraphUnsafeFallbackFlag();
    bool FastllmCudaMergeMOEUsedGraphUnsafeFallback();
#endif

#ifdef USE_CUDA
    namespace {
        bool Qwen4HasDraftEmbedding(const WeightMap &weights, const std::string &prefix, int width) {
            const auto it = weights.weight.find(prefix + "embed_tokens.weight");
            if (it == weights.weight.end()) return false;
            const Data &table = it->second;
            return !table.lockInCPU && table.dataDevice == CUDA && table.cudaData && !table.multiDeviceData &&
                (table.dataType == BFLOAT16 || table.dataType == FLOAT16 || table.dataType == FLOAT32) &&
                table.dims.size() == 2 && table.dims[1] == width;
        }

        struct Qwen4DraftCaptureScope {
            bool previous = FastllmCudaGraphSetManagedCaptureOnly(false);
            ~Qwen4DraftCaptureScope() { FastllmCudaGraphSetManagedCaptureOnly(previous); }
        };
    }
#endif

    const std::string Qwen4ExpModel::languagePrefix = "model.language_model.";
    const std::string Qwen4ExpModel::visualPrefix = "model.visual.";
    thread_local bool qwen4ThreadTpExecution = false;

    // Attention projections only read these activations. Borrow a dense tensor
    // already in the requested dtype instead of replacing a cast with a copy.
    void Qwen4AttentionInput(const Data &input, Data &output, DataType type) {
        bool dense = input.strides.size() == input.dims.size();
        uint64_t stride = 1;
        for (int i = int(input.dims.size()) - 1; i >= 0 && dense; --i) {
            dense = input.dims[i] > 0 && (input.dims[i] == 1 || input.strides[i] == stride);
            stride *= input.dims[i];
        }
        if (input.dataType == type && dense && !input.kvMemConfig && !input.kvStorageOwner &&
            (input.dataDevice == CPU || input.dataDevice == CUDA)) {
            output.FakeFrom(input, 0); output.Resize(input.dims);
        } else ToDataType(input, output, type);
    }

    static inline int Qwen4ClampInt(int value, int low, int high) {
        return std::max(low, std::min(value, high));
    }

    static float Qwen4BicubicWeight(float x) {
        const float a = -0.75f;
        x = std::fabs(x);
        if (x <= 1.0f) {
            return ((a + 2.0f) * x - (a + 3.0f)) * x * x + 1.0f;
        }
        if (x < 2.0f) {
            return ((a * x - 5.0f * a) * x + 8.0f * a) * x - 4.0f * a;
        }
        return 0.0f;
    }

    static void Qwen4ResizeRgbFrameBicubic(
            const float *source, int sourceHeight, int sourceWidth,
            int targetHeight, int targetWidth, std::vector<float> &target) {
        target.resize((size_t)targetHeight * targetWidth * 3);
        if (sourceHeight == targetHeight && sourceWidth == targetWidth) {
            std::memcpy(target.data(), source,
                        (size_t)sourceHeight * sourceWidth * 3 * sizeof(float));
            return;
        }
        const float scaleY = (float)sourceHeight / targetHeight;
        const float scaleX = (float)sourceWidth / targetWidth;
        for (int y = 0; y < targetHeight; y++) {
            const float sourceY = ((float)y + 0.5f) * scaleY - 0.5f;
            const int baseY = (int)std::floor(sourceY);
            float weightsY[4];
            int indicesY[4];
            for (int offset = 0; offset < 4; offset++) {
                indicesY[offset] = Qwen4ClampInt(
                    baseY + offset - 1, 0, sourceHeight - 1);
                weightsY[offset] = Qwen4BicubicWeight(
                    sourceY - (float)(baseY + offset - 1));
            }
            for (int x = 0; x < targetWidth; x++) {
                const float sourceX = ((float)x + 0.5f) * scaleX - 0.5f;
                const int baseX = (int)std::floor(sourceX);
                float weightsX[4];
                int indicesX[4];
                for (int offset = 0; offset < 4; offset++) {
                    indicesX[offset] = Qwen4ClampInt(
                        baseX + offset - 1, 0, sourceWidth - 1);
                    weightsX[offset] = Qwen4BicubicWeight(
                        sourceX - (float)(baseX + offset - 1));
                }
                float pixel[3] = {0.0f, 0.0f, 0.0f};
                for (int ky = 0; ky < 4; ky++) {
                    for (int kx = 0; kx < 4; kx++) {
                        const float weight = weightsY[ky] * weightsX[kx];
                        const float *sourcePixel = source +
                            ((size_t)indicesY[ky] * sourceWidth +
                             indicesX[kx]) * 3;
                        for (int channel = 0; channel < 3; channel++) {
                            pixel[channel] += sourcePixel[channel] * weight;
                        }
                    }
                }
                float *targetPixel = target.data() +
                    ((size_t)y * targetWidth + x) * 3;
                for (int channel = 0; channel < 3; channel++) {
                    targetPixel[channel] = std::max(
                        0.0f, std::min(255.0f, pixel[channel]));
                }
            }
        }
    }

    static void Qwen4BuildVisionPatches(
            const float *rawData, int sourceFrames,
            int sourceHeight, int sourceWidth,
            int gridT, int gridH, int gridW,
            int patchSize, int temporalPatchSize, int mergeSize,
            const std::vector<float> &imageMean,
            const std::vector<float> &imageStd,
            std::vector<float> &patches,
            std::vector<float> &positionH,
            std::vector<float> &positionW) {
        AssertInFastLLM(
            sourceFrames > 0 && sourceHeight > 0 && sourceWidth > 0,
            "Qwen4-Exp raw media shape is invalid.");
        AssertInFastLLM(gridT > 0 && gridH > 0 && gridW > 0,
                        "Qwen4-Exp grid_thw must be positive.");
        AssertInFastLLM(
            gridH % mergeSize == 0 && gridW % mergeSize == 0,
            "Qwen4-Exp vision grid must be divisible by spatial_merge_size.");
        AssertInFastLLM(
            gridT == (sourceFrames + temporalPatchSize - 1) /
                         temporalPatchSize,
            "Qwen4-Exp grid_thw does not match the sampled frame count.");

        const int targetHeight = gridH * patchSize;
        const int targetWidth = gridW * patchSize;
        std::vector<float> resizedFrames(
            (size_t)sourceFrames * targetHeight * targetWidth * 3);
        for (int frame = 0; frame < sourceFrames; frame++) {
            std::vector<float> resized;
            Qwen4ResizeRgbFrameBicubic(
                rawData + (size_t)frame * sourceHeight * sourceWidth * 3,
                sourceHeight, sourceWidth, targetHeight, targetWidth, resized);
            std::memcpy(
                resizedFrames.data() +
                    (size_t)frame * targetHeight * targetWidth * 3,
                resized.data(),
                (size_t)targetHeight * targetWidth * 3 * sizeof(float));
        }

        const int patchDim =
            3 * temporalPatchSize * patchSize * patchSize;
        const int patchCount = gridT * gridH * gridW;
        patches.clear();
        positionH.clear();
        positionW.clear();
        patches.reserve((size_t)patchCount * patchDim);
        positionH.reserve(patchCount);
        positionW.reserve(patchCount);

        const int blockHeight = gridH / mergeSize;
        const int blockWidth = gridW / mergeSize;
        for (int time = 0; time < gridT; time++) {
            for (int blockH = 0; blockH < blockHeight; blockH++) {
                for (int blockW = 0; blockW < blockWidth; blockW++) {
                    for (int mergeH = 0; mergeH < mergeSize; mergeH++) {
                        for (int mergeW = 0; mergeW < mergeSize; mergeW++) {
                            const int patchH = blockH * mergeSize + mergeH;
                            const int patchW = blockW * mergeSize + mergeW;
                            positionH.push_back((float)patchH);
                            positionW.push_back((float)patchW);
                            for (int channel = 0; channel < 3; channel++) {
                                for (int temporal = 0;
                                     temporal < temporalPatchSize; temporal++) {
                                    const int sourceFrame = std::min(
                                        time * temporalPatchSize + temporal,
                                        sourceFrames - 1);
                                    const float *frame = resizedFrames.data() +
                                        (size_t)sourceFrame * targetHeight *
                                            targetWidth * 3;
                                    for (int y = 0; y < patchSize; y++) {
                                        for (int x = 0; x < patchSize; x++) {
                                            const float pixel = frame[
                                                ((size_t)(patchH * patchSize + y) *
                                                     targetWidth +
                                                 patchW * patchSize + x) * 3 +
                                                channel];
                                            patches.push_back(
                                                (pixel / 255.0f -
                                                 imageMean[channel]) /
                                                imageStd[channel]);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    static void Qwen4BuildInterpolatedPositionEmbedding(
            const float *embeddingWeight, int hiddenSize,
            int gridPerSide, int gridT, int gridH, int gridW,
            int mergeSize, std::vector<float> &output) {
        AssertInFastLLM(
            gridH % mergeSize == 0 && gridW % mergeSize == 0,
            "Qwen4-Exp position interpolation needs merged grid alignment.");
        std::vector<float> heightIndices(gridH);
        std::vector<float> widthIndices(gridW);
        for (int index = 0; index < gridH; index++) {
            heightIndices[index] = gridH > 1
                ? (float)index * (gridPerSide - 1) / (gridH - 1) : 0.0f;
        }
        for (int index = 0; index < gridW; index++) {
            widthIndices[index] = gridW > 1
                ? (float)index * (gridPerSide - 1) / (gridW - 1) : 0.0f;
        }

        std::vector<float> spatial(
            (size_t)gridH * gridW * hiddenSize, 0.0f);
        for (int height = 0; height < gridH; height++) {
            const int lowH = (int)std::floor(heightIndices[height]);
            const int highH = std::min(lowH + 1, gridPerSide - 1);
            const float fractionH = heightIndices[height] - lowH;
            for (int width = 0; width < gridW; width++) {
                const int lowW = (int)std::floor(widthIndices[width]);
                const int highW = std::min(lowW + 1, gridPerSide - 1);
                const float fractionW = widthIndices[width] - lowW;
                const float highHigh = fractionH * fractionW;
                const float highLow = fractionH - highHigh;
                const float lowHigh = fractionW - highHigh;
                const float lowLow = 1.0f - fractionH - lowHigh;
                const float *v00 = embeddingWeight +
                    ((size_t)lowH * gridPerSide + lowW) * hiddenSize;
                const float *v01 = embeddingWeight +
                    ((size_t)lowH * gridPerSide + highW) * hiddenSize;
                const float *v10 = embeddingWeight +
                    ((size_t)highH * gridPerSide + lowW) * hiddenSize;
                const float *v11 = embeddingWeight +
                    ((size_t)highH * gridPerSide + highW) * hiddenSize;
                float *destination = spatial.data() +
                    ((size_t)height * gridW + width) * hiddenSize;
                for (int column = 0; column < hiddenSize; column++) {
                    destination[column] =
                        v00[column] * lowLow + v01[column] * lowHigh +
                        v10[column] * highLow + v11[column] * highHigh;
                }
            }
        }

        output.clear();
        output.reserve((size_t)gridT * gridH * gridW * hiddenSize);
        for (int time = 0; time < gridT; time++) {
            (void)time;
            for (int blockH = 0; blockH < gridH / mergeSize; blockH++) {
                for (int blockW = 0; blockW < gridW / mergeSize; blockW++) {
                    for (int mergeH = 0; mergeH < mergeSize; mergeH++) {
                        for (int mergeW = 0; mergeW < mergeSize; mergeW++) {
                            const int height = blockH * mergeSize + mergeH;
                            const int width = blockW * mergeSize + mergeW;
                            const float *source = spatial.data() +
                                ((size_t)height * gridW + width) * hiddenSize;
                            output.insert(output.end(), source,
                                          source + hiddenSize);
                        }
                    }
                }
            }
        }
    }

#ifdef USE_CUDA
        struct Qwen4QsaMirrorCompletion {
            int device = FastllmCudaGetDevice();
            void *event = FastllmCudaEventCreate();
            ~Qwen4QsaMirrorCompletion() {
                const int previous = FastllmCudaGetDevice();
                FastllmCudaSetDevice(device);
                FastllmCudaEventDestroy(event);
                FastllmCudaSetDevice(previous);
            }
        };

        Qwen4ExpModel::QsaHostMirrorTransfer::Batch::~Batch() { Flush(); }
        void Qwen4ExpModel::QsaHostMirrorTransfer::Batch::Flush() {
            if (devices.empty()) return;
            const int previous = FastllmCudaGetDevice();
            for (auto &item : devices) {
                auto &group = item.second;
                if (group.destinations.empty()) continue;
                FastllmCudaSetDevice(item.first);
                AssertInFastLLM(FastllmCudaBatchCopyFromDeviceToDeviceAsyncCurrentThread(
                    group.destinations.data(), group.sources.data(), group.sizes.data(),
                    (int)group.sizes.size()), "Qwen4 QSA mapped mirror batch failed.");
                FastllmCudaEventRecordCurrentThread(group.completion->event);
            }
            devices.clear();
            FastllmCudaSetDevice(previous);
        }

        Qwen4ExpModel::QsaHostMirrorTransfer::~QsaHostMirrorTransfer() {
            Release();
        }

        void Qwen4ExpModel::QsaHostMirrorTransfer::Prepare(const std::vector<float> &rawKeys,
                     const std::vector<float> &positions,
                     int expectedRows, int rowWidth) {
            AssertInFastLLM(
                expectedRows >= 0 && rowWidth > 0,
                "Qwen4-Exp QSA host mirror received an invalid history shape.");
            if (committedRows == expectedRows) {
                AssertInFastLLM(
                    committedRows == 0 || headDim == rowWidth,
                    "Qwen4-Exp QSA host mirror changed its row width.");
                return;
            }
            AssertInFastLLM(
                rawKeys.size() >= (size_t)expectedRows * rowWidth &&
                    positions.size() >= (size_t)expectedRows,
                "Qwen4-Exp QSA host mirror cannot recover its CUDA history.");
            EnsureCapacity(expectedRows, rowWidth);
            Synchronize();
            if (expectedRows > 0) {
                std::memcpy(rawStorage, rawKeys.data(),
                            (size_t)expectedRows * rowWidth * sizeof(float));
                std::memcpy(positionStorage, positions.data(),
                            (size_t)expectedRows * sizeof(float));
            }
            committedRows = expectedRows;
            headDim = rowWidth;
        }

        void Qwen4ExpModel::QsaHostMirrorTransfer::ReserveForPrefill(
                int promptRows, int outputLimit, int rowWidth) {
            const int decodeRows = outputLimit > 0
                ? std::min(outputLimit - 1, kQwen4DenseCacheMaxGrowth)
                : kQwen4DenseCacheMaxGrowth;
            const int rows = (int)std::min<int64_t>(
                (int64_t)promptRows + decodeRows, std::numeric_limits<int>::max());
            EnsureCapacity(Qwen4RoundUpCacheCapacity(rows, 4096), rowWidth);
        }

        void Qwen4ExpModel::QsaHostMirrorTransfer::Materialize(std::vector<float> &rawKeys,
                         std::vector<float> &positions, int rows) {
            Synchronize();
            rows = rows < 0 ? committedRows : std::min(rows, committedRows);
            if (rows == 0) {
                rawKeys.clear();
                positions.clear();
                return;
            }
            rawKeys.assign(rawStorage,
                           rawStorage + (size_t)rows * headDim);
            positions.assign(positionStorage,
                             positionStorage + rows);
        }

        void Qwen4ExpModel::QsaHostMirrorTransfer::MarkDeviceSynchronized() {
            pending = false;
        }

        void Qwen4ExpModel::QsaHostMirrorTransfer::Rollback(int rows, Batch *batch) {
            AssertInFastLLM(
                rows >= 0 && rows <= committedRows,
                "Qwen4-Exp QSA host mirror cannot roll forward.");
            if (batch && pending && completion && !batch->synced.insert(completion.get()).second) {
                pending = false;
            } else {
                Synchronize();
            }
            committedRows = rows;
        }

        void Qwen4ExpModel::QsaHostMirrorTransfer::Queue(const Data &rawKeys,
                   const Data &positions,
                   int previousRows, int rowCount, int rowWidth, Batch *batch) {
            AssertInFastLLM(
                committedRows == previousRows && rowCount > 0 &&
                rowWidth > 0 &&
                rawKeys.dataDevice == DataDevice::CUDA &&
                rawKeys.cudaData != nullptr &&
                positions.dataDevice == DataDevice::CUDA &&
                positions.cudaData != nullptr,
                "Qwen4-Exp QSA host mirror received an invalid CUDA append.");
            AssertInFastLLM(
                committedRows == 0 || headDim == rowWidth,
                "Qwen4-Exp QSA host mirror changed its row width.");
            const int nextDevice = rawKeys.dataDeviceIds.empty()
                ? FastllmCudaGetDevice() : rawKeys.dataDeviceIds[0];
            if (device >= 0 && device != nextDevice) {
                Synchronize();
                FastllmCudaSetDevice(device);
                completion.reset();
                FastllmCudaSetDevice(nextDevice);
                mappedRaw = static_cast<float *>(FastllmCudaHostDevicePointer(rawStorage));
                mappedPositions = static_cast<float *>(FastllmCudaHostDevicePointer(positionStorage));
            }
            device = nextDevice;
            FastllmCudaSetDevice(device);
            if (batch && rowCapacity < previousRows + rowCount) batch->Flush();
            EnsureCapacity(previousRows + rowCount, rowWidth);
            if (batch && mappedRaw && mappedPositions) {
                auto &group = batch->devices[device];
                if (pending && group.waited.insert(completion.get()).second)
                    FastllmCudaCurrentThreadStreamWaitEvent(completion->event);
                if (!group.completion) {
                    group.completion = completion ? completion
                        : std::make_shared<Qwen4QsaMirrorCompletion>();
                }
                // Subsequent appends in this batch are ordered by its single
                // launch; don't wait on an event that it has yet to record.
                group.waited.insert(group.completion.get());
                completion = group.completion;
                group.destinations.push_back(mappedRaw + (size_t)previousRows * rowWidth);
                group.sources.push_back(rawKeys.cudaData);
                group.sizes.push_back((size_t)rowCount * rowWidth * sizeof(float));
                group.destinations.push_back(mappedPositions + previousRows);
                group.sources.push_back(positions.cudaData);
                group.sizes.push_back((size_t)rowCount * sizeof(float));
                committedRows += rowCount;
                headDim = rowWidth;
                pending = true;
                return;
            }
            // The ordinary DMA path supports unmapped hosts and eager sources.
            if (batch) batch->Flush();
            if (!completion) completion = std::make_shared<Qwen4QsaMirrorCompletion>();
            // A request may resume on another scheduler worker. Order writes
            // to the same pinned mirror after its last producer's copies.
            if (pending) FastllmCudaCurrentThreadStreamWaitEvent(completion->event);
            const size_t rawBytes =
                (size_t)rowCount * rowWidth * sizeof(float);
            const size_t positionBytes =
                (size_t)rowCount * sizeof(float);
            const bool rawQueued =
                FastllmCudaCopyFromDeviceToHostAsyncCurrentThread(
                    rawStorage + (size_t)previousRows * rowWidth,
                    rawKeys.cudaData, rawBytes);
            const bool positionsQueued =
                FastllmCudaCopyFromDeviceToHostAsyncCurrentThread(
                    positionStorage + previousRows,
                    positions.cudaData, positionBytes);
            AssertInFastLLM(
                rawQueued && positionsQueued,
                "Qwen4-Exp failed to stage its CUDA QSA host mirror.");
            committedRows += rowCount;
            headDim = rowWidth;
            FastllmCudaEventRecordCurrentThread(completion->event);
            pending = true;
        }

        void Qwen4ExpModel::QsaHostMirrorTransfer::Synchronize() {
            if (!pending) {
                return;
            }
            FastllmCudaSetDevice(device);
            // Wait for the actual producer, including a different host
            // worker's per-thread stream, without draining expert admission.
            FastllmCudaEventSynchronize(completion->event);
            pending = false;
        }

        void Qwen4ExpModel::QsaHostMirrorTransfer::EnsureCapacity(int requiredRows, int rowWidth) {
            if (rowCapacity >= requiredRows) {
                return;
            }
            Synchronize();
            // Preserve geometric growth for dense requests. Doubling a long
            // KVMem mirror can pin another full context on the host.
            int grownRows = std::max(requiredRows, 4096);
            if (rowCapacity > 0) {
                const int growth = tiered ? std::min(rowCapacity, Qwen4KvMem::deviceIndexTokens) : rowCapacity;
                grownRows = (int)std::min<int64_t>(std::numeric_limits<int>::max(),
                    std::max<int64_t>(grownRows, (int64_t)rowCapacity + growth));
            }
            float *newRaw = reinterpret_cast<float *>(
                FastllmCudaHostMalloc(
                    (size_t)grownRows * rowWidth * sizeof(float)));
            float *newPositions = reinterpret_cast<float *>(
                FastllmCudaHostMalloc(
                    (size_t)grownRows * sizeof(float)));
            if (newRaw == nullptr || newPositions == nullptr) {
                if (newRaw != nullptr) {
                    FastllmCudaHostFree(newRaw);
                }
                if (newPositions != nullptr) {
                    FastllmCudaHostFree(newPositions);
                }
            }
            AssertInFastLLM(
                newRaw != nullptr && newPositions != nullptr,
                "Qwen4-Exp failed to allocate pinned QSA mirror memory.");
            if (committedRows > 0) {
                AssertInFastLLM(
                    headDim == rowWidth,
                    "Qwen4-Exp QSA host mirror changed its row width.");
                std::memcpy(newRaw, rawStorage,
                            (size_t)committedRows * rowWidth * sizeof(float));
                std::memcpy(newPositions, positionStorage,
                            (size_t)committedRows * sizeof(float));
            }
            if (rawStorage != nullptr) {
                FastllmCudaHostFree(rawStorage);
            }
            if (positionStorage != nullptr) {
                FastllmCudaHostFree(positionStorage);
            }
            rawStorage = newRaw;
            positionStorage = newPositions;
            mappedRaw = static_cast<float *>(FastllmCudaHostDevicePointer(rawStorage));
            mappedPositions = static_cast<float *>(FastllmCudaHostDevicePointer(positionStorage));
            rowCapacity = grownRows;
        }

        void Qwen4ExpModel::QsaHostMirrorTransfer::Release() {
            if (device >= 0) {
                FastllmCudaSetDevice(device);
            }
            Synchronize();
            completion.reset();
            mappedRaw = mappedPositions = nullptr;
            if (rawStorage != nullptr) {
                FastllmCudaHostFree(rawStorage);
                rawStorage = nullptr;
            }
            if (positionStorage != nullptr) {
                FastllmCudaHostFree(positionStorage);
                positionStorage = nullptr;
            }
            rowCapacity = 0;
            committedRows = 0;
            headDim = 0;
        }
#endif

    namespace {
        constexpr uint64_t kSplitMixGamma = 0x9E3779B97F4A7C15ULL;
        constexpr uint64_t kSplitMixM1 = 0xBF58476D1CE4E5B9ULL;
        constexpr uint64_t kSplitMixM2 = 0x94D049BB133111EBULL;
        constexpr uint64_t kPleLayerPrime = 10007ULL;

        int Qwen4NextCacheCapacity(int currentCapacity,
                                   int requiredCapacity,
                                   int quantum, int maxGrowth) {
            AssertInFastLLM(currentCapacity >= 0 &&
                            requiredCapacity >= 0 && quantum > 0 &&
                            maxGrowth >= quantum,
                            "Qwen4-Exp cache growth received invalid limits.\n");
            if (requiredCapacity <= currentCapacity) {
                return currentCapacity;
            }

            const int64_t base = std::max<int64_t>(
                currentCapacity, requiredCapacity);
            const int64_t growth = std::min<int64_t>(
                maxGrowth, std::max<int64_t>(quantum, base / 2));
            const int64_t limit = std::numeric_limits<int>::max();
            const int64_t target = std::min(limit, base + growth);
            int64_t rounded = target;
            if (target <= limit - (quantum - 1)) {
                rounded = ((target + quantum - 1) / quantum) * quantum;
            }
            rounded = std::min(rounded, limit);
            return std::max(requiredCapacity, (int)rounded);
        }

#ifdef USE_CUDA

        void Qwen4DetachBorrowedCudaTensor(
                Data &data, bool growFullAttentionCache = true) {
            if (data.kvMemCache || data.dataDevice != DataDevice::CUDA ||
                !data.cudaDataBorrowed || data.cudaData == nullptr || data.isPagedKVCache ||
                Qwen4IsPagedIndex(data) || (!growFullAttentionCache && data.isFake)) {
                return;
            }
            Qwen4CudaDeviceGuard deviceGuard(data.dataDeviceIds);
            if (growFullAttentionCache &&
                !data.isLinearAttention && data.dims.size() >= 2) {
                // Full-attention K/V grows along the token axis immediately
                // after restore.  Let Expansion perform COW and reserve the
                // same CUDA growth quantum used by RunFullAttention, avoiding
                // a second full-cache copy on the first appended token.
                std::vector<int> capacity = data.expansionDims;
                if (capacity.size() != data.dims.size()) {
                    capacity = data.dims;
                }
                AssertInFastLLM(
                    data.dims[1] < std::numeric_limits<int>::max(),
                    "Qwen4-Exp prefix cache capacity overflow.\n");
                capacity[1] = std::max(
                    capacity[1], data.dims[1] + 128);
                data.Expansion(capacity);
                return;
            }
            void *borrowed = data.cudaData;
            const uint64_t copyBytes = data.expansionBytes != 0
                ? data.expansionBytes : data.GetBytes();
            uint64_t allocationSize = data.expansionSize;
            if (allocationSize == 0 && !data.dims.empty()) {
                allocationSize = data.strides.empty()
                    ? data.Count(0)
                    : data.strides[0] * data.dims[0];
            }
            data.cudaData = nullptr;
            data.cudaDataBorrowed = false;
            data.expansionSize = 0;
            data.expansionBytes = 0;
            data.MallocSpace(allocationSize, false);
            AssertInFastLLM(data.cudaData != nullptr,
                            "Qwen4-Exp prefix cache COW allocation failed.\n");
            FastllmCudaCopyFromDeviceToDevice(
                data.cudaData, borrowed, copyBytes);
        }

        // Borrow CUDA storage while retaining normal ownership for any host
        // materialization created by Data::ToDevice(CPU).  Data::isFake is too
        // broad for this use: it suppresses both CUDA and CPU cleanup, whereas
        // cudaDataBorrowed already expresses the only ownership exception we
        // need here.

#endif

        bool Qwen4HostOnlyDeviceMap(
                const std::map<std::string, int> &deviceMap) {
            bool hasHost = false;
            for (const auto &item : deviceMap) {
                if (item.second <= 0) continue;
                if (item.first != "cpu" && item.first != "numa" &&
                    item.first.rfind("numa:", 0) != 0) return false;
                hasHost = true;
            }
            return hasHost;
        }

        bool Qwen4EnvFlagEnabled(const char *name, bool fallback = false) {
            const char *value = std::getenv(name);
            if (value == nullptr || value[0] == '\0') {
                return fallback;
            }
            return std::strcmp(value, "0") != 0 &&
                   std::strcmp(value, "false") != 0 &&
                   std::strcmp(value, "FALSE") != 0 &&
                   std::strcmp(value, "off") != 0 &&
                   std::strcmp(value, "OFF") != 0;
        }

        int Qwen4EnvInt(const char *name, int fallback) {
            const char *value = std::getenv(name);
            if (value == nullptr || value[0] == '\0') {
                return fallback;
            }
            char *end = nullptr;
            const long parsed = std::strtol(value, &end, 10);
            return end == value ? fallback : (int)parsed;
        }

        long long Qwen4PrefixSnapshotByteLimit(size_t ranks) {
            return (RecurrentPrefixLimit("FASTLLM_PREFIX_CACHE_SNAPSHOT_MAX_MB", 4096) *
                    (1LL << 20)) / static_cast<long long>(ranks);
        }

        const std::string kMtpPackedGateName = kQwen4MtpExpertPrefix + "gate_up_proj";
        const std::string kMtpPackedDownName = kQwen4MtpExpertPrefix + "down_proj";

        struct Qwen4MtpGdnModeGuard {
            bool previous = false;
            bool previousIndependent;
            explicit Qwen4MtpGdnModeGuard(bool enabled, bool independent = false)
                : previous(qwen4MtpDecodeEquivalentTarget), previousIndependent(qwen4IndependentDecode) {
                qwen4IndependentDecode = independent;
                qwen4MtpDecodeEquivalentTarget = enabled;
            }
            ~Qwen4MtpGdnModeGuard() {
                qwen4MtpDecodeEquivalentTarget = previous;
                qwen4IndependentDecode = previousIndependent;
            }
        };

        // A restored prefix may be followed by several prompt tokens in one
        // Forward. FastLLM represents that ordinary case with a dense causal
        // mask, while the incremental CUDA QSA selector represents the same
        // visibility through causalStart. Verify the mask once per Forward so
        // that path can keep its compressed state on the device. Arbitrary
        // masks deliberately return false and retain the established generic
        // CPU fallback.
        bool Qwen4IsContiguousCausalMask(const Data &mask,
                                         int previousLength,
                                         int sequence) {
            if (mask.dims.empty()) {
                return true;
            }
            if (previousLength < 0 || sequence <= 0 ||
                previousLength > std::numeric_limits<int>::max() - sequence) {
                return false;
            }
            const int keyLength = previousLength + sequence;
            const size_t expectedCount =
                (size_t)sequence * (size_t)keyLength;
            if (mask.dims.back() != keyLength ||
                mask.Count(0) < (long long)expectedCount) {
                return false;
            }

            const Data *hostMask = &mask;
            Data converted;
            if (mask.dataDevice != DataDevice::CPU ||
                mask.dataType != DataType::FLOAT32) {
                ToDataType(mask, converted, DataType::FLOAT32);
                converted.ToDevice(DataDevice::CPU);
                hostMask = &converted;
            }
            if (hostMask->cpuData == nullptr) {
                return false;
            }
            const float *values =
                reinterpret_cast<const float *>(hostMask->cpuData);
            for (int query = 0; query < sequence; query++) {
                const int lastVisible = previousLength + query;
                const float *row = values + (size_t)query * keyLength;
                for (int key = 0; key < keyLength; key++) {
                    const bool visible = std::fabs(row[key]) < 0.5f;
                    if (visible != (key <= lastVisible)) {
                        return false;
                    }
                }
            }
            return true;
        }

        uint64_t Qwen4SplitMix64(uint64_t value) {
            value += kSplitMixGamma;
            value = ((value ^ (value >> 30)) * kSplitMixM1);
            value = ((value ^ (value >> 27)) * kSplitMixM2);
            return value ^ (value >> 31);
        }

        bool Qwen4IsPrime(int64_t value) {
            if (value < 2) {
                return false;
            }
            if ((value & 1) == 0) {
                return value == 2;
            }
            for (int64_t divisor = 3; divisor * divisor <= value; divisor += 2) {
                if (value % divisor == 0) {
                    return false;
                }
            }
            return true;
        }

        int Qwen4DictInt(const std::map<std::string, std::string> &dicts,
                         const std::string &key, int defaultValue) {
            auto it = dicts.find(key);
            if (it == dicts.end() || it->second.empty() || it->second == "None") {
                return defaultValue;
            }
            return std::atoi(it->second.c_str());
        }

        float Qwen4DictFloat(const std::map<std::string, std::string> &dicts,
                             const std::string &key, float defaultValue) {
            auto it = dicts.find(key);
            if (it == dicts.end() || it->second.empty() || it->second == "None") {
                return defaultValue;
            }
            return (float)std::atof(it->second.c_str());
        }

        void Qwen4AddOne(Data &data) {
            // GGUF contains the effective gamma, including HF's +1 offset.
            if (data.dims.empty() || data.isGGUFData) {
                return;
            }
            data.ToDevice(DataDevice::CPU);
            ToDataType(data, DataType::FLOAT32);
            float *values = reinterpret_cast<float *>(data.cpuData);
            for (int i = 0; i < data.Count(0); i++) {
                values[i] += 1.0f;
            }
        }

        float Qwen4Silu(float value) {
            return value / (1.0f + std::exp(-value));
        }

        void Qwen4CastLike(Data &value, const Data &reference) {
            if (value.dataType != reference.dataType) {
                ToDataType(value, reference.dataType);
            }
        }

        void Qwen4ResetCacheTensor(Data &cache, bool linear) {
            const DataType dataType = cache.dataType;
            const long long cacheUid = cache.cacheUid;
            if (cache.multiDeviceData) {
                for (auto &item : cache.multiDeviceDatas) {
                    delete item.second;
                }
                cache.multiDeviceDatas.clear();
                cache.multiDeviceData = false;
            }
            Qwen4ReleasePagedReference(cache);
            cache.FreeSpace();
            cache = Data(dataType);
            cache.cacheUid = cacheUid;
            cache.isKVCache = true;
            cache.isLinearAttention = linear;
        }
    }

    struct Qwen4ReduceScatterScope {
        bool previous;
        explicit Qwen4ReduceScatterScope(bool enable) : previous(qwen4SpReduceScatter) {
            qwen4SpReduceScatter = enable;
        }
        ~Qwen4ReduceScatterScope() { qwen4SpReduceScatter = previous; }
    };

    void Qwen4PrefillTemporaries(std::initializer_list<Data *> tensors) {
#ifdef USE_CUDA
        BindPrefillTemporaries(tensors);
#endif
    }

    bool Qwen4EndsWith(const std::string &value, const std::string &suffix) {
        return value.size() >= suffix.size() &&
               value.compare(value.size() - suffix.size(), suffix.size(), suffix) == 0;
    }

    bool Qwen4ParsePackedExpertName(const std::string &name, const std::string &languagePrefix,
                                    int blockCnt, int &layer, bool &isGate) {
        if (name == kMtpPackedGateName) {
            layer = blockCnt;
            isGate = true;
            return true;
        }
        if (name == kMtpPackedDownName) {
            layer = blockCnt;
            isGate = false;
            return true;
        }
        const std::string layersPrefix = languagePrefix + "layers.";
        if (!Qwen4StartsWith(name, layersPrefix)) return false;
        const char *start = name.c_str() + layersPrefix.size();
        char *end = nullptr;
        const long parsed = std::strtol(start, &end, 10);
        if (end == start || parsed < 0 || parsed >= blockCnt) return false;
        if (std::strcmp(end, ".mlp.experts.gate_up_proj") == 0) {
            layer = int(parsed);
            isGate = true;
            return true;
        }
        if (std::strcmp(end, ".mlp.experts.down_proj") == 0) {
            layer = int(parsed);
            isGate = false;
            return true;
        }
        return false;
    }

    static bool Qwen4PackedPromptRows(const Data &x) {
        return !x.multiDeviceData && x.dims.size() == 3 && x.dims[0] == 1 &&
               x.strides.size() == 3 && x.strides[1] == size_t(x.dims[2]) && x.strides[2] == 1;
    }

#ifdef USE_CUDA
    static bool Qwen4CompactTpPrefill(int sequence) {
        return sequence >= qwen4::HyperPrefillTileRows && qwen4ThreadTpExecution && qwen4::PreferCompactTpMemory();
    }

    bool Qwen4ReusePrefillWorkspace(int sequence) {
        if (sequence < 32 || FastllmCudaGraphIsCapturingFast()) return false;
        const char *value = std::getenv("FASTLLM_QWEN38_PREFILL_REUSE");
        if (value) return std::strcmp(value, "1") == 0;
        if (sequence >= 32768) return qwen4ThreadTpExecution && qwen4::PreferLongPrefillReuse();
        return Qwen4CompactTpPrefill(sequence);
    }

#endif

    thread_local bool qwen4MtpDecodeEquivalentTarget = false;
    thread_local bool qwen4IndependentDecode = false;
#ifdef USE_CUDA
    bool Qwen4PrepareDecodeGraphTensor(Data &destination, const Data &source, int device) {
        if (source.dataDevice != DataDevice::CUDA ||
            source.cudaData == nullptr || source.multiDeviceData) {
            return false;
        }
        FastllmCudaSetDevice(device);
        bool reset = destination.isFake ||
                     destination.dataDevice != DataDevice::CUDA ||
                     destination.dataType != source.dataType ||
                     destination.cudaData == nullptr ||
                     (!destination.dataDeviceIds.empty() &&
                      destination.dataDeviceIds[0] != device);
        if (reset) {
            if (destination.isFake) {
                destination.isFake = false;
                destination.cpuData = nullptr;
                destination.cudaData = nullptr;
                destination.deviceData = nullptr;
                destination.expansionSize = 0;
                destination.expansionBytes = 0;
            } else {
                destination.FreeSpace();
            }
            destination.dataType = source.dataType;
            destination.UpdateUnitSize();
            destination.dataDevice = DataDevice::CUDA;
            destination.dataDeviceIds = {device};
            destination.multiDeviceData = false;
        }
        destination.expansionDims.clear();
        destination.Resize(source.dims);
        destination.Allocate(false);
        if (destination.cudaData == source.cudaData) {
            return true;
        }
        return FastllmCudaCopyFromDeviceToDeviceAsyncCurrentThread(
            destination.cudaData, source.cudaData, source.GetBytes());
    }
#endif

#ifdef USE_CUDA
    bool Qwen4PrepareDecodeGraphWorkspace(Data &workspace, DataType dataType,
                                          const std::vector<int> &dims, int device) {
        FastllmCudaSetDevice(device);
        return qwen4::PrepareOutput(
            workspace, dataType, dims, device);
    }
#endif

#ifdef USE_CUDA
    void Qwen4BorrowCudaStorage(Data &destination, const Data &source) {
        AssertInFastLLM(source.dataDevice == DataDevice::CUDA &&
                        source.cudaData != nullptr &&
                        !source.multiDeviceData,
                        "Qwen4 received invalid borrowed CUDA storage.\n");
        AssertInFastLLM(destination.cpuData == nullptr &&
                        destination.cudaData == nullptr,
                        "Qwen4 borrowed CUDA destination must be empty.\n");
        destination.isFake = false;
        destination.dataType = source.dataType;
        destination.UpdateUnitSize();
        destination.dataDevice = DataDevice::CUDA;
        destination.dataDeviceIds = source.dataDeviceIds;
        destination.dims = source.dims;
        destination.strides = source.strides;
        destination.expansionDims = source.expansionDims;
        destination.expansionSize = source.expansionSize;
        destination.expansionBytes = source.expansionBytes;
        destination.cudaData = source.cudaData;
        destination.cudaDataBorrowed = true;
        destination.multiDeviceData = false;
    }
#endif



    bool Qwen4CudaOnlyDeviceMap(const std::map<std::string, int> &deviceMap) {
        for (const auto &item : deviceMap) {
            const std::string &name = item.first;
            if (item.second > 0 && name != "cuda" &&
                !(name.size() > 5 && name.compare(0, 5, "cuda:") == 0)) {
                return false;
            }
        }
        return true;
    }

    bool Qwen4CudaOrNumaOnlyDeviceMap(const std::map<std::string, int> &deviceMap) {
        for (const auto &item : deviceMap) {
            const std::string &name = item.first;
            const bool cuda = name == "cuda" ||
                (name.size() > 5 && name.compare(0, 5, "cuda:") == 0);
            const bool numa = name == "numa" ||
                (name.size() > 5 && name.compare(0, 5, "numa:") == 0);
            if (item.second > 0 && !cuda && !numa) {
                return false;
            }
        }
        return true;
    }

    void Qwen4EnsureAppendCapacity(Data &cache, const Data &append, int axis, int quantum,
                                   int maxGrowth, bool geometricGrowth, int reserveTokens) {
        AssertInFastLLM(!append.dims.empty() && axis >= 0 &&
                        axis < (int)append.dims.size() &&
                        append.dims[axis] >= 0 && reserveTokens >= 0,
                        "Qwen4-Exp cache append received an invalid tensor.\n");
        if (!cache.dims.empty()) {
            AssertInFastLLM(cache.dims.size() == append.dims.size() &&
                            axis < (int)cache.dims.size(),
                            "Qwen4-Exp cache append rank mismatch.\n");
        }
        if (cache.kvMemConfig) {
            AssertInFastLLM(axis == 1 && cache.dims.size() == 3 &&
                cache.dims[1] + append.dims[1] <= cache.expansionDims[1],
                "Qwen4 KVMem logical capacity exceeded.");
            return;
        }
        if (Qwen4IsPagedKV(cache)) {
            Qwen4ReservePagedAppend(cache, cache.dims[1] + append.dims[1]);
            return;
        }
        const int logical = cache.dims.empty() ? 0 : cache.dims[axis];
        const int64_t required64 =
            (int64_t)logical + append.dims[axis] + reserveTokens;
        AssertInFastLLM(required64 <= std::numeric_limits<int>::max(),
                        "Qwen4-Exp cache capacity overflow.\n");
        const int required = (int)required64;
        const int currentCapacity = Qwen4AxisCapacity(cache, axis);
        if (currentCapacity >= required) {
            return;
        }
        std::vector<int> expanded = cache.dims.empty()
            ? append.dims : cache.dims;
        if (geometricGrowth) {
            expanded[axis] = Qwen4NextCacheCapacity(
                currentCapacity, required, quantum, maxGrowth);
        } else {
            const int roundedAppend = Qwen4RoundUpCacheCapacity(
                append.dims[axis] + reserveTokens, quantum);
            const int64_t legacyCapacity =
                (int64_t)logical + roundedAppend;
            AssertInFastLLM(
                legacyCapacity <= std::numeric_limits<int>::max(),
                "Qwen4-Exp cache capacity overflow.\n");
            expanded[axis] = (int)legacyCapacity;
        }
        cache.Expansion(expanded);
    }

    Data Qwen4BuildCausalMask(int previousLength, int sequence) {
        const int keyLength = previousLength + sequence;
        std::vector<float> values(
            (size_t)sequence * keyLength, 0.0f);
        for (int query = 0; query < sequence; query++) {
            for (int key = previousLength + query + 1;
                 key < keyLength; key++) {
                // FastLLM's dense Attention mask uses 1 for masked
                // entries; zero keeps a key visible.
                values[(size_t)query * keyLength + key] = 1.0f;
            }
        }
        return Data(
            DataType::FLOAT32, {1, sequence, keyLength}, values);
    }

    int Qwen4AxisCapacity(const Data &data, int axis) {
        if (data.dims.empty()) {
            return 0;
        }
        AssertInFastLLM(axis >= 0 && axis < (int)data.dims.size(),
                        "Qwen4-Exp cache axis is out of range.\n");
        if (data.expansionDims.size() == data.dims.size()) {
            return std::max(data.dims[axis],
                            data.expansionDims[axis]);
        }
        return data.dims[axis];
    }

    int Qwen4RoundUpCacheCapacity(int requiredCapacity, int quantum) {
        AssertInFastLLM(requiredCapacity >= 0 && quantum > 0,
                        "Qwen4-Exp cache rounding received invalid limits.\n");
        const int64_t limit = std::numeric_limits<int>::max();
        const int64_t required = requiredCapacity;
        if (required > limit - (quantum - 1)) {
            return requiredCapacity;
        }
        return (int)(((required + quantum - 1) / quantum) * quantum);
    }

    bool Qwen4TpDecodeFitsCapacityClass(const GenerationConfig &config, int indexerBudget) {
        if (indexerBudget <= 0) return false;
        if (config.input_token_length >= indexerBudget) return true;
        // A short request that will outgrow its idle capacity class cannot
        // amortize retained graph variants. Keep its legacy allocation and
        // rank-zero ownership, including unbounded generation.
        return config.input_token_length > 0 && config.output_token_limit > 0 &&
            (int64_t)config.input_token_length + config.output_token_limit - 1 <=
                2LL * Qwen4RoundUpCacheCapacity(config.input_token_length, 128);
    }

#ifdef USE_CUDA
    bool Qwen4BorrowCudaTensor(const Data &source, Data &destination, bool linear,
                               bool sharePages) {
        if (sharePages && source.isPagedKVCache) {
            Qwen4SharePagedCache(source, destination);
            return true;
        }
        if (source.dataDevice != DataDevice::CUDA ||
            source.cudaData == nullptr || source.multiDeviceData) {
            return false;
        }
        if (!sharePages && destination.cudaDataBorrowed && !destination.isPagedKVCache &&
            !destination.isFake && destination.cudaData == source.cudaData &&
            destination.dataDevice == DataDevice::CUDA && destination.dataType == source.dataType &&
            destination.isLinearAttention == linear && destination.isKVCache &&
            destination.dims.size() == source.dims.size() &&
            destination.strides.size() == source.strides.size() &&
            destination.dataDeviceIds == source.dataDeviceIds) {
            if (!linear) {
                for (size_t d = 0; d < source.dims.size(); ++d) destination.dims[d] = source.dims[d];
                for (size_t d = 0; d < source.strides.size(); ++d) destination.strides[d] = source.strides[d];
                destination.expansionSize = source.expansionSize;
                destination.expansionBytes = source.expansionBytes;
                if (destination.expansionDims.size() == source.dims.size()) {
                    const auto &srcExp = (source.expansionDims.size() == source.dims.size()) ? source.expansionDims : source.dims;
                    for (size_t d = 0; d < source.dims.size(); ++d) destination.expansionDims[d] = srcExp[d];
                    if (Qwen4IsPagedKV(source) && destination.expansionDims.size() > 1) {
                        destination.expansionDims[1] = (int)source.pageIndex.size() * source.pageLen;
                    }
                } else {
                    destination.expansionDims = (source.expansionDims.size() == source.dims.size()) ? source.expansionDims : source.dims;
                    if (Qwen4IsPagedKV(source) && destination.expansionDims.size() > 1) {
                        destination.expansionDims[1] = (int)source.pageIndex.size() * source.pageLen;
                    }
                }
            }
            destination.kvMemConfig = source.kvMemConfig;
            destination.kvMemCache = source.kvMemCache;
            destination.isLinearAttentionTransposed = source.isLinearAttentionTransposed;
            return true;
        }
        const long long cacheUid = destination.cacheUid;
        Qwen4ReleasePagedReference(destination);
        destination.FreeSpace();
        destination.isFake = false;
        destination.dataType = source.dataType;
        destination.UpdateUnitSize();
        destination.dims = source.dims;
        destination.strides = source.strides;
        destination.expansionSize = source.expansionSize;
        destination.expansionBytes = source.expansionBytes;
        destination.expansionDims = source.expansionDims;
        // Data::CopyFrom intentionally drops expansionDims when capacity
        // exactly equals the logical shape.  The legacy scheduler still
        // uses expansionDims[1] as its cache-capacity marker, so restore
        // the canonical exact-capacity metadata for a borrowed view.
        if (destination.expansionDims.size() !=
            destination.dims.size()) {
            destination.expansionDims = destination.dims;
        }
        if (!sharePages && Qwen4IsPagedKV(source)) {
            // The TP root is a scheduler-only view. Count the rank's used
            // pages without taking references that would force a needless
            // COW on every decode append. Workers own the actual page tables.
            destination.expansionDims[1] = (int)source.pageIndex.size() * source.pageLen;
        }
        destination.dataDevice = DataDevice::CUDA;
        destination.dataDeviceIds = source.dataDeviceIds;
        destination.cudaData = source.cudaData;
        destination.cudaDataBorrowed = true;
        destination.kvMemConfig = source.kvMemConfig;
        destination.kvMemCache = source.kvMemCache;
        destination.cacheUid = cacheUid;
        destination.isKVCache = true;
        destination.isLinearAttention = linear;
        destination.isLinearAttentionTransposed =
            source.isLinearAttentionTransposed;
        destination.isPagedKVCache = false;
        destination.pagedKVCacheData = nullptr;
        destination.pageIndex.clear();
        destination.lastPageLen = 0;
        destination.multiDeviceData = false;
        destination.multiDeviceDatas.clear();
        destination.ClearTensorParallelLayout();
        return true;
    }
#endif

    float Qwen4TopProbability(Data &logits, float maxLogit) {
#ifdef USE_CUDA
        if (logits.dataDevice == DataDevice::CUDA && logits.dataType == FLOAT32 &&
            logits.cudaData != nullptr && !logits.multiDeviceData &&
            !logits.dims.empty() && logits.dims.back() > 0 &&
            logits.Count(0) == logits.dims.back()) {
            Qwen4CudaDeviceGuard deviceGuard(logits.dataDeviceIds);
            Data probability(FLOAT32, {1});
            probability.ToDevice(DataDevice::CUDA, logits.dataDeviceIds);
            probability.Allocate();
            if (FastllmCudaQwen4TopProbability(
                    (const float *)logits.cudaData, (float *)probability.cudaData,
                    logits.dims.back(), maxLogit)) {
                probability.ToDevice(DataDevice::CPU);
                return *(const float *)probability.cpuData;
            }
        }
#endif
        Data probabilities, top;
        Softmax(logits, probabilities, -1);
        TopK(probabilities, top, 1);
        top.ToDevice(DataDevice::CPU);
        const float probability = reinterpret_cast<const float *>(top.cpuData)[1];
        return std::isfinite(probability) ? probability : 0;
    }

    bool Qwen4StartsWith(const std::string &value, const std::string &prefix) {
        return value.size() >= prefix.size() &&
               value.compare(0, prefix.size(), prefix) == 0;
    }

    const char *Qwen4TensorDumpDirectory() {
        const char *path = std::getenv("FASTLLM_QWEN4_DUMP_DIR");
        return path && *path ? path : nullptr;
    }

    bool Qwen4ExpModel::PrefixCacheEnabled() const {
        return attentionDpRank < 0 && !SupportsPrefillBatching() && Qwen4EnvFlagEnabled("FASTLLM_PREFIX_CACHE", true);
    }

    constexpr int Qwen4MaxMtpDrafts = 8;

    int Qwen4MtpDraftsPerStep() {
        return std::max(0, std::min(Qwen4MaxMtpDrafts, Qwen4EnvInt("FASTLLM_QWEN4_ENABLE_MTP", 0)));
    }

    struct Qwen4ExpModel::PinnedInputStaging {
        int device = -1;
        Data storage;
        void *host = nullptr;
        void *ready = nullptr;
        void *uploadStream = nullptr;
        void *rawConsumed = nullptr;

        size_t hostBytes = 0;
        std::vector<const Data*> pleShards;
        const Data *pleScale = nullptr;

#ifdef USE_CUDA
        static PinnedInputStaging &ForDevice(std::shared_ptr<PinnedInputStaging> &slot, int device) {
            if (!slot || slot->device != device) {
                slot = std::make_shared<PinnedInputStaging>();
                slot->device = device;
            }
            return *slot;
        }

        void ReserveHost(size_t bytes) {
            // This storage can be reused after request migration or rollback,
            // so protect the host buffer explicitly instead of relying on a
            // particular caller's stream synchronization.
            if (ready) FastllmCudaEventSynchronize(ready);
            else ready = FastllmCudaEventCreate();
            if (hostBytes < bytes) {
                ReleasePrefillHostBuffer(host, hostBytes);
                host = AcquirePrefillHostBuffer(bytes);
                hostBytes = bytes;
            }
            AssertInFastLLM(host && ready, "Qwen4 input staging allocation failed.");
        }
        void Upload(Data &destination, const void *source, size_t bytes) {
            ReserveHost(bytes);
            std::memcpy(host, source, bytes);
            Submit(destination, bytes);
        }
        void Submit(Data &destination, size_t bytes) {
            AssertInFastLLM(FastllmCudaCopyFromPinnedHostToDeviceAsyncCurrentThread(
                destination.cudaData, host, bytes), "Qwen4 input staging copy failed.");
            FastllmCudaEventRecordCurrentThread(ready);
        }
        bool DecodePLE(Data &destination, size_t bytes, float scale, int device, bool overlapUpload) {
            // A cold or growing buffer is acquired on the compute stream. Upload
            // there once. Subsequent transfers can reuse it on the copy stream as
            // soon as the previous lookup kernel has finished reading it.
            const bool reuseRaw = overlapUpload && rawConsumed && this->device == device &&
                                  storage.expansionBytes >= bytes;
            if (overlapUpload && !reuseRaw && rawConsumed) FastllmCudaEventSynchronize(rawConsumed);
            this->device = device;
            if (!Qwen4PrepareDecodeGraphWorkspace(storage, INT8, {int(bytes)}, device)) return false;
            if (reuseRaw) {
                if (!uploadStream) uploadStream = FastllmCudaStreamCreate();
                FastllmCudaStreamWaitEvent(uploadStream, rawConsumed);
                FastllmCudaCopyFromPinnedHostToDeviceAsync(storage.cudaData, host, bytes, uploadStream);
                FastllmCudaEventRecord(ready, uploadStream);
                FastllmCudaCurrentThreadStreamWaitEvent(ready);
            } else {
                Submit(storage, bytes);
            }
            static const FP8E4M3ToFP32Manager decoder;
            float table[256];
            for (int i = 0; i < 256; ++i) table[i] = decoder.dict[i] * scale;
            AssertInFastLLM(FastllmCudaDecodeFp8Lookup(static_cast<uint8_t*>(storage.cudaData),
                static_cast<float*>(destination.cudaData), int(bytes), table), "Qwen PLE lookup failed");
            if (overlapUpload) {
                if (!rawConsumed) rawConsumed = FastllmCudaEventCreate();
                FastllmCudaEventRecordCurrentThread(rawConsumed);
            }
            return true;
        }
#endif

        ~PinnedInputStaging() {
#ifdef USE_CUDA
            const int previousDevice = FastllmCudaGetDevice();
            if (device >= 0) FastllmCudaSetDevice(device);
            if (rawConsumed) {
                FastllmCudaEventSynchronize(rawConsumed);
                FastllmCudaEventDestroy(rawConsumed);
            }
            if (uploadStream) FastllmCudaStreamDestroy(uploadStream);
            if (ready) {
                FastllmCudaEventSynchronize(ready);
                FastllmCudaEventDestroy(ready);
            }
            ReleasePrefillHostBuffer(host, hostBytes);
            storage.FreeSpace();
            if (previousDevice >= 0) FastllmCudaSetDevice(previousDevice);
#endif
        }
    };

    struct Qwen4ExpModel::DecodeServingSlot {
        uint64_t id = 0;
        std::vector<std::pair<Data, Data>> cache;
        std::vector<int> devices;
        bool failed = false;
#ifdef USE_CUDA
        void *asyncReadyEvent = nullptr;
        int asyncReadyDevice = -1;
        bool asyncReadyPending = false;
        std::shared_ptr<Qwen4RuntimeTensorTransfer> asyncTransfer;
        ~DecodeServingSlot() {
            if (asyncReadyEvent) {
                const int prev = FastllmCudaGetDevice();
                if (asyncReadyDevice >= 0) FastllmCudaSetDevice(asyncReadyDevice);
                FastllmCudaEventSynchronize(asyncReadyEvent);
                FastllmCudaEventDestroy(asyncReadyEvent);
                if (prev >= 0) FastllmCudaSetDevice(prev);
            }
        }
#endif
    };

    struct Qwen4ExpModel::MtpDraftCudaGraphState {
        struct Segment {
            bool warmed = false;
            bool captured = false;
            bool disabled = false;
            bool parallelRegionsUnavailable = false;
            int captureFailures = 0;
            int warmupHits = 0;
            void *graph = nullptr;
            void *exec = nullptr;
            std::vector<void*> reservedPointers;
            std::vector<size_t> allocationRequests;
#if defined(USE_CUDA) && !defined(USE_ROCM)
            FastllmCudaSplitKGraphCounters splitKCounters;
#endif
            std::vector<uint64_t> inputSignature;
            Data projectedHidden;
            Data attentionOutput;
            Data attentionInjection;
            // Stable inputs to the captured tail: attention outputs for
            // resident experts, or MoE outputs when host dispatch stays eager.
            Data tailHidden;
            Data tailInjection;
            Data tailBranchOutput;
            Data multiHidden;
            Data logits;
            Data greedyOutput;
            Data sourceHidden, sourceEmbeds, attentionInput;
        };

#ifdef USE_CUDA
        struct FullSegment {
            DecodeCudaGraphState attention;
            Segment prefix, shared, tail;
            std::vector<uint64_t> signature;
            Data sourceHidden, sourceEmbeds, controlInputs, sourceTokenIds, afterAttention, mlpInput, mlpInjection;
            float *pinnedInputs = nullptr;
            size_t pinnedCapacity = 0;
            void *inputCopied = nullptr;
            ~FullSegment() {
                Qwen4CudaDeviceGuard guard(attention.device >= 0 ?
                    std::vector<int>{attention.device} : std::vector<int>{});
                if (inputCopied) {
                    FastllmCudaEventSynchronize(inputCopied);
                    FastllmCudaEventDestroy(inputCopied);
                }
                FastllmCudaHostFree(pinnedInputs);
            }
            Data moeOutput, multiHidden, logits, greedy;
            MoEPrepared moe;
            HybridMoeGraph graph;
            bool unavailable = false;
        };
        std::map<std::pair<int, int>, std::unique_ptr<FullSegment>> fullSegments;
#endif
        std::mutex mutex;
        int device = -1;
        std::map<int, Segment> segments;

        void DestroySegment(Segment &segment) {
#ifdef USE_CUDA
            if (segment.exec != nullptr) {
                FastllmCudaGraphExecDestroy(segment.exec);
                segment.exec = nullptr;
            }
            if (segment.graph != nullptr) {
                FastllmCudaGraphDestroy(segment.graph);
                segment.graph = nullptr;
            }
            if (!segment.reservedPointers.empty()) {
                FastllmCudaGraphMemoryPoolRelease(
                    segment.reservedPointers);
                segment.reservedPointers.clear();
            }
#ifndef USE_ROCM
            segment.splitKCounters.Release();
#endif
#endif
            segment.warmed = false;
            segment.captured = false;
            segment.disabled = false;
            segment.parallelRegionsUnavailable = false;
            segment.captureFailures = 0;
            segment.warmupHits = 0;
        }

        template <class Compute>
        void RunPrefix(Segment &segment, Compute &&compute, bool allowCapture, Qwen4ExpModel *tpModel = nullptr,
                       int minWarmups = 1, const void *serialWorkspace = nullptr) {
#ifdef USE_CUDA
            auto agree = [&](bool value) { return tpModel ? tpModel->AgreeGraph(value) : value; };
            if (segment.captured) {
                if (FastllmCudaGraphLaunch(segment.exec)) return;
                AssertInFastLLM(!tpModel, "Qwen TP graph replay failed");
                DestroySegment(segment);
                segment.disabled = true;
                FastllmCudaClearThreadError();
                FastllmCudaClearGraphError();
            }
            if (!allowCapture) {
                compute();
                return;
            }
            if (segment.disabled || !segment.warmed) {
                segment.allocationRequests.clear();
                FastllmCudaAllocationRecorder record(&segment.allocationRequests);
                FastllmCudaGraphPreparation preparation;
#ifndef USE_ROCM
                FastllmCudaSplitKGraphCounters::Scope counters(
                    segment.splitKCounters, FastllmCudaSplitKGraphCounters::Scope::Measure);
#endif
                FastllmCudaMergeMOEClearGraphUnsafeFallbackFlag();
                compute();
                segment.disabled = !agree(!FastllmCudaMergeMOEUsedGraphUnsafeFallback() && !segment.disabled);
                ++segment.warmupHits;
                segment.warmed = agree(segment.warmupHits >= std::max(1, minWarmups));
                return;
            }
            // These dense children are chained by the complete graph. The
            // separate native MoE factory stays outside this scratch group.
            FastllmCudaGraphScratchGroup scratchGroup(serialWorkspace ? serialWorkspace : this);
            void *graph = nullptr, *exec = nullptr;
            bool pool = false;
            const bool parallel = !segment.parallelRegionsUnavailable;
            bool ok = agree(FastllmCudaGraphPrepareCaptureDevice());
            if (ok) {
                ForceDeviceSync();
#ifndef USE_ROCM
                segment.splitKCounters.Reserve();
#endif
                ok = !FastllmCudaGetThreadError() &&
                    FastllmCudaReserveGraphWorkspace(segment.allocationRequests);
            }
            ok = agree(ok);
            if (ok && (!tpModel || std::max(tpModel->threadTpRank, tpModel->attentionDpRank) == 0)) ok = pool = FastllmCudaGraphMemoryPoolBegin();
            ok = agree(ok);
            bool capturing = false;
            if (ok) {
                FastllmCudaClearThreadError();
                FastllmCudaClearGraphError();
                ok = capturing = FastllmCudaGraphBeginCapture();
            }
            ok = agree(ok);
            if (ok) {
                bool failed = false;
                FastllmCudaMergeMOEClearGraphUnsafeFallbackFlag();
                const bool previousMarkers = FastllmCudaGraphSetParallelMarkersEnabled(parallel);
                try {
#ifndef USE_ROCM
                    FastllmCudaSplitKGraphCounters::Scope counters(
                        segment.splitKCounters, FastllmCudaSplitKGraphCounters::Scope::Capture);
#endif
                    compute();
                } catch (...) { failed = true; }
                FastllmCudaGraphSetParallelMarkersEnabled(previousMarkers);
                segment.disabled |= FastllmCudaMergeMOEUsedGraphUnsafeFallback();
                failed |= segment.disabled || FastllmCudaGetThreadError() || FastllmCudaGetGraphError() ||
                    FastllmCudaGraphCaptureInvalidated();
                ok = FastllmCudaGraphEndCapture(&graph) && graph && !failed;
                capturing = false;
            }
            if (capturing) FastllmCudaGraphEndCapture(&graph);
            ok = agree(ok);
            if (ok && pool) {
                ok = FastllmCudaGraphMemoryPoolEnd(segment.reservedPointers);
                pool = false;
            }
            if (pool) FastllmCudaGraphMemoryPoolAbort();
            if (ok && parallel) {
                const int regions = FastllmCudaGraphOptimizeParallelRegions(graph);
                segment.parallelRegionsUnavailable |=
                    regions == FASTLLM_CUDA_GRAPH_RECAPTURE_WITHOUT_PARALLEL_MARKERS;
                ok = regions >= 0;
            }
            if (tpModel) {
                segment.parallelRegionsUnavailable = !agree(!segment.parallelRegionsUnavailable);
            }
            if (ok) ok = FastllmCudaGraphInstantiate(graph, &exec) && exec;
            ok = agree(ok);
            if (ok) {
                segment.graph = graph;
                segment.exec = exec;
                segment.captured = true;
                if (FastllmCudaGraphLaunch(exec)) return;
                AssertInFastLLM(!tpModel, "Qwen TP captured graph launch failed");
            } else {
                if (exec) FastllmCudaGraphExecDestroy(exec);
                if (graph) FastllmCudaGraphDestroy(graph);
            }
            const int failures = segment.captureFailures + 1;
            const bool disabled = !agree(!segment.disabled);
            const bool parallelUnavailable = segment.parallelRegionsUnavailable;
            DestroySegment(segment);
            segment.parallelRegionsUnavailable = parallelUnavailable;
            segment.captureFailures = failures;
            segment.disabled = disabled || failures >= 3;
            FastllmCudaClearThreadError();
            FastllmCudaClearGraphError();
            FastllmCudaMergeMOEClearGraphUnsafeFallbackFlag();
#endif
            compute();
            segment.warmed = true;
        }

        void Reset(int newDevice) {
#ifdef USE_CUDA
            const int previousDevice = FastllmCudaGetDevice();
            if (device >= 0) {
                FastllmCudaSetDevice(device);
            }
            for (auto &item : fullSegments) {
                auto &full = *item.second;
                full.graph.Reset();
                DestroySegment(full.prefix); DestroySegment(full.shared); DestroySegment(full.tail);
            }
            fullSegments.clear();
#endif
            for (auto &item : segments) {
                DestroySegment(item.second);
            }
            segments.clear();
#ifdef USE_CUDA
            if (previousDevice >= 0) {
                FastllmCudaSetDevice(previousDevice);
            }
#endif
            device = newDevice;
        }

        ~MtpDraftCudaGraphState() {
            Reset(-1);
        }
    };

    std::string Qwen4ExpModel::SelectSpecialWeightDevice(
            const std::string &weightName, int layerId) const {
#if defined(USE_CUDA) && !defined(USE_ROCM)
        if (Qwen4StartsWith(weightName, kQwen4MtpExpertPrefix)) {
            // Parent loading streams CUDA shards without NUMA registration;
            // each rank executes its own shard outside the target expert cache.
            if (threadTpState && threadTpState->mtpGpuExperts) return "cuda";
            if (threadTpOwner && threadTpOwner->mtpGpuExperts)
                return "cuda:" + std::to_string(threadTpOwner->devices[threadTpRank]);
        }
        // The small draft stack runs repeatedly between target windows.
        // Keep its experts beside the draft stack, outside the target's
        // bounded expert cache. A pipeline uses its final GPU; TP uses
        // resident shards selected above.
        if (threadTpState == nullptr && threadTpRank < 0 &&
            Qwen4StartsWith(weightName, kQwen4MtpExpertPrefix) &&
            Qwen4CudaOnlyDeviceMap(deviceMap)) {
            const std::string device = SelectDeviceFromMap(deviceMap, block_cnt, block_cnt);
            if (device == "cuda" || device.compare(0, 5, "cuda:") == 0) {
                std::map<int, int> ratios;
                if (ParseDeviceIds(device, "cuda", ratios).size() <= 1)
                    return device;
            }
        }
#endif
        return Qwen3NextModel::SelectSpecialWeightDevice(weightName, layerId);
    }

    bool Qwen4ExpModel::CanRecoverCudaWorkspace() const {
        // A failed rank must not leave a peer blocked in a collective.
#if defined(USE_CUDA) && !defined(USE_ROCM)
        if (hybridOwnedPp) return false;
#endif
        return servingCache && !threadTpState && !threadTpOwner && threadTpRank < 0 &&
               attentionDpRank < 0 && !attentionDpExpertGroup && hybridEpWorld <= 1 &&
               deviceMap.size() == 1 && Qwen4CudaOnlyDeviceMap(deviceMap) &&
               (moeDeviceMap.empty() || Qwen4HostOnlyDeviceMap(moeDeviceMap) ||
                (moeDeviceMap.size() == 1 && moeDeviceMap.begin()->first == deviceMap.begin()->first));
    }

    bool Qwen4ExpModel::RetainCudaWorkspace() const {
        // Keep the warmed prefill chunk in the bounded eager pool between requests.
        if (threadTpState || threadTpRank >= 0) return true;
        return Qwen4CudaOnlyDeviceMap(deviceMap) &&
            (Qwen4HostOnlyDeviceMap(moeDeviceMap) ||
             (executionMode == ExecutionMode::Gpu && servingCache));
    }

    static void AdvancePLEHistory(int current, int eos, int &previous1, int &previous2) {
        previous2 = current == eos ? eos : previous1;
        previous1 = current;
    }

#if defined(USE_CUDA) && !defined(USE_ROCM)
    static const std::vector<int> *PrefillHostTokens(const Data &inputIds, const std::vector<int> *tokens,
            std::vector<int> &storage) {
        const int seq = inputIds.dims[1];
        if (tokens && tokens->size() >= size_t(seq)) return tokens;
        Data converted;
        const Data *ids = &inputIds;
        if (ids->dataDevice != DataDevice::CPU || ids->dataType != DataType::FLOAT32) {
            ToDataType(inputIds, converted, DataType::FLOAT32);
            converted.ToDevice(DataDevice::CPU);
            ids = &converted;
        }
        if (!ids->cpuData) return nullptr;
        const auto *values = reinterpret_cast<const float *>(ids->cpuData);
        storage.resize(seq);
        for (int i = 0; i < seq; ++i) storage[i] = int(values[i] + 0.01f);
        return &storage;
    }

    bool Qwen4ExpModel::TryPrepareDiskPrefillPLE(const Data &hyperInput, const Data &inputIds,
            RequestState &state, Data &embedding, const std::vector<int> *hostInputTokens,
            const DiskEmbeddingRowReader::Ticket *prefetched, bool parallel) {
        // The reader and input shape are shared by all TP ranks.
        if (!pleDiskReader || inputIds.dims.size() != 2 || inputIds.dims[0] != 1 || inputIds.dims[1] <= 1 ||
            !pleNgramDiskWeight.isDiskWeight || pleNgramDiskWeight.dataType != FP8_E4M3 ||
            int64_t(ngramHeads) * ngramHeadDim != pleEmbedDim ||
            int64_t(inputIds.dims[1]) * pleEmbedDim > INT_MAX) return false;

        const int seq = inputIds.dims[1];
        const bool readsRows = !parallel || threadTpRank == 0;
        bool ready = hyperInput.dataDevice == CUDA && !hyperInput.multiDeviceData &&
                     (!parallel || state.processedTokens.size() == state.parallelPlePrefillLength);
        float scale = 0;
        if (ready && readsRows) {
            const auto it = weight.weight.find(languagePrefix + "layers." + std::to_string(pleLayer) +
                                               ".ple.ple_embedding.ngram_embedding.weight_scale");
            ready = it != weight.weight.end();
            if (ready) {
                it->second.ToDevice(CPU);
                if (it->second.dataType != FLOAT32) ToDataType(it->second, FLOAT32);
                ready = it->second.cpuData != nullptr;
                if (ready) scale = *reinterpret_cast<const float *>(it->second.cpuData);
            }
        }
        std::vector<int> extracted;
        const auto *tokens = ready ? PrefillHostTokens(inputIds, hostInputTokens, extracted) : nullptr;
        if (!(parallel ? ThreadTpAllTrue(tokens != nullptr) : tokens != nullptr)) return false;

        const size_t bytes = size_t(seq) * pleEmbedDim;
        int p1 = state.previousToken1 < 0 ? eosToken : state.previousToken1;
        int p2 = state.previousToken2 < 0 ? eosToken : state.previousToken2;
        DiskEmbeddingRowReader::Ticket lookup;
        const uint8_t *raw = nullptr;
        if (readsRows) {
            std::vector<int32_t> rows;
            rows.reserve(size_t(seq) * ngramHeads);
            for (int i = 0; i < seq; ++i) AppendPLEDiskRows((*tokens)[i], p1, p2, rows);
            if (prefetched && prefetched->values.valid() && prefetched->rows == rows)
                lookup = *prefetched;
            else if (state.pleHint.read.values.valid() && state.pleHint.read.rows == rows)
                lookup = std::move(state.pleHint.read);
            else
                lookup = pleDiskReader->ReadAsync(rows);

            const auto &data = lookup.values.get();
            AssertInFastLLM(data.size() == bytes, "Qwen4 prefill FP8 PLE byte count mismatch.");
            raw = data.data();
            if (!state.pleHint.tokens.empty()) {
                const size_t end = state.pleHint.cursor + seq;
                if (end < state.pleHint.tokens.size() &&
                    std::equal(tokens->begin(), tokens->begin() + seq,
                               state.pleHint.tokens.begin() + state.pleHint.cursor)) {
                    state.pleHint.cursor = end;
                    const size_t n = std::min(size_t(state.pleHint.chunkSize), state.pleHint.tokens.size() - end);
                    rows.clear();
                    int next1 = p1, next2 = p2;
                    for (size_t i = 0; i < n; ++i)
                        AppendPLEDiskRows(state.pleHint.tokens[end + i], next1, next2, rows);
                    state.pleHint.read = pleDiskReader->ReadAsync(rows);
                } else {
                    state.pleHint = {};
                }
            }
            if (parallel) {
                threadTpOwner->sharedPleRawPtr = raw;
                threadTpOwner->sharedPleScale = scale;
            }
        } else {
            for (int i = 0; i < seq; ++i) AdvancePLEHistory((*tokens)[i], eosToken, p1, p2);
        }
        if (parallel) {
            threadTpOwner->Barrier();
            raw = threadTpOwner->sharedPleRawPtr;
            scale = threadTpOwner->sharedPleScale;
        }
        const int device = hyperInput.dataDeviceIds.empty() ? FastllmCudaGetDevice() : hyperInput.dataDeviceIds.front();
        FastllmCudaSetDevice(device);
        auto &stage = threadTpRank < 0 ? state.pleRawFp8Staging : threadTpOwner->prefillPleUpload[threadTpRank];
        if (!stage || stage->device != device) {
            stage = std::make_shared<PinnedInputStaging>();
            stage->device = device;
        }
        stage->ReserveHost(bytes);
        std::memcpy(stage->host, raw, bytes);
        embedding.dataType = FLOAT32;
        embedding.UpdateUnitSize();
        embedding.Resize({1, seq, pleEmbedDim});
        embedding.ToDevice(CUDA, {device}, false);
        embedding.Allocate(false);
        AssertInFastLLM(stage->DecodePLE(embedding, bytes, scale, device, true), "Qwen4 prefill FP8 PLE decode failed.");
        state.previousToken1 = p1;
        state.previousToken2 = p2;
        state.processedTokens.insert(state.processedTokens.end(), tokens->begin(), tokens->begin() + seq);
        if (parallel) state.parallelPlePrefillLength = state.processedTokens.size();
        // Rank zero owns the ticket until every rank has copied its rows.
        if (parallel) threadTpOwner->Barrier();
        return true;
    }
#endif

    void Qwen4ExpModel::RunThreadTpPLE(const Data &hyperInput, const Data &inputIds,
            RequestState &state, Data &output, const std::vector<int> *hostInputTokens,
            const DiskEmbeddingRowReader::Ticket *prefetched, bool packedPrefill) {
#ifdef USE_CUDA
#if !defined(USE_ROCM)
        if (packedPrefill &&
            inputIds.dims.size() == 2 && inputIds.dims[0] == 1 &&
            inputIds.dims[1] > 1 && inputIds.dims[1] <= 65535 &&
            hyperInput.dataDevice == DataDevice::CUDA && !hyperInput.multiDeviceData) {
            const int myDev = threadTpOwner->devices[threadTpRank];
            const int seq = inputIds.dims[1];
            const bool parallel = threadTpOwner->parallelPrefill &&
                (!threadTpOwner->hybrid.hostMoe || Qwen4ResidentExperts::Get(this));
            const bool parallelHistory = parallel && state.processedTokens.size() == state.parallelPlePrefillLength;
            auto finishPrefill = [&](Data &embedding, const std::vector<int> &tokens, int p1, int p2) {
                state.previousToken1 = p1;
                state.previousToken2 = p2;
                state.processedTokens.insert(state.processedTokens.end(), tokens.begin(), tokens.begin() + seq);
                if (parallelHistory) state.parallelPlePrefillLength = state.processedTokens.size();
                RunPLEProjection(embedding, hyperInput, state, output, nullptr);
            };
            // Every rank tracks the full history. Partition the lookups by row,
            // then gather the decoded vectors before the PLE projection.
            const int tpWorld = ThreadTpWorldSize();
            if (parallel && !pleDiskReader && seq >= 256 && seq % tpWorld == 0) {
                std::vector<int> extractedTokens;
                const auto *tokens = PrefillHostTokens(inputIds, hostInputTokens, extractedTokens);
                Data localEmbedding;
                int p1 = state.previousToken1 < 0 ? eosToken : state.previousToken1;
                int p2 = state.previousToken2 < 0 ? eosToken : state.previousToken2;
                bool staged = false;
                if (tokens && parallelHistory) {
                    const int rows = seq / tpWorld;
                    const int first = threadTpRank * rows;
                    std::vector<std::array<int, 3>> keys;
                    keys.reserve(rows);
                    for (int i = 0; i < seq; ++i) {
                        const int token = (*tokens)[i];
                        if (i >= first && i < first + rows) keys.push_back({token, p1, p2});
                        AdvancePLEHistory(token, eosToken, p1, p2);
                    }
                    FastllmCudaSetDevice(myDev);
                    auto &stage = PinnedInputStaging::ForDevice(threadTpOwner->prefillPleUpload[threadTpRank], myDev);
                    staged = StagePackedPLE(keys, stage, localEmbedding, {1, rows, pleEmbedDim}, myDev, true);
                }
                if (ThreadTpAllTrue(staged)) {
                    Data embedding;
                    AssertInFastLLM(ThreadTpAllGatherRows(localEmbedding, embedding), "Qwen4 TP PLE gather failed.");
                    finishPrefill(embedding, *tokens, p1, p2);
                    return;
                }
            }
            const bool readyLocal = EnsurePinnedPleContext(myDev);
            if (ThreadTpAllTrue(readyLocal)) {
                std::vector<int> extractedTokens;
                const auto *tokPtr = PrefillHostTokens(inputIds, hostInputTokens, extractedTokens);
                if (tokPtr) {
                    FastllmCudaSetDevice(myDev);
                    int p1 = state.previousToken1 < 0 ? eosToken : state.previousToken1;
                    int p2 = state.previousToken2 < 0 ? eosToken : state.previousToken2;
                    int32_t histHost[2] = {p1, p2};
                    Data tokDev(DataType::INT32, {seq}), histDev(DataType::INT32, {2});
                    for (Data *t : {&tokDev, &histDev}) {
                        t->dataDevice = DataDevice::CUDA;
                        t->dataDeviceIds = {myDev};
                        t->Allocate(false);
                    }
                    FastllmCudaCopyFromHostToDevice(tokDev.cudaData, const_cast<int *>(tokPtr->data()), size_t(seq) * sizeof(int32_t));
                    FastllmCudaCopyFromHostToDevice(histDev.cudaData, histHost, 2 * sizeof(int32_t));
                    Data embedding(DataType::FLOAT32, {1, seq, pleEmbedDim});
                    embedding.ToDevice(DataDevice::CUDA, std::vector<int>{myDev}, false);
                    embedding.Allocate(false);
                    if (FastllmCudaQwen4GatherPinnedPle(pinnedPleCtx, tokDev.cudaData, histDev.cudaData,
                            embedding.cudaData, seq)) {
                        for (int i = 0; i < seq; ++i) AdvancePLEHistory((*tokPtr)[i], eosToken, p1, p2);
                        finishPrefill(embedding, *tokPtr, p1, p2);
                        return;
                    }
                }
            }
        }
        Data diskEmbedding;
        if (packedPrefill && TryPrepareDiskPrefillPLE(hyperInput, inputIds, state, diskEmbedding, hostInputTokens,
                                                       prefetched, true)) {
            RunPLEProjection(diskEmbedding, hyperInput, state, output, nullptr);
            return;
        }
#endif
        // PLE consumes replicated residuals. One lookup/projection/convolution
        // followed by a broadcast avoids four identical host reads and pool use.
        if (threadTpRank == 0) {
            Data embedding;
            bool staged = false;
#if !defined(USE_ROCM)
            if (packedPrefill && inputIds.dims.size() == 2 &&
                inputIds.dims[0] == 1 && inputIds.dims[1] > 1 && inputIds.dims[1] <= 65535 &&
                EnsurePinnedPleContext(threadTpOwner->devices.front())) {
                const int dev0 = threadTpOwner->devices.front();
                const int seq = inputIds.dims[1];
                std::vector<int> extractedTokens;
                const auto *tokPtr = PrefillHostTokens(inputIds, hostInputTokens, extractedTokens);
                if (tokPtr) {
                    FastllmCudaSetDevice(dev0);
                    int p1 = state.previousToken1 < 0 ? eosToken : state.previousToken1;
                    int p2 = state.previousToken2 < 0 ? eosToken : state.previousToken2;
                    int32_t histHost[2] = {p1, p2};
                    Data tokDev(DataType::INT32, {seq}), histDev(DataType::INT32, {2});
                    for (Data *t : {&tokDev, &histDev}) {
                        t->dataDevice = DataDevice::CUDA;
                        t->dataDeviceIds = {dev0};
                        t->Allocate(false);
                    }
                    FastllmCudaCopyFromHostToDevice(tokDev.cudaData, const_cast<int *>(tokPtr->data()), size_t(seq) * sizeof(int32_t));
                    FastllmCudaCopyFromHostToDevice(histDev.cudaData, histHost, 2 * sizeof(int32_t));
                    embedding.dataType = DataType::FLOAT32;
                    embedding.UpdateUnitSize();
                    embedding.Resize({1, seq, pleEmbedDim});
                    embedding.ToDevice(DataDevice::CUDA, std::vector<int>{dev0}, false);
                    embedding.Allocate(false);
                    if (FastllmCudaQwen4GatherPinnedPle(pinnedPleCtx, tokDev.cudaData, histDev.cudaData,
                            embedding.cudaData, seq)) {
                        for (int i = 0; i < seq; ++i) AdvancePLEHistory((*tokPtr)[i], eosToken, p1, p2);
                        state.previousToken1 = p1;
                        state.previousToken2 = p2;
                        state.processedTokens.insert(state.processedTokens.end(),
                            tokPtr->begin(), tokPtr->begin() + seq);
                        staged = true;
                    } else {
                        embedding.FreeSpace();
                    }
                }
            }
#endif
            if (!staged && packedPrefill && inputIds.dims[1] > 1 && hostInputTokens &&
                hostInputTokens->size() == size_t(inputIds.dims[1])) {
                staged = StagePackedPrefillPLE(*hostInputTokens, state, threadTpOwner->prefillPleUpload[0],
                                              embedding, threadTpOwner->devices.front());
            }
            RunPLE(hyperInput, inputIds, state, output, hostInputTokens, prefetched, nullptr,
                   staged ? &embedding : nullptr);
        } else {
            // PLE's recurrent history belongs to rank zero, but prefix
            // matching and speculative rollback need the tokens on every rank.
            const int count = inputIds.Count(0);
            if (hostInputTokens && (int)hostInputTokens->size() >= count) {
                state.processedTokens.insert(state.processedTokens.end(),
                    hostInputTokens->begin(), hostInputTokens->begin() + count);
            } else {
                Data idsCpu;
                ToDataType(inputIds, idsCpu, DataType::FLOAT32);
                idsCpu.ToDevice(DataDevice::CPU);
                const auto *ids = reinterpret_cast<const float *>(idsCpu.cpuData);
                for (int i = 0; i < count; ++i) {
                    state.processedTokens.push_back((int)(ids[i] + 0.01f));
                }
            }
            output.dataType = hyperInput.dataType;
            output.UpdateUnitSize();
            output.Resize(hyperInput.dims);
            output.ToDevice(DataDevice::CUDA,
                            std::vector<int>{threadTpOwner->devices[threadTpRank]}, false);
            output.Allocate(false);
        }
        AssertInFastLLM(output.Count(0) <= std::numeric_limits<int>::max(),
                        "Qwen4 TP PLE broadcast is too large.");
        threadTpOwner->Barrier();
        FastllmNcclBroadcast(output.cudaData, output.Count(0), output.dataType,
                             threadTpOwner->devices.front(),
                             threadTpOwner->devices[threadTpRank]);
        threadTpOwner->Barrier();
#endif
    }

    bool Qwen4ExpModel::RestoreThreadTpPrefixSnapshot(
            ResponseContext *context,
            const std::shared_ptr<PrefixSnapshot> &snapshot) {
        ThreadTpState &tp = *threadTpState;
        std::lock_guard<std::mutex> guard(tp.forwardMutex);
        if (tp.ranks.empty() || snapshot->ranks.size() != tp.ranks.size() ||
            (int)context->pastKeyValues.size() < block_cnt) return false;
        for (const auto &shard : snapshot->ranks) {
            if (!shard || shard->cachedLen != snapshot->cachedLen ||
                shard->tokens != snapshot->tokens) return false;
        }
        const Data *key = &context->pastKeyValues.front().first;
        if (tp.caches.count(key)) return false;
        // All ranks have to agree on the kind of storage and the lane id.
        const int laneMode = PrefixSnapshotLaneMode(*snapshot->ranks.front());
        if (laneMode < 0 || (laneMode == 1 && maxBatch != 1)) return false;
        for (size_t r = 1; r < tp.ranks.size(); ++r)
            if (PrefixSnapshotLaneMode(*snapshot->ranks[r]) != laneMode) return false;
        // A restored request needs its own mutable buffers; an idle graph's
        // captured addresses cannot be transplanted onto a prefix snapshot.
        tp.ReleaseCache(nullptr, tp.idleCache);
        auto entry = std::make_unique<ThreadTpState::RequestCache>();
        entry->ranks.resize(tp.ranks.size());
        for (size_t rank = 1; rank < tp.ranks.size(); ++rank) {
            entry->ranks[rank].resize(block_cnt);
        }
        bool forceCopy = false;
        if (laneMode >= 2) {
            std::vector<const Data *> laneKeys(tp.ranks.size());
            for (size_t rank = 0; rank < tp.ranks.size(); ++rank) {
                auto &cache = rank == 0 ? context->pastKeyValues : entry->ranks[rank];
                laneKeys[rank] = &cache.front().first;
            }
            // Validate and claim every rank's lane atomically; no snapshot is
            // erased unless all ranks agree. If another request owns the lane,
            // copy the snapshot's host prefix into fresh backings instead of
            // dropping a valid cached prefix to a full recompute.
            if (!ClaimThreadTpPrefixLanes(laneKeys, snapshot, laneMode - 2, forceCopy)) return false;
            entry->prefixLaneClaimed = !forceCopy;
        }
#ifdef USE_CUDA
        Qwen4CudaDeviceGuard deviceGuard;
#endif
        bool restored = true;
        try {
            for (size_t rank = 0; rank < tp.ranks.size(); ++rank) {
#ifdef USE_CUDA
                FastllmCudaSetDevice(tp.devices[rank]);
#endif
                auto &cache = rank == 0 ? context->pastKeyValues : entry->ranks[rank];
                restored = tp.ranks[rank]->RestorePrefixSnapshot(
                    cache, context->generationConfig, snapshot->ranks[rank],
                    kvMemConfig.enabled ? KVReservationTokens(*context, kvMemConfig.maxTokens) : 0,
                    forceCopy, !context->prefixImages.empty());
#ifdef USE_CUDA
                // Rank workers run on different per-thread streams.
                FastllmCudaSyncCurrentThreadStream();
#endif
                if (!restored) break;
            }
        } catch (...) {
            entry->failed = true;
            tp.ReleaseCache(key, entry);
            throw;
        }
        if (!restored) {
            entry->failed = true;
            tp.ReleaseCache(key, entry);
            // Retire the whole hit, including a target-only snapshot rejected
            // after enabling MTP. Recompute once and record compatible shards.
            for (size_t rank = 0; rank < tp.ranks.size(); ++rank) {
                auto &model = *tp.ranks[rank];
                std::lock_guard<std::mutex> lock(model.prefixCacheMutex);
                auto &records = model.prefixSnapshots;
                records.erase(std::remove(records.begin(), records.end(),
                                          snapshot->ranks[rank]), records.end());
            }
            return false;
        }
        tp.caches.emplace(key, std::move(entry));
        return true;
    }

    Qwen4ExpModel::Qwen4ExpModel() : Qwen3NextModel() {
        this->canDoBatchForward = true;
        // Decode batches share projections and experts while each segment
        // retains its own KV, recurrent state and MTP acceptance history.
        this->canDoConcurrentForward = true;
        this->model_type = "qwen4_exp";
        this->model_struct = "qwen4_exp";
        this->strictThinking = true;
        this->defaultChunkedPrefillSize = 4096;
        this->block_cnt = 48;
        this->rotary_dim = 64;

        this->weight.embeddingNames.clear();
        this->weight.linearNames.clear();
        this->weight.embeddingNames.insert(languagePrefix + "embed_tokens.weight");
        this->weight.linearNames = {
            "lm_head.weight",
            languagePrefix + "hyper_connection_mixer.input_mix_weight_down.weight",
            languagePrefix + "hyper_connection_mixer.input_mix_weight_up.weight",
            languagePrefix + "layers.*.attn_hyper_connection.input_mix_weight_down.weight",
            languagePrefix + "layers.*.attn_hyper_connection.input_mix_weight_up.weight",
            languagePrefix + "layers.*.attn_hyper_connection.block_inject_weight.weight",
            languagePrefix + "layers.*.mlp_hyper_connection.input_mix_weight_down.weight",
            languagePrefix + "layers.*.mlp_hyper_connection.input_mix_weight_up.weight",
            languagePrefix + "layers.*.mlp_hyper_connection.block_inject_weight.weight",
            languagePrefix + "layers.*.linear_attn.in_proj_qkv.weight",
            languagePrefix + "layers.*.linear_attn.in_proj_z.weight",
            languagePrefix + "layers.*.linear_attn.in_proj_b.weight",
            languagePrefix + "layers.*.linear_attn.in_proj_a.weight",
            languagePrefix + "layers.*.linear_attn.out_proj.weight",
            languagePrefix + "layers.*.self_attn.q_proj.weight",
            languagePrefix + "layers.*.self_attn.k_proj.weight",
            languagePrefix + "layers.*.self_attn.v_proj.weight",
            languagePrefix + "layers.*.self_attn.o_proj.weight",
            languagePrefix + "layers.*.self_attn.indexer.index_qk_proj.weight",
            languagePrefix + "layers.*.mlp.gate.weight",
            languagePrefix + "layers.*.mlp.shared_expert_gate.weight",
            languagePrefix + "layers.*.mlp.shared_expert.gate_proj.weight",
            languagePrefix + "layers.*.mlp.shared_expert.up_proj.weight",
            languagePrefix + "layers.*.mlp.shared_expert.down_proj.weight",
            languagePrefix + "layers.*.mlp.shared_expert.gateup_proj.weight",
            languagePrefix + "layers.*.mlp.experts.*.gate_proj.weight",
            languagePrefix + "layers.*.mlp.experts.*.up_proj.weight",
            languagePrefix + "layers.*.mlp.experts.*.down_proj.weight",
            languagePrefix + "layers.*.mlp.experts.*.gateup_proj.weight",
            languagePrefix + "layers.*.mlp.experts.gate_up_proj",
            languagePrefix + "layers.*.mlp.experts.down_proj",
            languagePrefix + "layers.*.ple.key_proj.weight",
            languagePrefix + "layers.*.ple.value_proj.weight",
            "mtp.fc_embedding.weight",
            "mtp.fc_hidden.weight",
            "mtp.hyper_connection_mixer.input_mix_weight_down.weight",
            "mtp.hyper_connection_mixer.input_mix_weight_up.weight",
            "mtp.layers.*.attn_hyper_connection.input_mix_weight_down.weight",
            "mtp.layers.*.attn_hyper_connection.input_mix_weight_up.weight",
            "mtp.layers.*.attn_hyper_connection.block_inject_weight.weight",
            "mtp.layers.*.mlp_hyper_connection.input_mix_weight_down.weight",
            "mtp.layers.*.mlp_hyper_connection.input_mix_weight_up.weight",
            "mtp.layers.*.mlp_hyper_connection.block_inject_weight.weight",
            "mtp.layers.*.self_attn.q_proj.weight",
            "mtp.layers.*.self_attn.k_proj.weight",
            "mtp.layers.*.self_attn.v_proj.weight",
            "mtp.layers.*.self_attn.o_proj.weight",
            "mtp.layers.*.self_attn.indexer.index_qk_proj.weight",
            "mtp.layers.*.mlp.gate.weight",
            "mtp.layers.*.mlp.shared_expert_gate.weight",
            "mtp.layers.*.mlp.shared_expert.gate_proj.weight",
            "mtp.layers.*.mlp.shared_expert.up_proj.weight",
            "mtp.layers.*.mlp.shared_expert.down_proj.weight",
            "mtp.layers.*.mlp.shared_expert.gateup_proj.weight",
            "mtp.layers.*.mlp.experts.*.gate_proj.weight",
            "mtp.layers.*.mlp.experts.*.up_proj.weight",
            "mtp.layers.*.mlp.experts.*.down_proj.weight",
            "mtp.layers.*.mlp.experts.*.gateup_proj.weight"
        };
    }

    Qwen4ExpModel::~Qwen4ExpModel() {
        ShutdownRuntime();
        threadTpState.reset();
        for (auto &item : decodeServingSlots) ReleaseDecodeServingSlot(item.second);
        decodeServingSlots.clear();
        for (auto &slot : idleDecodeServingSlots) ReleaseDecodeServingSlot(slot);
        idleDecodeServingSlots.clear();
#ifdef USE_CUDA
        prefillPipeline.reset();
#ifndef USE_ROCM
        hybridPeer.reset();
        if (pinnedPleCtx) {
            FastllmCudaQwen4DestroyPinnedPle(pinnedPleCtx);
            pinnedPleCtx = nullptr;
            pinnedPleDevice = -1;
            pinnedPleTried = false;
        }
#endif
#endif
        {
            std::lock_guard<std::mutex> guard(this->prefixCacheMutex);
            this->pendingPrefixRestores.clear();
            this->prefixSnapshots.clear();
        }
        {
            std::lock_guard<std::mutex> guard(this->stateMutex);
            this->decodeCudaGraphStates.clear();
            this->requestStates.clear();
        }
        ClearServingBatchGraphs();
        servingCache.reset();
#if defined(USE_CUDA) && !defined(USE_ROCM)
        auto releaseResidentFp8 = [](std::vector<Data *> &layer) {
            if (layer.size() < 4 || !layer[2] || (layer[2]->dataType != FP8_E4M3 &&
                    layer[2]->dataType != FP8_E4M3_BLOCK_128 && layer[2]->dataType != FP8_E4M3_MARLIN) ||
                layer[2]->dataDevice != CUDA || layer[2]->dataDeviceIds.empty()) return;
            CudaDeviceScope device(layer[2]->dataDeviceIds);
            ReleaseCudaIndexedMoeWeights(layer.data());
        };
        for (auto &layer : weights) releaseResidentFp8(layer);
        releaseResidentFp8(mtpMoeWeights);
#endif
        if (threadTpRank < 0 || !threadTpOwner->hybrid.hostMoe || hybridEpWorld > 1) {
#if defined(USE_CUDA) && !defined(USE_ROCM)
            DiscardMoeExchange(weights);
#endif
            ReleaseMoeCudaCache(this->weights);
        }
#ifdef USE_CUDA
        if (threadTpRank >= 0) {
            FastllmCudaSetDevice(threadTpOwner->devices[threadTpRank]);
            for (int i = 0; i < (int)this->weights.size(); ++i) {
                if (threadTpOwner->hybrid.hostMoeLayers[i]) continue;
                auto &layer = this->weights[i];
                if (layer.size() > 2 && layer[2] != nullptr)
                    FastllmCudaReleaseMergeMOEVllmMarlinCache(layer[2]);
            }
            if ((!threadTpOwner->hybrid.hostMoeLayers.back() || threadTpOwner->mtpGpuExperts) &&
                mtpMoeWeights.size() > 2 && mtpMoeWeights[2])
                FastllmCudaReleaseMergeMOEVllmMarlinCache(mtpMoeWeights[2]);
        }
#endif
    }

    void Qwen4ExpModel::SetNvfp4PrefillMode(Nvfp4PrefillMode mode) {
        basellm::SetMoeAtype(DataType::DATA_AUTO_NONE);
        nvfp4Prefill = mode;
    }

    void Qwen4ExpModel::SetMoeAtype(DataType type) {
        if (type == DataType::FP4_E2M1) {
            SetNvfp4PrefillMode(Nvfp4PrefillMode::Ordered);
        } else {
            basellm::SetMoeAtype(type);
            nvfp4Prefill = Nvfp4PrefillMode::Disabled;
        }
    }

    void Qwen4ExpModel::InitParams() {
        // The public checkpoint is multimodal and stores text settings below
        // text_config.  FastLLM's common initializer consumes flat keys.
        std::map<std::string, std::string> flattened;
        for (const auto &item : this->weight.dicts) {
            if (!Qwen4StartsWith(item.first, "text_config.")) {
                continue;
            }
            std::string key = item.first.substr(std::strlen("text_config."));
            flattened[key] = item.second;
            if (Qwen4StartsWith(key, "rope_parameters.")) {
                flattened[key.substr(std::strlen("rope_parameters."))] = item.second;
            }
        }
        for (const auto &item : flattened) {
            if (this->weight.dicts.find(item.first) == this->weight.dicts.end()) {
                this->weight.dicts[item.first] = item.second;
            }
        }

        basellm::InitParams();

        this->num_experts = Qwen4DictInt(weight.dicts, "num_experts", 512);
        this->num_experts_per_tok = Qwen4DictInt(weight.dicts, "num_experts_per_tok", 10);
        this->norm_topk_prob = true;
        this->routed_scaling_factor = Qwen4DictFloat(weight.dicts, "routed_scaling_factor", 1.0f);
        this->num_key_value_heads = Qwen4DictInt(weight.dicts, "num_key_value_heads", 2);
        this->head_dim = Qwen4DictInt(weight.dicts, "head_dim", 256);
        this->num_k_heads = Qwen4DictInt(weight.dicts, "linear_num_key_heads", 16);
        this->num_v_heads = Qwen4DictInt(weight.dicts, "linear_num_value_heads", 48);
        this->head_k_dim = Qwen4DictInt(weight.dicts, "linear_key_head_dim", 128);
        this->head_v_dim = Qwen4DictInt(weight.dicts, "linear_value_head_dim", 128);
        this->linearConvKernel = Qwen4DictInt(weight.dicts, "linear_conv_kernel_dim", 4);
        this->rms_norm_eps = Qwen4DictFloat(weight.dicts, "rms_norm_eps", 1e-6f);
        this->max_positions = Qwen4DictInt(weight.dicts, "max_position_embeddings", 262144);
        this->hcCount = Qwen4DictInt(weight.dicts, "hc_count", 4);
        this->hcLowRank = Qwen4DictInt(weight.dicts, "hc_lowrank", 320);
        this->pleEmbedDim = Qwen4DictInt(weight.dicts, "ple_embed_dim", this->embed_dim);
        this->pleConvKernel = Qwen4DictInt(weight.dicts, "ple_conv_kernel_size", 4);
        this->ngramSize = Qwen4DictInt(weight.dicts, "ngram_size", 3);
        this->headsPerNgram = Qwen4DictInt(weight.dicts, "heads_per_ngram", 8);
        this->ngramHeads = (this->ngramSize - 1) * this->headsPerNgram;
        this->ngramHeadDim = this->pleEmbedDim / this->ngramHeads;
        this->ngramVocabBase = Qwen4DictInt(weight.dicts, "ngram_vocab_size_base", 20000000);
        this->ngramShardCount = Qwen4DictInt(weight.dicts, "split_ngram_parts", 128);
        this->eos_token_id = Qwen4DictInt(weight.dicts, "eos_token_id", 248044);
        this->eosToken = Qwen4DictInt(weight.dicts, "ple_eos_token_id", this->eos_token_id);
        this->pleSeed = Qwen4DictInt(weight.dicts, "seed", 1234);
        this->indexerHeads = Qwen4DictInt(weight.dicts, "indexer_n_heads", 4);
        this->indexerKvHeads = Qwen4DictInt(weight.dicts, "indexer_kv_heads", 1);
        this->indexerHeadDim = Qwen4DictInt(weight.dicts, "indexer_head_dim", 128);
        this->indexerBudget = Qwen4DictInt(weight.dicts, "indexer_budget", 2048);
        this->indexerCompressRatio = Qwen4DictInt(weight.dicts, "indexer_compress_ratio", 4);

        InitThreadTp();
        if (threadTpRank < 0) InitExecutionMode();

        auto parseIntegerArray = [&](const std::string &key,
                                     std::vector<int> &values) {
            auto iterator = this->weight.dicts.find(key);
            if (iterator == this->weight.dicts.end() ||
                iterator->second.empty() || iterator->second[0] != '[') {
                return;
            }
            std::string error;
            const json11::Json array =
                json11::Json::parse(iterator->second, error);
            if (!error.empty() || !array.is_array()) {
                return;
            }
            std::vector<int> parsed;
            for (const auto &item : array.array_items()) {
                parsed.push_back(item.int_value());
            }
            values.swap(parsed);
        };
        parseIntegerArray("mrope_section", this->mropeSections);

        this->visionDepth = Qwen4DictInt(
            weight.dicts, "vision_config.depth", 0);
        this->visionHiddenSize = Qwen4DictInt(
            weight.dicts, "vision_config.hidden_size", 0);
        this->visionNumHeads = Qwen4DictInt(
            weight.dicts, "vision_config.num_heads", 0);
        this->visionIntermediateSize = Qwen4DictInt(
            weight.dicts, "vision_config.intermediate_size", 0);
        this->visionPatchSize = Qwen4DictInt(
            weight.dicts, "vision_config.patch_size", 16);
        this->visionTemporalPatchSize = Qwen4DictInt(
            weight.dicts, "vision_config.temporal_patch_size", 2);
        this->visionSpatialMergeSize = Qwen4DictInt(
            weight.dicts, "vision_config.spatial_merge_size", 2);
        this->visionOutHiddenSize = Qwen4DictInt(
            weight.dicts, "vision_config.out_hidden_size", this->embed_dim);
        this->visionNumPositionEmbeddings = Qwen4DictInt(
            weight.dicts, "vision_config.num_position_embeddings", 0);
        this->visionNumGridPerSide = this->visionNumPositionEmbeddings > 0
            ? (int)(std::sqrt((double)this->visionNumPositionEmbeddings) + 0.5)
            : 0;
        this->visionHeadDim = this->visionNumHeads > 0
            ? this->visionHiddenSize / this->visionNumHeads : 0;
        this->imageTokenId = Qwen4DictInt(
            weight.dicts, "image_token_id", -1);
        this->videoTokenId = Qwen4DictInt(
            weight.dicts, "video_token_id", -1);
        this->visionDeepstackIndexes.clear();
        parseIntegerArray("vision_config.deepstack_visual_indexes",
                          this->visionDeepstackIndexes);

        this->rotary_dim = (int)(this->head_dim *
            Qwen4DictFloat(weight.dicts, "partial_rotary_factor", 0.25f) + 1e-5f);
        if (this->mropeSections.size() != 3 ||
            this->mropeSections[0] + this->mropeSections[1] +
                    this->mropeSections[2] != this->rotary_dim / 2) {
            const int base = this->rotary_dim / 6;
            this->mropeSections = {
                base, base, this->rotary_dim / 2 - base * 2};
        }
        this->rope_base = Qwen4DictFloat(weight.dicts, "rope_theta", 10000000.0f);

        this->linearLayers.assign(this->block_cnt, true);
        for (int layer = 0; layer < this->block_cnt; layer++) {
            this->linearLayers[layer] = ((layer + 1) % 4 != 0);
        }
        auto layerTypesIt = this->weight.dicts.find("layer_types");
        if (layerTypesIt != this->weight.dicts.end()) {
            std::string error;
            json11::Json values = json11::Json::parse(layerTypesIt->second, error);
            if (error.empty() && values.is_array() &&
                values.array_items().size() == (size_t)this->block_cnt) {
                for (int layer = 0; layer < this->block_cnt; layer++) {
                    this->linearLayers[layer] =
                        values.array_items()[layer].string_value() == "linear_attention";
                }
            }
        }
        for (int layer = 0; layer < this->block_cnt; layer++) {
            if (!this->IsLinearAttentionLayer(layer)) {
                this->kvCacheId = layer;
                break;
            }
        }

        // ple_layer_ids are one-indexed.  The released checkpoint has one PLE
        // at decoder layer 2, i.e. C++ layer index 1.
        this->pleLayer = 1;
        auto pleLayersIt = this->weight.dicts.find("ple_layer_ids");
        if (pleLayersIt != this->weight.dicts.end()) {
            std::string error;
            json11::Json values = json11::Json::parse(pleLayersIt->second, error);
            if (error.empty() && values.is_array() && !values.array_items().empty()) {
                this->pleLayer = values.array_items()[0].int_value() - 1;
            }
        }

        AssertInFastLLM(this->hcCount > 1 && this->embed_dim > 0,
                        "Qwen4-Exp invalid hyper-connection configuration.");
        AssertInFastLLM(this->ngramHeads > 0 &&
                        this->pleEmbedDim % this->ngramHeads == 0,
                        "Qwen4-Exp invalid PLE embedding dimensions.");
        AssertInFastLLM(this->num_v_heads % this->num_k_heads == 0,
                        "Qwen4-Exp GDN value heads must be divisible by key heads.");
        AssertInFastLLM(this->indexerKvHeads == 1 &&
                        this->indexerBudget % this->indexerCompressRatio == 0,
                        "Qwen4-Exp QSA requires one KV head and a divisible token budget.");

        const float linearInvScale =
            1.0f / std::sqrt((float)this->head_k_dim);
        Data linearInvScaleData(
            DataType::FLOAT32, {this->head_k_dim},
            std::vector<float>(this->head_k_dim, linearInvScale));
        this->linearInvScaleData.CopyFrom(linearInvScaleData);

        const bool ggufModel = weight.dicts["gguf_architecture"] == "qwen4exp";
        if (ggufModel) {
            auto integers = [&](const std::string &name, size_t count) {
                std::string error;
                const auto array = json11::Json::parse(weight.dicts[name], error);
                AssertInFastLLM(error.empty() && array.is_array() && array.array_items().size() == count,
                                "Qwen4 GGUF invalid PLE metadata: " + name);
                std::vector<uint64_t> values;
                for (const auto &item : array.array_items()) {
                    const double number = item.number_value();
                    AssertInFastLLM(item.is_number() && number >= 0 && number <= 9007199254740991.0 &&
                                    number == std::floor(number), "Qwen4 GGUF PLE integer is not exactly representable.");
                    values.push_back((uint64_t)number);
                }
                return values;
            };
            AssertInFastLLM(ngramSize >= 2 && ngramSize <= 3 && pleLayer >= 0 && pleLayer < block_cnt,
                            "Qwen4 GGUF has an unsupported PLE layout.");
            pleMultipliers = integers("ple_layer_multipliers", ngramSize);
            const auto offsets = integers("ple_head_offsets", ngramHeads);
            const auto sizes = integers("ple_head_vocab_sizes", ngramHeads);
            pleHeadOffsets.assign(offsets.begin(), offsets.end());
            pleHeadVocabSizes.assign(sizes.begin(), sizes.end());
            for (int head = 0; head < ngramHeads; head++) {
                AssertInFastLLM(sizes[head] > 0 && offsets[head] + sizes[head] <= INT32_MAX,
                                "Qwen4 GGUF PLE head range is invalid.");
            }
        } else {
            // Rebuild HF hash metadata without truncating uint64 multipliers
            // through the int32 parameter representation.
            this->pleMultipliers.clear();
            uint64_t unigramVocab = (uint64_t)Qwen4DictInt(weight.dicts, "vocab_size", 248320);
            uint64_t maxLong = (uint64_t)std::numeric_limits<int64_t>::max();
            uint64_t multiplierMax = maxLong / std::max<uint64_t>(unigramVocab, 1);
            uint64_t halfBound = std::max<uint64_t>(1, multiplierMax / 2);
            uint64_t baseSeed = (uint64_t)this->pleSeed; // PLE index is zero here.
            for (int index = 0; index < this->ngramSize; index++) {
                uint64_t value = baseSeed + kSplitMixGamma * (uint64_t)(index + 1);
                this->pleMultipliers.push_back(
                    2 * (Qwen4SplitMix64(value) % halfBound) + 1);
            }

            this->pleHeadVocabSizes.clear();
            this->pleHeadOffsets.clear();
            int64_t candidate = (int64_t)this->ngramVocabBase - 1;
            int64_t offset = 0;
            for (int head = 0; head < this->ngramHeads; head++) {
                do {
                    candidate++;
                } while (!Qwen4IsPrime(candidate));
                this->pleHeadVocabSizes.push_back(candidate);
                this->pleHeadOffsets.push_back(offset);
                offset += candidate;
            }
        }

        this->weights.clear();
        this->biass.clear();
        this->preparedWeights.store(false, std::memory_order_release);
        this->ggufWeightsRestored = false;
        this->mtpWeightsStatus.store(-1, std::memory_order_release);

        auto mergeGgufIndexer = [&](const std::string &indexer) {
            this->weightMergeRules.push_back(WeightMergeRule({WeightMergeRuleSingle(
                {indexer + "index_q_proj.weight", indexer + "index_k_proj.weight"},
                indexer + "index_qk_proj.weight", std::string("linear"))}));
        };
        for (int layer = 0; layer < this->block_cnt; layer++) {
            if (ggufModel && !IsLinearAttentionLayer(layer)) {
                mergeGgufIndexer(languagePrefix + "layers." + std::to_string(layer) + ".self_attn.indexer.");
            }
            const std::string mlp = languagePrefix + "layers." +
                                    std::to_string(layer) + ".mlp.";
            const std::string sharedGate = mlp + "shared_expert.gate_proj.weight";
            const std::string sharedUp = mlp + "shared_expert.up_proj.weight";
            const std::string sharedGateUp = mlp + "shared_expert.gateup_proj.weight";
            this->weightMergeRules.push_back(WeightMergeRule({
                WeightMergeRuleSingle({sharedGate, sharedUp}, sharedGateUp,
                                      std::string("linearSwiglu"))}));

            for (int expert = 0; expert < this->num_experts; expert++) {
                const std::string expertPrefix = mlp + "experts." +
                                                 std::to_string(expert) + ".";
                const std::string gate = expertPrefix + "gate_proj.weight";
                const std::string up = expertPrefix + "up_proj.weight";
                const std::string gateUp = expertPrefix + "gateup_proj.weight";
                const std::string down = expertPrefix + "down_proj.weight";
                this->weightMergeRules.push_back(WeightMergeRule({
                    WeightMergeRuleSingle({gate, up}, gateUp,
                                          std::string("linearSwiglu"))}));
                this->AddSpecialWeight(gateUp, "linearSwiglu", layer);
                this->AddSpecialWeight(down, "linearColumn", layer);
                this->moeLinears.insert(gate);
                this->moeLinears.insert(up);
                this->moeLinears.insert(down);
            }
        }
        if (Qwen4MtpDraftsPerStep() > 0) {
            if (ggufModel) mergeGgufIndexer("mtp.layers.0.self_attn.indexer.");
            const std::string mlp = "mtp.layers.0.mlp.";
            const std::string sharedGate =
                mlp + "shared_expert.gate_proj.weight";
            const std::string sharedUp =
                mlp + "shared_expert.up_proj.weight";
            this->weightMergeRules.push_back(WeightMergeRule({
                WeightMergeRuleSingle(
                    {sharedGate, sharedUp},
                    mlp + "shared_expert.gateup_proj.weight",
                    std::string("linearSwiglu"))}));
            for (int expert = 0; expert < this->num_experts; expert++) {
                const std::string expertPrefix = mlp + "experts." +
                    std::to_string(expert) + ".";
                const std::string gate = expertPrefix + "gate_proj.weight";
                const std::string up = expertPrefix + "up_proj.weight";
                const std::string gateUp =
                    expertPrefix + "gateup_proj.weight";
                const std::string down = expertPrefix + "down_proj.weight";
                this->weightMergeRules.push_back(WeightMergeRule({
                    WeightMergeRuleSingle(
                        {gate, up}, gateUp,
                        std::string("linearSwiglu"))}));
                // MTP follows the last target layer's placement policy. This
                // keeps the standard --moe_device behavior while pure CUDA
                // naturally leaves all draft experts on the GPU.
                this->AddSpecialWeight(
                    gateUp, "linearSwiglu", this->block_cnt - 1);
                this->AddSpecialWeight(
                    down, "linearColumn", this->block_cnt - 1);
                this->moeLinears.insert(gate);
                this->moeLinears.insert(up);
                this->moeLinears.insert(down);
            }
        }
        if (weight.dicts.count("dflash.model_path")) {
            dflash = std::make_unique<QwenDFlashRuntime>(*this);
        }

    }

    std::map<std::string, std::vector<std::pair<std::string, DataType>>>
    Qwen4ExpModel::GetTensorMap(const std::vector<std::string> &tensorNames) {
        std::map<std::string, std::vector<std::pair<std::string, DataType>>> result;
        std::vector<std::string> ordinary;
        const bool compactNvfp4Experts = std::any_of(
            tensorNames.begin(), tensorNames.end(), [](const std::string &name) {
                if (name.find(".mlp.experts.") == std::string::npos) {
                    return false;
                }
                // Scalar safetensors (including weight_scale_2) are omitted
                // from GetSortedItemNames().  The planar block-scale tensor is
                // non-scalar and therefore is the reliable model-map marker.
                return Qwen4EndsWith(name, ".weight_scale") ||
                       Qwen4EndsWith(name, ".weight_scale_2");
            });
        const bool scaledFp8Ple = std::any_of(
            tensorNames.begin(), tensorNames.end(), [](const std::string &name) {
                return name.find(
                    "ple_embedding.ngram_embedding.weight_scale") !=
                    std::string::npos;
            });
        const bool loadMtp = !dflash && Qwen4MtpDraftsPerStep() > 0;
        if (dflash) result = dflash->MapExternalWeights(tensorNames);
        for (const std::string &name : tensorNames) {
            if (result.count(name)) continue;
            const bool mtpWeight = Qwen4StartsWith(name, "mtp.");
            if (name != "lm_head.weight" &&
                !Qwen4StartsWith(name, languagePrefix) &&
                !Qwen4StartsWith(name, visualPrefix) &&
                !(mtpWeight && loadMtp)) {
                // MTP remains opt-in so normal inference keeps its established
                // memory footprint. Vision weights are loaded when present so
                // the public conditional-generation checkpoint is complete.
                continue;
            }
            if (Qwen4StartsWith(name, visualPrefix)) {
                // ModelOpt explicitly excludes model.visual.* from NVFP4.
                // Keep only matrix weights on FastLLM's standard FP16 Linear
                // path; biases, norms and positional embeddings stay FP32,
                // as required by the generic CUDA/CPU operation contracts.
                const bool visualLinear =
                    name == visualPrefix + "patch_embed.proj.weight" ||
                    name.find(".attn.qkv.weight") != std::string::npos ||
                    name.find(".attn.proj.weight") != std::string::npos ||
                    name.find(".mlp.linear_fc1.weight") != std::string::npos ||
                    name.find(".mlp.linear_fc2.weight") != std::string::npos ||
                    name.find(".merger.linear_fc1.weight") != std::string::npos ||
                    name.find(".merger.linear_fc2.weight") != std::string::npos ||
                    (name.find(".deepstack_merger_list.") != std::string::npos &&
                     (Qwen4EndsWith(name, ".linear_fc1.weight") ||
                      Qwen4EndsWith(name, ".linear_fc2.weight")));
                const DataType visualType = visualLinear
                    ? DataType::FLOAT16 : DataType::DATA_AUTO_NONE;
                result[name].push_back({name, visualType});
                continue;
            }
            int packedExpertLayer = -1;
            bool packedExpertIsGate = false;
            if (Qwen4ParsePackedExpertName(name, languagePrefix, block_cnt,
                                           packedExpertLayer, packedExpertIsGate)) {
                if (packedExpertLayer == block_cnt) {
                    // ModelOpt leaves the packed MTP experts in BF16. Keep the
                    // source precision and split the expert axis after loading;
                    // these tensors must not inherit the target's NVFP4 layout.
                    result[name].push_back({name, DataType::BFLOAT16});
                } else {
                    this->moeLinears.insert(name);
                    result[name].push_back({name, DataType::DATA_AUTO_LINEAR});
                }
                continue;
            }
            if (name.find("ple_embedding.layer_multipliers") != std::string::npos ||
                name.find("ple_embedding.ngram_heads_offsets") != std::string::npos ||
                name.find("ple_embedding.ngram_heads_vocab_sizes") != std::string::npos) {
                continue;
            }
            if (name.find("ple_embedding.ngram_embedding.shard_") != std::string::npos &&
                Qwen4EndsWith(name, ".weight")) {
                // Older Qwen4-Exp checkpoints store an unscaled E4M3 payload
                // plus one common scalar.  Official Qwen3.8-Flash-Next NVFP4
                // checkpoints instead keep the large CPU-offloaded PLE table
                // in BF16 and omit that scalar.  Preserve either source
                // representation so the table is neither expanded nor
                // requantized while loading.
                result[name].push_back({
                    name,
                    scaledFp8Ple ? DataType::FP8_E4M3 : DataType::BFLOAT16});
                this->ngramWeights.insert(name);
                continue;
            }
            if (name.find("ple_embedding.ngram_embedding.weight_scale") != std::string::npos) {
                result[name].push_back({name, DataType::FLOAT32});
                continue;
            }
            ordinary.push_back(name);
        }
        auto mapped = basellm::GetTensorMap(ordinary);
        if (compactNvfp4Experts) {
#if defined(USE_CUDA) && !defined(USE_ROCM)
            PrepareHybridExpertLoad();
#endif
            for (auto &source : mapped) {
                for (auto &target : source.second) {
                    if (this->moeLinears.find(target.first) !=
                        this->moeLinears.end()) {
                        target.second =
                            DataType::NVFP4_BLOCK_16_E4M3;
                    }
                }
            }
        }
        result.insert(mapped.begin(), mapped.end());
        return result;
    }

    void Qwen4ExpModel::OnWeightLoaded(
            const std::string &weightName,
            const std::set<std::string> &finishedWeightNames) {
#if defined(USE_CUDA) && !defined(USE_ROCM)
        if (moeExchangeLoad) StageHybridExpert(weightName);
#endif
        int packedLayer = -1;
        bool packedIsGate = false;
        const bool isPackedExpert = Qwen4ParsePackedExpertName(
            weightName, languagePrefix, block_cnt, packedLayer, packedIsGate);
        const std::string packedPrefix = isPackedExpert
            ? (packedLayer == block_cnt
                   ? kQwen4MtpExpertPrefix
                   : languagePrefix + "layers." + std::to_string(packedLayer) + ".mlp.experts.")
            : std::string();
        const std::string packedGateName = isPackedExpert ? packedPrefix + "gate_up_proj" : std::string();
        const std::string packedDownName = isPackedExpert ? packedPrefix + "down_proj" : std::string();
        // Streaming TP GPU expert layers are sharded directly from the 3D CPU
        // tensors inside OnWeightLoadGroupFinished without an intermediate CPU unpack.
        if (!isPackedExpert || StreamingThreadTpExpertLayer(weightName) >= 0 ||
            finishedWeightNames.count(packedGateName) == 0 ||
            finishedWeightNames.count(packedDownName) == 0) {
#ifdef USE_CUDA
            // TP needs host weights; routed experts have their own placement path.
            if (threadTpState || threadTpRank >= 0 ||
                weightName.find(".mlp.experts.") != std::string::npos ||
                (weightName != "lm_head.weight" &&
                 !Qwen4StartsWith(weightName, languagePrefix) &&
                 !Qwen4StartsWith(weightName, "mtp."))) {
                return;
            }
            // GPU experts can retain their source layout until warmup repacks
            // them. Streaming all dense weights now would overlap those sources
            // and consume the headroom needed by loading and repacking.
            // Keep the host-memory optimization for CPU/NUMA/disk experts.
            for (int i = 0; i < this->block_cnt; ++i) {
                const std::string moeDevice = this->SelectMoeDeviceForLayer(i);
                if (moeDevice == "cuda" || Qwen4StartsWith(moeDevice, "cuda:") ||
                    moeDevice == "multicuda" || Qwen4StartsWith(moeDevice, "multicuda:")) {
                    return;
                }
            }
            auto found = this->weight.weight.find(weightName);
            if (found == this->weight.weight.end()) return;
            Data &data = found->second;
            // Norms, embeddings and PLE metadata still have CPU consumers.
            if (!data.isModelWeight || data.isFake || data.isDiskWeight ||
                data.dataDevice != DataDevice::CPU || data.cpuData == nullptr ||
                data.dims.size() != 2 ||
                this->weight.GetWeightType(weightName) != WeightType::LINEAR) {
                return;
            }
            int layer = this->block_cnt - 1;
            const std::string layersPrefix = languagePrefix + "layers.";
            if (Qwen4StartsWith(weightName, layersPrefix)) {
                const char *start = weightName.c_str() + layersPrefix.size();
                char *end = nullptr;
                const long parsed = std::strtol(start, &end, 10);
                if (end == start || *end != '.' || parsed < 0 ||
                    parsed >= this->block_cnt) return;
                layer = (int)parsed;
            }
            const std::string device = SelectDeviceFromMap(
                this->deviceMap, layer + 1, this->block_cnt);
            if (device != "cuda" && !Qwen4StartsWith(device, "cuda:")) return;
            std::map<int, int> ratios;
            const std::vector<int> devices = ParseDeviceIds(device, "cuda", ratios);
            // ToDevice resolves bare "cuda"; splitting still needs the host source.
            if (devices.size() > 1 || (!devices.empty() &&
                (devices[0] < 0 || devices[0] >= FastllmCudaGetDeviceCount()))) return;
            for (const auto &rule : this->weightMergeRules) {
                if (rule.allInputs.count(weightName)) return;
            }
            // Merged outputs also reach this callback. Release their host storage
            // now instead of retaining all dense weights until warmup.
            const int previousDevice = FastllmCudaGetDevice();
            // Long-lived weights should not fill the reusable workspace pool.
            // Preserve an explicitly configured model-weight slab.
            if (FastllmCudaGetWeightSlabBytes() == 0) data.directMemory = true;
            data.ToDevice(DataDevice::CUDA, devices);
            FastllmCudaSetDevice(previousDevice);
#endif
            return;
        }
        auto gate = this->weight.weight.find(packedGateName);
        auto down = this->weight.weight.find(packedDownName);
        if (gate == this->weight.weight.end() ||
            down == this->weight.weight.end()) {
            return;
        }
        const Data &gateUp = gate->second;
        const Data &downProj = down->second;
        AssertInFastLLM(
            gateUp.dims.size() == 3 && downProj.dims.size() == 3 &&
            this->num_experts > 0 &&
            gateUp.dims[0] == this->num_experts &&
            downProj.dims[0] == this->num_experts &&
            downProj.dims[1] > 0 && downProj.dims[2] > 0 &&
            gateUp.dims[1] == 2 * downProj.dims[2] &&
            gateUp.dims[2] == downProj.dims[1],
            "Qwen4-Exp packed expert shapes are inconsistent.\n");
        for (const Data *source : {&gateUp, &downProj}) {
            AssertInFastLLM(
                source->dataDevice == DataDevice::CPU &&
                source->cpuData != nullptr &&
                (source->dataType == DataType::FLOAT16 ||
                 source->dataType == DataType::BFLOAT16 ||
                 source->dataType == DataType::FLOAT32),
                "Qwen4-Exp packed experts require CPU floating-point weights.\n");
        }
        for (int expert = 0; expert < this->num_experts; expert++) {
            for (const Data *source : {&gateUp, &downProj}) {
                const bool isGate = source == &gateUp;
                const std::string name = packedPrefix + std::to_string(expert) +
                    (isGate ? ".gateup_proj.weight" : ".down_proj.weight");
                AssertInFastLLM(this->weight.weight.count(name) == 0,
                    "Qwen4-Exp checkpoint mixes packed and separate experts.\n");
                Data &target = this->weight.weight[name];
                target = Data(source->dataType,
                              {source->dims[1], source->dims[2]});
                target.Allocate();
                std::memcpy(target.cpuData,
                            source->cpuData + target.GetBytes() * expert,
                            target.GetBytes());
                target.name = name;
                target.weightType = WeightType::LINEAR;
                target.isModelWeight = true;
                target.CalcWeightSum();
                const std::string kind = isGate ? "linearSwiglu" : "linearColumn";
#ifdef USE_TFACC
                if (ShouldRegisterSpecialWeightForDeviceType(name, "tfacc")) {
                    target.weightSum.resize(1);
                    RegisterFastllmData(&target, kind);
                }
#endif
#ifdef USE_NUMAS
                if (ShouldRegisterSpecialWeightForDeviceType(name, "numa")) {
                    RegisterNumas(&target, kind);
                }
#endif
                MoveSpecialWeightToCudaIfNeeded(name, target);
            }
        }
        this->weight.weight.erase(packedGateName);
        this->weight.weight.erase(packedDownName);
    }

    void Qwen4ExpModel::RestoreGdnOutputWeight(Data &out, int tpSize) {
        AssertInFastLLM(out.dataDevice == DataDevice::CPU && out.cpuData &&
                        out.dims.size() == 2 && out.dims[1] == num_v_heads * head_v_dim &&
                        tpSize > 0 && num_k_heads % tpSize == 0,
                        "Qwen4 GGUF GDN output projection has an invalid layout.");
        if (out.dataType == DataType::DATA_GGUF_FORMAT && out.ggmlType >= 0 &&
            !out.IsRepacked && ggml_is_quantized((ggml_type)out.ggmlType) &&
            (num_k_heads / tpSize * head_v_dim) %
                std::max(32, (int)ggml_blck_size((ggml_type)out.ggmlType)) == 0) {
            // Preserve complete quantization blocks, including their scales.
            // TP selects an aligned interval within each tiled value group.
            return;
        }
        if (out.dataType != DataType::FLOAT16) {
            std::vector<float> values((size_t)out.dims[0] * out.dims[1]);
            if (out.dataType == DataType::FLOAT32) {
                std::memcpy(values.data(), out.cpuData, values.size() * sizeof(float));
            } else {
                AssertInFastLLM(out.dataType == DataType::DATA_GGUF_FORMAT &&
                                out.ggmlType >= 0 && !out.IsRepacked,
                                "Qwen4 GGUF GDN output type cannot be restored.");
                const auto toFloat = ggml_type_to_float((ggml_type)out.ggmlType);
                AssertInFastLLM(toFloat != nullptr, "Qwen4 GGUF GDN output type cannot be decoded.");
                toFloat(out.cpuData, values.data(), values.size());
            }
            Data dense(DataType::FLOAT16, out.dims);
            dense.Allocate();
            // Match GGUF's FP16 import conversion for unaligned TP layouts.
            extern void Float32ToFloat16(float *, uint16_t *, int);
            Float32ToFloat16(values.data(), (uint16_t *)dense.cpuData, values.size());
            dense.name = out.name;
            dense.isGGUFData = true;
            out.CopyFrom(dense);
        }
        const int perKey = num_v_heads / num_k_heads;
        const size_t rowBytes = out.dims[1] * sizeof(uint16_t);
        const size_t headBytes = head_v_dim * sizeof(uint16_t);
        std::vector<uint8_t> row(rowBytes);
        for (int r = 0; r < out.dims[0]; r++) {
            uint8_t *source = out.cpuData + r * rowBytes;
            for (int head = 0; head < num_v_heads; head++) {
                const int tiled = (head % perKey) * num_k_heads + head / perKey;
                std::memcpy(row.data() + head * headBytes, source + tiled * headBytes, headBytes);
            }
            std::memcpy(source, row.data(), rowBytes);
        }
    }

    void Qwen4ExpModel::RestoreGgufWeights() {
        if (ggufWeightsRestored || weight.dicts["gguf_architecture"] != "qwen4exp") return;
        // GGUF's GDN value heads are tiled [value-within-group, key-head],
        // while FastLLM uses the HF grouped order. Restore rows once before
        // TP splitting or CUDA upload. Packed output columns stay tiled;
        // RunGdnOutputProjection permutes the much smaller activation.
        const int perKey = num_v_heads / num_k_heads;
        auto restoreRows = [&](Data &data, int offset, int headDim) {
            AssertInFastLLM(data.dataDevice == DataDevice::CPU && data.cpuData &&
                            !data.dims.empty() && offset >= 0 &&
                            offset + num_v_heads * headDim <= data.dims[0],
                            "Qwen4 GGUF GDN row layout is invalid.");
            const size_t rowBytes = data.GetBytes() / data.dims[0];
            const size_t headBytes = rowBytes * headDim;
            std::vector<uint8_t> rows(num_v_heads * headBytes);
            for (int head = 0; head < num_v_heads; head++) {
                const int tiled = (head % perKey) * num_k_heads + head / perKey;
                std::memcpy(rows.data() + head * headBytes,
                    data.cpuData + offset * rowBytes + tiled * headBytes, headBytes);
            }
            std::memcpy(data.cpuData + offset * rowBytes, rows.data(), rows.size());
        };
        for (int layer = 0; layer < block_cnt; layer++) {
            const std::string prefix = languagePrefix + "layers." + std::to_string(layer) + ".";
            auto &gate = weight[prefix + "mlp.shared_expert_gate.weight"];
            if (gate.dims.size() == 1) gate.Reshape({1, embed_dim});
            if (layer == pleLayer) {
                Data &conv = weight[prefix + "ple.conv1d.weight"];
                AssertInFastLLM(conv.dims.size() == 2 && conv.dims[1] == pleConvKernel,
                                "Qwen4 GGUF PLE convolution has an invalid layout.");
                conv.Reshape({conv.dims[0], 1, conv.dims[1]});
            }
            if (!IsLinearAttentionLayer(layer)) continue;
            const std::string linear = prefix + "linear_attn.";
            auto get = [&](const char *suffix) -> Data & {
                auto it = weight.weight.find(linear + suffix);
                AssertInFastLLM(it != weight.weight.end() && it->second.isGGUFData,
                                "Qwen4 GGUF GDN weight is missing: " + linear + suffix);
                return it->second;
            };
            restoreRows(get("in_proj_qkv.weight"), 2 * num_k_heads * head_k_dim, head_v_dim);
            restoreRows(get("in_proj_z.weight"), 0, head_v_dim);
            restoreRows(get("in_proj_a.weight"), 0, 1);
            restoreRows(get("in_proj_b.weight"), 0, 1);
            restoreRows(get("conv1d.weight"), 2 * num_k_heads * head_k_dim, head_v_dim);
            restoreRows(get("dt_bias"), 0, 1);
            Data &a = get("A_log");
            restoreRows(a, 0, 1);
            AssertInFastLLM(a.dataType == DataType::FLOAT32, "Qwen4 GGUF ssm_a must be FP32.");
            float *values = reinterpret_cast<float *>(a.cpuData);
            for (uint64_t i = 0; i < a.Count(0); i++) {
                AssertInFastLLM(std::isfinite(values[i]) && values[i] < 0,
                                "Qwen4 GGUF ssm_a contains an invalid decay.");
                values[i] = std::log(-values[i]);
            }
            int tpSize = 1;
#ifdef USE_CUDA
            if (threadTpState) tpSize = threadTpState->devices.size();
#endif
            RestoreGdnOutputWeight(get("out_proj.weight"), tpSize);
        }
        ggufWeightsRestored = true;
    }

    void Qwen4ExpModel::OnModelWeightsLoaded() {
        RestoreGgufWeights();
        // Hybrid GGUF restores the backbone before the parallel MTP reads.
        // Only the final load notification guarantees the projection and gate are ready.
        auto eh = weight.weight.find("mtp.eh_proj.weight");
        if (ggufWeightsRestored && eh != weight.weight.end()) {
            const auto &input = eh->second;
            AssertInFastLLM(input.dataType == FLOAT16 && input.cpuData &&
                            input.dims == std::vector<int>({embed_dim, 2 * embed_dim}),
                            "Invalid Qwen4 MTP GGUF input projection.");
            // llama.cpp concatenates the embedding and hidden projections along the input axis.
            const size_t rowBytes = sizeof(uint16_t) * embed_dim;
            int half = 0;
            for (const char *name : {"mtp.fc_embedding.weight", "mtp.fc_hidden.weight"}) {
                weight.AddEmptyWeight(name, {embed_dim, embed_dim}, FLOAT16);
                Data &out = weight[name];
                out.Allocate();
                for (int row = 0; row < embed_dim; ++row) {
                    memcpy(out.cpuData + row * rowBytes, input.cpuData + (2 * row + half) * rowBytes, rowBytes);
                }
                ++half;
            }
            weight.weight.erase("mtp.eh_proj.weight");
            auto gate = weight.weight.find("mtp.layers.0.mlp.shared_expert_gate.weight");
            if (gate != weight.weight.end() && gate->second.dims.size() == 1)
                gate->second.Reshape({1, embed_dim});
        }
        RestoreQwenGGUFVisionPatch(*this, visualPrefix);
        if (this->ngramDevice != "disk") {
            if (MoeCudaCacheRequested()) {
                PrepareWeights();
            }
            return;
        }

        const std::string embeddingPrefix = languagePrefix + "layers." +
            std::to_string(this->pleLayer) +
            ".ple.ple_embedding.ngram_embedding.";
        int64_t totalRows = 0;
        DataType dataType = DataType::FLOAT32;
        std::vector<DiskWeightPart> parts;
        for (int shardIndex = 0; shardIndex < this->ngramShardCount;
             shardIndex++) {
            const std::string name = embeddingPrefix + "shard_" +
                std::to_string(shardIndex) + ".weight";
            auto it = this->weight.weight.find(name);
            AssertInFastLLM(it != this->weight.weight.end(),
                            "Qwen4-Exp disk PLE is missing shard metadata: " +
                                name + "\n");
            const Data &shard = it->second;
            AssertInFastLLM(
                shard.isDiskWeight && shard.cpuData == nullptr &&
                    shard.dims.size() == 2 && shard.dims[0] > 0 &&
                    shard.dims[1] == this->ngramHeadDim &&
                    !shard.diskWeightParts.empty(),
                "Qwen4-Exp disk PLE shard has invalid metadata: " + name +
                    "\n");
            if (shardIndex == 0) {
                dataType = shard.dataType;
            } else {
                AssertInFastLLM(shard.dataType == dataType,
                                "Qwen4-Exp disk PLE shards have mixed dtypes.\n");
            }
            totalRows += shard.dims[0];
            parts.insert(parts.end(), shard.diskWeightParts.begin(),
                         shard.diskWeightParts.end());
        }
        AssertInFastLLM(
            totalRows > 0 && totalRows <= std::numeric_limits<int>::max(),
            "Qwen4-Exp disk PLE table is too large for int32 row indices.\n");

        this->pleNgramDiskWeight.dataType = dataType;
        if (dataType == DataType::DATA_GGUF_FORMAT) {
            const Data &first = weight[embeddingPrefix + "shard_0.weight"];
            AssertInFastLLM(ngramShardCount == 1 && first.ggmlTensor,
                            "Qwen4 GGUF requires one contiguous PLE tensor.");
            pleNgramDiskWeight.isGGUFData = true;
            pleNgramDiskWeight.ggmlType = first.ggmlType;
            if (pleNgramDiskWeight.ggmlTensor == nullptr) pleNgramDiskWeight.ggmlTensor = new ggml_tensor();
            *static_cast<ggml_tensor *>(pleNgramDiskWeight.ggmlTensor) =
                *static_cast<ggml_tensor *>(first.ggmlTensor);
        }
        this->pleNgramDiskWeight.UpdateUnitSize();
        this->pleNgramDiskWeight.Resize(
            {(int)totalRows, this->ngramHeadDim});
        this->pleNgramDiskWeight.name = embeddingPrefix + "weight";
        this->pleNgramDiskWeight.isModelWeight = true;
        this->pleNgramDiskWeight.weightType = WeightType::EMBEDDING;
        this->pleNgramDiskWeight.dataDevice = DataDevice::CPU;
        this->pleNgramDiskWeight.isDiskWeight = true;
        this->pleNgramDiskWeight.diskWeightParts = std::move(parts);
        // This cache stores compressed PLE rows in host memory. It is separate
        // from expert residency and bounded even for very large ngram tables.
        if (Qwen4EnvFlagEnabled("FASTLLM_PLE_PREFETCH", true)) {
            const size_t cacheBytes = (size_t)std::max(0,
                Qwen4EnvInt("FASTLLM_PLE_CACHE_BYTES", 64 * 1024 * 1024));
            const int ioThreads = std::min(32, std::max(8, (int)std::thread::hardware_concurrency()));
            pleDiskReader = std::make_shared<DiskEmbeddingRowReader>(
                pleNgramDiskWeight, cacheBytes, ioThreads);
        } else {
            pleDiskReader.reset();
        }
        if (MoeCudaCacheRequested()) {
            PrepareWeights();
        }
    }

    bool Qwen4ExpModel::IsLinearAttentionLayer(int layer) const {
        return layer >= 0 && layer < (int)this->linearLayers.size() &&
               this->linearLayers[layer];
    }

    bool Qwen4ExpModel::HasDFlashDraft() const {
        return dflash || (threadTpOwner && threadTpOwner->hasDFlash);
    }

    bool Qwen4ExpModel::HasMtpWeights() const {
        if (Qwen4MtpDraftsPerStep() <= 0) {
            return false;
        }
        const int status = this->mtpWeightsStatus.load(std::memory_order_acquire);
        if (status >= 0) {
            return status != 0;
        }
        const std::vector<std::string> required = {
            "mtp.fc_embedding.weight",
            "mtp.fc_hidden.weight",
            "mtp.pre_fc_norm_embedding.weight",
            "mtp.pre_fc_norm_hidden.weight",
            "mtp.hyper_connection_mixer.hc_norm.weight",
            "mtp.hyper_connection_mixer.input_mix_weight_down.weight",
            "mtp.hyper_connection_mixer.input_mix_weight_up.weight",
            "mtp.layers.0.attn_hyper_connection.hc_norm.weight",
            "mtp.layers.0.attn_hyper_connection.input_mix_weight_down.weight",
            "mtp.layers.0.attn_hyper_connection.input_mix_weight_up.weight",
            "mtp.layers.0.attn_hyper_connection.block_inject_weight.weight",
            "mtp.layers.0.mlp_hyper_connection.hc_norm.weight",
            "mtp.layers.0.mlp_hyper_connection.input_mix_weight_down.weight",
            "mtp.layers.0.mlp_hyper_connection.input_mix_weight_up.weight",
            "mtp.layers.0.mlp_hyper_connection.block_inject_weight.weight",
            "mtp.layers.0.self_attn.q_proj.weight",
            "mtp.layers.0.self_attn.k_proj.weight",
            "mtp.layers.0.self_attn.v_proj.weight",
            "mtp.layers.0.self_attn.o_proj.weight",
            "mtp.layers.0.self_attn.q_norm.weight",
            "mtp.layers.0.self_attn.k_norm.weight",
            "mtp.layers.0.self_attn.indexer.index_qk_proj.weight",
            "mtp.layers.0.self_attn.indexer.q_layernorm.weight",
            "mtp.layers.0.self_attn.indexer.k_layernorm.weight",
            "mtp.layers.0.mlp.gate.weight",
            "mtp.layers.0.mlp.shared_expert.gateup_proj.weight",
            "mtp.layers.0.mlp.shared_expert.down_proj.weight",
            "mtp.layers.0.mlp.shared_expert_gate.weight"
        };
        for (const std::string &name : required) {
            const auto it = this->weight.weight.find(name);
            if (it == this->weight.weight.end() || it->second.dims.empty()) {
                return false;
            }
        }
        const bool hasPackedMtpExperts =
            this->weight.weight.find(kMtpPackedGateName) != this->weight.weight.end() &&
            this->weight.weight.find(kMtpPackedDownName) != this->weight.weight.end();
        if (!hasPackedMtpExperts) {
            for (int expert = 0; expert < this->num_experts; expert++) {
                const std::string prefix = "mtp.layers.0.mlp.experts." +
                    std::to_string(expert) + ".";
                if (this->weight.weight.find(prefix + "gateup_proj.weight") ==
                        this->weight.weight.end() ||
                    this->weight.weight.find(prefix + "down_proj.weight") ==
                        this->weight.weight.end()) {
                    return false;
                }
            }
        }
        return true;
    }

    void Qwen4ExpModel::InitExecutionMode() {
        std::vector<std::string> placements;
        const std::string fallback = ((Executor*)GetExecutor())->GetFirstDeviceType();
        for (int layer = 0; layer < block_cnt; ++layer) {
            auto main = SelectDeviceFromMap(deviceMap, layer + 1, block_cnt);
            if (main.empty()) main = fallback;
            auto moe = SelectMoeDeviceForLayer(layer);
            placements.push_back(main);
            placements.push_back(moe.empty() ? main : moe);
        }
        const char *requested = std::getenv("FASTLLM_EXECUTION_MODE");
        executionMode = ResolveExecutionMode(requested, placements);
#if defined(USE_CUDA) && !defined(USE_ROCM)
        std::vector<CudaPrefillStage> stages;
        if (deviceMap.size() > 1 && BuildCudaPrefillStages(deviceMap, block_cnt, stages)) {
            // Single-chunk prefill also transfers hidden states between adjacent stages.
            for (size_t i = 1; i < stages.size(); ++i)
                FastllmCudaPeerAccessInit({stages[i - 1].device, stages[i].device});
        }
#endif
        std::printf("[Fastllm] FASTLLM_EXECUTION_MODE=%s -> %s (Qwen4)\n",
            requested ? requested : "auto", ExecutionModeName(executionMode));
    }

    void Qwen4ExpModel::PrepareMappedEmbedding(const std::vector<int> &devices) {
#if defined(USE_CUDA) && !defined(USE_ROCM)
        if (devices.empty() || embeddingRegistration || GetCudaEmbedding() || GetLowMemMode() ||
            !GetFastllmEnv().cudaGraph || FastllmCudaGraphIsCapturingFast()) return;
        const auto name = languagePrefix + "embed_tokens.weight";
        auto found = weight.weight.find(name);
        if (found == weight.weight.end()) return;
        Data &source = found->second;
        if (source.dataDevice != CPU || !source.cpuData || source.multiDeviceData ||
            source.cudaData || source.isFake || source.dims.size() != 2 || source.dims[1] != embed_dim ||
            source.dims[0] <= 0 || source.IsRepacked || source.isDiskWeight) return;
        const bool packed = source.dataType == DATA_GGUF_FORMAT &&
            GGUFSupportsCudaEmbedding((ggml_type)source.ggmlType) &&
            source.dims[1] % ggml_blck_size((ggml_type)source.ggmlType) == 0;
        if (!packed && source.dataType != BFLOAT16 && source.dataType != FLOAT16 &&
            source.dataType != FLOAT32) return;

        CudaDeviceScope restore;
        FastllmCudaSetDevice(devices.front());
        // Direct GGUF imports can have packed bytes and no dense strides.
        const size_t bytes = packed ? source.expansionBytes : source.GetBytes();
        if (!bytes || !FastllmCudaHostRegister(source.cpuData, bytes)) return;
        std::shared_ptr<void> owner(source.cpuData, FastllmCudaHostUnregister);
        // Validate every alias before publishing any. A failed mapping must
        // leave all ranks on CPU lookup, including on non-UVA systems.
        std::vector<void *> aliases;
        for (int device : devices) {
            FastllmCudaSetDevice(device);
            void *alias = FastllmCudaHostDevicePointer(source.cpuData);
            if (!alias || (!threadTpState && !aliases.empty() && alias != aliases.front())) return;
            aliases.push_back(alias);
        }
        for (size_t i = 0; i < (threadTpState ? devices.size() : 1); ++i) {
            auto &rank = threadTpState ? *threadTpState->ranks[i] : *this;
            auto &table = rank.weight[name];
            table.weightType = WeightType::EMBEDDING;
            table.lockInCPU = false;
            table.cudaDataBorrowed = true;
            table.mappedHostEmbedding = true;
            table.cudaData = aliases[i];
            table.dataDevice = CUDA;
            table.dataDeviceIds = {devices[i]};
            rank.embeddingRegistration = owner;
        }
        embeddingRegistration = std::move(owner);
        std::printf("[Fastllm] Qwen4: CUDA lookup of %.2f MiB host embedding on %zu device(s).\n",
                    bytes / 1048576.0, devices.size());
#endif
    }

    void Qwen4ExpModel::PrepareWeights() {
        if (this->preparedWeights.load(std::memory_order_acquire)) {
            return;
        }
        std::lock_guard<std::mutex> guard(this->prepareMutex);
        if (this->preparedWeights.load(std::memory_order_relaxed)) {
            return;
        }

        this->weights.assign(this->block_cnt, {});
        this->biass.assign(this->block_cnt, {});
        this->qsaKeyNormValues.clear();
        for (int layer = 0; layer < this->block_cnt; layer++) {
            this->weights[layer].push_back(nullptr);
            this->weights[layer].push_back(nullptr);
            this->biass[layer].push_back(nullptr);
            this->biass[layer].push_back(nullptr);
            const std::string experts = languagePrefix + "layers." +
                std::to_string(layer) + ".mlp.experts.";
            for (int expert = 0; expert < this->num_experts; expert++) {
                const std::string prefix = experts + std::to_string(expert) + ".";
                this->weights[layer].push_back(&this->weight[prefix + "gateup_proj.weight"]);
                this->weights[layer].push_back(&this->weight[prefix + "down_proj.weight"]);
                this->biass[layer].push_back(nullptr);
                this->biass[layer].push_back(nullptr);
            }

            for (const std::string &connection : {
                     "attn_hyper_connection", "mlp_hyper_connection"}) {
                const std::string connectionPrefix =
                    languagePrefix + "layers." + std::to_string(layer) +
                    "." + connection + ".";
                Qwen4AddOne(this->weight[
                    connectionPrefix + "hc_norm.weight"]);
            }
            if (!this->IsLinearAttentionLayer(layer)) {
                const std::string attention = languagePrefix + "layers." +
                    std::to_string(layer) + ".self_attn.";
                Qwen4AddOne(this->weight[attention + "q_norm.weight"]);
                Qwen4AddOne(this->weight[attention + "k_norm.weight"]);
                Qwen4AddOne(this->weight[attention + "indexer.q_layernorm.weight"]);
                Data &indexKeyNorm = this->weight[
                    attention + "indexer.k_layernorm.weight"];
                Qwen4AddOne(indexKeyNorm);
                AssertInFastLLM(
                    indexKeyNorm.dataType == DataType::FLOAT32 &&
                    indexKeyNorm.dataDevice == DataDevice::CPU &&
                    indexKeyNorm.cpuData != nullptr &&
                    indexKeyNorm.Count(0) == (uint64_t)this->indexerHeadDim,
                    "Qwen4-Exp indexer key norm has an invalid shape.");
                const float *values =
                    reinterpret_cast<const float *>(indexKeyNorm.cpuData);
                this->qsaKeyNormValues[layer].assign(
                    values, values + this->indexerHeadDim);
            }
            if (layer == this->pleLayer) {
                const std::string ple = languagePrefix + "layers." +
                    std::to_string(layer) + ".ple.";
                Qwen4AddOne(this->weight[ple + "norm_key.weight"]);
                Qwen4AddOne(this->weight[ple + "norm_query.weight"]);
                Qwen4AddOne(this->weight[ple + "norm_conv.weight"]);
            }
        }
        Qwen4AddOne(this->weight[languagePrefix +
            "hyper_connection_mixer.hc_norm.weight"]);
        this->mtpMoeWeights.clear();
        this->mtpMoeBiass.clear();
        const bool hasMtpWeights = HasMtpWeights();
        if (hasMtpWeights) {
            for (const std::string &name : {
                     "mtp.pre_fc_norm_embedding.weight",
                     "mtp.pre_fc_norm_hidden.weight",
                     "mtp.hyper_connection_mixer.hc_norm.weight",
                     "mtp.layers.0.attn_hyper_connection.hc_norm.weight",
                     "mtp.layers.0.mlp_hyper_connection.hc_norm.weight",
                     "mtp.layers.0.self_attn.q_norm.weight",
                     "mtp.layers.0.self_attn.k_norm.weight",
                     "mtp.layers.0.self_attn.indexer.q_layernorm.weight",
                     "mtp.layers.0.self_attn.indexer.k_layernorm.weight"}) {
                Qwen4AddOne(this->weight[name]);
            }
            Data &mtpIndexKeyNorm = this->weight[
                "mtp.layers.0.self_attn.indexer.k_layernorm.weight"];
            AssertInFastLLM(
                mtpIndexKeyNorm.dataType == DataType::FLOAT32 &&
                mtpIndexKeyNorm.dataDevice == DataDevice::CPU &&
                mtpIndexKeyNorm.cpuData != nullptr &&
                mtpIndexKeyNorm.Count(0) ==
                    (uint64_t)this->indexerHeadDim,
                "Qwen4-Exp MTP indexer key norm has an invalid shape.");
            const float *mtpNormValues = reinterpret_cast<const float *>(
                mtpIndexKeyNorm.cpuData);
            this->qsaKeyNormValues[this->block_cnt].assign(
                mtpNormValues, mtpNormValues + this->indexerHeadDim);

            this->mtpMoeWeights.assign(2, nullptr);
            this->mtpMoeBiass.assign(2, nullptr);
            for (int expert = 0; expert < this->num_experts; expert++) {
                const std::string prefix =
                    "mtp.layers.0.mlp.experts." +
                    std::to_string(expert) + ".";
                this->mtpMoeWeights.push_back(
                    &this->weight[prefix + "gateup_proj.weight"]);
                this->mtpMoeWeights.push_back(
                    &this->weight[prefix + "down_proj.weight"]);
                this->mtpMoeBiass.push_back(nullptr);
                this->mtpMoeBiass.push_back(nullptr);
            }
        }
        this->mtpWeightsStatus.store(hasMtpWeights ? 1 : 0, std::memory_order_release);
        PrepareMoEExecutionPlans();
        PrepareHybridExperts(hasMtpWeights);
#ifdef USE_CUDA
        if (!threadTpState && threadTpRank < 0 && !GetCudaEmbedding() && !deviceMap.empty() &&
            Qwen4CudaOnlyDeviceMap(deviceMap)) {
            std::vector<int> devices;
            for (const auto &entry : deviceMap) {
                if (entry.second <= 0) continue;
                std::map<int, int> ratios;
                auto ids = ParseDeviceIds(entry.first, "cuda", ratios);
                devices.insert(devices.end(), ids.begin(), ids.end());
            }
            PrepareMappedEmbedding(devices);
        }
#endif
        this->preparedWeights.store(true, std::memory_order_release);
    }

    void Qwen4ExpModel::PrepareMtpDraftSubsetHead() {
#ifdef USE_CUDA
        if (mtpDraftSubsetAttempted) return;
        const char *path = std::getenv("FASTLLM_MTP_DRAFT_VOCAB");
        if (!path || !*path) return;
        std::lock_guard<std::mutex> guard(prepareMutex);
        if (mtpDraftSubsetAttempted) return;
        auto require = [](bool ok, const char *message) {
            if (!ok) throw std::runtime_error(message);
        };
        Data &head = weight["lm_head.weight"];
        const bool prepareTp = threadTpState != nullptr && threadTpRank < 0;
        require(head.dataType == DATA_GGUF_FORMAT &&
            (head.ggmlType == GGML_TYPE_Q8_0 || head.ggmlType == GGML_TYPE_Q6_K) &&
            !head.IsRepacked && head.dims.size() == 2 &&
            ((prepareTp && head.cpuData) || (head.dataDevice == CUDA && head.cudaData)) &&
            !head.multiDeviceData,
            "MTP draft vocabulary requires a canonical Q8_0 or Q6_K head before TP sharding.");
        std::ifstream file(path, std::ios::binary | std::ios::ate);
        const auto bytes = file ? file.tellg() : std::streampos(-1);
        require(bytes > 0 && size_t(bytes) % sizeof(int32_t) == 0 &&
            size_t(bytes) / sizeof(int32_t) <= size_t(head.dims[0]),
            "Invalid MTP draft vocabulary file; expected little-endian int32 token ids.");
        std::vector<int32_t> ids(size_t(bytes) / sizeof(int32_t));
        file.seekg(0);
        file.read(reinterpret_cast<char *>(ids.data()), size_t(bytes));
        require(bool(file), "Failed to read MTP draft vocabulary.");
        std::vector<bool> seen(head.dims[0], false);
        for (int id : ids) {
            require(id >= 0 && id < head.dims[0] && !seen[id],
                "MTP draft vocabulary contains an invalid or duplicate token id.");
            seen[id] = true;
        }
        const size_t rowBytes = ggml_row_size(static_cast<ggml_type>(head.ggmlType), head.dims[1]);
        require(head.GetBytes() == rowBytes * head.dims[0], "MTP head row layout mismatch.");
        // Requantize only the selected draft rows, before the first verifier
        // can repack the target in place. Never materialize a second shortlist.
        bool nvfp4 = false;
#ifndef USE_ROCM
        const char *quant = std::getenv("FASTLLM_DRAFT_QUANT");
        if (!prepareTp && head.dataDeviceIds.size() == 1 && quant &&
            (!std::strcmp(quant, "nvfp4_head") || !std::strcmp(quant, "nvfp4"))) {
            Qwen4CudaDeviceGuard guard(head.dataDeviceIds);
            if (FastllmCudaMarlinNVFP4Supported(int(ids.size()), head.dims[1])) {
                nvfp4 = FastllmCudaQuantizeLinearWeightNVFP4Block16Rows(head, mtpDraftSubsetHead, ids);
                if (!nvfp4) {
                    // A failed conversion can leave an empty CUDA destination.
                    mtpDraftSubsetHead.FreeSpace();
                    mtpDraftSubsetHead.dataDevice = CPU;
                    mtpDraftSubsetHead.dataDeviceIds.clear();
                    mtpDraftSubsetHead.blockK = mtpDraftSubsetHead.blockM = -1;
                }
            }
        }
#endif
        std::vector<uint8_t> source;
        const uint8_t *canonical = head.cpuData;
        if (!nvfp4 && !canonical) {
            source.resize(head.GetBytes());
            FastllmCudaCopyFromDeviceToHost(source.data(), head.cudaData, source.size());
            canonical = source.data();
        }
        auto prepare = [&](Qwen4ExpModel &model, int first, int end,
                           const std::vector<int> &devices) {
            auto &subset = model.mtpDraftSubsetHead;
            if (!nvfp4) {
                subset.dataType = DATA_GGUF_FORMAT;
                subset.ggmlType = head.ggmlType;
                subset.isGGUFData = true;
                subset.Resize({end - first, head.dims[1]});
                subset.Allocate(false);
                for (int row = first; row < end; ++row)
                    std::memcpy(subset.cpuData + size_t(row - first) * rowBytes,
                        canonical + size_t(ids[row]) * rowBytes, rowBytes);
            }
            subset.name = "lm_head.weight.mtp_draft_subset";
            subset.weightType = WeightType::LINEAR;
            subset.isModelWeight = true;
            if (!nvfp4) subset.ToDevice(CUDA, devices);
            model.mtpDraftSubsetIds.assign(ids.begin() + first, ids.begin() + end);
            model.mtpDraftSubsetOffset = first;
            model.mtpDraftSubsetAttempted = true;
        };
        if (prepareTp) {
            auto &tp = *threadTpState;
            // Keep nonempty, 256-row-aligned shards for the TopK reduction.
            // A tiny subset safely retains the full-vocabulary TP path.
            if (ids.size() / 256 < tp.ranks.size()) {
                for (auto &rank : tp.ranks) rank->mtpDraftSubsetAttempted = true;
                mtpDraftSubsetAttempted = true;
                std::fprintf(stderr, "[Qwen4-Exp MTP] draft vocabulary too small for TP; retaining full head.\n");
                return;
            }
            Qwen4CudaDeviceGuard deviceGuard;
            for (int rank = 0; rank < (int)tp.ranks.size(); ++rank) {
                auto range = qwen4_tp::VocabRange(ids.size(), tp.ranks.size(), rank);
                prepare(*tp.ranks[rank], range.first, range.second, {tp.devices[rank]});
            }
        } else {
            // The proposal sampler runs in target token order, including the
            // omitted tokens with zero mass. Do not compact the verifier.
            mtpDraftSubsetRows.dataType = INT32;
            mtpDraftSubsetRows.Resize({head.dims[0]});
            mtpDraftSubsetRows.Allocate(false);
            auto *rows = reinterpret_cast<int *>(mtpDraftSubsetRows.cpuData);
            std::fill_n(rows, head.dims[0], -1);
            for (int i = 0; i < int(ids.size()); ++i) rows[ids[i]] = i;
            mtpDraftSubsetRows.ToDevice(CUDA, head.dataDeviceIds);
            prepare(*this, 0, ids.size(), head.dataDeviceIds);
        }
        mtpDraftSubsetAttempted = true;
        const size_t bytesUsed = nvfp4 ? mtpDraftSubsetHead.GetBytes() : ids.size() * rowBytes;
        std::fprintf(stderr, "[Qwen4-Exp MTP] draft vocabulary %zu/%d, %s, %.2f MiB total, %zu rank(s); full target head retained.\n",
            ids.size(), head.dims[0], nvfp4 ? "NVFP4" : "GGUF", bytesUsed / 1048576.0,
            prepareTp ? threadTpState->ranks.size() : size_t(1));
#endif
    }

    void Qwen4ExpModel::PrepareMtpDraftLmHeadWeight() {
#ifdef USE_CUDA
        if (this->mtpDraftLmHeadReady || this->mtpDraftLmHeadAttempted) {
            return;
        }
        std::lock_guard<std::mutex> guard(this->prepareMutex);
        if (this->mtpDraftLmHeadReady || this->mtpDraftLmHeadAttempted) {
            return;
        }
        // We get here after the target head has run at least once, so the
        // executor has already placed a pure-CUDA lm_head on its final GPU.
        // Delay quantization until now rather than inspecting the still-lazy
        // model weight during PrepareWeights().
        Data &lmHead = this->weight["lm_head.weight"];
        if (lmHead.dataDevice != DataDevice::CUDA ||
            lmHead.cudaData == nullptr || lmHead.dims.size() != 2 ||
            (lmHead.dataType != DataType::FLOAT16 &&
             lmHead.dataType != DataType::BFLOAT16) ||
            lmHead.dataDeviceIds.empty()) {
            this->mtpDraftLmHeadAttempted = true;
            return;
        }
        const int previousDevice = FastllmCudaGetDevice();
        FastllmCudaSetDevice(lmHead.dataDeviceIds[0]);
        const bool useNvfp4 = FastllmCudaMarlinNVFP4Supported(
            lmHead.dims[0], lmHead.dims[1]);
        if (previousDevice >= 0 &&
            previousDevice != lmHead.dataDeviceIds[0]) {
            FastllmCudaSetDevice(previousDevice);
        }
        if ((!useNvfp4 && !Qwen4EnvFlagEnabled("FASTLLM_MTP_FP8_DRAFT_HEAD", true)) ||
            lmHead.dims[1] % (useNvfp4 ? 16 : 128) != 0) {
            this->mtpDraftLmHeadAttempted = true;
            return;
        }
        this->mtpDraftLmHeadAttempted = true;
        const bool quantized = useNvfp4
            ? FastllmCudaQuantizeLinearWeightNVFP4Block16(
                  lmHead, this->mtpDraftLmHeadWeight)
            : FastllmCudaQuantizeLinearWeightFP8E4M3Block128(
                  lmHead, this->mtpDraftLmHeadWeight);
        if (!quantized) {
            return;
        }
        this->mtpDraftLmHeadWeight.name =
            lmHead.name + (useNvfp4
                ? ".mtp_draft_nvfp4" : ".mtp_draft_fp8");
        this->mtpDraftLmHeadWeight.weightType = WeightType::LINEAR;
        this->mtpDraftLmHeadWeight.isModelWeight = true;
        this->mtpDraftLmHeadReady = true;
        std::printf(
            "[Qwen4-Exp MTP] %s draft lm_head prepared "
            "(source retained: %.2f GB, extra quantized copy: %.2f GB).\n",
            useNvfp4 ? "NVFP4" : "FP8",
            lmHead.GetBytes() / 1.0e9,
            this->mtpDraftLmHeadWeight.GetBytes() / 1.0e9);
        std::fflush(stdout);
#endif
    }

    void Qwen4ExpModel::ProjectMtpDraftLogits(Data &hidden, bool useSubset, Data &logits) {
        Data &head = useSubset ? mtpDraftSubsetHead :
            mtpDraftLmHeadReady ? mtpDraftLmHeadWeight : weight["lm_head.weight"];
#if defined(USE_CUDA) && !defined(USE_ROCM)
        if (!useSubset && qwen4::TryBlockFp8Projection(hidden, head, logits, true)) return;
#endif
        Data halfInput, projected;
        Data *input = &hidden;
        if ((useSubset && head.dataType == NVFP4_BLOCK_16 && hidden.dataType != FLOAT16) ||
            (!useSubset && mtpDraftLmHeadReady && hidden.dataType == FLOAT32)) {
            ToDataType(hidden, halfInput, FLOAT16);
            input = &halfInput;
        }
        Linear(*input, head, Data(), projected);
        ToDataType(projected, logits, FLOAT32);
    }

    void Qwen4ExpModel::MaterializePLEHostHistory(
            RequestState &state) {
        const int channels = this->hcCount * this->embed_dim;
        const int historyLength =
            (this->pleConvKernel - 1) * this->ngramSize;
        const size_t historyCount =
            (size_t)historyLength * channels;
        if (state.convHistory.size() != historyCount) {
            state.convHistory.assign(historyCount, 0.0f);
        }

        AssertInFastLLM(
            state.pleConvHistoryIndex == 0 ||
                state.pleConvHistoryIndex == 1,
            "Qwen4-Exp PLE device history has an invalid active index.");
        const std::shared_ptr<Data> &deviceHistory =
            state.pleConvHistoryTensors[state.pleConvHistoryIndex];
        if (deviceHistory == nullptr) {
            return;
        }
        AssertInFastLLM(
            deviceHistory->dataType == DataType::FLOAT32 &&
                deviceHistory->dims ==
                    std::vector<int>({historyLength, channels}) &&
                ((deviceHistory->dataDevice == DataDevice::CUDA &&
                  deviceHistory->cudaData != nullptr) ||
                 (deviceHistory->dataDevice == DataDevice::CPU &&
                  deviceHistory->cpuData != nullptr)),
            "Qwen4-Exp PLE device history is invalid.");

        Data hostHistory;
        hostHistory.CopyFrom(*deviceHistory);
        hostHistory.ToDevice(DataDevice::CPU);
        std::memcpy(state.convHistory.data(), hostHistory.cpuData,
                    historyCount * sizeof(float));
    }

    int64_t Qwen4ExpModel::PLEHashRow(const int *shifted, int head) const {
        const int ngram = head / this->headsPerNgram + 2;
        uint64_t mixedBits = (uint64_t)(int64_t)shifted[0] * this->pleMultipliers[0];
        for (int position = 1; position < ngram; ++position) {
            mixedBits ^= (uint64_t)(int64_t)shifted[position] * this->pleMultipliers[position];
        }
        int64_t mixedSigned;
        std::memcpy(&mixedSigned, &mixedBits, sizeof(mixedSigned));
        const int64_t vocab = this->pleHeadVocabSizes[head];
        int64_t remainder = mixedSigned % vocab;
        if (remainder < 0) remainder += vocab;
        return this->pleHeadOffsets[head] + remainder;
    }

    void Qwen4ExpModel::AppendPLEDiskRows(int token, int &previous1, int &previous2,
                                          std::vector<int32_t> &rows) const {
        const int shifted[3] = {token, previous1, previous2};
        for (int head = 0; head < ngramHeads; ++head) {
            rows.push_back(static_cast<int32_t>(PLEHashRow(shifted, head)));
        }
        AdvancePLEHistory(token, eosToken, previous1, previous2);
    }

#ifdef USE_CUDA
#if !defined(USE_ROCM)
    bool Qwen4ExpModel::EnsurePinnedPleContext(int device) {
        if (pinnedPleCtx && pinnedPleDevice == device) return true;
        if (pinnedPleTried && pinnedPleDevice == device) return false;
        if (pinnedPleCtx) {
            FastllmCudaQwen4DestroyPinnedPle(pinnedPleCtx);
            pinnedPleCtx = nullptr;
        }
        pinnedPleTried = true;
        pinnedPleDevice = device;
        if (pleDiskReader || ngramShardCount <= 0 || ngramHeads <= 0 || headsPerNgram <= 0 ||
            ngramHeadDim <= 0 || int64_t(ngramHeads) * ngramHeadDim != pleEmbedDim ||
            pleMultipliers.size() < 3 || int(pleHeadVocabSizes.size()) != ngramHeads ||
            int(pleHeadOffsets.size()) != ngramHeads) {
            return false;
        }
        const std::string base = languagePrefix + "layers." + std::to_string(pleLayer) +
            ".ple.ple_embedding.ngram_embedding.";
        std::vector<const void *> hostPtrs;
        std::vector<size_t> shardBytes;
        hostPtrs.reserve(ngramShardCount);
        shardBytes.reserve(ngramShardCount);

        int rowsPerShard = 0;
        int pleFormat = -1;
        size_t rowBytes = 0;
        for (int i = 0; i < ngramShardCount; ++i) {
            auto it = weight.weight.find(base + "shard_" + std::to_string(i) + ".weight");
            if (it == weight.weight.end()) return false;
            Data &w = it->second;
            int shardFmt;
            size_t shardRowBytes;
            if (w.dataType == FP8_E4M3) {
                if (w.dataDevice != CPU || !w.cpuData) return false;
                shardFmt = FASTLLM_QWEN4_PLE_FP8_E4M3;
                shardRowBytes = size_t(ngramHeadDim);
            } else if (w.dataType == BFLOAT16) {
                if (w.dataDevice != CPU || !w.cpuData) return false;
                shardFmt = FASTLLM_QWEN4_PLE_BF16;
                shardRowBytes = size_t(ngramHeadDim) * sizeof(uint16_t);
            } else if (w.dataType == DATA_GGUF_FORMAT && ngramHeadDim % 32 == 0 &&
                       (w.ggmlType == GGML_TYPE_Q8_0 || w.ggmlType == GGML_TYPE_IQ4_NL)) {
                shardFmt = w.ggmlType == GGML_TYPE_Q8_0 ? FASTLLM_QWEN4_PLE_Q8_0 : FASTLLM_QWEN4_PLE_IQ4_NL;
                shardRowBytes = ggml_row_size((ggml_type)w.ggmlType, ngramHeadDim);
            } else {
                return false;
            }
            if (i == 0) {
                pleFormat = shardFmt;
                rowBytes = shardRowBytes;
            } else if (shardFmt != pleFormat || shardRowBytes != rowBytes) {
                return false;
            }
            if (w.isDiskWeight || w.multiDeviceData ||
                w.dims.size() != 2 || w.dims[0] <= 0 || w.dims[1] != ngramHeadDim) {
                return false;
            }
            if (w.dataDevice != CPU || !w.cpuData) w.ToDevice(DataDevice::CPU);
            if (!w.cpuData) return false;
            if (i == 0) rowsPerShard = w.dims[0];
            else if (w.dims[0] != rowsPerShard) return false;
            hostPtrs.push_back(w.cpuData);
            shardBytes.push_back(pleFormat == FASTLLM_QWEN4_PLE_FP8_E4M3
                ? w.GetBytes()
                : size_t(w.dims[0]) * rowBytes);
        }
        const float *lutPtr = nullptr;
        float lut[256];
        if (pleFormat == FASTLLM_QWEN4_PLE_FP8_E4M3) {
            auto scaleIt = weight.weight.find(base + "weight_scale");
            if (scaleIt == weight.weight.end()) return false;
            const Data &scaleW = scaleIt->second;
            if (scaleW.dataType != FLOAT32 || scaleW.dataDevice != CPU || !scaleW.cpuData) return false;
            static const FP8E4M3ToFP32Manager decoder;
            const float scale = *reinterpret_cast<const float *>(scaleW.cpuData);
            for (int i = 0; i < 256; ++i) lut[i] = decoder.dict[i] * scale;
            lutPtr = lut;
        }
        pinnedPleCtx = FastllmCudaQwen4CreatePinnedPle(
            device, hostPtrs.data(), shardBytes.data(), ngramShardCount,
            rowsPerShard, ngramHeads, headsPerNgram, ngramHeadDim, eosToken,
            pleMultipliers.data(), int(pleMultipliers.size()),
            pleHeadVocabSizes.data(), pleHeadOffsets.data(), pleFormat, rowBytes, lutPtr);
        return pinnedPleCtx != nullptr;
    }
#endif

    bool Qwen4ExpModel::StagePackedPrefillPLE(const std::vector<int> &tokens, RequestState &state,
            std::shared_ptr<PinnedInputStaging> &staging, Data &embedding, int device) {
        int p1 = state.previousToken1 < 0 ? eosToken : state.previousToken1;
        int p2 = state.previousToken2 < 0 ? eosToken : state.previousToken2;
        std::vector<std::array<int, 3>> keys;
        keys.reserve(tokens.size());
        for (int token : tokens) {
            keys.push_back({token, p1, p2});
            AdvancePLEHistory(token, eosToken, p1, p2);
        }
        auto &upload = PinnedInputStaging::ForDevice(staging, device);
        if (!StagePackedPLE(keys, upload, embedding, {1, int(tokens.size()), pleEmbedDim}, device, true))
            return false;
        state.previousToken1 = p1;
        state.previousToken2 = p2;
        state.processedTokens.insert(state.processedTokens.end(), tokens.begin(), tokens.end());
        return true;
    }

    bool Qwen4ExpModel::StagePackedPLE(const std::vector<std::array<int,3>> &keys,
            PinnedInputStaging &staging, Data &destination, const std::vector<int> &dims, int device, bool overlapUpload) {
        auto &pleShards = staging.pleShards;
        auto &pleScale = staging.pleScale;
        if (pleShards.empty()) {
            const std::string base = languagePrefix + "layers." + std::to_string(pleLayer) +
                ".ple.ple_embedding.ngram_embedding.";
            std::vector<const Data*> shards;
            for (int i = 0; i < ngramShardCount; ++i) {
                auto it = weight.weight.find(base+"shard_"+std::to_string(i)+".weight");
                if (it == weight.weight.end()) return false;
                const Data &w = it->second;
                if (w.isDiskWeight || w.dataType != FP8_E4M3 || w.dataDevice != CPU || !w.cpuData ||
                    w.multiDeviceData || w.dims.size() != 2 || w.dims[0] <= 0 ||
                    w.dims[1] != ngramHeadDim) return false;
                shards.push_back(&w);
            }
            auto it = weight.weight.find(base+"weight_scale");
            if (shards.empty() || it == weight.weight.end()) return false;
            pleScale = &it->second;
            pleShards.swap(shards);
        }
        if (pleScale->dataType != FLOAT32 || pleScale->dataDevice != CPU || !pleScale->cpuData) return false;
        const size_t bytes = keys.size() * size_t(pleEmbedDim);
        if (keys.empty() || bytes > INT_MAX || int64_t(ngramHeads) * ngramHeadDim != pleEmbedDim ||
            (destination.cudaData && destination.Count(0) != bytes)) return false;
        staging.ReserveHost(bytes);
        auto *raw = static_cast<uint8_t*>(staging.host);
        const int rowsPerShard = pleShards.front()->dims[0];
        for (size_t i = 0; i < keys.size(); ++i) {
            for (int h = 0; h < ngramHeads; ++h) {
                const auto row = PLEHashRow(keys[i].data(), h);
                if (row < 0 || size_t(row/rowsPerShard) >= pleShards.size()) return false;
                const Data &shard = *pleShards[row/rowsPerShard];
                const int local = row % rowsPerShard;
                if (shard.dataDevice != CPU || !shard.cpuData || local >= shard.dims[0]) return false;
                std::memcpy(raw + i*pleEmbedDim + h*ngramHeadDim,
                            shard.cpuData + size_t(local)*ngramHeadDim, ngramHeadDim);
            }
        }
        if (destination.cudaData) {
            if (destination.dims != dims || destination.dataType != FLOAT32 ||
                destination.dataDeviceIds != std::vector<int>{device}) return false;
        } else if (!Qwen4PrepareDecodeGraphWorkspace(destination, FLOAT32, dims, device)) return false;
        return staging.DecodePLE(destination, bytes, *reinterpret_cast<const float*>(pleScale->cpuData),
                                 device, overlapUpload);
    }
#endif

    void Qwen4ExpModel::RunPLE(const Data &hyperInput, const Data &inputIds,
            RequestState &state, Data &output, const std::vector<int> *hostInputTokens,
            const DiskEmbeddingRowReader::Ticket *prefetched, Data *normalizedCapture,
            Data *preparedEmbedding) {
        Data localEmbedding;
        if (!preparedEmbedding) {
            PreparePLEEmbedding(hyperInput, inputIds, state, localEmbedding, hostInputTokens, prefetched);
            preparedEmbedding = &localEmbedding;
        }
        RunPLEProjection(*preparedEmbedding, hyperInput, state, output, normalizedCapture);
    }

    std::vector<float> Qwen4ExpModel::PLEEmbeddingRows(const Data &inputIds, RequestState &state,
            const std::vector<int> *hostInputTokens, const DiskEmbeddingRowReader::Ticket *prefetched) {
        AssertInFastLLM(inputIds.dims.size() == 2 && inputIds.dims[0] == 1,
                        "Qwen4-Exp PLE currently expects one request per forward.");
        const int batch = inputIds.dims[0];
        const int sequence = inputIds.dims[1];
        std::vector<int> convertedInputTokens;
        const int *ids = nullptr;
        if (hostInputTokens != nullptr &&
            hostInputTokens->size() >= (size_t)batch * sequence) {
            ids = hostInputTokens->data();
        } else {
            Data idsCpu;
            ToDataType(inputIds, idsCpu, DataType::FLOAT32);
            idsCpu.ToDevice(DataDevice::CPU);
            const float *values = reinterpret_cast<const float *>(
                idsCpu.cpuData);
            convertedInputTokens.resize((size_t)batch * sequence);
            for (size_t i = 0; i < convertedInputTokens.size(); i++) {
                convertedInputTokens[i] = (int)(values[i] + 0.01f);
            }
            ids = convertedInputTokens.data();
        }
        state.processedTokens.insert(state.processedTokens.end(), ids, ids + sequence);

        auto &q8Cache = q8PleTable;
        std::call_once(q8Cache.initialized, [&]() {
            const std::string pfx = languagePrefix + "layers." +
                std::to_string(this->pleLayer) + ".ple.ple_embedding.ngram_embedding.";
            auto it0 = this->weight.weight.find(pfx + "shard_0.weight");
            if (it0 != this->weight.weight.end() && !it0->second.isDiskWeight &&
                it0->second.dataType == DataType::DATA_GGUF_FORMAT &&
                (ggml_type)it0->second.ggmlType == GGML_TYPE_Q8_0 &&
                it0->second.dims.size() == 2 && it0->second.dims[0] > 0 && it0->second.dims[1] == this->ngramHeadDim &&
                (this->ngramHeadDim % 32) == 0 && this->ngramShardCount > 0) {
                bool allOk = true;
                q8Cache.rowsPerShard = it0->second.dims[0];
                q8Cache.rowBytes = ggml_row_size(GGML_TYPE_Q8_0, this->ngramHeadDim);
                q8Cache.shardPtrs.resize(this->ngramShardCount);
                for (int si = 0; si < this->ngramShardCount; ++si) {
                    auto it = this->weight.weight.find(pfx + "shard_" + std::to_string(si) + ".weight");
                    if (it == this->weight.weight.end() || it->second.isDiskWeight ||
                        it->second.dataType != DataType::DATA_GGUF_FORMAT ||
                        (ggml_type)it->second.ggmlType != GGML_TYPE_Q8_0 ||
                        it->second.dims.size() != 2 || it->second.dims[0] != q8Cache.rowsPerShard ||
                        it->second.dims[1] != this->ngramHeadDim) {
                        allOk = false; break;
                    }
                    it->second.ToDevice(DataDevice::CPU);
                    if (!it->second.cpuData) { allOk = false; break; }
                    q8Cache.shardPtrs[si] = it->second.cpuData;
                }
                if (!allOk) q8Cache.shardPtrs.clear();
            }
        });

        if (!q8Cache.shardPtrs.empty() && this->ngramHeads <= 32) {
            std::vector<float> embeddings((size_t)batch * sequence * this->pleEmbedDim);
            const uint8_t *ptrs[512];
            int previous1 = state.previousToken1 < 0 ? this->eosToken : state.previousToken1;
            int previous2 = state.previousToken2 < 0 ? this->eosToken : state.previousToken2;
            static const auto q8ToFloat = ggml_type_to_float(GGML_TYPE_Q8_0);
            // Bound the prefetch window for long prompts. History crosses window boundaries.
            for (int base = 0; base < sequence; base += 16) {
                const int count = std::min(16, sequence - base);
                for (int i = 0; i < count; ++i) {
                    const int current = ids[base + i];
                    const int shifted[3] = {current, previous1, previous2};
                    for (int head = 0; head < this->ngramHeads; ++head) {
                        const int64_t globalRow = PLEHashRow(shifted, head);
                        AssertInFastLLM(globalRow >= 0 && globalRow / q8Cache.rowsPerShard < (int64_t)q8Cache.shardPtrs.size(),
                                        "Qwen4 PLE hash selected an invalid Q8 shard.");
                        const int si = int(globalRow / q8Cache.rowsPerShard);
                        const int64_t sr = globalRow % q8Cache.rowsPerShard;
                        const uint8_t *src = q8Cache.shardPtrs[si] + size_t(sr) * q8Cache.rowBytes;
                        ptrs[i * this->ngramHeads + head] = src;
#if defined(__GNUC__) || defined(__clang__)
                        __builtin_prefetch(src, 0, 0);
                        if (q8Cache.rowBytes > 64) __builtin_prefetch(src + 64, 0, 0);
                        if (q8Cache.rowBytes > 128) __builtin_prefetch(src + 128, 0, 0);
#endif
                    }
                    AdvancePLEHistory(current, this->eosToken, previous1, previous2);
                }
                float *dst = embeddings.data() + size_t(base) * this->pleEmbedDim;
                for (int i = 0; i < count * this->ngramHeads; ++i) {
                    q8ToFloat(ptrs[i], dst + size_t(i) * this->ngramHeadDim, this->ngramHeadDim);
                }
            }
            state.previousToken1 = previous1;
            state.previousToken2 = previous2;
            return embeddings;
        }
        const std::string ple = languagePrefix + "layers." +
            std::to_string(this->pleLayer) + ".ple.";
        const std::string embeddingPrefix = ple +
            "ple_embedding.ngram_embedding.";
        Data &firstShard = this->weight[embeddingPrefix + "shard_0.weight"];
        const bool fp8Embedding = firstShard.dataType == DataType::FP8_E4M3;
        const bool bf16Embedding = firstShard.dataType == DataType::BFLOAT16;
        const bool ggufEmbedding = firstShard.dataType == DataType::DATA_GGUF_FORMAT;
        const bool diskEmbedding = firstShard.isDiskWeight;
        AssertInFastLLM((fp8Embedding || bf16Embedding || ggufEmbedding) &&
                        firstShard.dims.size() == 2 &&
                        firstShard.dims[1] == this->ngramHeadDim,
                        "Qwen4-Exp PLE shard has an unexpected dtype or shape.");
        AssertInFastLLM(
            !diskEmbedding ||
                (this->pleNgramDiskWeight.isDiskWeight &&
                 this->pleNgramDiskWeight.dataType == firstShard.dataType &&
                 this->pleNgramDiskWeight.dims.size() == 2 &&
                 this->pleNgramDiskWeight.dims[1] == this->ngramHeadDim),
            "Qwen4-Exp disk PLE table was not initialized.");
        const int64_t rowsPerShard = firstShard.dims[0];

        float embeddingScale = 1.0f;
        if (fp8Embedding) {
            const std::string scaleName = embeddingPrefix + "weight_scale";
            auto scaleIt = this->weight.weight.find(scaleName);
            AssertInFastLLM(scaleIt != this->weight.weight.end(),
                            "Qwen4-Exp FP8 PLE shard is missing weight_scale.");
            Data &scaleWeight = scaleIt->second;
            scaleWeight.ToDevice(DataDevice::CPU);
            ToDataType(scaleWeight, DataType::FLOAT32);
            embeddingScale =
                reinterpret_cast<const float *>(scaleWeight.cpuData)[0];
        }
        static const FP8E4M3ToFP32Manager fp8Decoder;

        std::vector<float> embeddings((size_t)batch * sequence * this->pleEmbedDim);
        std::vector<int32_t> diskRows;
        if (diskEmbedding) {
            diskRows.resize((size_t)batch * sequence * this->ngramHeads);
        }
        int previous1 = state.previousToken1 < 0 ? this->eosToken : state.previousToken1;
        int previous2 = state.previousToken2 < 0 ? this->eosToken : state.previousToken2;
        for (int tokenIndex = 0; tokenIndex < sequence; tokenIndex++) {
            const int current = ids[tokenIndex];
            const int shifted[3] = {current, previous1, previous2};
            for (int head = 0; head < this->ngramHeads; ++head) {
                const int64_t globalRow = PLEHashRow(shifted, head);
                const size_t lookupIndex =
                    (size_t)tokenIndex * this->ngramHeads + head;
                if (diskEmbedding) {
                    AssertInFastLLM(
                        globalRow >= 0 &&
                            globalRow < this->pleNgramDiskWeight.dims[0],
                        "Qwen4-Exp PLE hash selected an invalid disk row.");
                    diskRows[lookupIndex] = (int32_t)globalRow;
                    continue;
                }
                const int shardIndex = (int)(globalRow / rowsPerShard);
                const int64_t shardRow = globalRow % rowsPerShard;
                AssertInFastLLM(shardIndex >= 0 &&
                                shardIndex < this->ngramShardCount,
                                "Qwen4-Exp PLE hash selected an invalid shard.");
                Data &shard = this->weight[embeddingPrefix + "shard_" +
                                           std::to_string(shardIndex) +
                                           ".weight"];
                shard.ToDevice(DataDevice::CPU);
                float *destination = embeddings.data() +
                    lookupIndex * this->ngramHeadDim;
                if (ggufEmbedding) {
                    const auto toFloat = ggml_type_to_float((ggml_type)shard.ggmlType);
                    AssertInFastLLM(toFloat != nullptr, "Qwen4 GGUF PLE type cannot be decoded.");
                    const size_t rowBytes = ggml_row_size((ggml_type)shard.ggmlType, ngramHeadDim);
                    toFloat(shard.cpuData + shardRow * rowBytes, destination, ngramHeadDim);
                } else if (fp8Embedding) {
                    const uint8_t *source = shard.cpuData +
                        (size_t)shardRow * this->ngramHeadDim;
                    for (int column = 0; column < this->ngramHeadDim; column++) {
                        destination[column] =
                            fp8Decoder.dict[source[column]] * embeddingScale;
                    }
                } else {
                    const uint16_t *source =
                        reinterpret_cast<const uint16_t *>(shard.cpuData) +
                        (size_t)shardRow * this->ngramHeadDim;
                    for (int column = 0; column < this->ngramHeadDim; column++) {
                        destination[column] =
                            BFloat16BitsToFloat32(source[column]);
                    }
                }
            }

            AdvancePLEHistory(current, this->eosToken, previous1, previous2);
        }
        state.previousToken1 = previous1;
        state.previousToken2 = previous2;

        if (diskEmbedding && pleDiskReader) {
            DiskEmbeddingRowReader::Ticket lookup;
            if (prefetched && prefetched->values.valid() && prefetched->rows == diskRows) {
                lookup = *prefetched;
            } else {
                lookup = pleDiskReader->ReadAsync(diskRows);
            }
            const auto &raw = lookup.values.get();
            const size_t rowBytes = pleDiskReader->RowBytes();
            AssertInFastLLM(raw.size() == diskRows.size() * rowBytes,
                            "Qwen4 PLE prefetched row size mismatch.\n");
            const auto toFloat = ggufEmbedding
                ? ggml_type_to_float((ggml_type)firstShard.ggmlType) : nullptr;
            AssertInFastLLM(!ggufEmbedding || toFloat, "Qwen4 GGUF PLE type cannot be decoded.\n");
            for (size_t row = 0; row < diskRows.size(); ++row) {
                const uint8_t *source = raw.data() + row * rowBytes;
                float *destination = embeddings.data() + row * this->ngramHeadDim;
                if (ggufEmbedding) {
                    toFloat(source, destination, this->ngramHeadDim);
                } else if (fp8Embedding) {
                    for (int c = 0; c < this->ngramHeadDim; ++c)
                        destination[c] = fp8Decoder.dict[source[c]] * embeddingScale;
                } else {
                    const auto *values = reinterpret_cast<const uint16_t *>(source);
                    for (int c = 0; c < this->ngramHeadDim; ++c)
                        destination[c] = BFloat16BitsToFloat32(values[c]);
                }
            }
        } else if (diskEmbedding) {
            Data lookupRows(DataType::INT32,
                            {batch, sequence, this->ngramHeads});
            lookupRows.Allocate(false);
            std::memcpy(lookupRows.cpuData, diskRows.data(),
                        diskRows.size() * sizeof(int32_t));
            Data diskValues;
            auto *executor = (Executor*)GetExecutor();
            executor->RunOnDevice(
                "disk", "EmbeddingDirect",
                {{"input", &lookupRows},
                 {"weight", &this->pleNgramDiskWeight},
                 {"output", &diskValues}},
                {}, {});
            AssertInFastLLM(
                diskValues.dataDevice == DataDevice::CPU &&
                    diskValues.cpuData != nullptr &&
                    diskValues.dataType == (ggufEmbedding ? DataType::FLOAT32 : firstShard.dataType) &&
                    diskValues.Count(0) ==
                        (uint64_t)diskRows.size() * this->ngramHeadDim,
                "Qwen4-Exp disk PLE lookup returned an invalid tensor.");

            const size_t valueCount =
                diskRows.size() * (size_t)this->ngramHeadDim;
            if (ggufEmbedding) {
                std::memcpy(embeddings.data(), diskValues.cpuData, valueCount * sizeof(float));
            } else if (fp8Embedding) {
                const uint8_t *source = diskValues.cpuData;
                for (size_t i = 0; i < valueCount; i++) {
                    embeddings[i] =
                        fp8Decoder.dict[source[i]] * embeddingScale;
                }
            } else {
                const uint16_t *source =
                    reinterpret_cast<const uint16_t *>(diskValues.cpuData);
                for (size_t i = 0; i < valueCount; i++) {
                    embeddings[i] = BFloat16BitsToFloat32(source[i]);
                }
            }
        }

        return embeddings;
    }

    void Qwen4ExpModel::PreparePLEEmbedding(const Data &hyperInput, const Data &inputIds,
            RequestState &state, Data &embeddingData, const std::vector<int> *hostInputTokens,
            const DiskEmbeddingRowReader::Ticket *prefetched) {
#if defined(USE_CUDA) && !defined(USE_ROCM)
        const bool cudaPrefill = inputIds.dims.size() == 2 && inputIds.dims[0] == 1 && inputIds.dims[1] > 1 &&
            hyperInput.dataDevice == DataDevice::CUDA && !hyperInput.multiDeviceData;
        if (cudaPrefill && inputIds.dims[1] <= 65535) {
            const int dev = hyperInput.dataDeviceIds.empty() ? FastllmCudaGetDevice() : hyperInput.dataDeviceIds[0];
            if (EnsurePinnedPleContext(dev)) {
                const int seq = inputIds.dims[1];
                std::vector<int> extractedTokens;
                const auto *tokPtr = PrefillHostTokens(inputIds, hostInputTokens, extractedTokens);
                if (tokPtr) {
                    FastllmCudaSetDevice(dev);
                    int p1 = state.previousToken1 < 0 ? eosToken : state.previousToken1;
                    int p2 = state.previousToken2 < 0 ? eosToken : state.previousToken2;
                    const bool preAllocated = embeddingData.dataDevice == DataDevice::CUDA &&
                        embeddingData.cudaData != nullptr && !embeddingData.multiDeviceData &&
                        embeddingData.dataType == FLOAT32 &&
                        embeddingData.dims == std::vector<int>{1, seq, pleEmbedDim} &&
                        (embeddingData.dataDeviceIds.empty() || embeddingData.dataDeviceIds == std::vector<int>{dev});
                    if (!preAllocated) {
                        embeddingData.dataType = FLOAT32;
                        embeddingData.UpdateUnitSize();
                        embeddingData.Resize({1, seq, pleEmbedDim});
                        embeddingData.ToDevice(DataDevice::CUDA, std::vector<int>{dev}, false);
                        embeddingData.Allocate(false);
                    }
                    if (FastllmCudaQwen4GatherPinnedPleFromHost(pinnedPleCtx, tokPtr->data(), p1, p2,
                            embeddingData.cudaData, seq)) {
                        for (int i = 0; i < seq; ++i) AdvancePLEHistory((*tokPtr)[i], eosToken, p1, p2);
                        state.previousToken1 = p1;
                        state.previousToken2 = p2;
                        state.processedTokens.insert(state.processedTokens.end(),
                            tokPtr->begin(), tokPtr->begin() + seq);
                        return;
                    }
                    embeddingData.FreeSpace();
                }
            }
        }
        if (TryPrepareDiskPrefillPLE(hyperInput, inputIds, state, embeddingData, hostInputTokens, prefetched, false)) return;
        // Gather packed rows while the preceding PP layer runs on the GPU.
        if (cudaPrefill && !threadTpOwner && deviceMap.size() > 1 && !pleDiskReader &&
            hostInputTokens && hostInputTokens->size() == size_t(inputIds.dims[1]) &&
            !FastllmCudaGraphIsCapturingFast()) {
            const int device = hyperInput.dataDeviceIds.empty() ? FastllmCudaGetDevice() : hyperInput.dataDeviceIds.front();
            Qwen4CudaDeviceGuard guard({device});
            if (StagePackedPrefillPLE(*hostInputTokens, state, state.pleRawFp8Staging, embeddingData, device)) return;
        }
#endif
        auto embeddings = PLEEmbeddingRows(inputIds, state, hostInputTokens, prefetched);
        const int batch = inputIds.dims[0], sequence = inputIds.dims[1];
        embeddingData.dataType = FLOAT32;
        embeddingData.UpdateUnitSize();
        embeddingData.Resize({batch, sequence, pleEmbedDim});
#ifdef USE_CUDA
        const bool directCuda = embeddingData.dataDevice == DataDevice::CUDA &&
            embeddingData.cudaData && !embeddingData.multiDeviceData;
        const bool tpStaging = threadTpRank == 0 && sequence == 1 && hostInputTokens &&
            hyperInput.dataDevice == DataDevice::CUDA;
        if (directCuda || tpStaging) {
            const int device = directCuda ? (embeddingData.dataDeviceIds.empty()
                ? FastllmCudaGetDevice() : embeddingData.dataDeviceIds[0]) : threadTpOwner->devices[0];
            FastllmCudaSetDevice(device);
            auto &staging = PinnedInputStaging::ForDevice(state.pleStaging, device);
            Data &destination = directCuda ? embeddingData : staging.storage;
            AssertInFastLLM(Qwen4PrepareDecodeGraphWorkspace(destination,
                DataType::FLOAT32, embeddingData.dims, device), "Qwen4 PLE CUDA allocation failed.");
            staging.Upload(destination, embeddings.data(), embeddingData.GetBytes());
            if (!directCuda) {
                embeddingData.FakeFrom(staging.storage, 0);
                embeddingData.Resize(staging.storage.dims);
                embeddingData.dataDeviceIds = {device};
            }
        } else
#endif
        {
            embeddingData.Allocate(false);
            std::memcpy(embeddingData.cpuData, embeddings.data(), embeddingData.GetBytes());
        }
    }

    void Qwen4ExpModel::ProjectPLEInputs(const std::string &ple, Data &embeddingData, const Data &hyperInput,
            Data &keyNormed, Data &queryNormed, Data &value) {
        Data key;
        Qwen4PrefillTemporaries({&key, &value, &keyNormed, &queryNormed});
        auto project = [&](Data &weight, Data &result) {
#ifdef USE_CUDA
            if (qwen4IndependentDecode && qwen4::TryPleProjection(embeddingData, weight, result)) return;
#endif
            Linear(embeddingData, weight, Data(), result);
        };
        project(this->weight[ple + "key_proj.weight"], key);
        project(this->weight[ple + "value_proj.weight"], value);
        GroupedRMSNorm(key, this->weight[ple + "norm_key.weight"], keyNormed);
        GroupedRMSNorm(hyperInput, this->weight[ple + "norm_query.weight"],
                       queryNormed);

    }

    void Qwen4ExpModel::RunPLEProjection(Data &embeddingData, const Data &hyperInput,
            RequestState &state, Data &output, Data *normalizedCapture, bool stableHistory,
            Data *overrideHistoryIn, Data *overrideHistoryOut) {
        const std::string ple = languagePrefix + "layers." + std::to_string(pleLayer) + ".ple.";
        auto project = [&](Data &embedding, const Data &hidden, Data &out) {
            Data value, keyNormed, queryNormed;
            ProjectPLEInputs(ple, embedding, hidden, keyNormed, queryNormed, value);
            RunPLEFromProjected(keyNormed, queryNormed, value, hidden, state, out,
                                normalizedCapture, stableHistory, overrideHistoryIn, overrideHistoryOut);
        };
#if defined(USE_CUDA) && !defined(USE_ROCM)
        // Bound PLE scratch independently of the attention and MoE GEMMs.
        // A short final chunk must respect the tile used during warmup.
        const bool hybrid = executionMode == ExecutionMode::Hybrid;
        const bool compact = hybrid || (hyperInput.dims.size() == 3 &&
            Qwen4CompactTpPrefill(std::max(hyperInput.dims[1], GetChunkedPrefillSize())));
        const int tile = compact ? qwen4::CompactPleTileRows : qwen4::HyperPrefillTileRows;
        auto packedRows = [](const Data &x) {
            return x.dataDevice == CUDA && x.cudaData && Qwen4PackedPromptRows(x);
        };
        if (hyperInput.dims.size() == 3 && hyperInput.dims[1] > tile &&
            (executionMode == ExecutionMode::Gpu || hybrid) && !normalizedCapture && !stableHistory &&
            !overrideHistoryIn && !overrideHistoryOut && packedRows(hyperInput) && packedRows(embeddingData) &&
            hyperInput.dataType == FLOAT32 && embeddingData.dataType == FLOAT32 &&
            hyperInput.dims[1] == embeddingData.dims[1] && !FastllmCudaGraphIsCapturingFast() &&
            (hyperInput.dataDeviceIds.empty() || hyperInput.dataDeviceIds.front() == FastllmCudaGetDevice()) &&
            (embeddingData.dataDeviceIds.empty() || embeddingData.dataDeviceIds.front() == FastllmCudaGetDevice())) {
            // Each tile reads the preceding tile's convolution history on the same
            // stream. Only the residual output needs storage for the full chunk.
            const int rows = hyperInput.dims[1];
            AssertInFastLLM(Qwen4PrepareDecodeGraphWorkspace(output, FLOAT32, hyperInput.dims, FastllmCudaGetDevice()),
                            "Qwen4 PLE prefill output allocation failed.");
            for (int first = 0; first < rows; first += tile) {
                const int count = std::min(tile, rows - first);
                Data embedding, hidden, result;
                Qwen4BatchView(embedding, embeddingData, first, count);
                Qwen4BatchView(hidden, hyperInput, first, count);
                Qwen4BatchView(result, output, first, count);
                project(embedding, hidden, result);
            }
            return;
        }
#endif
        project(embeddingData, hyperInput, output);
    }

    void Qwen4ExpModel::RunPLEFromProjected(Data &keyNormed, Data &queryNormed, Data &value,
            const Data &hyperInput, RequestState &state, Data &output,
            Data *normalizedCapture, bool stableHistory,
            Data *overrideHistoryIn, Data *overrideHistoryOut) {
        if (normalizedCapture) {
            normalizedCapture->dims.clear(); normalizedCapture->strides.clear();
        }
        const int batch = hyperInput.dims[0], sequence = hyperInput.dims[1];
        const std::string ple = languagePrefix + "layers." + std::to_string(pleLayer) + ".ple.";

        // The ngram lookup above intentionally remains on the host.  Keep the
        // projection tail and the dilated short-convolution state on the
        // execution device for both prefill and decode.  This follows the
        // accelerator-resident short-conv cache used by vLLM while retaining
        // convHistory as a self-contained CPU snapshot/fallback image.
        if (keyNormed.dataDevice == DataDevice::CUDA &&
            queryNormed.dataDevice == DataDevice::CUDA &&
            value.dataDevice == DataDevice::CUDA) {
            const int channels = this->hcCount * this->embed_dim;
            const int dilation = this->ngramSize;
            const int historyLength =
                (this->pleConvKernel - 1) * dilation;
            if ((int)state.convHistory.size() != historyLength * channels) {
                state.convHistory.assign(
                    (size_t)historyLength * channels, 0.0f);
            }

            AssertInFastLLM(
                state.pleConvHistoryIndex == 0 ||
                    state.pleConvHistoryIndex == 1,
                "Qwen4-Exp PLE device history has an invalid active index.");
            std::vector<int> targetDeviceIds =
                keyNormed.dataDeviceIds;
#ifdef USE_CUDA
            // Data::ToDevice canonicalizes an empty CUDA device list to the
            // current device. Canonicalize the producer metadata as well so
            // an otherwise identical request does not look like a device-map
            // migration on every token.
            if (targetDeviceIds.empty()) {
                targetDeviceIds = {FastllmCudaGetDevice()};
            }
#endif
            auto sameHistoryDevice = [&](
                    const std::shared_ptr<Data> &history) {
                return history != nullptr &&
                    history->dataDevice == DataDevice::CUDA &&
                    history->dataDeviceIds == targetDeviceIds &&
                    history->dataType == DataType::FLOAT32 &&
                    history->dims ==
                        std::vector<int>({historyLength, channels}) &&
                    history->cudaData != nullptr;
            };

            const int currentIndex = state.pleConvHistoryIndex;
            if (state.pleConvHistoryTensors[currentIndex] != nullptr &&
                !sameHistoryDevice(
                    state.pleConvHistoryTensors[currentIndex])) {
                // A device-map change is a compatibility boundary.  Preserve
                // the latest state once, then rebuild both buffers on the new
                // execution device.
                MaterializePLEHostHistory(state);
                state.pleConvHistoryTensors[0].reset();
                state.pleConvHistoryTensors[1].reset();
                state.pleConvHistoryIndex = 0;
            }

            if (!sameHistoryDevice(
                    state.pleConvHistoryTensors[
                        state.pleConvHistoryIndex])) {
                state.pleConvHistoryTensors[
                    state.pleConvHistoryIndex] =
                    std::make_shared<Data>(
                        DataType::FLOAT32,
                        std::vector<int>({historyLength, channels}),
                        state.convHistory);
                state.pleConvHistoryTensors[
                    state.pleConvHistoryIndex]->ToDevice(
                        DataDevice::CUDA, targetDeviceIds);
            }
            const int nextIndex = 1 - state.pleConvHistoryIndex;
            if (!sameHistoryDevice(
                    state.pleConvHistoryTensors[nextIndex])) {
                state.pleConvHistoryTensors[nextIndex] =
                    std::make_shared<Data>(
                        DataType::FLOAT32,
                        std::vector<int>({historyLength, channels}));
                state.pleConvHistoryTensors[nextIndex]->ToDevice(
                    DataDevice::CUDA, targetDeviceIds, false);
            }

            Data gatedData, localNormalized;
            Qwen4PrefillTemporaries({&gatedData, &localNormalized});
            Data &normalized = normalizedCapture != nullptr
                ? *normalizedCapture : localNormalized;
            // The residual may be half precision while PLE projections use
            // float32. Preserve the rounded norm values and keep the gate on
            // CUDA instead of silently falling back to a host conversion.
            ToDataType(queryNormed, keyNormed.dataType);
            ToDataType(value, keyNormed.dataType);
            Data &normWeight = this->weight[ple + "norm_conv.weight"];
            bool fusedGateNorm = false;
#if defined(USE_CUDA) && !defined(USE_ROCM)
            fusedGateNorm = threadTpRank >= 0 && sequence >= 128 && !normalizedCapture && !stableHistory &&
                qwen4::TryPlePrefillGateNorm(keyNormed, queryNormed, value, normWeight,
                                            gatedData, normalized, hcCount, rms_norm_eps);
#endif
            if (!fusedGateNorm) {
                fastllm::Qwen4PLEGate(keyNormed, queryNormed, value, this->hcCount, gatedData);
                GroupedRMSNorm(gatedData, normWeight, normalized);
            }

            Data &convWeight = this->weight[ple + "conv1d.weight"];
            if (convWeight.dataType != DataType::FLOAT32) {
                convWeight.ToDevice(DataDevice::CPU);
                ToDataType(convWeight, DataType::FLOAT32);
            }
            convWeight.ToDevice(normalized.dataDevice);
            AssertInFastLLM(
                convWeight.dims.size() == 3 &&
                convWeight.dims[0] == channels &&
                convWeight.dims.back() == this->pleConvKernel,
                "Qwen4-Exp PLE convolution weight has an invalid shape.");

            if (overrideHistoryIn && overrideHistoryOut) {
                fastllm::Qwen4PLECausalConv(
                    normalized, gatedData, convWeight,
                    *overrideHistoryIn,
                    this->pleConvKernel, dilation, output,
                    *overrideHistoryOut);
            } else {
                fastllm::Qwen4PLECausalConv(
                    normalized, gatedData, convWeight,
                    *state.pleConvHistoryTensors[
                        state.pleConvHistoryIndex],
                    this->pleConvKernel, dilation, output,
                    *state.pleConvHistoryTensors[nextIndex]);
#ifdef USE_CUDA
                if (stableHistory) {
                    auto &current = *state.pleConvHistoryTensors[state.pleConvHistoryIndex];
                    AssertInFastLLM(FastllmCudaCopyFromDeviceToDeviceAsyncCurrentThread(current.cudaData,
                        state.pleConvHistoryTensors[nextIndex]->cudaData, current.GetBytes()),
                        "Qwen4 PLE graph history commit failed");
                } else
#endif
                    state.pleConvHistoryIndex = nextIndex;
            }
            ToDataType(output, hyperInput.dataType);
            output.ToDevice(hyperInput.dataDevice);
            return;
        }

        // CPU and other generic device fallbacks consume the host image.
        // Materialize only at this boundary; ordinary CUDA forwards never
        // synchronize the persistent history back to the host.
        MaterializePLEHostHistory(state);
        state.pleConvHistoryTensors[0].reset();
        state.pleConvHistoryTensors[1].reset();
        state.pleConvHistoryIndex = 0;

        Data keyCpu, queryCpu, valueCpu;
        ToDataType(keyNormed, keyCpu, DataType::FLOAT32);
        ToDataType(queryNormed, queryCpu, DataType::FLOAT32);
        ToDataType(value, valueCpu, DataType::FLOAT32);
        keyCpu.ToDevice(DataDevice::CPU);
        queryCpu.ToDevice(DataDevice::CPU);
        valueCpu.ToDevice(DataDevice::CPU);
        const float *keyValues = reinterpret_cast<const float *>(keyCpu.cpuData);
        const float *queryValues = reinterpret_cast<const float *>(queryCpu.cpuData);
        const float *values = reinterpret_cast<const float *>(valueCpu.cpuData);

        const int channels = this->hcCount * this->embed_dim;
        std::vector<float> gated((size_t)sequence * channels);
        const float inverseSqrtHidden = 1.0f / std::sqrt((float)this->embed_dim);
        for (int token = 0; token < sequence; token++) {
            for (int stream = 0; stream < this->hcCount; stream++) {
                const size_t base = (size_t)token * channels +
                                    (size_t)stream * this->embed_dim;
                float dot = 0.0f;
                for (int column = 0; column < this->embed_dim; column++) {
                    dot += keyValues[base + column] *
                           queryValues[base + column];
                }
                float gate = dot * inverseSqrtHidden;
                if (gate != 0.0f) {
                    gate = std::copysign(
                        std::sqrt(std::max(std::fabs(gate), 1e-6f)), gate);
                }
                const float probability = 1.0f / (1.0f + std::exp(-gate));
                const float *tokenValue = values +
                    (size_t)token * this->embed_dim;
                for (int column = 0; column < this->embed_dim; column++) {
                    gated[base + column] = probability * tokenValue[column];
                }
            }
        }

        Data gatedData(DataType::FLOAT32,
                       {batch, sequence, channels}, gated);
        Data normalized;
        GroupedRMSNorm(gatedData, this->weight[ple + "norm_conv.weight"],
                       normalized);
        Data normalizedCpu;
        ToDataType(normalized, normalizedCpu, DataType::FLOAT32);
        normalizedCpu.ToDevice(DataDevice::CPU);
        const float *normalizedValues =
            reinterpret_cast<const float *>(normalizedCpu.cpuData);

        Data &convWeight = this->weight[ple + "conv1d.weight"];
        convWeight.ToDevice(DataDevice::CPU);
        ToDataType(convWeight, DataType::FLOAT32);
        AssertInFastLLM(convWeight.dims.size() == 3 &&
                        convWeight.dims[0] == channels &&
                        convWeight.dims.back() == this->pleConvKernel,
                        "Qwen4-Exp PLE convolution weight has an invalid shape.");
        const float *kernel = reinterpret_cast<const float *>(convWeight.cpuData);
        const int dilation = this->ngramSize;
        const int historyLength = (this->pleConvKernel - 1) * dilation;
        if ((int)state.convHistory.size() != historyLength * channels) {
            state.convHistory.assign((size_t)historyLength * channels, 0.0f);
        }

        std::vector<float> result((size_t)sequence * channels);
        for (int token = 0; token < sequence; token++) {
            for (int channel = 0; channel < channels; channel++) {
                float sum = 0.0f;
                for (int tap = 0; tap < this->pleConvKernel; tap++) {
                    const int relative = token - historyLength + tap * dilation;
                    float sample = 0.0f;
                    if (relative >= 0) {
                        sample = normalizedValues[(size_t)relative * channels +
                                                  channel];
                    } else {
                        sample = state.convHistory[
                            (size_t)(historyLength + relative) * channels +
                            channel];
                    }
                    sum += sample * kernel[(size_t)channel * this->pleConvKernel + tap];
                }
                const size_t index = (size_t)token * channels + channel;
                result[index] = gated[index] + Qwen4Silu(sum);
            }
        }

        std::vector<float> newHistory((size_t)historyLength * channels);
        for (int history = 0; history < historyLength; history++) {
            const int sourceToken = sequence - historyLength + history;
            const float *source;
            if (sourceToken >= 0) {
                source = normalizedValues + (size_t)sourceToken * channels;
            } else {
                source = state.convHistory.data() +
                    (size_t)(historyLength + sourceToken) * channels;
            }
            std::memcpy(newHistory.data() + (size_t)history * channels,
                        source, (size_t)channels * sizeof(float));
        }
        state.convHistory.swap(newHistory);

        output.CopyFrom(Data(DataType::FLOAT32,
                             {batch, sequence, channels}, result));
        ToDataType(output, hyperInput.dataType);
        output.ToDevice(hyperInput.dataDevice);
    }

    namespace {
        constexpr int visionMlpChunkRows = 2048;

        std::string VisionDeviceSetting() {
            const char *device = std::getenv("FASTLLM_QWEN4_VISION_DEVICE");
            return device && *device ? device : "auto";
        }
    }

    size_t Qwen4ExpModel::VisionWorkspaceBytes(int patches, bool primaryRank) const {
        int ranks = 1;
#if defined(USE_CUDA) && !defined(USE_ROCM)
        if (threadTpState && !threadTpState->visionRanks.empty()) ranks = threadTpState->devices.size();
#endif
        return EstimateVisionWorkspace(patches, visionHiddenSize, visionNumHeads, visionIntermediateSize,
            visionPatchSize, visionTemporalPatchSize, dataType == FLOAT32, ranks, primaryRank);
    }

    size_t Qwen4ExpModel::EstimateVisionWorkspace(int patches, int visionHiddenSize, int visionNumHeads,
            int visionIntermediateSize, int visionPatchSize, int visionTemporalPatchSize, bool fp32,
            int ranks, bool primaryRank) {
        if (patches <= 0 || visionHiddenSize <= 0 || visionNumHeads <= 0 || visionIntermediateSize <= 0 ||
            visionPatchSize <= 0 || visionTemporalPatchSize <= 0 || ranks <= 0 ||
            visionHiddenSize % visionNumHeads || visionNumHeads % ranks || visionIntermediateSize % ranks) return 0;
        constexpr size_t slab = 16ULL << 20;
        const size_t rows = patches;
        const size_t element = fp32 ? 4 : 2;
        const size_t hidden = rows * visionHiddenSize * element;
        // The residual and reduced FP32 projection stay full-width. Packed QKV,
        // padded attention tiles and MLP activations follow the local shard.
        size_t attnHidden = ranks == 1 ? 12 * hidden : 4 * hidden + 10 * hidden / ranks;
#if defined(USE_CUDA) && !defined(USE_ROCM)
        if (ranks > 1 && !fp32 && visionHiddenSize / visionNumHeads == 72) {
            const size_t localHeads = visionNumHeads / ranks;
            const size_t staged = std::min(rows * localHeads,
                    std::max<size_t>(rows, FastllmVisionAttentionHeadRows));
            // Full residual, FP32 partial and allocator slack; local QKV + output.
            // Four padded tiles cover Q, K, V and the attention result.
            // Rank zero retains the patch projection across attention. Allow a full
            // additional half-width buffer for fragmentation around this long-lived allocation.
            const size_t fullWidth = primaryRank ? 3 * hidden : 2 * hidden + hidden / 2;
            attnHidden = fullWidth + 4 * hidden / ranks + 4 * staged * 128 * element;
        }
#endif
        const size_t attention = attnHidden + std::min<size_t>(32ULL << 20, rows * rows * 2);
        const size_t mlp = 4 * hidden + std::min<size_t>(rows, visionMlpChunkRows) * (visionIntermediateSize / ranks) * 12;
        const size_t pixels = rows * 3 * visionTemporalPatchSize * visionPatchSize * visionPatchSize * (4 + element);
        return (std::max({attention, mlp, primaryRank ? pixels + hidden : size_t(0)}) + 2 * slab - 1) / slab * slab;
    }

    void Qwen4ExpModel::WarmVisionCudaWeights(int device) {
#ifdef USE_CUDA
        if (visionCudaWarmed) return;
        Qwen4CudaDeviceGuard guard({device});
        // Trigger persistent uploads and lazy weight conversions outside the scratch arena.
        const int merge = visionSpatialMergeSize;
        Data pixels(FLOAT32, {merge * visionPatchSize, merge * visionPatchSize, 3});
        pixels.Allocate();
        std::fill_n((float *)pixels.cpuData, pixels.Count(0), 0.5f);
        Data grid(FLOAT32, {1, 3}, {1.f, (float)merge, (float)merge}), features;
        std::vector<std::vector<int>> grids;
        EncodeVisualItems({&pixels}, &grid, false, features, grids, nullptr, 0, true);
        FastllmCudaSyncDevice(device);
        visionCudaWarmed = true;
#endif
    }

    std::string Qwen4ExpModel::VisionDevice() const {
        const std::string setting = VisionDeviceSetting();
#if defined(USE_CUDA) && !defined(USE_ROCM)
        if (threadTpState && !threadTpState->hybrid.hostMoe && (setting == "auto" || setting == "cuda"))
            return "cuda:" + std::to_string(threadTpState->devices.front());
#endif
        return setting == "auto" ? SelectDeviceFromMap(deviceMap, 1, std::max(1, block_cnt)) : setting;
    }

#if defined(USE_CUDA) && !defined(USE_ROCM)
    void Qwen4ExpModel::PrepareVisionRanks() {
        const std::string setting = VisionDeviceSetting();
        if (!threadTpState || threadTpState->hybrid.hostMoe || dataType != FLOAT16 ||
            (setting != "cuda" && setting != "auto")) return;
        auto &tp = *threadTpState;
        const int count = tp.devices.size();
        if (visionNumHeads % count || visionIntermediateSize % count) return;
        const std::string blocks = visualPrefix + "blocks.";
        for (auto &entry : weight.weight) {
            if (!Qwen4StartsWith(entry.first, blocks)) continue;
            auto &w = entry.second;
            if (w.isGGUFData || (w.dataType != FLOAT16 && w.dataType != FLOAT32) ||
                (w.dims.size() == 2 && w.dataType != FLOAT16)) return;
        }
        Qwen4CudaDeviceGuard deviceGuard;
        AssertInFastLLM(FastllmInitNccl(tp.devices), "Vision TP cannot initialize NCCL.");
        if (tp.hybrid.workerCpus.empty()) tp.hybrid.workerCpus = HybridWorkerCpuSets(tp.devices);
        decltype(tp.visionRanks) ranks(count);
        for (auto &entry : weight.weight) {
            const auto &name = entry.first;
            if (!Qwen4StartsWith(name, blocks)) continue;
            Data &source = entry.second;
            if (source.dims.empty()) continue;
            source.ToDevice(DataDevice::CPU);
            const bool qkv = name.find(".attn.qkv.") != std::string::npos;
            const bool column = qkv || name.find(".mlp.linear_fc1.") != std::string::npos;
            const bool row = name.find(".attn.proj.weight") != std::string::npos ||
                             name.find(".mlp.linear_fc2.weight") != std::string::npos;
            const bool rowBias = name.find(".attn.proj.bias") != std::string::npos ||
                                 name.find(".mlp.linear_fc2.bias") != std::string::npos;
            if (rowBias)
                AssertInFastLLM(source.Count(0) == visionHiddenSize, "Invalid vision TP bias shape: " + name);

            // Split Q, K and V separately along their head ranges.
            auto dims = source.dims;
            size_t block = 0;
            int slices = 0;
            if (column || row) {
                const int parts = qkv ? 3 : 1, axis = row ? 1 : 0;
                AssertInFastLLM(dims.size() <= 2 && axis < (int)dims.size() &&
                                dims[axis] > 0 && dims[axis] % (parts * count) == 0,
                                "Invalid vision TP weight shape: " + name);
                dims[axis] /= count;
                const size_t inner = !row && dims.size() == 2 ? dims[1] : 1;
                block = (dims[axis] / parts) * inner * source.unitSize;
                slices = row ? dims[0] : parts;
            }
            for (int r = 0; r < count; ++r) {
                Data &target = ranks[r].weights[name];
                if (column || row) {
                    target.dataType = source.dataType;
                    target.Resize(dims);
                    target.Allocate(false);
                    for (int i = 0; i < slices; ++i)
                        std::memcpy(target.cpuData + i * block, source.cpuData + (i * count + r) * block, block);
                } else {
                    target.CopyFrom(source);
                }
                if (rowBias && target.dataType != FLOAT32) ToDataTypeForceCPU(target, FLOAT32);
                target.isModelWeight = true;
                target.ToDevice(DataDevice::CUDA, std::vector<int>{tp.devices[r]});
            }
        }
        tp.visionRanks = std::move(ranks);
    }
#endif

    void Qwen4ExpModel::Prepare() {
#ifdef USE_CUDA
        const char *setting = std::getenv("FASTLLM_QWEN35_MM_MAX_PATCHES");
        const int patches = setting ? std::atoi(setting) : 0;
        if (patches <= 0 || visionWorkspace || threadTpRank >= 0 || visionDepth == 0) return;
        const std::string device = VisionDevice();
        if (!Qwen4StartsWith(device, "cuda")) return;

        Qwen4CudaDeviceGuard guard;
        const int gpu = device == "cuda" ? FastllmCudaGetDevice() : std::stoi(device.substr(5));
        FastllmCudaSetDevice(gpu);
        const int merge = visionSpatialMergeSize;
        AssertInFastLLM(patches >= merge * merge, "Vision patch budget is smaller than a merged token.");
        WarmVisionCudaWeights(gpu);
        const size_t bytes = VisionWorkspaceBytes(patches);
        auto rootWorkspace = std::make_shared<CudaWorkspace>(gpu, bytes);
#if !defined(USE_ROCM)
        if (threadTpState && !threadTpState->visionRanks.empty()) {
            const auto &devices = threadTpState->devices;
            std::vector<std::shared_ptr<CudaWorkspace>> workspaces(devices.size());
            const size_t peerBytes = VisionWorkspaceBytes(patches, false);
            for (size_t r = 1; r < devices.size(); ++r)
                workspaces[r] = std::make_shared<CudaWorkspace>(devices[r], peerBytes);
            for (size_t r = 1; r < devices.size(); ++r)
                threadTpState->visionRanks[r].workspace = std::move(workspaces[r]);
            printf("[Vision] Encoder TP=%zu, up to %d patches per item before KV allocation:", devices.size(), patches);
            for (size_t r = 0; r < devices.size(); ++r)
                printf(" cuda:%d %.0f MiB", devices[r], (r == 0 ? bytes : peerBytes) / 1048576.0);
            printf(".\n");
        } else
#endif
        {
            printf("[Vision] Reserved %.0f MiB on cuda:%d for up to %d patches per item before KV allocation.\n",
                   bytes / 1048576.0, gpu, patches);
        }
        visionWorkspace = std::move(rootWorkspace);
        visionWorkspaceMaxPatches = patches;
#endif
    }

    bool Qwen4ExpModel::DeferDenseWeight(const std::string &name) const {
        return Qwen4StartsWith(name, visualPrefix);
    }

    void Qwen4ExpModel::PrepareVision() {
        std::lock_guard<std::mutex> guard(this->prepareMutex);
        if (this->visionPrepared) {
            return;
        }
        AssertInFastLLM(
            this->visionDepth > 0 && this->visionHiddenSize > 0 &&
                this->visionNumHeads > 0 &&
                this->visionIntermediateSize > 0 &&
                this->visionOutHiddenSize > 0 &&
                this->visionNumPositionEmbeddings > 0 &&
                this->visionNumGridPerSide > 0 && this->visionPatchSize > 0 &&
                this->visionTemporalPatchSize > 0 && this->visionSpatialMergeSize > 0,
            "Qwen4-Exp vision_config is incomplete.");
        AssertInFastLLM(
            this->visionHiddenSize % this->visionNumHeads == 0 &&
                this->visionHeadDim > 0 && this->visionHeadDim % 4 == 0,
            "Qwen4-Exp vision hidden size must produce a head dim divisible by four.");
        AssertInFastLLM(
            this->visionNumGridPerSide * this->visionNumGridPerSide ==
                this->visionNumPositionEmbeddings,
            "Qwen4-Exp vision position embedding count must be a square.");
        AssertInFastLLM(
            this->visionImageMean.size() == 3 &&
                this->visionImageStd.size() == 3 &&
                std::all_of(this->visionImageStd.begin(),
                            this->visionImageStd.end(),
                            [](float value) { return value != 0.0f; }),
            "Qwen4-Exp vision normalization requires three nonzero channel scales.");
        AssertInFastLLM(
            this->visionDeepstackIndexes.empty(),
            "Qwen4-Exp deepstack vision is not supported yet.");
        auto hasWeight = [&](const std::string &name) {
            return this->weight.weight.find(name) != this->weight.weight.end();
        };
        AssertInFastLLM(
            hasWeight(visualPrefix + "patch_embed.proj.weight") &&
                hasWeight(visualPrefix + "patch_embed.proj.bias") &&
                hasWeight(visualPrefix + "pos_embed.weight") &&
                hasWeight(visualPrefix + "merger.norm.weight") &&
                hasWeight(visualPrefix + "merger.norm.bias") &&
                hasWeight(visualPrefix + "merger.linear_fc1.weight") &&
                hasWeight(visualPrefix + "merger.linear_fc1.bias") &&
                hasWeight(visualPrefix + "merger.linear_fc2.weight") &&
                hasWeight(visualPrefix + "merger.linear_fc2.bias"),
            "Qwen4-Exp multimodal inference needs model.visual.* weights.");

        MaterializeDeferredWeights();
        Data &patchWeight =
            this->weight[visualPrefix + "patch_embed.proj.weight"];
        const int patchDim = 3 * this->visionTemporalPatchSize *
            this->visionPatchSize * this->visionPatchSize;
        AssertInFastLLM(
            patchWeight.Count(0) ==
                (uint64_t)this->visionHiddenSize * patchDim,
            "Qwen4-Exp vision patch embedding weight shape is invalid.");
        if (patchWeight.dims !=
                std::vector<int>({this->visionHiddenSize, patchDim})) {
            patchWeight.Reshape({this->visionHiddenSize, patchDim});
        }

#if defined(USE_CUDA) && !defined(USE_ROCM)
        PrepareVisionRanks();
#endif
        this->visionPrepared = true;
    }

    void Qwen4ExpModel::ApplyVisionRotary(
            Data &input, const Data &positionH, const Data &positionW) {
        AssertInFastLLM(
            input.dims.size() == 4 && input.dims.back() % 4 == 0,
            "Qwen4-Exp vision rotary expects [batch, seq, heads, dim].");
        const int axis = (int)input.dims.size() - 1;
        const int quarter = input.dims.back() / 4;
        const int half = quarter * 2;
        Data first, second, third, fourth, heightPair, widthPair;
        Split(input, axis, 0, quarter, first);
        Split(input, axis, quarter, half, second);
        Split(input, axis, half, half + quarter, third);
        Split(input, axis, half + quarter, input.dims.back(), fourth);
        Cat(first, third, axis, heightPair);
        Cat(second, fourth, axis, widthPair);
        RopeEncoding(heightPair, positionH, half, 10000.0f, 1.0f, true);
        RopeEncoding(widthPair, positionW, half, 10000.0f, 1.0f, true);

        Data rotatedFirst, rotatedSecond, rotatedThird, rotatedFourth;
        Data firstHalf, secondHalf, rotated;
        Split(heightPair, axis, 0, quarter, rotatedFirst);
        Split(heightPair, axis, quarter, half, rotatedThird);
        Split(widthPair, axis, 0, quarter, rotatedSecond);
        Split(widthPair, axis, quarter, half, rotatedFourth);
        Cat(rotatedFirst, rotatedSecond, axis, firstHalf);
        Cat(rotatedThird, rotatedFourth, axis, secondHalf);
        Cat(firstHalf, secondHalf, axis, rotated);
        input.CopyFrom(rotated);
    }

    void Qwen4ExpModel::ApplyTextRotary(
            Data &input, const Data &positionIds) {
        if (positionIds.dims.size() == 2 && positionIds.dims[0] == 3) {
            fastllm::Qwen35InterleavedRope(
                input, positionIds, this->rotary_dim,
                this->mropeSections[0], this->mropeSections[1],
                this->mropeSections[2], this->rope_base, 1.0f);
        } else {
            RopeEncoding(input, positionIds,
                this->rotary_dim, this->rope_base, 1.0f, true);
        }
    }

    void Qwen4ExpModel::RunVisionBlocks(std::unordered_map<std::string, Data> &weights, Data &hiddenStates,
            const std::vector<float> &positionsH, const std::vector<float> &positionsW,
            int temporalChunks, int spatialPatchCount, int heads, int rankDevice) {
        const int patchCount = temporalChunks * spatialPatchCount;
        const float attentionScale = std::pow((float)visionHeadDim, -0.5f);
        const int localWidth = heads * visionHeadDim;

        auto projectResidual = [&](Data &x, Data &w, Data &bias, Data &residual) {
#if defined(USE_CUDA) && !defined(USE_ROCM)
            if (rankDevice >= 0) {
                // Preserve the unsharded projection's activation precision, but
                // combine row shards in FP32 before rounding and adding bias.
                const bool floatInput = x.dataType == FLOAT32;
                if (floatInput) ToDataType(x, FLOAT16);
                Data partial(FLOAT32);
                auto shape = x.dims;
                shape.back() = w.dims[0];
                partial.Resize(shape);
                partial.ToDevice(DataDevice::CUDA, {rankDevice}, false);
                partial.Allocate(false);
                AssertInFastLLM(FastllmCudaVisionLinearFloat32(x, w, partial),
                                "Vision TP partial projection failed.");
                threadTpState->Barrier();
                FastllmNcclAllReduceNoCustom(partial.cudaData, partial.cudaData,
                    partial.Count(0), FLOAT32, rankDevice);
                FastllmCudaVisionProjectionResidual(partial, bias, residual, floatInput);
                return;
            }
#endif
            Data out;
            Linear(x, w, bias, out);
            if (out.dataType != residual.dataType) ToDataType(out, residual.dataType);
            AddTo(residual, out);
        };
        Data positionH(FLOAT32, {1, patchCount}, positionsH);
        Data positionW(FLOAT32, {1, patchCount}, positionsW);
        Data visionAngles;
        for (int layer = 0; layer < this->visionDepth; layer++) {
            Data blockInput, qkv, attentionOutput;
            const std::string prefix = visualPrefix + "blocks." +
                std::to_string(layer);
            LayerNorm(
                hiddenStates, weights[prefix + ".norm1.weight"],
                weights[prefix + ".norm1.bias"], -1, blockInput);
            Linear(
                blockInput, weights[prefix + ".attn.qkv.weight"],
                weights[prefix + ".attn.qkv.bias"], qkv);
            blockInput.FreeSpace();
#if defined(USE_CUDA) && !defined(USE_ROCM)
            if (!FastllmCudaVisionAttention(qkv, positionH, positionW, visionAngles,
                                            temporalChunks, heads, visionHeadDim, attentionOutput))
#endif
            {
                Data query, key, value;
                Split(qkv, -1, 0, localWidth, query);
                Split(qkv, -1, localWidth, 2 * localWidth, key);
                Split(qkv, -1, 2 * localWidth, 3 * localWidth, value);
                qkv.FreeSpace();
                for (Data *part : {&query, &key, &value})
                    part->Reshape({1, patchCount, heads, visionHeadDim});
                ApplyVisionRotary(query, positionH, positionW);
                ApplyVisionRotary(key, positionH, positionW);
                for (Data *part : {&query, &key, &value}) {
                    PermuteSelf(*part, {0, 2, 1, 3});
                    part->Reshape({heads * temporalChunks, spatialPatchCount, visionHeadDim});
                }
                Attention(query, key, value, *GetEmptyData(), attentionOutput, 1, attentionScale, 2);
                query.FreeSpace();
                key.FreeSpace();
                value.FreeSpace();
                attentionOutput.Reshape({heads, temporalChunks, spatialPatchCount, visionHeadDim});
                PermuteSelf(attentionOutput, {1, 2, 0, 3});
                attentionOutput.Reshape({1, patchCount, localWidth});
            }
            qkv.FreeSpace();
            projectResidual(attentionOutput, weights[prefix + ".attn.proj.weight"],
                            weights[prefix + ".attn.proj.bias"], hiddenStates);
            attentionOutput.FreeSpace();

            // Norm and both MLP projections are independent per patch. Only attention
            // needs the complete spatial sequence. Preserve the original FP32 GELU.
            for (int start = 0; start < patchCount; start += visionMlpChunkRows) {
                const int rows = std::min(visionMlpChunkRows, patchCount - start);
                Data residual, norm, intermediate;
                residual.FakeFrom(hiddenStates, (size_t)start * visionHiddenSize * hiddenStates.unitSize);
                residual.Resize({1, rows, visionHiddenSize});
                residual.dataDeviceIds = hiddenStates.dataDeviceIds;
                LayerNorm(residual, weights[prefix + ".norm2.weight"],
                          weights[prefix + ".norm2.bias"], -1, norm);
                Linear(norm, weights[prefix + ".mlp.linear_fc1.weight"],
                       weights[prefix + ".mlp.linear_fc1.bias"], intermediate);
                if (intermediate.dataType != FLOAT32) ToDataType(intermediate, FLOAT32);
                GeluNew(intermediate, intermediate);
                projectResidual(intermediate, weights[prefix + ".mlp.linear_fc2.weight"],
                                weights[prefix + ".mlp.linear_fc2.bias"], residual);
            }
        }
    }

    void Qwen4ExpModel::EncodeVisualItems(
            const std::vector<Data *> &rawInputs,
            const Data *gridThwData, bool isVideo,
            Data &features,
            std::vector<std::vector<int>> &gridThwList,
            const Data *mediaKeys, int cachedRows, bool warming) {
        gridThwList.clear();
        features = Data();
        if (rawInputs.empty()) {
            return;
        }
        PrepareVision();
        AssertInFastLLM(
            gridThwData != nullptr,
            "Qwen4-Exp multimodal media needs grid_thw metadata.");

        Data gridCpu(*gridThwData);
        gridCpu.ToDevice(DataDevice::CPU);
        AssertInFastLLM(
            gridCpu.dims.size() == 2 &&
                gridCpu.dims[0] == (int)rawInputs.size() &&
                gridCpu.dims[1] == 3,
            "Qwen4-Exp grid_thw should have shape [count, 3].");
        AssertInFastLLM(
            gridCpu.dataType == DataType::FLOAT32 ||
                gridCpu.dataType == DataType::INT32 ||
                gridCpu.dataType == DataType::INT32PARAM,
            "Qwen4-Exp grid_thw should contain float32 or int32 values.");
        auto gridValue = [&](int index) {
            return gridCpu.dataType == DataType::FLOAT32
                ? (int)reinterpret_cast<float *>(gridCpu.cpuData)[index]
                : reinterpret_cast<int *>(gridCpu.cpuData)[index];
        };

        const std::string patchWeightName =
            visualPrefix + "patch_embed.proj.weight";
        const std::string patchBiasName =
            visualPrefix + "patch_embed.proj.bias";
        const std::string visionDevice = VisionDevice();
        ApplyDeviceMap({{visionDevice, 1}}, 1, 1);
        if (visionDevice == "cpu") {
            for (auto &entry : weight.weight)
                if (Qwen4StartsWith(entry.first, visualPrefix)) entry.second.ToDevice(DataDevice::CPU);
        }
        // CPU LayerNorm and the vision nonlinearities consume FP32. Keep
        // checkpoint weights in their original representation, but do not
        // pass half-sized activation storage to those host operators.
        const DataType visionDataType = visionDevice == "cpu"
            ? DataType::FLOAT32 : this->dataType;
        std::vector<float> allFeatures;
        int featureCount = 0;

#ifdef USE_CUDA
        std::shared_ptr<CudaWorkspace> scratch = visionWorkspace;
        const int gpu = visionDevice == "cuda" ? FastllmCudaGetDevice() :
            Qwen4StartsWith(visionDevice, "cuda:") ? std::stoi(visionDevice.substr(5)) : -1;
#endif
        const bool keyed = mediaKeys && mediaKeys->cpuData && mediaKeys->dataType == INT32 &&
            mediaKeys->dims == std::vector<int>({(int)rawInputs.size(), 8});
        if (keyed && !imageEmbeddingCache) imageEmbeddingCache = std::make_unique<ImageEmbeddingCache>();
        for (int media = 0; media < (int)rawInputs.size(); media++) {
            AssertInFastLLM(
                rawInputs[media] != nullptr,
                "Qwen4-Exp multimodal media contains a null tensor.");
            const std::vector<int> grid = {
                gridValue(media * 3), gridValue(media * 3 + 1),
                gridValue(media * 3 + 2)};
            if (grid[0] <= 0 || grid[1] <= 0 || grid[2] <= 0 ||
                (int64_t)grid[0] * grid[1] > INT_MAX / grid[2]) {
                throw std::runtime_error("Invalid visual patch grid.");
            }
            const int patchCount = grid[0] * grid[1] * grid[2];
            gridThwList.push_back(grid);
            if (visionWorkspaceMaxPatches > 0 && patchCount > visionWorkspaceMaxPatches) {
                throw std::runtime_error("Visual item exceeds the preallocated processor patch budget.");
            }
            const int rows = patchCount / (visionSpatialMergeSize * visionSpatialMergeSize);
            if (cachedRows >= rows && rows > 0) {
                cachedRows -= rows;
                continue;
            }
            AssertInFastLLM(!cachedRows, "Qwen4 checkpoint splits a visual item.");
            std::string cacheKey;
            if (keyed && imageEmbeddingCache->Capacity()) {
                cacheKey.assign((const char *)mediaKeys->cpuData + 32 * media, 32);
                cacheKey += std::to_string((int)visionDataType);
                size_t count = imageEmbeddingCache->Append(cacheKey, allFeatures);
                if (count) { featureCount += count / visionOutHiddenSize; continue; }
            }

#ifdef USE_CUDA
            if (gpu >= 0 && !warming && !visionWorkspace && !HasCudaReservation(gpu)) {
                WarmVisionCudaWeights(gpu);
                const size_t bytes = VisionWorkspaceBytes(patchCount);
                if (!scratch || scratch->Capacity() < bytes) {
                    scratch.reset();
                    try {
                        scratch = std::make_shared<CudaWorkspace>(gpu, bytes, bytes);
                    } catch (const CudaWorkspaceExhausted &) {
                        // The ordinary allocator can reuse smaller cached blocks if a contiguous arena won't fit.
                    }
                }
            }
            CudaWorkspaceScope workspaceScope(scratch);
#endif
            Data rawCpu(*rawInputs[media]);
            rawCpu.ToDevice(DataDevice::CPU);
            if (rawCpu.dataType != DataType::FLOAT32) {
                ToDataType(rawCpu, DataType::FLOAT32);
                rawCpu.ToDevice(DataDevice::CPU);
            }
            int sourceFrames = 1;
            int sourceHeight = 0;
            int sourceWidth = 0;
            if (isVideo) {
                AssertInFastLLM(
                    rawCpu.dims.size() == 4 && rawCpu.dims[3] == 3,
                    "Qwen4-Exp video tensor should have shape [T, H, W, 3].");
                sourceFrames = rawCpu.dims[0];
                sourceHeight = rawCpu.dims[1];
                sourceWidth = rawCpu.dims[2];
            } else {
                AssertInFastLLM(
                    rawCpu.dims.size() == 3 && rawCpu.dims[2] == 3,
                    "Qwen4-Exp image tensor should have shape [H, W, 3].");
                sourceHeight = rawCpu.dims[0];
                sourceWidth = rawCpu.dims[1];
            }

            const int temporalChunks = grid[0], spatialPatchCount = grid[1] * grid[2];
            std::vector<float> positionsH, positionsW;
            Data pixelOnDevice;
            Data &patchWeight = this->weight[patchWeightName];
#if defined(USE_CUDA) && !defined(USE_ROCM)
            const int merge = visionSpatialMergeSize;
            if (gpu >= 0 && patchWeight.dataType == FLOAT16 &&
                sourceHeight == (int64_t)grid[1] * visionPatchSize &&
                sourceWidth == (int64_t)grid[2] * visionPatchSize &&
                grid[1] % merge == 0 && grid[2] % merge == 0 &&
                grid[0] == (sourceFrames + visionTemporalPatchSize - 1) / visionTemporalPatchSize) {
                FastllmCudaVisionPackPixels(rawCpu, pixelOnDevice, gpu, sourceFrames, grid[1], grid[2],
                                            visionPatchSize, visionTemporalPatchSize, merge,
                                            visionImageMean, visionImageStd);
                positionsH.resize(patchCount);
                positionsW.resize(patchCount);
                for (int i = 0; i < patchCount; ++i) {
                    int block = (i % spatialPatchCount) / (merge * merge);
                    positionsH[i] = (block / (grid[2] / merge)) * merge + i / merge % merge;
                    positionsW[i] = (block % (grid[2] / merge)) * merge + i % merge;
                }
            } else
#endif
            {
                std::vector<float> patches;
                Qwen4BuildVisionPatches(
                    reinterpret_cast<float *>(rawCpu.cpuData),
                    sourceFrames, sourceHeight, sourceWidth,
                    grid[0], grid[1], grid[2], this->visionPatchSize,
                    this->visionTemporalPatchSize,
                    this->visionSpatialMergeSize,
                    this->visionImageMean, this->visionImageStd,
                    patches, positionsH, positionsW);

                const int patchDim = 3 * this->visionTemporalPatchSize *
                    this->visionPatchSize * this->visionPatchSize;
                AssertInFastLLM(
                    patches.size() == (size_t)patchCount * patchDim &&
                        positionsH.size() == (size_t)patchCount &&
                        positionsW.size() == (size_t)patchCount,
                    "Qwen4-Exp vision patch packing size is invalid.");

                Data pixelInput(
                    DataType::FLOAT32, {patchCount, patchDim}, patches);
                pixelOnDevice.CopyFrom(pixelInput);
                if (patchWeight.dataType == DataType::FLOAT16 ||
                    patchWeight.dataType == DataType::BFLOAT16) {
                    // Match Conv3d.forward in Transformers, which casts pixels to
                    // the patch projection's checkpoint dtype before convolution.
                    ToDataType(pixelOnDevice, patchWeight.dataType);
                }
                if (visionDevice == "cpu") {
                    // Preserve checkpoint pixel rounding before host FP32 math.
                    ToDataType(pixelOnDevice, DataType::FLOAT32);
                }
#ifdef USE_CUDA
                if (gpu >= 0) {
                    pixelOnDevice.ToDevice(DataDevice::CUDA, std::vector<int>{gpu});
                } else
#endif
                if (patchWeight.dataDevice != DataDevice::CPU) {
                    if (!patchWeight.dataDeviceIds.empty()) {
                        pixelOnDevice.ToDevice(
                            patchWeight.dataDevice, patchWeight.dataDeviceIds);
                    } else {
                        pixelOnDevice.ToDevice(patchWeight.dataDevice);
                    }
                }
            }
            rawCpu.FreeSpace();
            Data hiddenStates;
            Linear(pixelOnDevice, patchWeight,
                   this->weight[patchBiasName], hiddenStates);
            pixelOnDevice.FreeSpace();
            if (hiddenStates.dataType != visionDataType) {
                ToDataType(hiddenStates, visionDataType);
            }
            hiddenStates.Reshape(
                {1, patchCount, this->visionHiddenSize});

            Data &positionTable = this->weight[visualPrefix + "pos_embed.weight"];
#if defined(USE_CUDA) && !defined(USE_ROCM)
            if (!FastllmCudaVisionAddPosition(hiddenStates, positionTable, visionNumGridPerSide,
                                              grid[1], grid[2], visionSpatialMergeSize))
#endif
            {
                Data positionWeight(positionTable);
                positionWeight.ToDevice(DataDevice::CPU);
                if (positionWeight.dataType != DataType::FLOAT32) {
                    ToDataType(positionWeight, DataType::FLOAT32);
                    positionWeight.ToDevice(DataDevice::CPU);
                }
                AssertInFastLLM(
                    positionWeight.dims.size() == 2 &&
                        positionWeight.dims[0] ==
                            this->visionNumPositionEmbeddings &&
                        positionWeight.dims[1] == this->visionHiddenSize,
                    "Qwen4-Exp vision position embedding shape is invalid.");
                std::vector<float> interpolatedPosition;
                Qwen4BuildInterpolatedPositionEmbedding(
                    reinterpret_cast<float *>(positionWeight.cpuData),
                    this->visionHiddenSize, this->visionNumGridPerSide,
                    grid[0], grid[1], grid[2],
                    this->visionSpatialMergeSize, interpolatedPosition);
                Data positionEmbedding(
                    DataType::FLOAT32,
                    {1, patchCount, this->visionHiddenSize},
                    interpolatedPosition);
                positionEmbedding.ToDevice(
                    hiddenStates.dataDevice, hiddenStates.dataDeviceIds);
                if (positionEmbedding.dataType != hiddenStates.dataType) {
                    ToDataType(positionEmbedding, hiddenStates.dataType);
                }
                AddTo(hiddenStates, positionEmbedding);
            }

#if defined(USE_CUDA) && !defined(USE_ROCM)
            if (threadTpState && !threadTpState->visionRanks.empty()) {
                auto &tp = *threadTpState;
                AssertInFastLLM(hiddenStates.Count(0) <= INT_MAX, "Vision TP collective exceeds its element limit.");
                std::lock_guard<std::mutex> lock(tp.forwardMutex);
                FastllmCudaSyncCurrentThreadStream();
                tp.RunRanks([&](int r) {
                    const int device = tp.devices[r];
                    auto &rank = tp.visionRanks[r];
                    CudaWorkspaceScope rankWorkspace(r == 0 ? scratch : rank.workspace);
                    Data replica(hiddenStates.dataType);
                    if (r != 0) {
                        replica.Resize(hiddenStates.dims);
                        replica.ToDevice(DataDevice::CUDA, {device}, false);
                        replica.Allocate(false);
                    }
                    Data &local = r ? replica : hiddenStates;
                    tp.Barrier();
                    FastllmNcclBroadcast(local.cudaData, local.Count(0), local.dataType, tp.devices.front(), device);
                    RunVisionBlocks(rank.weights, local, positionsH, positionsW, temporalChunks,
                                    spatialPatchCount, visionNumHeads / tp.devices.size(), device);
                });
                FastllmCudaSetDevice(gpu);
            } else
#endif
            {
                RunVisionBlocks(weight.weight, hiddenStates, positionsH, positionsW, temporalChunks,
                                spatialPatchCount, visionNumHeads, -1);
            }

            Data mergerInput;
            LayerNorm(
                hiddenStates, this->weight[visualPrefix + "merger.norm.weight"],
                this->weight[visualPrefix + "merger.norm.bias"],
                -1, mergerInput);
            hiddenStates.FreeSpace();
            const int mergeUnit = this->visionSpatialMergeSize *
                this->visionSpatialMergeSize;
            AssertInFastLLM(
                patchCount % mergeUnit == 0,
                "Qwen4-Exp vision merger received a partial merge unit.");
            mergerInput.Reshape(
                {patchCount / mergeUnit,
                 this->visionHiddenSize * mergeUnit});
            Data mergerHidden, mergerOutput;
            Linear(
                mergerInput,
                this->weight[visualPrefix + "merger.linear_fc1.weight"],
                this->weight[visualPrefix + "merger.linear_fc1.bias"],
                mergerHidden);
            mergerInput.FreeSpace();
            if (mergerHidden.dataType != DataType::FLOAT32) {
                ToDataType(mergerHidden, DataType::FLOAT32);
            }
            Gelu(mergerHidden, mergerHidden);
            Linear(
                mergerHidden,
                this->weight[visualPrefix + "merger.linear_fc2.weight"],
                this->weight[visualPrefix + "merger.linear_fc2.bias"],
                mergerOutput);
#ifdef USE_CUDA
            if (mergerOutput.dataDevice == DataDevice::CUDA) {
                FastllmCudaSyncCurrentThreadStream();
            }
#endif
            mergerOutput.ToDevice(DataDevice::CPU);
            if (mergerOutput.dataType != DataType::FLOAT32) {
                ToDataType(mergerOutput, DataType::FLOAT32);
                mergerOutput.ToDevice(DataDevice::CPU);
            }
            AssertInFastLLM(
                mergerOutput.dims.size() == 2 &&
                    mergerOutput.dims[1] == this->visionOutHiddenSize,
                "Qwen4-Exp vision merger output shape is invalid.");
            const float *values =
                reinterpret_cast<float *>(mergerOutput.cpuData);
            if (!cacheKey.empty()) imageEmbeddingCache->Put(cacheKey, values, mergerOutput.Count(0));
            allFeatures.insert(allFeatures.end(), values, values + mergerOutput.Count(0));
            featureCount += mergerOutput.dims[0];
        }

        if (featureCount > 0) {
            features.CopyFrom(Data(
                DataType::FLOAT32,
                {1, featureCount, this->visionOutHiddenSize},
                allFeatures));
        }
    }

    void Qwen4ExpModel::BuildMultimodalPositionData(
            const Data &inputIds,
            const std::vector<std::vector<int>> &imageGridThwList,
            const std::vector<std::vector<int>> &videoGridThwList,
            Data &mmTokenTypeIds, Data &mropePositionIds,
            Data &mropePositionDelta) {
        Data idsCpu(inputIds);
        idsCpu.ToDevice(DataDevice::CPU);
        if (idsCpu.dataType != DataType::FLOAT32) {
            ToDataType(idsCpu, DataType::FLOAT32);
            idsCpu.ToDevice(DataDevice::CPU);
        }
        AssertInFastLLM(
            idsCpu.dims.size() == 2 && idsCpu.dims[0] == 1,
            "Qwen4-Exp multimodal positions expect one text batch.");
        const int sequence = idsCpu.dims[1];
        const float *ids = reinterpret_cast<float *>(idsCpu.cpuData);
        std::vector<int> tokenTypes(sequence, 0);
        for (int index = 0; index < sequence; index++) {
            const int token = (int)ids[index];
            if (token == this->imageTokenId) {
                tokenTypes[index] = 1;
            } else if (token == this->videoTokenId) {
                tokenTypes[index] = 2;
            }
        }

        std::vector<std::vector<int>> repeatedVideoGrids;
        for (const auto &grid : videoGridThwList) {
            for (int time = 0; time < grid[0]; time++) {
                repeatedVideoGrids.push_back({1, grid[1], grid[2]});
            }
        }

        std::vector<float> typeValues(sequence, 0.0f);
        std::vector<float> temporalPositions;
        std::vector<float> heightPositions;
        std::vector<float> widthPositions;
        temporalPositions.reserve(sequence);
        heightPositions.reserve(sequence);
        widthPositions.reserve(sequence);
        int currentPosition = 0;
        int imageIndex = 0;
        int videoIndex = 0;
        for (int begin = 0; begin < sequence;) {
            const int type = tokenTypes[begin];
            int end = begin + 1;
            while (end < sequence && tokenTypes[end] == type) {
                end++;
            }
            const int length = end - begin;
            std::fill(typeValues.begin() + begin,
                      typeValues.begin() + end, (float)type);
            if (type == 0) {
                for (int offset = 0; offset < length; offset++) {
                    const float position =
                        (float)(currentPosition + offset);
                    temporalPositions.push_back(position);
                    heightPositions.push_back(position);
                    widthPositions.push_back(position);
                }
                currentPosition += length;
            } else {
                const std::vector<int> *grid = nullptr;
                if (type == 1) {
                    AssertInFastLLM(
                        imageIndex < (int)imageGridThwList.size(),
                        "Qwen4-Exp image metadata does not match placeholders.");
                    grid = &imageGridThwList[imageIndex++];
                } else {
                    AssertInFastLLM(
                        videoIndex < (int)repeatedVideoGrids.size(),
                        "Qwen4-Exp video metadata does not match placeholders.");
                    grid = &repeatedVideoGrids[videoIndex++];
                }
                const int llmGridT = (*grid)[0];
                const int llmGridH =
                    (*grid)[1] / this->visionSpatialMergeSize;
                const int llmGridW =
                    (*grid)[2] / this->visionSpatialMergeSize;
                AssertInFastLLM(
                    llmGridT > 0 && llmGridH > 0 && llmGridW > 0 &&
                        length == llmGridT * llmGridH * llmGridW,
                    "Qwen4-Exp vision token count does not match grid_thw.");
                for (int time = 0; time < llmGridT; time++) {
                    for (int height = 0; height < llmGridH; height++) {
                        for (int width = 0; width < llmGridW; width++) {
                            temporalPositions.push_back(
                                (float)(currentPosition + time));
                            heightPositions.push_back(
                                (float)(currentPosition + height));
                            widthPositions.push_back(
                                (float)(currentPosition + width));
                        }
                    }
                }
                currentPosition += std::max((*grid)[1], (*grid)[2]) /
                    this->visionSpatialMergeSize;
            }
            begin = end;
        }
        AssertInFastLLM(
            imageIndex == (int)imageGridThwList.size() &&
                videoIndex == (int)repeatedVideoGrids.size(),
            "Qwen4-Exp multimodal grid metadata was not fully consumed.");

        mmTokenTypeIds.CopyFrom(Data(
            DataType::FLOAT32, {1, sequence}, typeValues));
        std::vector<float> positions;
        positions.reserve((size_t)sequence * 3);
        positions.insert(positions.end(), temporalPositions.begin(),
                         temporalPositions.end());
        positions.insert(positions.end(), heightPositions.begin(),
                         heightPositions.end());
        positions.insert(positions.end(), widthPositions.begin(),
                         widthPositions.end());
        mropePositionIds.CopyFrom(Data(
            DataType::FLOAT32, {3, sequence}, positions));
        float maximum = 0.0f;
        if (!positions.empty()) {
            maximum = *std::max_element(positions.begin(), positions.end());
        }
        mropePositionDelta.CopyFrom(Data(
            DataType::FLOAT32, {1, 1},
            {positions.empty() ? 0.0f : maximum + 1.0f - sequence}));
    }

    void Qwen4ExpModel::MergeMultimodalFeaturesIntoText(
            const Data &mmTokenTypeIds, const Data *imageEmbeds,
            const Data *videoEmbeds, Data &hiddenStates) {
        Data types(mmTokenTypeIds);
        types.ToDevice(DataDevice::CPU);
        if (types.dataType != DataType::FLOAT32) {
            ToDataType(types, DataType::FLOAT32);
            types.ToDevice(DataDevice::CPU);
        }
        const DataType hiddenType = hiddenStates.dataType;
        hiddenStates.ToDevice(DataDevice::CPU);
        AssertInFastLLM(
            (hiddenType == DataType::FLOAT32 ||
             hiddenType == DataType::FLOAT16 ||
             hiddenType == DataType::BFLOAT16) &&
                hiddenStates.dims.size() == 3 &&
                hiddenStates.dims[0] == 1,
            "Qwen4-Exp multimodal hidden states have an invalid shape or type.");
        AssertInFastLLM(
            types.Count(0) == (uint64_t)hiddenStates.dims[1],
            "Qwen4-Exp modality types must match the input sequence.");

        const int hiddenSize = hiddenStates.dims[2];
        const size_t rowBytes = (size_t)hiddenSize * hiddenStates.unitSize /
            hiddenStates.unitSizeDiv;
        Data imageCpu, videoCpu;
        int imageCount = 0;
        int videoCount = 0;
        uint8_t *imageValues = nullptr;
        uint8_t *videoValues = nullptr;
        auto prepareFeatures = [&](const Data *source, Data &destination,
                                   int &count, uint8_t *&values) {
            if (source == nullptr || source->dims.empty()) {
                return;
            }
            destination.CopyFrom(*source);
            destination.ToDevice(DataDevice::CPU);
            if (destination.dataType != hiddenType) {
                ToDataType(destination, hiddenType);
                destination.ToDevice(DataDevice::CPU);
            }
            if (destination.dims.size() == 3 &&
                destination.dims[0] == 1) {
                destination.Reshape(
                    {destination.dims[1], destination.dims[2]});
            }
            AssertInFastLLM(
                destination.dims.size() == 2 &&
                    destination.dims[1] == hiddenSize,
                "Qwen4-Exp visual feature shape does not match text hidden size.");
            count = destination.dims[0];
            values = reinterpret_cast<uint8_t *>(destination.cpuData);
        };
        prepareFeatures(imageEmbeds, imageCpu, imageCount, imageValues);
        prepareFeatures(videoEmbeds, videoCpu, videoCount, videoValues);

        uint8_t *hiddenValues =
            reinterpret_cast<uint8_t *>(hiddenStates.cpuData);
        const float *typeValues =
            reinterpret_cast<float *>(types.cpuData);
        int nextImage = 0;
        int nextVideo = 0;
        for (int token = 0; token < hiddenStates.dims[1]; token++) {
            if ((int)typeValues[token] == 1) {
                AssertInFastLLM(
                    nextImage < imageCount,
                    "Qwen4-Exp image features do not match placeholders.");
                std::memcpy(hiddenValues + (size_t)token * rowBytes,
                            imageValues + (size_t)nextImage++ * rowBytes,
                            rowBytes);
            } else if ((int)typeValues[token] == 2) {
                AssertInFastLLM(
                    nextVideo < videoCount,
                    "Qwen4-Exp video features do not match placeholders.");
                std::memcpy(hiddenValues + (size_t)token * rowBytes,
                            videoValues + (size_t)nextVideo++ * rowBytes,
                            rowBytes);
            }
        }
        AssertInFastLLM(
            nextImage == imageCount && nextVideo == videoCount,
            "Qwen4-Exp visual features were not fully consumed.");
    }

    void Qwen4ExpModel::AdjustPositionIdsWithDelta(
            const Data &positionIds, const Data &mropePositionDelta,
            Data &adjustedPositionIds) {
        adjustedPositionIds.CopyFrom(positionIds);
        adjustedPositionIds.ToDevice(DataDevice::CPU);
        if (adjustedPositionIds.dataType != DataType::FLOAT32) {
            ToDataType(adjustedPositionIds, DataType::FLOAT32);
            adjustedPositionIds.ToDevice(DataDevice::CPU);
        }
        Data deltaCpu(mropePositionDelta);
        deltaCpu.ToDevice(DataDevice::CPU);
        if (deltaCpu.dataType != DataType::FLOAT32) {
            ToDataType(deltaCpu, DataType::FLOAT32);
            deltaCpu.ToDevice(DataDevice::CPU);
        }
        const float delta =
            reinterpret_cast<float *>(deltaCpu.cpuData)[0];
        if (adjustedPositionIds.dims.size() == 2 &&
            adjustedPositionIds.dims[0] == 3) {
            float *values =
                reinterpret_cast<float *>(adjustedPositionIds.cpuData);
            for (uint64_t index = 0;
                 index < adjustedPositionIds.Count(0); index++) {
                values[index] += delta;
            }
            return;
        }
        const int sequence = adjustedPositionIds.Count(0);
        const float *values =
            reinterpret_cast<float *>(adjustedPositionIds.cpuData);
        std::vector<float> expanded((size_t)sequence * 3);
        for (int axis = 0; axis < 3; axis++) {
            for (int token = 0; token < sequence; token++) {
                expanded[(size_t)axis * sequence + token] =
                    values[token] + delta;
            }
        }
        adjustedPositionIds.CopyFrom(Data(
            DataType::FLOAT32, {3, sequence}, expanded));
    }

    bool Qwen4ExpModel::MtpSupportsGenerationConfig(
            const GenerationConfig &generationConfig) const {
        const bool greedy = generationConfig.IsSimpleGreedy();
        const bool samplingSupported =
            generationConfig.top_k > 1 &&
            std::isfinite(generationConfig.temperature) &&
            generationConfig.temperature > 0.0f &&
            std::isfinite(generationConfig.top_p) &&
            generationConfig.top_p > 0.0f &&
            generationConfig.top_p <= 1.0f;
        const auto *tp = threadTpOwner ? threadTpOwner : threadTpState.get();
        const bool hasDFlash = dflash != nullptr || (tp && tp->hasDFlash);
        bool dflashTopologyOk = Qwen4CudaOnlyDeviceMap(this->deviceMap) &&
            (executionMode == ExecutionMode::Gpu || executionMode == ExecutionMode::Hybrid);
        if (hasDFlash && deviceMap.size() > 1) {
            if (tp || !dflash) {
                dflashTopologyOk = false;
            } else {
                const std::string lastDev = SelectDeviceFromMap(this->deviceMap, this->block_cnt, this->block_cnt);
                for (int l = 0; l < this->block_cnt; ++l) {
                    if (dflash->Captures(l) &&
                        SelectDeviceFromMap(this->deviceMap, l + 1, this->block_cnt) != lastDev) {
                        dflashTopologyOk = false;
                        break;
                    }
                }
            }
        }
        const bool draftAvailable = hasDFlash ? dflashTopologyOk : HasMtpWeights();
        if (tp && (Qwen4TensorDumpDirectory() || (!hasDFlash && !greedy && tp->vocabSize <= 0)))
            return false;
        return draftAvailable && (greedy || samplingSupported) &&
            !generationConfig.output_logits && !generationConfig.tool_call_token_mask &&
            generationConfig.tool_call_allowed_token_ids.empty() &&
            std::fabs(generationConfig.repeat_penalty - 1.0f) <= 1.0e-6f &&
            !generationConfig.tool_call_name_constraint_enabled &&
            !generationConfig.tool_call_parameter_name_constraint_enabled &&
            !generationConfig.tool_call_content_sampling_enabled &&
            Qwen4CudaOnlyDeviceMap(this->deviceMap) &&
            // Mixed placement is supported. Each graph entry independently
            // requires CUDA-resident experts or a usable GPU expert cache.
            // ResolveExecutionMode only selects ExecutionMode::Gpu when every
            // layer's main and MoE placement resolves to a GPU device.
            (executionMode == ExecutionMode::Gpu ||
             (Qwen4CudaOrNumaOnlyDeviceMap(this->moeDeviceMap) &&
              Qwen4CudaOrNumaOnlyDeviceMap(this->layeredMoeDeviceMap)));
    }

#ifdef USE_CUDA
    namespace {
        struct Qwen4CudaCopyBatch {
            std::vector<void *> destinations;
            std::vector<const void *> sources;
            std::vector<size_t> sizes;

            void Add(Data &destination, const Data &source) {
                destinations.push_back(destination.cudaData);
                sources.push_back(source.cudaData);
                sizes.push_back(source.GetBytes());
            }

            bool Copy(void *stream = nullptr) const {
                if (stream) return FastllmCudaBatchCopyFromDeviceToDeviceAsync(
                    destinations.data(), sources.data(), sizes.data(),
                    (int)destinations.size(), stream);
                return FastllmCudaBatchCopyFromDeviceToDeviceAsyncCurrentThread(
                    destinations.data(), sources.data(), sizes.data(),
                    (int)destinations.size());
            }
        };
    }
#endif

    struct Qwen4RuntimeTensorCopies {
#ifdef USE_CUDA
        std::map<int, Qwen4CudaCopyBatch> devices;
#endif
        bool AddLinear(Data &destination, const Data &source) {
#ifdef USE_CUDA
            if (destination.dataDevice != DataDevice::CUDA ||
                source.dataDevice != DataDevice::CUDA ||
                destination.cudaData == nullptr || source.cudaData == nullptr ||
                destination.dataType != source.dataType ||
                destination.dims != source.dims ||
                destination.GetBytes() != source.GetBytes() ||
                destination.dataDeviceIds != source.dataDeviceIds) return false;
            const int device = source.dataDeviceIds.empty()
                ? FastllmCudaGetDevice() : source.dataDeviceIds[0];
            devices[device].Add(destination, source);
            return true;
#else
            return false;
#endif
        }
        bool AddRange(Data &destination, size_t destinationOffset,
                      const Data &source, size_t sourceOffset, size_t bytes) {
#ifdef USE_CUDA
            if (source.dataDevice != CUDA || destination.dataDevice != CUDA ||
                !source.cudaData || !destination.cudaData || source.multiDeviceData ||
                destination.multiDeviceData || source.dataDeviceIds.size() != 1 ||
                destination.dataDeviceIds != source.dataDeviceIds ||
                sourceOffset > source.GetBytes() || bytes > source.GetBytes() - sourceOffset ||
                destinationOffset > destination.GetBytes() || bytes > destination.GetBytes() - destinationOffset)
                return false;
            auto &copy = devices[source.dataDeviceIds.front()];
            copy.destinations.push_back(static_cast<uint8_t *>(destination.cudaData) + destinationOffset);
            copy.sources.push_back(static_cast<const uint8_t *>(source.cudaData) + sourceOffset);
            copy.sizes.push_back(bytes);
            return true;
#else
            return false;
#endif
        }
        bool Add(Data &destination, const Data &source) {
#ifdef USE_CUDA
            // Checkpoint histories are plain, compact tensors. The first
            // copy and any layout/device change keep Data::CopyFrom's
            // allocation and metadata path; reuse batches only stable
            // storage, including logically resized QSA tails.
            if (source.dataDevice != DataDevice::CUDA ||
                destination.dataDevice != DataDevice::CUDA ||
                source.cudaData == nullptr || destination.cudaData == nullptr ||
                source.dataType != DataType::FLOAT32 ||
                destination.dataType != source.dataType ||
                source.dataDeviceIds.size() != 1 ||
                destination.dataDeviceIds != source.dataDeviceIds ||
                destination.dims != source.dims ||
                destination.strides != source.strides ||
                destination.expansionDims != source.expansionDims ||
                source.strides.size() != source.dims.size() ||
                source.name != destination.name ||
                source.isKVCache || destination.isKVCache ||
                source.isLinearAttention || destination.isLinearAttention ||
                source.tpLayout != TP_LAYOUT_NONE || destination.tpLayout != TP_LAYOUT_NONE ||
                source.multiDeviceData || destination.multiDeviceData) {
                return false;
            }
            uint64_t stride = 1;
            for (int i = (int)source.dims.size() - 1; i >= 0; --i) {
                if (source.strides[i] != stride) return false;
                stride *= source.dims[i];
            }
            if (source.GetBytes() != stride * sizeof(float) ||
                destination.GetBytes() != source.GetBytes()) return false;
            const int device = source.dataDeviceIds[0];
            // CopyFrom resolves the allocation's device independently of
            // tensor metadata. A device-copy kernel cannot use its peer
            // fallback, so preserve that path when metadata is stale.
            if (GetPointerDeviceId(source.cudaData) != device ||
                GetPointerDeviceId(destination.cudaData) != device) return false;
            devices[device].Add(destination, source);
            return true;
#else
            return false;
#endif
        }
        void Copy(bool synchronize = true) const {
#ifdef USE_CUDA
            for (const auto &device : devices) {
                Qwen4CudaDeviceGuard guard({device.first});
                AssertInFastLLM(device.second.Copy(),
                    "Qwen4-Exp failed to batch runtime checkpoint copies.");
            }
            if (synchronize) {
                for (const auto &device : devices) {
                    Qwen4CudaDeviceGuard guard({device.first});
                    FastllmCudaSyncCurrentThreadStream();
                }
            }
#endif
        }
    };

#ifdef USE_CUDA
    struct Qwen4TargetCommitPlan {
        struct Group {
            std::vector<FastllmCudaQwen4LinearCommitItem> items;
            std::vector<FastllmCudaQwen4LinearUpdate> updates;
            std::vector<int> layers;
        };
        std::map<int, Group> groups;
        bool ready = false;
        int submittedPrefix = 0;
        const void *checkpoint = nullptr;
        int rows = 0;

        bool Matches(const void *source, int prefix) const {
            return ready && checkpoint == source && prefix > 0 && prefix <= rows;
        }

        // Only a local, non-deferred update can run ahead of rollback.
        void SubmitLocalPrefix(const void *source, int prefix) {
            if (!Matches(source, prefix) || groups.size() != 1) return;
            const auto &entry = *groups.begin();
            if (entry.second.updates.empty() || entry.first != FastllmCudaGetDevice()) return;
            FastllmCudaQwen4LaunchLinearUpdates(entry.second.updates, prefix, nullptr, 0);
            submittedPrefix = prefix;
        }
    };

    struct Qwen4RuntimeTensorTransfer {
        struct Device {
            int id = FastllmCudaGetDevice();
            void *stream = FastllmCudaStreamCreate();
            void *ready = FastllmCudaEventCreate();
            void *verifyReady = FastllmCudaEventCreate();
            void *done = FastllmCudaEventCreate();
            bool pending = false;
            bool verifyReadyValid = false;
            bool linearUpdatesLaunched = false;
            std::vector<FastllmCudaQwen4LinearUpdate> linearUpdates;
            int committedInputs = 0;
            int linearUpdateMode = 0;

            void RecordLaunchedUpdates() {
                if (linearUpdatesLaunched) {
                    FastllmCudaEventRecord(done, stream);
                    linearUpdatesLaunched = false;
                    pending = true;
                }
            }
            void Synchronize() {
                if (!pending && !linearUpdatesLaunched) return;
                Qwen4CudaDeviceGuard guard({id});
                RecordLaunchedUpdates();
                FastllmCudaEventSynchronize(done);
                pending = false;
            }
            ~Device() {
                Qwen4CudaDeviceGuard guard({id});
                RecordLaunchedUpdates();
                FastllmCudaEventSynchronize(done);
                pending = false;
                FastllmCudaEventDestroy(ready);
                FastllmCudaEventDestroy(verifyReady);
                FastllmCudaEventDestroy(done);
                FastllmCudaStreamDestroy(stream);
            }
        };
        std::map<int, std::unique_ptr<Device>> devices;

        void Synchronize() {
            for (auto &item : devices) item.second->Synchronize();
        }
        void WaitOnCurrentStream() {
            for (auto &item : devices) {
                auto &d = *item.second;
                if (!d.pending && !d.linearUpdatesLaunched) continue;
                Qwen4CudaDeviceGuard guard({d.id});
                d.RecordLaunchedUpdates();
                FastllmCudaCurrentThreadStreamWaitEvent(d.done);
                d.pending = false;
            }
        }
        void MarkVerifyReady(int device) {
            Qwen4CudaDeviceGuard guard({device});
            auto &entry = devices[device];
            if (!entry) entry.reset(new Device());
            FastllmCudaEventRecordCurrentThread(entry->verifyReady);
            entry->verifyReadyValid = true;
        }
        void AddStreamWaitEvent(int device, void *event) {
            if (!event) return;
            Qwen4CudaDeviceGuard guard({device});
            auto &entry = devices[device];
            if (!entry) entry.reset(new Device());
            FastllmCudaStreamWaitEvent(entry->stream, event);
        }
        void QueueLinearUpdates(int device, std::vector<FastllmCudaQwen4LinearUpdate> updates, int inputs, int mode = 0) {
            Qwen4CudaDeviceGuard guard({device});
            auto &entry = devices[device];
            if (!entry) entry.reset(new Device());
            AssertInFastLLM(entry->linearUpdates.empty(), "Qwen4 unsubmitted recurrent updates.");
            if (entry->verifyReadyValid && !updates.empty()) {
                // Launch linear updates immediately waiting ONLY on verifyReady
                // (recorded before Draft) so they execute in parallel with Draft!
                FastllmCudaStreamWaitEvent(entry->stream, entry->verifyReady);
                entry->verifyReadyValid = false;
                FastllmCudaQwen4LaunchLinearUpdates(updates, inputs, entry->stream, mode);
                entry->linearUpdatesLaunched = true;
            } else {
                entry->linearUpdates = std::move(updates);
                entry->committedInputs = inputs;
                entry->linearUpdateMode = mode;
            }
        }
        void Submit(const Qwen4RuntimeTensorCopies &copies) {
            for (const auto &item : copies.devices) {
                Qwen4CudaDeviceGuard guard({item.first});
                auto &entry = devices[item.first];
                if (!entry) entry.reset(new Device());
                if (entry->verifyReadyValid && entry->linearUpdates.empty() && !entry->linearUpdatesLaunched) {
                    // Full-acceptance path: all checkpoint sources were already
                    // produced before verifyReady, so overlap copies behind Draft!
                    FastllmCudaStreamWaitEvent(entry->stream, entry->verifyReady);
                    entry->verifyReadyValid = false;
                    AssertInFastLLM(item.second.Copy(entry->stream),
                        "Qwen4-Exp failed to submit its target state transfer.");
                    FastllmCudaEventRecord(entry->done, entry->stream);
                    entry->pending = true;
                    continue;
                }
                // Rejection replay and PLE/QSA repair produce these sources on
                // this thread's stream. Drafting owns separate state and does
                // not consume this checkpoint, so it need not wait for copies.
                FastllmCudaEventRecordCurrentThread(entry->ready);
                FastllmCudaStreamWaitEvent(entry->stream, entry->ready);
                entry->verifyReadyValid = false;
                // Commit uses the old convolution checkpoint. Its replacement
                // copy follows on this stream; independent drafting proceeds
                // on the caller's stream until serving publication joins both.
                if (!entry->linearUpdates.empty()) {
                    FastllmCudaQwen4LaunchLinearUpdates(entry->linearUpdates, entry->committedInputs, entry->stream, entry->linearUpdateMode);
                    entry->linearUpdates.clear();
                    entry->linearUpdateMode = 0;
                }
                entry->linearUpdatesLaunched = false;
                AssertInFastLLM(item.second.Copy(entry->stream),
                    "Qwen4-Exp failed to submit its target state transfer.");
                FastllmCudaEventRecord(entry->done, entry->stream);
                entry->pending = true;
            }
            for (auto &item : devices) {
                auto &d = *item.second;
                if (d.linearUpdatesLaunched) {
                    Qwen4CudaDeviceGuard guard({d.id});
                    d.RecordLaunchedUpdates();
                }
            }
        }
    };
#endif

    namespace {
        void Qwen4CopyRuntimeTensor(
                const std::shared_ptr<Data> &source,
                std::shared_ptr<Data> &destination,
                Qwen4RuntimeTensorCopies *copies = nullptr) {
            if (source == nullptr || source->dims.empty()) {
                destination.reset();
                return;
            }
            const bool expandedSource =
                !source->expansionDims.empty() &&
                std::all_of(
                    source->expansionDims.begin(),
                    source->expansionDims.end(),
                    [](int dimension) { return dimension > 0; });
            const bool reusableExpansion =
                expandedSource && destination && destination->expansionBytes > 0 &&
                destination->dataType == source->dataType &&
                destination->dataDevice == source->dataDevice &&
                destination->dataDeviceIds == source->dataDeviceIds &&
                destination->expansionDims == source->expansionDims;
            if (reusableExpansion) {
                // Data::CopyFrom normally rebuilds whenever logical dims
                // differ. Resize first so an append/truncate cycle keeps the
                // existing cache allocation and its padded strides.
                destination->Resize(source->dims);
            } else if (expandedSource) {
                // Preserve capacity even when the source currently fills its
                // complete expansion. CopyFrom treats dims == expansionDims
                // as a compact tensor, which would force a new allocation on
                // the next truncate.
#ifdef USE_CUDA
                // Allocate on the source device even when a different pipeline stage is current.
                Qwen4CudaDeviceGuard deviceGuard(
                    source->dataDevice == DataDevice::CUDA
                        ? source->dataDeviceIds : std::vector<int>());
#endif
                destination = std::make_shared<Data>();
                destination->dataType = source->dataType;
                destination->UpdateUnitSize();
                destination->ToDevice(
                    source->dataDevice, source->dataDeviceIds, false);
                // Expansion on an empty tensor forces a direct allocation.
                // Keep the padded strides but let checkpoint copies reuse the pool.
                destination->Resize(source->expansionDims);
                destination->Allocate();
                destination->expansionDims = source->expansionDims;
                destination->Resize(source->dims);
            } else if (!destination) {
                destination = std::make_shared<Data>();
            }
            if (copies == nullptr || !copies->Add(*destination, *source)) {
                destination->CopyFrom(*source);
            }
        }

        void Qwen4CopyRuntimeTensorMap(
                const std::map<int, std::shared_ptr<Data>> &source,
                std::map<int, std::shared_ptr<Data>> &destination,
                Qwen4RuntimeTensorCopies *copies = nullptr) {
            for (auto item = destination.begin();
                 item != destination.end();) {
                auto sourceItem = source.find(item->first);
                if (sourceItem == source.end() ||
                    sourceItem->second == nullptr ||
                    sourceItem->second->dims.empty()) {
                    item = destination.erase(item);
                } else {
                    ++item;
                }
            }
            for (const auto &item : source) {
                Qwen4CopyRuntimeTensor(
                    item.second, destination[item.first], copies);
            }
        }

        uint64_t Qwen4SnapshotKVBytes(const Data &data, bool deferredTable = false) {
            if (data.dims.empty() || data.kvMemCache) return 0;
            if (Qwen4IsPagedKV(data)) {
                // The fixed KV pool owns the payload. A snapshot copies page IDs
                // and, for a standalone CUDA cache, owns its device page table.
                uint64_t entries = data.pageIndex.size();
                if (!deferredTable && data.dataDevice == CUDA)
                    entries += data.pagedKVCacheData->maxPages;
                return entries * sizeof(int);
            }
            uint64_t elements = 1;
            for (int dim : data.dims) {
                elements *= (uint64_t)dim;
            }
            return (elements * data.unitSize + data.unitSizeDiv - 1) /
                   data.unitSizeDiv;
        }

        bool Qwen4CopyCompactCacheTensor(
                const Data &source, Data &destination,
                bool allowEmpty = false, bool deferredTable = false) {
            if (source.dims.empty() || source.Count(0) == 0) {
                destination = Data();
                return allowEmpty;
            }
            // Tiered KV is checkpointed by KvMemPrefix, never as a dense tensor.
            if (source.kvMemCache) return false;
            if (Qwen4IsPagedKV(source)) {
                Qwen4SharePagedCache(source, destination, !deferredTable);
                return true;
            }
            if (source.multiDeviceData ||
                (source.dataDevice == DataDevice::CUDA &&
                 source.cudaData == nullptr) ||
                (source.dataDevice == DataDevice::CPU &&
                 source.cpuData == nullptr)) {
                return false;
            }
#ifdef USE_CUDA
            Qwen4CudaDeviceGuard deviceGuard(
                source.dataDevice == DataDevice::CUDA
                    ? source.dataDeviceIds : std::vector<int>());
#endif
            if (!source.isLinearAttention && source.dims.size() >= 2) {
                // Growing K/V caches may retain spare token capacity. Copy
                // only their logical rows into independently owned storage.
                fastllm::Split(
                    source, 1, 0, source.dims[1], destination);
            } else {
                destination.CopyFrom(source);
            }
            destination.dataDeviceIds = source.dataDeviceIds;
            destination.isKVCache = true;
            destination.isLinearAttention = source.isLinearAttention;
            destination.isLinearAttentionTransposed =
                source.isLinearAttentionTransposed;
            destination.isPagedKVCache = false;
            destination.pagedKVCacheData = nullptr;
            destination.pageIndex.clear();
            destination.lastPageLen = 0;
            destination.multiDeviceData = false;
            destination.multiDeviceDatas.clear();
            destination.ClearTensorParallelLayout();
            return (destination.dataDevice == DataDevice::CUDA &&
                    destination.cudaData != nullptr) ||
                   (destination.dataDevice == DataDevice::CPU &&
                    destination.cpuData != nullptr);
        }

        bool Qwen4CopyCompactQsaTensor(
                const Data &source, Data &destination) {
            if (source.dims.empty() || source.dims[0] <= 0 ||
                source.multiDeviceData ||
                (source.dataDevice == DataDevice::CUDA &&
                 source.cudaData == nullptr) ||
                (source.dataDevice == DataDevice::CPU &&
                 source.cpuData == nullptr)) {
                return false;
            }
            // Only the first axis grows. Copy the live rows on the source
            // device, independently of the current vision executor or TP rank.
            destination.dataType = source.dataType;
            destination.UpdateUnitSize();
            destination.dataDevice = source.dataDevice;
            destination.dataDeviceIds = source.dataDeviceIds;
            destination.Resize(source.dims);
#ifdef USE_CUDA
            if (source.dataDevice == CUDA) {
                Qwen4CudaDeviceGuard guard(source.dataDeviceIds);
                destination.Allocate();
                FastllmCudaCopyFromDeviceToDevice(destination.cudaData, source.cudaData, destination.GetBytes());
                return true;
            }
#endif
            if (source.dataDevice != CPU) return false;
            destination.Allocate();
            std::memcpy(destination.cpuData, source.cpuData, destination.GetBytes());
            return true;
        }

        bool Qwen4CopyCompactQsaTensorMap(
                const std::map<int, std::shared_ptr<Data>> &source,
                std::map<int, std::shared_ptr<Data>> &destination) {
            destination.clear();
            for (const auto &item : source) {
                if (item.second == nullptr || item.second->dims.empty() ||
                    item.second->Count(0) == 0) {
                    continue;
                }
                std::shared_ptr<Data> copied = std::make_shared<Data>();
                if (!Qwen4CopyCompactQsaTensor(
                        *item.second, *copied)) {
                    destination.clear();
                    return false;
                }
                destination[item.first] = std::move(copied);
            }
            return true;
        }

        uint64_t Qwen4RuntimeTensorMapBytes(
                const std::map<int, std::shared_ptr<Data>> &tensors) {
            uint64_t bytes = 0;
            for (const auto &item : tensors) {
                if (item.second != nullptr) {
                    bytes += item.second->GetBytes();
                }
            }
            return bytes;
        }

        uint64_t Qwen4FloatVectorMapBytes(
                const std::map<int, std::vector<float>> &values) {
            uint64_t bytes = 0;
            for (const auto &item : values) {
                bytes += (uint64_t)item.second.size() * sizeof(float);
            }
            return bytes;
        }

    }

#ifdef USE_CUDA
    // Keep headroom across nearby agent turns without reserving the whole
    // logical context for a short request. One quantum is 4 MiB of QSA index.
    int Qwen4ExpModel::KvMemPrefixCapacity(int tokens) const {
        constexpr int quantum = Qwen4KvMem::deviceIndexTokens;
        // A single request already owns full-size backing. Exclusive lanes
        // allocate on admission, so even the first short turn needs room to
        // append. Shared pools must not round beyond the admitted reservation.
        if (tokens <= 0 || (maxBatch == 1 && tokens <= quantum) || !PrefixCacheEnabled() ||
            (maxBatch != 1 && (!servingCache || servingCache->kvPrefixOwners.empty()))) return tokens;
        return std::min(kvMemConfig.maxTokens, Qwen4RoundUpCacheCapacity(tokens, quantum));
    }

    int Qwen4ExpModel::KvMemIndexBlocks(int tokens) const {
        return (KvMemPrefixCapacity(tokens) + KvMemLookahead() + indexerCompressRatio - 1) / indexerCompressRatio;
    }

    // Each lane rounds its own page tail and carries its own lookup tables.
    // Use the same upper bound at admission and when reserving QSA indices.
    struct Qwen4KvPoolBudget {
        int64_t hotTokens, mapBytes;
        Qwen4KvPoolBudget(int64_t tokens, int64_t slots, int lookahead, int residentTokens) {
            constexpr int page = Qwen4KvMem::pageTokens;
            const int64_t logical = (tokens + slots * (lookahead + page - 1)) / page;
            const int64_t hot = std::min(logical, slots * residentTokens / page);
            hotTokens = hot * page;
            mapBytes = (3 * logical + 2 * hot + 4 * slots) * sizeof(int) + 2 * slots * sizeof(uint64_t);
        }
    };

    void Qwen4ExpModel::ReserveKvMemIndices() {
        const auto &tp = threadTpState;
        if (tp) {
            tp->replicatedIndexTokens = 0;
            tp->indexOwners.clear();
            tp->indexArenas.clear();
        }
        const int world = tp ? int(tp->ranks.size()) : 1;
        if (!world || indexerHeadDim <= 0 || indexerCompressRatio <= 0) return;
        const auto local = [&](int r) -> Qwen4ExpModel & { return tp ? *tp->ranks[r] : *this; };
        if (maxBatch > 1) {
            // Slots allocate their own storage on admission. Decide ownership once
            // for the shared token pool, never from rank-local free space at replay.
            if (tp && (tp->attentionDp2 || tp->hybrid.hostMoe)) return;
            const int64_t pool = KvMemPoolTokens(kvMemConfig);
            const int64_t slots = maxBatch;
            const int lookahead = KvMemLookahead();
            const Qwen4KvPoolBudget budget(pool, slots, lookahead, kvMemConfig.residentTokens);
            const int64_t blocks = (pool + slots * (lookahead + indexerCompressRatio - 1)) /
                                   indexerCompressRatio;
            // Each per-request index is aligned independently by CudaWorkspace.
            constexpr int64_t alignment = 256;
            const int64_t index = (blocks * indexerHeadDim * int64_t(sizeof(float)) +
                                   slots * (alignment - 1)) / alignment * alignment;
            int layers = 0;
            for (int layer = 0; layer < block_cnt; ++layer) layers += !IsLinearAttentionLayer(layer);
            std::vector<int64_t> arenaBytes(world);
            bool share = false;
            bool nativeMtp = false;
            for (int r = 0; r < world; ++r) {
                auto &rank = local(r);
                if (!rank.servingCache || (tp && rank.threadTpRank != r) || rank.executionMode != ExecutionMode::Gpu ||
                    rank.deviceMap.size() != 1 || !rank.prefillReservation) return;
                const int device = rank.prefillReservation->Device();
                Qwen4CudaDeviceGuard guard({device});
                const int draft = rank.servingCache->pageMetadata.size() > size_t(block_cnt) || (!tp && lookahead);
                const int64_t kv = 2 * GetDataBytes(kvCacheDataType, budget.hotTokens,
                                                    rank.num_key_value_heads * head_dim);
                int64_t spare = Qwen4KvAvailableBytes(device) - (layers + draft) * (kv + budget.mapBytes);
                if (tp && !rank.servingCache->nativeMtpVerifiers.empty()) {
                    // Rollback and verification buffers are allocated lazily,
                    // after the index arena has been carved out of free memory.
                    nativeMtp = true;
                    for (const auto &layer : rank.servingCache->layers) {
                        if (layer.first && layer.second && layer.first->isLinearAttention)
                            spare -= int64_t(layer.first->GetBytes() + layer.second->GetBytes());
                    }
                    const int64_t rows = slots * (lookahead + 1LL);
                    // Both deferred GDN update slots may still be in flight.
                    spare -= 2 * rows * (block_cnt - layers) * rank.num_v_heads *
                             (rank.head_k_dim + rank.head_v_dim + 1) * int64_t(sizeof(float));
                    // Interleaved prefill can run while all verifier slots are
                    // live. Charge one tiled QSA workspace per rank, not per lane.
                    const int64_t chunk = std::max(0, rank.GetChunkedPrefillSize());
                    spare -= qwen4::QsaPrefillWorkspaceBound(chunk + 1, kvMemConfig.maxTokens,
                                                             indexerBudget, indexerCompressRatio, true);
                    spare -= ThreadTpState::MtpLogitBytes(tp->vocabSize, world, r, slots, lookahead);
                }
                share |= (layers + draft) * index > spare;
                const int owned = (layers + world - 1 - r) / world + draft;
                arenaBytes[r] = std::clamp(spare / alignment * alignment, int64_t(0), owned * index);
            }
            if (!tp) {
                // Early graph captures must not displace later lanes' indices.
                // Keep hot pages and runtime headroom outside the arena.
                if (arenaBytes.front() >= index) {
                    try {
                        const int device = prefillReservation->Device();
                        servingCache->kvIndexArena = std::make_shared<CudaWorkspace>(
                            device, arenaBytes.front(), arenaBytes.front());
                        // In a full pool, short and long turns must release interchangeable
                        // slots. Otherwise an idle prefix can split the last free index
                        // across two ranges and force a layer back to mapped memory.
                        if (!share && pool == slots * kvMemConfig.maxTokens)
                            servingCache->kvIndexSlotBlocks = KvMemIndexBlocks(kvMemConfig.maxTokens);
                    } catch (const CudaWorkspaceExhausted &) {
                        // The normal per-layer fallback is still available.
                    }
                }
                return;
            }
            if (!share) return;
            tp->replicatedIndexTokens = Qwen4KvMem::deviceIndexTokens;
            tp->indexOwners.assign(block_cnt, -1);
            int ordinal = 0;
            for (int layer = 0; layer < block_cnt; ++layer)
                if (!IsLinearAttentionLayer(layer)) tp->indexOwners[layer] = ordinal++ % world;
            // Reserve the sharded indices before earlier lanes capture their
            // decode graphs. Charge one shared pool, not maxTokens per lane.
            // Leave space for resident KV and page maps even for late arrivals.
            // MTP uses the same arena for short replicated and long sharded
            // indices. Reserve only the common working set up front. Each rank
            // can still grow individual indices from its remaining free space.
            const int64_t limit = nativeMtp ? *std::min_element(arenaBytes.begin(), arenaBytes.end()) : INT64_MAX;
            const int64_t shortIndex = int64_t(KvMemIndexBlocks(tp->replicatedIndexTokens)) *
                                       indexerHeadDim * int64_t(sizeof(float));
            const int64_t minimum = nativeMtp ? std::min(index, shortIndex) : index;
            tp->indexArenas.resize(world);
            for (int r = 0; r < world; ++r) {
                const auto bytes = std::min(arenaBytes[r], limit);
                if (bytes < minimum) continue;
                const int device = local(r).prefillReservation->Device();
                try {
                    tp->indexArenas[r] = std::make_shared<CudaWorkspace>(device, bytes, bytes);
                } catch (const CudaWorkspaceExhausted &) {
                    // Optional. Individual indices can still use the ordinary fallback.
                }
            }
            return;
        }
        const auto &first = local(0).servingCache;
        if (!first || first->kvMemStorage.empty()) return;
        const int ratio = indexerCompressRatio;
        const int blocks = KvMemIndexBlocks(kvMemConfig.maxTokens);
        const int64_t blockBytes = int64_t(indexerHeadDim) * sizeof(float);
        const int64_t layerBytes = blocks * blockBytes;
        const int64_t layers = first->kvMemStorage.size();
        bool share = world > 1 && !tp->attentionDp2 && !tp->hybrid.hostMoe;
        int64_t budget = INT64_MAX;
        for (int r = 0; r < world; ++r) {
            auto &rank = local(r);
            if (!rank.servingCache || rank.deviceMap.size() != 1 || !rank.prefillReservation ||
                rank.servingCache->kvMemStorage.size() != size_t(layers)) return;
            const int device = rank.prefillReservation->Device();
            Qwen4CudaDeviceGuard guard({device});
            budget = std::min(budget, Qwen4KvAvailableBytes(device));
            share = share && rank.threadTpRank == r && rank.executionMode == ExecutionMode::Gpu;
        }
        // Keep stable addresses when the whole group fits. Under pressure
        // grow at request boundaries with the draft first.
        if (layerBytes * layers <= budget) {
            for (int r = 0; r < world; ++r) {
                auto &rank = local(r);
                auto &cache = *rank.servingCache;
                const int device = rank.prefillReservation->Device();
                for (auto it = cache.kvMemStorage.rbegin(); it != cache.kvMemStorage.rend(); ++it) {
                    auto index = Qwen4KvMem::TryCreateDeviceIndex(device, blocks, indexerHeadDim);
                    if (!index) break;
                    cache.kvMemIndices.emplace(it->first, std::move(index));
                }
            }
            return;
        }
        if (!share) return;
        // Account for the full-size draft before estimating the common limit
        // for replicated target indices. Never branch on rank-local free space
        // during capture or replay. Keep the ordinary path for short requests.
        const int draft = first->kvMemStorage.count(block_cnt) != 0;
        if (layers <= draft) return;
        const int64_t available = std::max<int64_t>(0, budget - draft * layerBytes);
        constexpr int quantum = Qwen4KvMem::deviceIndexTokens;
        int64_t replicated = available / ((layers - draft) * blockBytes) * ratio - KvMemLookahead();
        // Match KvMemPrefixCapacity once here, so every rank uses the same cutoff during replay.
        if (PrefixCacheEnabled()) replicated = replicated / quantum * quantum;
        tp->replicatedIndexTokens = int(std::max<int64_t>(quantum, replicated));
        tp->indexOwners.assign(block_cnt, -1);
        int ordinal = 0;
        for (const auto &entry : first->kvMemStorage) {
            if (entry.first != block_cnt) tp->indexOwners[entry.first] = ordinal++ % world;
        }
    }

    int Qwen4ExpModel::KvMemIndexOwner(int layer, int tokens) const {
        if (!threadTpOwner || threadTpRank < 0 || tokens <= threadTpOwner->replicatedIndexTokens ||
            size_t(layer) >= threadTpOwner->indexOwners.size()) return -1;
        return threadTpOwner->indexOwners[layer];
    }

    std::shared_ptr<Data> Qwen4ExpModel::AllocateKvMemIndex(
            int layer, int device, int tokens, const std::shared_ptr<Data> &previous) {
        const int blocks = KvMemIndexBlocks(tokens);
        const int capacity = previous ? Qwen4AxisCapacity(*previous, 0) : 0;
        const int owner = KvMemIndexOwner(layer, tokens);
        const bool local = owner < 0 || owner == threadTpRank;
        if (capacity >= blocks && (!previous->cudaDataBorrowed || !local)) return previous;
        // Do not replace valid mapped storage with another mapped allocation.
        // At a turn boundary it can be promoted if the previous graph released space.
        std::shared_ptr<Data> next;
        if (local) {
            auto arena = servingCache ? servingCache->kvIndexArena : nullptr;
            if (threadTpOwner && size_t(threadTpRank) < threadTpOwner->indexArenas.size() &&
                (owner >= 0 || layer == block_cnt || (servingCache && !servingCache->nativeMtpVerifiers.empty())))
                arena = threadTpOwner->indexArenas[threadTpRank];
            const int slot = servingCache && !threadTpOwner ? servingCache->kvIndexSlotBlocks : 0;
            next = Qwen4KvMem::TryCreateDeviceIndex(device, blocks, indexerHeadDim, prefillReservation, arena, slot);
        }
        if (!next && capacity >= blocks) return previous;
        if (!next) next = Qwen4KvMem::CreateIndex(device, blocks, indexerHeadDim);
        if (previous && previous->dims[0]) {
            Qwen4KvMem::StageIndex(*previous, next->cudaData);
            FastllmCudaSyncCurrentThreadStream();
            next->Resize(previous->dims);
        }
        return next;
    }

    // Dense cache copies cannot describe KVMem: cudaData contains only the
    // resident slots. An exclusive serving lane can rewind its original backing.
    // Requests sharing a smaller token pool fork from a budgeted host copy.
    struct Qwen4ExpModel::KvMemPrefix {
        struct Layer {
            int id, device, heads;
            std::shared_ptr<Qwen4KvMem> backing;
            std::shared_ptr<Data> index;
            std::shared_ptr<QsaHostMirrorTransfer> mirror;
            std::vector<uint8_t> planes;
            std::vector<float> blocks, raw, positions;
        };
        std::vector<Layer> layers;
        uint64_t bytes = 0;
        int lane = -1;

        bool Save(Qwen4ExpModel &model, const std::vector<std::pair<Data, Data>> &kv,
                  const RequestState &state, int length, uint64_t limit) {
            const int width = model.indexerHeadDim, ratio = model.indexerCompressRatio;
            if (model.servingCache && !model.servingCache->kvPrefixOwners.empty()) {
                std::lock_guard<std::mutex> guard(model.prefixCacheMutex);
                const auto &owners = model.servingCache->kvPrefixOwners;
                auto it = std::find(owners.begin(), owners.end(), &kv.front().first);
                if (it != owners.end()) lane = int(it - owners.begin());
            }
            const bool inplace = model.maxBatch == 1 || lane >= 0;
            auto add = [&](int id, const Data &key, const Data &value, const RequestState &s, int rows) {
                auto storage = std::dynamic_pointer_cast<Qwen4KvMem>(key.kvMemCache);
                if (!storage || value.kvMemCache != storage || key.dataDeviceIds.size() != 1 ||
                    key.dataType != model.kvCacheDataType || storage->dim != model.head_dim ||
                    key.dims.size() != 3 || key.dims[1] != rows || key.dims != value.dims) return false;
                const int count = rows / ratio, complete = count * ratio;
                auto idx = s.indexerBlockKeyTensors.find(id);
                Layer &layer = layers.emplace_back();
                layer.id = id;
                layer.heads = storage->heads;
                layer.device = key.dataDeviceIds.front();
                layer.backing = std::move(storage);
                if (idx != s.indexerBlockKeyTensors.end()) layer.index = idx->second;
                if (!model.UsesDirectKvMemIndex(s)) {
                    auto mirror = s.indexerHostMirrorTransfers.find(id);
                    if (mirror != s.indexerHostMirrorTransfers.end()) layer.mirror = mirror->second;
                    if (count && (!layer.mirror || !layer.mirror->Covers(complete, width))) return false;
                }
                if (count && (!layer.index || !layer.index->cudaData || layer.index->dataType != FLOAT32 ||
                              layer.index->dims != std::vector<int>{count, width})) return false;
                if (model.maxBatch == 1) return true;
                bytes += size_t(count) * width * sizeof(float);
                if (layer.mirror)
                    bytes += size_t(complete) * (width + 1) * sizeof(float);
                if (!inplace)
                    bytes += 2 * size_t(rows) * GetDataBytes(key.dataType, layer.heads, model.head_dim);
                return bytes <= limit;
            };
            for (int i = 0; i < model.block_cnt; ++i)
                if (!model.IsLinearAttentionLayer(i) && !add(i, kv[i].first, kv[i].second, state, length))
                    return false;
            if (state.mtpState && !state.mtpState->key.dims.empty() && length > 1 &&
                !add(model.block_cnt, state.mtpState->key, state.mtpState->value,
                     state.mtpState->attentionState, length - 1)) return false;
            // A single slot owns the index across turns. Do not introduce
            // an index round trip on this already zero-copy path.
            if (model.maxBatch == 1) {
                for (auto &layer : layers) layer.backing->prefixIndex = std::move(layer.index);
                return true;
            }

            // Validate the complete checkpoint against the per-rank limit
            // before allocating any host copies. Never copy a resident slot.
            for (auto &layer : layers) {
                const int rows = length - (layer.id == model.block_cnt);
                Qwen4CudaDeviceGuard guard({layer.device});
                FastllmCudaSyncCurrentThreadStream();
                const size_t plane = size_t(rows) * GetDataBytes(model.kvCacheDataType, layer.heads, model.head_dim);
                if (!inplace) {
                    layer.planes.resize(2 * plane);
                    std::memcpy(layer.planes.data(), layer.backing->hostKey, plane);
                    std::memcpy(layer.planes.data() + plane, layer.backing->hostValue, plane);
                }
                if (rows >= ratio) {
                    layer.blocks.resize(size_t(rows / ratio) * width);
                    const size_t size = layer.blocks.size() * sizeof(float);
                    if (auto *host = Qwen4KvMem::HostIndex(*layer.index))
                        std::memcpy(layer.blocks.data(), host, size);
                    else
                        FastllmCudaCopyFromDeviceToHost(layer.blocks.data(), layer.index->cudaData, size);
                    if (layer.mirror) layer.mirror->Materialize(layer.raw, layer.positions, (rows / ratio) * ratio);
                }
                // Keep only the host KV planes across batched turns. A snapshot
                // owns its compressed index independently of the live CUDA arena.
                if (!inplace) layer.backing.reset();
                layer.mirror.reset();
                layer.index.reset();
            }
            return true;
        }

        bool Restore(Qwen4ExpModel &model, std::vector<std::pair<Data, Data>> &kv,
                     RequestState &state, int length, int reservation,
                     bool copyBacking = false) const {
            if (!model.kvMemConfig.enabled || reservation < length) return false;
            const int width = model.indexerHeadDim, ratio = model.indexerCompressRatio;
            state.kvMemTokens = reservation;
            if (state.mtpState) state.mtpState->attentionState.kvMemTokens = reservation;
            Qwen4KvHostBatch hostBatch(int(layers.size()));
            // Save appends the draft last. Restore it first when memory is tight.
            for (auto it = layers.rbegin(); it != layers.rend(); ++it) {
                const auto &layer = *it;
                const bool draft = layer.id == model.block_cnt;
                if (draft && !state.mtpState) return false;
                auto &s = draft ? state.mtpState->attentionState : state;
                auto &key = draft ? state.mtpState->key : kv[layer.id].first;
                auto &value = draft ? state.mtpState->value : kv[layer.id].second;
                const int rows = length - draft, count = rows / ratio;
                Qwen4CudaDeviceGuard guard({layer.device});
                auto &index = s.indexerBlockKeyTensors[layer.id];
                if (model.maxBatch == 1 && layer.backing) {
                    auto &current = layer.backing->prefixIndex;
                    if (count && !model.UsesDirectKvMemIndex(s) &&
                        (!layer.mirror || !layer.mirror->Covers(count * ratio, width))) return false;
                    if (layer.backing->capacity < reservation + model.KvMemLookahead() ||
                        (count && (!current || current->dims.size() != 2 || current->dims[0] < count))) return false;
                    layer.backing->Attach(key, value, layer.backing);
                    if (current) current->Resize({count, width});
                    if (reservation > Qwen4KvMem::deviceIndexTokens)
                        current = model.AllocateKvMemIndex(layer.id, layer.device, reservation, current);
                    index = current;
                    if (layer.mirror) {
                        s.indexerHostMirrorTransfers[layer.id] = layer.mirror;
                        layer.mirror->Rollback(count * ratio);
                    }
                } else {
                    // All multi-request snapshots own immutable QSA blocks. A fork
                    // copies the valid rows. Growth also migrates earlier checkpoints
                    // in this lane, one layer at a time, after retiring the suffix.
                    const size_t plane = size_t(rows) * GetDataBytes(
                        model.kvCacheDataType, layer.heads, model.head_dim);
                    const auto old = layer.backing;
                    if (layer.blocks.size() != size_t(count) * width ||
                        (old && (lane < 0 || old->capacity < rows || !old->hostKey || !old->hostValue)) ||
                        (!old && layer.planes.size() != 2 * plane)) return false;
                    if (old && !copyBacking && old->capacity >= reservation + model.KvMemLookahead()) {
                        if (!old->RehydrateDevice(rows)) return false;
                        old->Attach(key, value, old);
                    } else {
                        const bool grow = old && !copyBacking;
                        if (grow) old->ParkDevice();
                        KvMemConfig config = model.kvMemConfig;
                        config.maxTokens = model.KvMemPrefixCapacity(reservation) + model.KvMemLookahead();
                        auto storage = std::make_shared<Qwen4KvMem>(config, model.kvCacheDataType,
                            layer.heads, model.head_dim, layer.device,
                            !grow && model.deviceMap.size() == 1 ? &hostBatch : nullptr);
                        std::memcpy(storage->hostKey, old ? old->hostKey : layer.planes.data(), plane);
                        std::memcpy(storage->hostValue, old ? old->hostValue : layer.planes.data() + plane, plane);
                        if (!storage->StagePrefix(storage->deviceKey, storage->deviceValue,
                                                  std::min(rows, storage->resident))) return false;
                        storage->Attach(key, value, storage);
                        if (grow) {
                            std::lock_guard<std::mutex> lock(model.prefixCacheMutex);
                            for (const auto &item : model.prefixSnapshots) {
                                if (!item->tiered || item->tiered->lane != lane) continue;
                                for (auto &peer : item->tiered->layers)
                                    if (peer.backing == old) peer.backing = storage;
                            }
                        }
                    }
                    index = model.AllocateKvMemIndex(layer.id, layer.device, reservation);
                    index->Resize({count, width});
                    if (count) {
                        const size_t size = layer.blocks.size() * sizeof(float);
                        if (auto *host = Qwen4KvMem::HostIndex(*index))
                            std::memcpy(host, layer.blocks.data(), size);
                        else
                            FastllmCudaCopyFromHostToDevice(index->cudaData, const_cast<float *>(layer.blocks.data()), size);
                        if (!model.UsesDirectKvMemIndex(s))
                            model.GetQsaHostMirror(s, layer.id)->Prepare(layer.raw, layer.positions, count * ratio, width);
                    }
                    FastllmCudaSyncCurrentThreadStream();
                }
                Qwen4ResizeKVCache(key, rows);
                Qwen4ResizeKVCache(value, rows);
            }
            return true;
        }
    };
#endif

    // Admission can look up a checkpoint before taking a recurrent slot. Claim
    // its KV lane first, so a simultaneous fork never rewinds a live backing.
    bool Qwen4ExpModel::ClaimKvMemPrefixLane(const Data *key, const std::shared_ptr<PrefixSnapshot> &snapshot) {
#ifdef USE_CUDA
        if (!servingCache || servingCache->kvPrefixOwners.empty()) return true;
        std::lock_guard<std::mutex> guard(prefixCacheMutex);
        auto &owners = servingCache->kvPrefixOwners;
        auto owned = std::find(owners.begin(), owners.end(), key);
        int lane = -1;
        if (snapshot) {
            if (!snapshot->tiered || snapshot->tiered->lane < 0) return false;
            lane = snapshot->tiered->lane;
            if (size_t(lane) >= owners.size() || owners[lane] || owned != owners.end() ||
                std::find(prefixSnapshots.begin(), prefixSnapshots.end(), snapshot) == prefixSnapshots.end())
                return false;
        } else {
            if (owned != owners.end()) return true;
            // Prefer an empty lane, then the least recently used idle lane.
            std::vector<long long> last(owners.size(), 0);
            for (const auto &s : prefixSnapshots)
                if (s->tiered && size_t(s->tiered->lane) < last.size())
                    last[s->tiered->lane] = std::max(last[s->tiered->lane], s->timestamp);
            for (int i = 0; i < int(owners.size()); ++i)
                if (!owners[i] && (lane < 0 || last[i] < last[lane])) lane = i;
            if (lane < 0) return false;
        }
        owners[lane] = key;
        prefixSnapshots.erase(std::remove_if(prefixSnapshots.begin(), prefixSnapshots.end(),
            [&](const auto &s) {
                return s->tiered && s->tiered->lane == lane && (!snapshot || s->cachedLen > snapshot->cachedLen);
            }), prefixSnapshots.end());
#endif
        return true;
    }

    void Qwen4ExpModel::ReleaseKvMemPrefixLane(const Data *key, bool discard) {
#ifdef USE_CUDA
        if (!servingCache || servingCache->kvPrefixOwners.empty()) return;
        std::lock_guard<std::mutex> guard(prefixCacheMutex);
        auto &owners = servingCache->kvPrefixOwners;
        auto it = std::find(owners.begin(), owners.end(), key);
        if (it == owners.end()) return;
        *it = nullptr;
        const int lane = int(it - owners.begin());
        if (discard) {
            prefixSnapshots.erase(std::remove_if(prefixSnapshots.begin(), prefixSnapshots.end(),
                [lane](const auto &s) { return s->tiered && s->tiered->lane == lane; }), prefixSnapshots.end());
        }
#else
        (void)key; (void)discard;
#endif
    }

    void Qwen4ExpModel::ParkIdlePrefixBackings() {
#ifdef USE_CUDA
        if (!servingCache || servingCache->kvPrefixOwners.empty()) return;
        std::lock_guard<std::mutex> guard(prefixCacheMutex);
        auto &owners = servingCache->kvPrefixOwners;
        struct Candidate { std::shared_ptr<Qwen4KvMem> storage; int refs = 0; };
        std::map<Qwen4KvMem *, Candidate> candidates;
        for (const auto &snapshot : prefixSnapshots) {
            if (!snapshot || !snapshot->tiered) continue;
            const int lane = snapshot->tiered->lane;
            if (lane < 0 || size_t(lane) >= owners.size() || owners[lane] != nullptr) continue;
            for (const auto &layer : snapshot->tiered->layers) {
                if (!layer.backing) continue;
                auto &entry = candidates[layer.backing.get()];
                if (!entry.storage) entry.storage = layer.backing;
                ++entry.refs;
            }
        }
        std::set<int> devices;
        std::vector<Qwen4KvMem *> parkable;
        for (const auto &item : candidates) {
            const auto &holding = item.second.storage;
            if (!holding || !holding->HasDeviceStorage() ||
                holding.use_count() != item.second.refs + 1) continue;
            devices.insert(holding->Device());
            parkable.push_back(holding.get());
        }
        if (parkable.empty()) return;
        for (int device : devices) {
            Qwen4CudaDeviceGuard guard({device});
            ForceDeviceSync();
        }
        for (Qwen4KvMem *storage : parkable) storage->ParkDevice(false);
#endif
    }

    int Qwen4ExpModel::PrefixSnapshotLaneMode(const PrefixSnapshot &snapshot) const {
#ifdef USE_CUDA
        if (!snapshot.tiered) return 0;
        bool any = false, allBacking = true, allCopy = true;
        for (const auto &layer : snapshot.tiered->layers) {
            any = true;
            allBacking = allBacking && layer.backing != nullptr;
            allCopy = allCopy && layer.backing == nullptr && !layer.planes.empty();
        }
        if (!any) return -1;
        if (allBacking)
            return snapshot.tiered->lane >= 0 ? 2 + snapshot.tiered->lane : 1;
        return allCopy ? 0 : -1;
#else
        (void)snapshot;
        return 0;
#endif
    }

    bool Qwen4ExpModel::CanAdmitThreadTpPrefixLane(const Data *key) {
#ifdef USE_CUDA
        if (!threadTpState) return true;
        ThreadTpState &tp = *threadTpState;
        if (tp.ranks.empty() || !key) return true;
        std::vector<std::unique_lock<std::mutex>> locks;
        locks.reserve(tp.ranks.size());
        for (auto &rank : tp.ranks)
            locks.emplace_back(rank->prefixCacheMutex);
        auto &firstOwners = tp.ranks.front()->servingCache->kvPrefixOwners;
        if (firstOwners.empty()) return true;
        if (std::find(firstOwners.begin(), firstOwners.end(), key) != firstOwners.end())
            return true; // already restored/claimed by this request
        for (size_t lane = 0; lane < firstOwners.size(); ++lane) {
            bool free = true;
            for (auto &rank : tp.ranks) {
                if (!rank->servingCache ||
                    rank->servingCache->kvPrefixOwners.size() != firstOwners.size() ||
                    rank->servingCache->kvPrefixOwners[lane] != nullptr) {
                    free = false;
                    break;
                }
            }
            if (free) return true;
        }
        return false;
#else
        (void)key;
        return true;
#endif
    }

    // Claim the same free lane on every rank. Prefer an empty lane, then
    // the one with the oldest last access on any rank.
    bool Qwen4ExpModel::ClaimThreadTpColdPrefixLanes(const std::vector<const Data *> &keys) {
#ifdef USE_CUDA
        auto &ranks = threadTpState->ranks;
        if (ranks.empty() || keys.size() != ranks.size()) return false;
        std::vector<std::unique_lock<std::mutex>> locks;
        for (auto &rank : ranks) locks.emplace_back(rank->prefixCacheMutex);
        const size_t lanes = ranks.front()->servingCache->kvPrefixOwners.size();
        std::vector<long long> last(lanes, 0);
        for (size_t r = 0; r < ranks.size(); ++r) {
            auto &rank = *ranks[r];
            if (!keys[r] || !rank.servingCache) return false;
            const auto &owners = rank.servingCache->kvPrefixOwners;
            if (owners.size() != lanes || std::find(owners.begin(), owners.end(), keys[r]) != owners.end())
                return false;
            for (size_t i = 0; i < lanes; ++i)
                if (owners[i]) last[i] = std::numeric_limits<long long>::max();
            for (const auto &s : rank.prefixSnapshots) {
                if (s->tiered && size_t(s->tiered->lane) < lanes)
                    last[s->tiered->lane] = std::max(last[s->tiered->lane], s->timestamp);
            }
        }
        auto best = std::min_element(last.begin(), last.end());
        if (best == last.end() || *best == std::numeric_limits<long long>::max()) return false;
        const int lane = int(best - last.begin());
        for (size_t r = 0; r < ranks.size(); ++r) {
            ranks[r]->servingCache->kvPrefixOwners[lane] = keys[r];
            auto &records = ranks[r]->prefixSnapshots;
            records.erase(std::remove_if(records.begin(), records.end(), [lane](const auto &s) {
                return s->tiered && s->tiered->lane == lane;
            }), records.end());
        }
        return true;
#else
        (void)keys;
        return false;
#endif
    }

    bool Qwen4ExpModel::ClaimThreadTpPrefixLanes(
            const std::vector<const Data *> &keys,
            const std::shared_ptr<PrefixSnapshot> &snapshot, int lane, bool &copy) {
#ifdef USE_CUDA
        if (!threadTpState || !snapshot || lane < 0) return false;
        ThreadTpState &tp = *threadTpState;
        if (tp.ranks.empty() || keys.size() != tp.ranks.size() ||
            snapshot->ranks.size() != tp.ranks.size()) return false;
        std::vector<std::unique_lock<std::mutex>> locks;
        locks.reserve(tp.ranks.size());
        for (auto &rank : tp.ranks)
            locks.emplace_back(rank->prefixCacheMutex);
        // Validate every rank before changing any owner or erasing a record.
        for (size_t r = 0; r < tp.ranks.size(); ++r) {
            auto &model = *tp.ranks[r];
            auto &shard = snapshot->ranks[r];
            if (!shard || !shard->tiered || shard->tiered->lane != lane ||
                !model.servingCache ||
                size_t(lane) >= model.servingCache->kvPrefixOwners.size() ||
                !keys[r]) return false;
            auto &owners = model.servingCache->kvPrefixOwners;
            if (std::find(owners.begin(), owners.end(), keys[r]) != owners.end()) return false;
            if (owners[lane]) copy = true;
            if (std::find(model.prefixSnapshots.begin(), model.prefixSnapshots.end(), shard) ==
                model.prefixSnapshots.end()) return false;
        }
        // An erased checkpoint may already have been overwritten. Copy only
        // when the checkpoint is still published and its lane is in use.
        if (copy) return true;
        for (size_t r = 0; r < tp.ranks.size(); ++r) {
            auto &model = *tp.ranks[r];
            auto &owners = model.servingCache->kvPrefixOwners;
            owners[lane] = keys[r];
            auto &records = model.prefixSnapshots;
            records.erase(std::remove_if(records.begin(), records.end(),
                [&](const auto &s) {
                    return s && s->tiered && s->tiered->lane == lane &&
                           s->cachedLen > snapshot->cachedLen;
                }), records.end());
        }
        return true;
#else
        (void)keys; (void)snapshot; (void)lane; (void)copy;
        return false;
#endif
    }

    // Each rank owns its backing. On rewind, discard just the checkpoints
    // whose rows the next append can overwrite. Private copies stay valid.
    void Qwen4ExpModel::RetireKvMemSuffix(int length) {
        if (!kvMemConfig.enabled || maxBatch != 1) return;
        std::lock_guard<std::mutex> guard(prefixCacheMutex);
        prefixSnapshots.erase(std::remove_if(prefixSnapshots.begin(), prefixSnapshots.end(),
            [length](const auto &s) { return s->tiered && s->cachedLen > length; }), prefixSnapshots.end());
#ifdef USE_CUDA
        // Drop every old layer before allocating the first new one. Waiting
        // until Reset() temporarily pins both indices across a cold turn.
        if (!length && servingCache)
            for (auto &kv : servingCache->kvMemStorage) kv.second->prefixIndex.reset();
#endif
    }

    bool Qwen4ExpModel::CanCloneMtpPrefixState(
            const MtpRuntimeState &source, int cachedLen) const {
        if (threadTpRank > 0 && threadTpOwner && threadTpOwner->hasDFlash)
            return true; // Only rank zero owns draft weights and KV.
        if (source.dflashSession) {
            const auto &draft = source.dflashSession->proposal;
            return cachedLen > 0 && draft.committedTokens == cachedLen && !draft.draftKeyValues.empty() &&
                std::all_of(draft.draftKeyValues.begin(), draft.draftKeyValues.end(), [&](const auto &kv) {
                    return kv.first.dims.size() == 3 && kv.first.dims == kv.second.dims &&
                           kv.first.dims[1] > 0 && kv.first.dims[1] <= cachedLen;
                });
        }
        const int expectedMtpLength = std::max(0, cachedLen - 1);
        const auto cacheLength = [](const Data &cache) {
            return cache.dims.size() > 1 ? cache.dims[1] : 0;
        };
        return cachedLen > 0 && source.hasDeferredTargetHidden &&
            !source.deferredPosition.empty() &&
            source.deferredTargetHidden.dims ==
                std::vector<int>({1, 1, this->hcCount * this->embed_dim}) &&
            cacheLength(source.key) == expectedMtpLength &&
            cacheLength(source.value) == expectedMtpLength &&
            source.proposals.empty() && source.pendingOutputTokens.empty();
    }

    std::shared_ptr<Qwen4ExpModel::MtpRuntimeState>
    Qwen4ExpModel::CloneMtpPrefixState(
            const MtpRuntimeState &source, int cachedLen) const {
        // The live MTP boundary is validated before saving. A tiered snapshot
        // stores the draft KV separately from its recurrent state.
        const bool tiered = kvMemConfig.enabled;
        if (!tiered && !CanCloneMtpPrefixState(source, cachedLen)) {
            return nullptr;
        }

        std::shared_ptr<MtpRuntimeState> cloned =
            std::make_shared<MtpRuntimeState>();
        if (threadTpRank > 0 && threadTpOwner && threadTpOwner->hasDFlash) return cloned;
        if (source.dflashSession) {
            cloned->dflashSession = std::make_shared<QwenDFlashSession>();
            auto &dst = cloned->dflashSession->proposal;
            const auto &src = source.dflashSession->proposal;
            dst.committedTokens = src.committedTokens;
            dst.draftKeyValues.resize(src.draftKeyValues.size());
            for (size_t i = 0; i < src.draftKeyValues.size(); ++i) {
                if (!Qwen4CopyCompactCacheTensor(src.draftKeyValues[i].first, dst.draftKeyValues[i].first) ||
                    !Qwen4CopyCompactCacheTensor(src.draftKeyValues[i].second, dst.draftKeyValues[i].second)) return nullptr;
            }
            return cloned;
        }
        if (!tiered && (!Qwen4CopyCompactCacheTensor(
                source.key, cloned->key, true) ||
            !Qwen4CopyCompactCacheTensor(
                source.value, cloned->value, true))) {
            return nullptr;
        }
        cloned->deferredTargetHidden.CopyFrom(
            source.deferredTargetHidden);
        cloned->deferredPosition = source.deferredPosition;
        cloned->hasDeferredTargetHidden = true;

        const RequestState &sourceAttention = source.attentionState;
        RequestState &clonedAttention = cloned->attentionState;
        clonedAttention.hasMultimodalInput = sourceAttention.hasMultimodalInput;
        clonedAttention.scalarMediaDecode = sourceAttention.scalarMediaDecode;
        clonedAttention.servingCache = sourceAttention.servingCache;
        clonedAttention.causalServingCache = sourceAttention.causalServingCache;
        clonedAttention.indexerRawKeys = sourceAttention.indexerRawKeys;
        clonedAttention.indexerPositions = sourceAttention.indexerPositions;
        clonedAttention.indexerBlockKeys = sourceAttention.indexerBlockKeys;
        clonedAttention.geometricCacheGrowthReadyLayers =
            sourceAttention.geometricCacheGrowthReadyLayers;
        const auto index = sourceAttention.indexerBlockKeyTensors.find(block_cnt);
        const bool paged = index != sourceAttention.indexerBlockKeyTensors.end() &&
            index->second && Qwen4IsPagedIndex(*index->second);
        if (!Qwen4CopyCompactQsaTensorMap(
                sourceAttention.indexerTailKeyTensors,
                clonedAttention.indexerTailKeyTensors) ||
            !Qwen4CopyCompactQsaTensorMap(
                sourceAttention.indexerTailPositionTensors,
                clonedAttention.indexerTailPositionTensors) ||
            (!paged && !tiered && !Qwen4CopyCompactQsaTensorMap(
                sourceAttention.indexerBlockKeyTensors,
                clonedAttention.indexerBlockKeyTensors))) {
            return nullptr;
        }
        if (paged)
            Qwen4BindPagedIndex(cloned->key, cloned->key.dims[1], PagedIndexTokenLimit(), clonedAttention.indexerBlockKeyTensors[block_cnt]);
        return cloned;
    }

    // Host QSA appends raw rows and completes immutable compression groups. The
    // visual positions are interleaved T/H/W here, unlike the model input tensor.
    bool Qwen4ExpModel::TruncateMultimodalHostQsa(RequestState &state, int layer, int length) {
        if (!state.hasMultimodalInput) return false;
        auto pos = state.indexerPositions.find(layer);
        if (pos == state.indexerPositions.end() || pos->second.empty()) return false;
        auto &keys = state.indexerRawKeys.at(layer);
        auto &blocks = state.indexerBlockKeys.at(layer);
        AssertInFastLLM(pos->second.size() >= size_t(length) * 3 &&
            keys.size() >= size_t(length) * indexerHeadDim &&
            blocks.size() >= size_t(length / indexerCompressRatio) * indexerHeadDim,
            "Incomplete multimodal host QSA history.");
        pos->second.resize(size_t(length) * 3);
        keys.resize(size_t(length) * indexerHeadDim);
        blocks.resize(size_t(length / indexerCompressRatio) * indexerHeadDim);
        return true;
    }

    void Qwen4ExpModel::CaptureRequestRuntimeCheckpoint(
            RequestState &state,
            const std::map<int, int> &qsaLengths,
            RequestRuntimeCheckpoint &checkpoint,
            Qwen4RuntimeTensorCopies *pendingCopies) {
        Qwen4RuntimeTensorCopies localCopies;
        auto &copies = pendingCopies ? *pendingCopies : localCopies;
        checkpoint.previousToken1 = state.previousToken1;
        checkpoint.previousToken2 = state.previousToken2;
        // CUDA PLE restores from the two device histories below.  Its host
        // image is deliberately lazy and can be rematerialized at a snapshot
        // or device-fallback boundary.
        checkpoint.convHistory.clear();
        checkpoint.pleConvHistoryIndex = state.pleConvHistoryIndex;
        Qwen4CopyRuntimeTensor(
            state.pleConvHistoryTensors[0],
            checkpoint.pleConvHistoryTensors[0], &copies);
        Qwen4CopyRuntimeTensor(
            state.pleConvHistoryTensors[1],
            checkpoint.pleConvHistoryTensors[1], &copies);
        // Completed QSA groups stay in their existing storage (paged on GPU
        // for serving). Checkpoint just the incomplete group and its length;
        // copying every history to std::vector here would synchronize all
        // full-attention layers and move tens of MiB per verifier round.
        checkpoint.indexerRawKeys.clear();
        checkpoint.indexerPositions.clear();
        checkpoint.indexerBlockKeys.clear();
        checkpoint.indexerLengths = qsaLengths;
        Qwen4CopyRuntimeTensorMap(
            state.indexerTailKeyTensors,
            checkpoint.indexerTailKeyTensors, &copies);
        Qwen4CopyRuntimeTensorMap(
            state.indexerTailPositionTensors,
            checkpoint.indexerTailPositionTensors, &copies);
        // A short prompt can take the host QSA fallback before mixed MTP
        // switches its verifier to CUDA. Preserve only that fallback's
        // incomplete group (at most compression_ratio - 1 rows), so rollback
        // remains exact without copying the completed history.
        for (const auto &item : qsaLengths) {
            const int layer = item.first;
            const int length = item.second;
            const int tail = length % this->indexerCompressRatio;
            const auto hostPositions = state.indexerPositions.find(layer);
            if (state.hasMultimodalInput && hostPositions != state.indexerPositions.end() &&
                hostPositions->second.size() == size_t(length) * 3) continue;
            if (tail == 0) {
                continue;
            }
            const auto tailKeys =
                checkpoint.indexerTailKeyTensors.find(layer);
            const auto tailPositions =
                checkpoint.indexerTailPositionTensors.find(layer);
            const bool deviceTailReady =
                tailKeys != checkpoint.indexerTailKeyTensors.end() &&
                tailKeys->second != nullptr &&
                tailKeys->second->dims ==
                    std::vector<int>({tail, this->indexerHeadDim}) &&
                tailPositions !=
                    checkpoint.indexerTailPositionTensors.end() &&
                tailPositions->second != nullptr &&
                tailPositions->second->dims == (state.UsesMediaPositions() ?
                    std::vector<int>{tail, 3} : std::vector<int>{tail});
            if (deviceTailReady) {
                continue;
            }

            auto rawKeys = state.indexerRawKeys.find(layer);
            auto rawPositions = state.indexerPositions.find(layer);
            const size_t requiredKeys =
                (size_t)length * this->indexerHeadDim;
            if (rawKeys == state.indexerRawKeys.end() ||
                rawKeys->second.size() < requiredKeys ||
                rawPositions == state.indexerPositions.end() ||
                rawPositions->second.size() < (size_t)length) {
                MaterializeQsaHostHistory(layer, length, state);
                rawKeys = state.indexerRawKeys.find(layer);
                rawPositions = state.indexerPositions.find(layer);
            }
            AssertInFastLLM(
                rawKeys != state.indexerRawKeys.end() &&
                rawKeys->second.size() >= requiredKeys &&
                rawPositions != state.indexerPositions.end() &&
                rawPositions->second.size() >= (size_t)length,
                "Qwen4-Exp MTP cannot checkpoint its host QSA tail.");
            const size_t keyBegin =
                (size_t)(length - tail) * this->indexerHeadDim;
            std::shared_ptr<Data> fallbackTailKeys =
                std::make_shared<Data>(
                    DataType::FLOAT32,
                    std::vector<int>({tail, this->indexerHeadDim}),
                    std::vector<float>(
                        rawKeys->second.begin() + keyBegin,
                        rawKeys->second.begin() + requiredKeys));
            std::shared_ptr<Data> fallbackTailPositions =
                std::make_shared<Data>(
                    DataType::FLOAT32,
                    std::vector<int>({tail}),
                    std::vector<float>(
                        rawPositions->second.begin() + length - tail,
                        rawPositions->second.begin() + length));
            checkpoint.indexerTailKeyTensors[layer] =
                std::move(fallbackTailKeys);
            checkpoint.indexerTailPositionTensors[layer] =
                std::move(fallbackTailPositions);
        }
        // Compressed QSA rows are append-only. Keep the storage identity and
        // restore its logical row count instead of copying every historical
        // block into the checkpoint. Newly appended rows never overwrite the
        // committed prefix.
        checkpoint.indexerBlockKeyTensors =
            state.indexerBlockKeyTensors;
        checkpoint.geometricCacheGrowthReadyLayers =
            state.geometricCacheGrowthReadyLayers;
        checkpoint.processedTokens = state.processedTokens;
        if (!pendingCopies) copies.Copy();
    }

    void Qwen4ExpModel::RestoreRequestRuntimeCheckpoint(
            RequestState &state,
            const RequestRuntimeCheckpoint &checkpoint,
            bool restoreQsa,
            bool synchronize) {
        Qwen4RuntimeTensorCopies copies;
#ifdef USE_CUDA
        if (restoreQsa) {
            // A speculative draft advances this mirror by only a few rows
            // before rolling back to its committed checkpoint. Keep the
            // pinned allocation and restore its logical prefix in place;
            // destroying it here made every verifier round pay one large
            // cudaFreeHost/cudaHostAlloc pair.
            for (auto transfer = state.indexerHostMirrorTransfers.begin();
                 transfer != state.indexerHostMirrorTransfers.end();) {
                const auto length = checkpoint.indexerLengths.find(
                    transfer->first);
                if (transfer->second == nullptr ||
                    length == checkpoint.indexerLengths.end()) {
                    transfer = state.indexerHostMirrorTransfers.erase(
                        transfer);
                    continue;
                }
                const int completedRows =
                    length->second /
                    this->indexerCompressRatio *
                    this->indexerCompressRatio;
                transfer->second->Rollback(completedRows);
                ++transfer;
            }
        }
#endif
        state.previousToken1 = checkpoint.previousToken1;
        state.previousToken2 = checkpoint.previousToken2;
        state.convHistory = checkpoint.convHistory;
        state.pleConvHistoryIndex = checkpoint.pleConvHistoryIndex;
        Qwen4CopyRuntimeTensor(
            checkpoint.pleConvHistoryTensors[0],
            state.pleConvHistoryTensors[0], &copies);
        Qwen4CopyRuntimeTensor(
            checkpoint.pleConvHistoryTensors[1],
            state.pleConvHistoryTensors[1], &copies);
        if (restoreQsa) {
            if (state.hasMultimodalInput) {
                for (const auto &item : checkpoint.indexerLengths)
                    TruncateMultimodalHostQsa(state, item.first, item.second);
            } else {
                state.indexerRawKeys = checkpoint.indexerRawKeys;
                state.indexerPositions = checkpoint.indexerPositions;
                state.indexerBlockKeys = checkpoint.indexerBlockKeys;
            }
            Qwen4CopyRuntimeTensorMap(
                checkpoint.indexerTailKeyTensors,
                state.indexerTailKeyTensors, &copies);
            Qwen4CopyRuntimeTensorMap(
                checkpoint.indexerTailPositionTensors,
                state.indexerTailPositionTensors, &copies);
            state.indexerBlockKeyTensors =
                checkpoint.indexerBlockKeyTensors;
            for (const auto &item : checkpoint.indexerLengths) {
                auto blocks = state.indexerBlockKeyTensors.find(
                    item.first);
                if (blocks != state.indexerBlockKeyTensors.end() &&
                    blocks->second != nullptr) {
                    blocks->second->Resize({
                        item.second / this->indexerCompressRatio,
                        this->indexerHeadDim});
                }
            }
            state.geometricCacheGrowthReadyLayers =
                checkpoint.geometricCacheGrowthReadyLayers;
        }
        state.processedTokens = checkpoint.processedTokens;
        copies.Copy(synchronize);
    }

    void Qwen4ExpModel::EnsureTargetRecurrentStorage(std::vector<std::pair<Data, Data>> &cache,
                                                     TargetRuntimeCheckpoint &checkpoint) {
        if (!checkpoint.deferredRecurrentStorage) return;
        // The indirect GDN verifier records rank-one updates and preserves the
        // live recurrent matrix. A verifier that writes its candidate matrix
        // out of place needs a separate destination before its first launch.
        for (int layer = 0; layer < block_cnt; ++layer) {
            if (IsLinearAttentionLayer(layer))
                Qwen4CopyLinearState(cache[layer].second, checkpoint.linearSecond[layer]);
        }
        checkpoint.deferredRecurrentStorage = false;
    }

    void Qwen4ExpModel::CaptureTargetRuntimeCheckpoint(
            std::vector<std::pair<Data, Data>> &pastKeyValues,
            RequestState &state,
            TargetRuntimeCheckpoint &checkpoint,
            bool synchronize,
            bool captureLinearRecurrent,
            bool commitRecurrent) {
        AssertInFastLLM(!commitRecurrent || !captureLinearRecurrent,
            "Qwen4-Exp cannot overwrite a recurrent result while committing it.");
#ifdef USE_CUDA
        if (checkpoint.transfer) {
            for (auto &item : checkpoint.transfer->devices) {
                if (item.second && item.second->pending) item.second->Synchronize();
            }
        }
        if (captureLinearRecurrent && state.deferredLinearCommitted > 0) {
            FlushDeferredLinearCommit(state, pastKeyValues);
        }
#endif
        if (captureLinearRecurrent) checkpoint.deferredRecurrentStorage = false;
        checkpoint.keyLengths.assign(this->block_cnt, 0);
        checkpoint.valueLengths.assign(this->block_cnt, 0);
        checkpoint.linearFirst.resize(this->block_cnt);
        checkpoint.linearSecond.resize(this->block_cnt);
        Qwen4RuntimeTensorCopies copies;
        auto captureLinearState = [&](Data &destination,
                                      const Data &source) {
            if (!copies.AddLinear(destination, source)) {
                destination.CopyFrom(source);
                return;
            }
            destination.isKVCache = source.isKVCache;
            destination.isLinearAttention = source.isLinearAttention;
            destination.isLinearAttentionTransposed =
                source.isLinearAttentionTransposed;
            destination.cacheUid = source.cacheUid;
            destination.strides = source.strides;
            destination.expansionDims = source.expansionDims;
            destination.expansionSize = source.expansionSize;
            destination.expansionBytes = source.expansionBytes;
        };
        std::map<int, int> qsaLengths;
        for (int layer = 0; layer < this->block_cnt; layer++) {
            Data &first = pastKeyValues[layer].first;
            Data &second = pastKeyValues[layer].second;
            if (this->IsLinearAttentionLayer(layer)) {
                // The verifier wrote the candidate state out of place. Its
                // accepted result and the next convolution/PLE/QSA checkpoint
                // are independent copies; submit one batch on each device.
                if (commitRecurrent) {
                    const Data &result = checkpoint.linearSecond[layer];
                    AssertInFastLLM(!result.dims.empty(),
                        "Qwen4-Exp MTP recurrent result is incomplete.");
                    if (!copies.AddLinear(second, result))
                        Qwen4CopyLinearState(result, second);
                }
                captureLinearState(checkpoint.linearFirst[layer], first);
                if (captureLinearRecurrent) {
                    captureLinearState(
                        checkpoint.linearSecond[layer], second);
                }
                continue;
            }
            checkpoint.keyLengths[layer] =
                first.dims.size() > 1 ? first.dims[1] : 0;
            checkpoint.valueLengths[layer] =
                second.dims.size() > 1 ? second.dims[1] : 0;
            qsaLengths[layer] = checkpoint.keyLengths[layer];
#ifdef USE_CUDA
            // The target checkpoint lives no longer than the reference to this
            // request's slot. Reserve the rollback tail alongside its live tail.
            if (state.causalServingCache && state.servingCache && Qwen4IsPagedKV(first)) {
                auto &meta = state.servingCache->pageMetadata[layer];
                auto keys = state.indexerTailKeyTensors.find(layer);
                auto pos = state.indexerTailPositionTensors.find(layer);
                if (meta && first.cudaDataBorrowed && keys != state.indexerTailKeyTensors.end() &&
                    pos != state.indexerTailPositionTensors.end() && keys->second && pos->second) {
                    const int ratio = indexerCompressRatio;
                    auto *live = static_cast<float*>(first.cudaData) + 2 * first.pagedKVCacheData->maxPages;
                    if (keys->second->cudaData == live) {
                        auto *backup = live + ratio * (indexerHeadDim + 3);
                        const int rows = keys->second->dims[0];
                        const int axes = pos->second->dims.size() == 1 ? 1 : pos->second->dims[1];
                        Qwen4BindIndexTail(checkpoint.request.indexerTailKeyTensors[layer], backup, *meta,
                                           rows, indexerHeadDim, ratio, false);
                        Qwen4BindIndexTail(checkpoint.request.indexerTailPositionTensors[layer],
                                           backup + ratio * indexerHeadDim, *meta, rows, axes, ratio, false);
                    }
                }
            }
#endif
        }
        CaptureRequestRuntimeCheckpoint(
            state, qsaLengths, checkpoint.request, &copies);
        // Serving publishes all participating per-thread streams before a
        // different scheduler worker can consume the request. Callers without
        // that boundary retain the explicit completion guarantee.
#ifdef USE_CUDA
        const bool hasDFlashOrTp = HasDFlashDraft();
        synchronize = synchronize ||
            (state.servingSlot == nullptr && !hasDFlashOrTp && copies.devices.size() > 1);
        if (!synchronize && (state.servingSlot != nullptr || hasDFlashOrTp) && !copies.devices.empty()) {
            if (!checkpoint.transfer)
                checkpoint.transfer.reset(new Qwen4RuntimeTensorTransfer());
            checkpoint.transfer->Submit(copies);
            return;
        }
#endif
        copies.Copy(synchronize);
    }

    bool Qwen4ExpModel::TryCommitPLEPrefix(
            RequestState &state, const Data &normalized,
            const std::vector<int> &tokens, int count) {
#ifdef USE_CUDA
        const int channels = this->hcCount * this->embed_dim;
        const int historyLength = (this->pleConvKernel - 1) * this->ngramSize;
        if (count <= 0 || (size_t)count > tokens.size() || historyLength <= 0 ||
            normalized.dataDevice != DataDevice::CUDA ||
            normalized.dataType != DataType::FLOAT32 ||
            normalized.cudaData == nullptr || normalized.dims.size() != 3 ||
            normalized.dims[0] != 1 || normalized.dims[1] < count ||
            normalized.dims[2] != channels || normalized.dataDeviceIds.size() != 1 ||
            (state.pleConvHistoryIndex != 0 && state.pleConvHistoryIndex != 1)) {
            return false;
        }
        for (const auto &history : state.pleConvHistoryTensors) {
            if (history == nullptr || history->dataDevice != DataDevice::CUDA ||
                history->dataType != DataType::FLOAT32 ||
                history->dataDeviceIds != normalized.dataDeviceIds ||
                history->dims != std::vector<int>({historyLength, channels}) ||
                history->cudaData == nullptr) {
                return false;
            }
        }
        const int nextIndex = 1 - state.pleConvHistoryIndex;
        const auto *oldHistory = reinterpret_cast<const uint8_t *>(
            state.pleConvHistoryTensors[state.pleConvHistoryIndex]->cudaData);
        auto *newHistory = reinterpret_cast<uint8_t *>(
            state.pleConvHistoryTensors[nextIndex]->cudaData);
        if (oldHistory == newHistory) return false;
        // Match Qwen4PLEUpdateHistoryKernel: retain the last historyLength
        // rows of [checkpoint history, accepted normalized input]. Both
        // copies read immutable buffers and write disjoint destinations.
        const size_t rowBytes = (size_t)channels * sizeof(float);
        const int newRows = std::min(count, historyLength);
        const int retained = historyLength - newRows;
        void *destinations[] = {newHistory, newHistory + retained * rowBytes};
        const void *sources[] = {
            oldHistory + newRows * rowBytes,
            reinterpret_cast<const uint8_t *>(normalized.cudaData) +
                (count - newRows) * rowBytes};
        const size_t sizes[] = {retained * rowBytes, newRows * rowBytes};
        Qwen4CudaDeviceGuard deviceGuard(normalized.dataDeviceIds);
        if (!FastllmCudaBatchCopyFromDeviceToDeviceAsyncCurrentThread(
                destinations, sources, sizes, 2)) return false;
        state.pleConvHistoryIndex = nextIndex;
        int previous1 = state.previousToken1 < 0 ? this->eosToken : state.previousToken1;
        int previous2 = state.previousToken2 < 0 ? this->eosToken : state.previousToken2;
        for (int i = 0; i < count; i++) {
            if (tokens[i] == this->eosToken) {
                previous1 = previous2 = this->eosToken;
            } else {
                previous2 = previous1;
                previous1 = tokens[i];
            }
        }
        state.previousToken1 = previous1;
        state.previousToken2 = previous2;
        state.processedTokens.insert(state.processedTokens.end(),
                                     tokens.begin(), tokens.begin() + count);
        return true;
#else
        return false;
#endif
    }

    void Qwen4ExpModel::PrepareTargetCommitPlan(
            std::vector<std::pair<Data, Data>> &pastKeyValues,
            TargetVerificationCapture &capture) {
#ifdef USE_CUDA
        if (!capture.commitPlan) capture.commitPlan = std::make_shared<Qwen4TargetCommitPlan>();
        auto &plan = *capture.commitPlan;
        plan.ready = false;
        plan.submittedPrefix = 0;
        plan.checkpoint = capture.runtimeCheckpoint;
        plan.rows = std::numeric_limits<int>::max();
        for (auto &group : plan.groups) {
            group.second.items.clear(); group.second.updates.clear(); group.second.layers.clear();
        }
        auto *checkpoint = capture.runtimeCheckpoint;
        if (!checkpoint) return;
        for (int layer = 0; layer < block_cnt; ++layer) {
            if (!IsLinearAttentionLayer(layer) || layer >= (int)capture.linearUpdates.size() ||
                layer >= (int)capture.linearConvInputs.size() || layer >= (int)checkpoint->linearFirst.size()) continue;
            const Data &updates = capture.linearUpdates[layer];
            if (updates.dataDevice != CUDA || updates.dims.size() != 4 || !updates.cudaData ||
                updates.dataDeviceIds.size() != 1) continue;
            auto &group = plan.groups[updates.dataDeviceIds.front()];
            group.items.push_back({&capture.linearConvInputs[layer], &checkpoint->linearFirst[layer],
                &pastKeyValues[layer].second, &updates, &pastKeyValues[layer].first, &pastKeyValues[layer].second});
            group.layers.push_back(layer);
            plan.rows = std::min(plan.rows, updates.dims[1]);
        }
        for (auto &item : plan.groups) {
            Qwen4CudaDeviceGuard guard({item.first});
            auto &group = item.second;
            if (!FastllmCudaQwen4PrepareLinearUpdates(group.items, 1, group.updates)) {
                group.updates.clear(); group.layers.clear();
            }
        }
        plan.ready = true;
#endif
    }

    void Qwen4ExpModel::FlushDeferredLinearCommit(RequestState &state,
            std::vector<std::pair<Data, Data>> &pastKeyValues) {
#ifdef USE_CUDA
        if (state.deferredLinearCommitted <= 0) return;
        const int committed = state.deferredLinearCommitted;
        const int slot = state.deferredLinearPendingSlot;
        AssertInFastLLM(slot >= 0 && slot < 2 && state.deferredLinearUpdates[slot].size() >= size_t(block_cnt) &&
                        pastKeyValues.size() >= size_t(block_cnt), "Qwen4 deferred recurrent state is incomplete.");
        const int device = state.deferredLinearDevice >= 0 ? state.deferredLinearDevice : FastllmCudaGetDevice();
        Qwen4CudaDeviceGuard guard({device});
        std::vector<FastllmCudaQwen4LinearUpdate> prepared;
        prepared.reserve(block_cnt);
        for (int layer = 0; layer < block_cnt; ++layer) {
            if (!IsLinearAttentionLayer(layer)) continue;
            Data &s = pastKeyValues[layer].second;
            const Data &u = state.deferredLinearUpdates[slot][layer];
            AssertInFastLLM(s.dataDevice == CUDA && s.cudaData && u.dataDevice == CUDA && u.cudaData &&
                            s.dataDeviceIds == u.dataDeviceIds && (s.dataDeviceIds.empty() || s.dataDeviceIds.front() == device) &&
                            s.dataType == FLOAT32 && u.dataType == FLOAT32 && s.dims.size() == 4 && u.dims.size() == 4 &&
                            s.dims[2] == 128 && s.dims[3] == 128 && u.dims[0] == s.dims[0] && u.dims[1] >= committed &&
                            u.dims[2] == s.dims[1] && u.dims[3] == 257, "Qwen4 deferred recurrent update has an invalid layout.");
            FastllmCudaQwen4LinearUpdate item{};
            item.recurrentCheckpoint = static_cast<const float *>(s.cudaData);
            item.updates = static_cast<const float *>(u.cudaData);
            item.recurrentState = static_cast<float *>(s.cudaData);
            item.batch = s.dims[0];
            item.heads = s.dims[1];
            item.rows = u.dims[1];
            prepared.push_back(item);
        }
        if (!prepared.empty()) {
            FastllmCudaQwen4LaunchLinearUpdates(prepared, committed, nullptr, 2 /* recurrentOnly */);
        }
        state.deferredLinearCommitted = 0;
#endif
    }

    void Qwen4ExpModel::FinishTargetVerification(const Data &ids, const Data &positions,
            const std::vector<int> &tokens, int committed, std::vector<std::pair<Data, Data>> &cache,
            RequestState &state, bool synchronizeRollback) {
        auto &mtp = *state.mtpState;
        const bool allAccepted = committed == (int)tokens.size();
#ifdef USE_CUDA
        const bool usedDeferred = mtp.targetCapture.usedDeferredLinearCommit &&
            !mtp.targetCapture.linearUpdates.empty() &&
            state.deferredLinearUpdates[mtp.targetCapture.usedDeferredLinearSlot].size() == size_t(block_cnt);
        const bool canDeferRecurrent = !synchronizeRollback && usedDeferred;
#else
        constexpr bool usedDeferred = false;
        constexpr bool canDeferRecurrent = false;
#endif
        if (!allAccepted) {
#ifdef USE_CUDA
            const bool hasDFlashOrTp = HasDFlashDraft();
            if (!synchronizeRollback && (state.servingSlot != nullptr || hasDFlashOrTp) &&
                !mtp.targetCheckpoint.transfer) {
                mtp.targetCheckpoint.transfer.reset(new Qwen4RuntimeTensorTransfer());
            }
#endif
            CommitTargetVerificationPrefix(ids, positions, tokens, committed, cache, state,
                mtp.targetCheckpoint, mtp.targetCapture, synchronizeRollback);
        }
#ifdef USE_CUDA
        else if (usedDeferred) {
            state.deferredLinearPendingSlot = mtp.targetCapture.usedDeferredLinearSlot;
            state.deferredLinearSlot = 1 - state.deferredLinearPendingSlot;
            state.deferredLinearCommitted = committed;
            state.deferredLinearDevice = FastllmCudaGetDevice();
            if (!canDeferRecurrent) {
                FlushDeferredLinearCommit(state, cache);
                FastllmCudaSyncCurrentThreadStream();
            }
        }
#endif
        // An out-of-place verifier leaves the full candidate state in the checkpoint.
        // Publish it on full acceptance before either draft algorithm starts its next round.
        // When deferred recurrent commit is active, nextState was skipped; recurrent state
        // commits inside the next verify graph (or via FlushDeferredLinearCommit).
        CaptureTargetRuntimeCheckpoint(cache, state, mtp.targetCheckpoint, false, false,
            allAccepted && !usedDeferred && mtp.targetCapture.runtimeCheckpoint == &mtp.targetCheckpoint);
        mtp.targetCheckpointPrepared = true;
    }

    void Qwen4ExpModel::CommitTargetVerificationPrefix(
            const Data &candidateIds,
            const Data &candidatePositionIds,
            const std::vector<int> &candidateTokens,
            int committedInputs,
            std::vector<std::pair<Data, Data>> &pastKeyValues,
            RequestState &state,
            const TargetRuntimeCheckpoint &checkpoint,
            TargetVerificationCapture &capture,
            bool synchronize) {
        AssertInFastLLM(
            committedInputs > 0 && candidateIds.dims.size() == 2 &&
            candidatePositionIds.dims.size() == 2 &&
            committedInputs <= candidateIds.dims[1] &&
            committedInputs <= candidatePositionIds.dims[1],
            "Qwen4-Exp MTP received an invalid committed prefix.");

        const int previousQsaLength =
            checkpoint.keyLengths[this->kvCacheId];
        const int committedQsaLength =
            previousQsaLength + committedInputs;
        const int candidateQsaLength =
            previousQsaLength + candidateIds.dims[1];
        const bool rollbackQsaBlock =
            committedQsaLength / this->indexerCompressRatio !=
            candidateQsaLength / this->indexerCompressRatio;
        const int positionWidth = state.UsesMediaPositions() ? 3 : 1;
        auto tailPositionShape = [positionWidth](int rows) {
            return positionWidth == 3 ? std::vector<int>{rows, 3} : std::vector<int>{rows};
        };
        Data committedPositions;
        if (rollbackQsaBlock) {
#ifdef USE_CUDA
            if (candidatePositionIds.dataDevice == CUDA && candidatePositionIds.cudaData &&
                candidatePositionIds.dataType == FLOAT32 && !candidatePositionIds.multiDeviceData &&
                candidatePositionIds.dims[0] == 1 && candidatePositionIds.strides.size() == 2 &&
                candidatePositionIds.strides[1] == 1) {
                Qwen4BorrowCudaStorage(committedPositions, candidatePositionIds);
                committedPositions.Resize({1, committedInputs});
            } else
#endif
            if (candidatePositionIds.dataDevice == CPU && candidatePositionIds.cpuData &&
                candidatePositionIds.dataType == FLOAT32 && candidatePositionIds.dims.size() == 2 &&
                candidatePositionIds.dims[0] == 1 && candidatePositionIds.dims[1] >= committedInputs) {
                committedPositions.dataType = DataType::FLOAT32;
                committedPositions.UpdateUnitSize();
                committedPositions.Resize({1, committedInputs});
                committedPositions.Allocate();
                std::memcpy(committedPositions.cpuData, candidatePositionIds.cpuData,
                            size_t(committedInputs) * sizeof(float));
            } else {
                Split(candidatePositionIds, 1, 0, committedInputs, committedPositions);
            }
        }
        if (rollbackQsaBlock && positionWidth == 3) {
            // Candidate tokens are generated text. The ordinary paged append broadcasts
            // their scalar M-RoPE coordinate to all axes of the persisted QSA tail.
            Data cpu(committedPositions);
            cpu.ToDevice(CPU);
            const auto *values = reinterpret_cast<const float *>(cpu.cpuData);
            std::vector<float> rows(committedInputs * 3);
            for (int row = 0; row < committedInputs; ++row)
                for (int axis = 0; axis < 3; ++axis)
                    rows[row * 3 + axis] = values[(cpu.dims[0] == 3 ? axis * committedInputs : 0) + row];
            committedPositions.CopyFrom(Data(FLOAT32, {committedInputs, 3}, rows));
        }
        Qwen4RuntimeTensorCopies qsaCopies;
#ifdef USE_CUDA
        QsaHostMirrorTransfer::Batch qsaMirrorBatch;
#endif
        // Batched copies are submitted after all layers. Keep fallback-owned
        // sources alive until then, as well as the borrowed fast-path views.
        struct QsaRollbackSources {
            Data keys, positions, baseKeys, basePositions;
        };
        std::map<int, QsaRollbackSources> qsaSources;
#ifdef USE_CUDA
        std::map<int, Data> qsaDevicePositions;
        if (rollbackQsaBlock) {
            struct QsaPosAsyncStage {
                Data dev;
                float *pinned = nullptr;
                ~QsaPosAsyncStage() { if (pinned) FastllmCudaHostFree(pinned); }
            };
            static thread_local std::map<int, QsaPosAsyncStage> qsaPosStageMap;
            // Stage shared position IDs before recurrent replay without blocking default-stream copies.
            for (const auto &item : capture.qsaRawKeys) {
                const Data &keys = item.second;
                if (keys.dataDevice != CUDA || keys.dataDeviceIds.size() != 1) continue;
                const int device = keys.dataDeviceIds.front();
                auto &positions = qsaDevicePositions[device];
                if (!positions.dims.empty()) continue;
                if (committedPositions.dataDevice == CUDA &&
                    committedPositions.dataDeviceIds == std::vector<int>{device}) {
                    Qwen4BorrowCudaStorage(positions, committedPositions);
                } else if (committedPositions.dataDevice == CPU && committedPositions.cpuData &&
                           committedPositions.dataType == FLOAT32 && positionWidth == 1 && committedInputs <= 64) {
                    Qwen4CudaDeviceGuard posGuard({device});
                    auto &stage = qsaPosStageMap[device];
                    if (!stage.pinned) {
                        stage.pinned = static_cast<float *>(FastllmCudaHostMalloc(64 * sizeof(float)));
                    }
                    if (stage.dev.dataDevice != CUDA || stage.dev.dataType != FLOAT32 ||
                        stage.dev.dataDeviceIds != std::vector<int>{device} || !stage.dev.cudaData ||
                        stage.dev.expansionBytes < 64 * sizeof(float)) {
                        stage.dev.FreeSpace();
                        stage.dev.dataDevice = CUDA;
                        stage.dev.dataDeviceIds = {device};
                        stage.dev.dataType = FLOAT32;
                        stage.dev.UpdateUnitSize();
                        stage.dev.Resize({1, 64});
                        stage.dev.Allocate(false);
                    }
                    if (stage.pinned && stage.dev.cudaData) {
                        std::memcpy(stage.pinned, committedPositions.cpuData,
                                    size_t(committedInputs) * sizeof(float));
                        FastllmCudaCopyFromPinnedHostToDeviceAsyncCurrentThread(
                            stage.dev.cudaData, stage.pinned, size_t(committedInputs) * sizeof(float));
                        Qwen4BorrowCudaStorage(positions, stage.dev);
                        positions.Resize({1, committedInputs});
                    } else {
                        positions.CopyFrom(committedPositions);
                        positions.ToDevice(CUDA, std::vector<int>{device});
                    }
                } else {
                    positions.CopyFrom(committedPositions);
                    positions.ToDevice(CUDA, std::vector<int>{device});
                }
            }
        }
#endif
        Qwen4MtpGdnModeGuard mtpGdnMode(true);
        std::vector<int> linearReplayLayers;
        const bool recurrentStatePreserved =
            capture.runtimeCheckpoint == &checkpoint;
        std::vector<const Data *> linearStateCheckpoints(
            this->block_cnt, nullptr);
        std::vector<bool> cudaReplayedLayers(this->block_cnt, false);
#ifdef USE_CUDA
        int totalLinearLayers = 0;
        for (int layer = 0; layer < this->block_cnt; ++layer)
            if (this->IsLinearAttentionLayer(layer)) ++totalLinearLayers;
        const bool canDeferRecurrentCommit = !synchronize && capture.usedDeferredLinearCommit &&
            state.deferredLinearUpdates[capture.usedDeferredLinearSlot].size() == size_t(this->block_cnt);
        // Native single-device MTP also runs on the current stream without
        // an asynchronous transfer. The graph consumes the pending rank-one
        // updates, while the convolution must be committed before checkpoint.
        const bool localCommit = canDeferRecurrentCommit && !threadTpOwner && !HasDFlashDraft() &&
            kvMemConfig.enabled && UsesNativeMtpServingGraphs();
        auto recordPending = [&](int device) {
            state.deferredLinearPendingSlot = capture.usedDeferredLinearSlot;
            state.deferredLinearSlot = 1 - state.deferredLinearPendingSlot;
            state.deferredLinearCommitted = committedInputs;
            state.deferredLinearDevice = device;
        };
        auto *plan = capture.commitPlan.get();
        if (plan && plan->Matches(&checkpoint, committedInputs)) {
            // Prepared while target verification/sampling was in flight. No
            // live state is touched until the actual accepted prefix is known.
            plan->ready = false;
            for (const auto &entry : plan->groups) {
                const auto &group = entry.second;
                if (group.updates.empty()) continue;
                Qwen4CudaDeviceGuard guard({entry.first});
                const bool hasDFlashOrTp = HasDFlashDraft();
                const bool defer = !synchronize && (state.servingSlot || hasDFlashOrTp) && checkpoint.transfer;
                const bool deferRecurrent = canDeferRecurrentCommit &&
                    (localCommit || ((state.servingSlot || dflash) && checkpoint.transfer)) &&
                    plan->groups.size() == 1 && int(group.layers.size()) == totalLinearLayers;
                if (plan->submittedPrefix) {
                    AssertInFastLLM(plan->submittedPrefix == committedInputs && plan->groups.size() == 1,
                        "Qwen4 MTP commit prefix changed during draft execution.");
                } else if (defer) {
                    checkpoint.transfer->QueueLinearUpdates(entry.first, group.updates, committedInputs,
                        deferRecurrent ? 1 : 0);
                } else {
                    FastllmCudaQwen4LaunchLinearUpdates(group.updates, committedInputs, nullptr, deferRecurrent ? 1 : 0);
                    if (synchronize || plan->groups.size() > 1) FastllmCudaSyncCurrentThreadStream();
                }
                if (deferRecurrent && !plan->submittedPrefix) recordPending(entry.first);
                for (int layer : group.layers) cudaReplayedLayers[layer] = true;
            }
        }
#endif
        for (int layer = 0; layer < this->block_cnt; layer++) {
            Data &first = pastKeyValues[layer].first;
            Data &second = pastKeyValues[layer].second;
            if (!this->IsLinearAttentionLayer(layer)) {
                AssertInFastLLM(
                    first.dims.size() > 1 && second.dims.size() > 1 &&
                    first.dims[1] >= checkpoint.keyLengths[layer] +
                        committedInputs &&
                    second.dims[1] >= checkpoint.valueLengths[layer] +
                        committedInputs,
                    "Qwen4-Exp MTP full-attention cache is incomplete.");
                Qwen4ResizeKVCache(first, checkpoint.keyLengths[layer] + committedInputs);
                Qwen4ResizeKVCache(second, checkpoint.valueLengths[layer] + committedInputs);
                continue;
            }

            if (cudaReplayedLayers[layer]) {
                linearReplayLayers.push_back(layer);
                continue;
            }
            AssertInFastLLM(
                layer < (int)checkpoint.linearFirst.size() &&
                layer < (int)checkpoint.linearSecond.size() &&
                layer < (int)capture.linearConvInputs.size() &&
                layer < (int)capture.linearAlphas.size() &&
                layer < (int)capture.linearBetas.size(),
                "Qwen4-Exp MTP linear replay metadata is incomplete.");
            const Data *linearStateCheckpoint = recurrentStatePreserved
                ? &second : &checkpoint.linearSecond[layer];
            AssertInFastLLM(
                !checkpoint.linearFirst[layer].dims.empty() &&
                linearStateCheckpoint != nullptr &&
                !linearStateCheckpoint->dims.empty() &&
                capture.linearConvInputs[layer].dims.size() == 3 &&
                capture.linearConvInputs[layer].dims[1] >= committedInputs &&
                capture.linearAlphas[layer].dims.size() == 3 &&
                capture.linearAlphas[layer].dims[1] >= committedInputs &&
                capture.linearBetas[layer].dims.size() == 3 &&
                capture.linearBetas[layer].dims[1] >= committedInputs,
                "Qwen4-Exp MTP linear-attention replay capture is incomplete.");
            linearStateCheckpoints[layer] = linearStateCheckpoint;
            linearReplayLayers.push_back(layer);
        }


#ifdef USE_CUDA
        // Verification already computed each token's rank-one state update.
        // Applying the accepted prefix avoids repeating convolution and the
        // GDN dot products; unsupported captures keep the replay path below.
        std::map<int, std::vector<FastllmCudaQwen4LinearCommitItem>> updateGroups;
        std::map<int, std::vector<int>> updateLayers;
        for (int layer : linearReplayLayers) {
            if (cudaReplayedLayers[layer] || layer >= (int)capture.linearUpdates.size()) continue;
            const Data &updates = capture.linearUpdates[layer];
            if (updates.dataDevice != CUDA || updates.dims.size() != 4 || !updates.cudaData ||
                updates.dataDeviceIds.size() != 1) continue;
            const int device = updates.dataDeviceIds.front();
            updateGroups[device].push_back({&capture.linearConvInputs[layer],
                &checkpoint.linearFirst[layer], linearStateCheckpoints[layer], &updates,
                &pastKeyValues[layer].first, &pastKeyValues[layer].second});
            updateLayers[device].push_back(layer);
        }
        for (auto &group : updateGroups) {
            Qwen4CudaDeviceGuard guard({group.first});
            std::vector<FastllmCudaQwen4LinearUpdate> prepared;
            if (FastllmCudaQwen4PrepareLinearUpdates(group.second, committedInputs, prepared)) {
                const bool hasDFlashOrTp = HasDFlashDraft();
                bool defer = !synchronize && (state.servingSlot != nullptr || hasDFlashOrTp) && checkpoint.transfer;
                for (const auto &item : group.second) {
                    // The immediately following checkpoint capture must reuse
                    // this allocation, so it queues a copy after the update
                    // instead of taking Data::CopyFrom's synchronous fallback.
                    defer = defer && item.convCheckpoint->dataDeviceIds == item.convState->dataDeviceIds &&
                        item.convCheckpoint->GetBytes() == item.convState->GetBytes();
                }
                const bool deferRecurrent = (defer || localCommit) && canDeferRecurrentCommit &&
                    updateGroups.size() == 1 && int(updateLayers[group.first].size()) == totalLinearLayers;
                if (defer) {
                    checkpoint.transfer->QueueLinearUpdates(group.first, std::move(prepared), committedInputs,
                        deferRecurrent ? 1 : 0);
                } else {
                    FastllmCudaQwen4LaunchLinearUpdates(prepared, committedInputs, nullptr, deferRecurrent ? 1 : 0);
                    if (synchronize || updateGroups.size() > 1) FastllmCudaSyncCurrentThreadStream();
                }
                if (deferRecurrent) recordPending(group.first);
                for (int layer : updateLayers[group.first]) cudaReplayedLayers[layer] = true;
            }
        }
        std::vector<int> fallbackReplayLayers;
        for (int layer : linearReplayLayers)
            if (!cudaReplayedLayers[layer]) fallbackReplayLayers.push_back(layer);
        // A rejected speculative suffix only needs the committed recurrent
        // states; its per-layer GDN output is discarded. Batch independent
        // layers on each CUDA device, including pipeline-parallel placement.
        // Unsupported placements retain the standard operation path below.
        bool cudaReplayCandidate =
            !fallbackReplayLayers.empty() && !GetKVCacheInCPU() &&
            qwen4::SupportsGdnDimensions(head_k_dim, head_v_dim) &&
            this->num_k_heads > 0 && this->num_v_heads > 0 &&
            this->num_v_heads % this->num_k_heads == 0;
        DataType replayInputType = DataType::FLOAT32;
        DataType replayGateType = DataType::FLOAT32;
        bool replayTypesReady = false;
        std::map<int, std::vector<FastllmCudaQwen4LinearReplayItem>> replayGroups;
        std::map<int, std::vector<int>> replayLayers;
        if (cudaReplayCandidate) {
            capture.linearReplayOutputs.resize(this->block_cnt);
            capture.linearReplayCoreOutputs.resize(this->block_cnt);
            const int currentDevice = FastllmCudaGetDevice();
            int replayDevice = -1;
            auto sameReplayDevice = [&](const Data &data) {
                if (data.dataDevice != DataDevice::CUDA ||
                    data.cudaData == nullptr) {
                    return false;
                }
                const int device = data.dataDeviceIds.empty()
                    ? currentDevice : data.dataDeviceIds[0];
                if (replayDevice < 0) {
                    replayDevice = device;
                }
                return device == replayDevice;
            };
            for (int layer : fallbackReplayLayers) {
                replayDevice = -1;
                const std::string linear = languagePrefix + "layers." +
                    std::to_string(layer) + ".linear_attn.";
                Data &convolved = capture.linearReplayOutputs[layer];
                Data &coreOutput =
                    capture.linearReplayCoreOutputs[layer];
                const Data &convInput = capture.linearConvInputs[layer];
                const Data &alpha = capture.linearAlphas[layer];
                const Data &beta = capture.linearBetas[layer];
                Data &first = pastKeyValues[layer].first;
                Data &second = pastKeyValues[layer].second;
                Data &convWeight =
                    this->weight[linear + "conv1d.weight"];
                Data &aLog = this->weight[linear + "A_log"];
                Data &dtBias = this->weight[linear + "dt_bias"];
                cudaReplayCandidate = cudaReplayCandidate &&
                    sameReplayDevice(convInput) &&
                    sameReplayDevice(alpha) && sameReplayDevice(beta) &&
                    sameReplayDevice(first) && sameReplayDevice(second) &&
                    sameReplayDevice(checkpoint.linearFirst[layer]) &&
                    sameReplayDevice(*linearStateCheckpoints[layer]) &&
                    sameReplayDevice(convWeight) &&
                    sameReplayDevice(aLog) &&
                    sameReplayDevice(dtBias);
                if (!replayTypesReady) {
                    replayInputType = convInput.dataType;
                    replayGateType = alpha.dataType;
                    replayTypesReady = true;
                } else {
                    cudaReplayCandidate = cudaReplayCandidate &&
                        convInput.dataType == replayInputType &&
                        alpha.dataType == replayGateType;
                }
                replayLayers[replayDevice].push_back(layer);
                replayGroups[replayDevice].push_back({
                    &convInput,
                    &convWeight,
                    &checkpoint.linearFirst[layer],
                    &first,
                    &convolved,
                    &alpha,
                    &beta,
                    &aLog,
                    &dtBias,
                    linearStateCheckpoints[layer],
                    &second,
                    &coreOutput
                });
            }
        }
        if (cudaReplayCandidate) {
            const int qkvChannels =
                2 * this->num_k_heads * this->head_k_dim +
                this->num_v_heads * this->head_v_dim;
            const bool singleDeviceReplay = replayGroups.size() == 1;
            Qwen4CudaDeviceGuard deviceGuard;
            for (auto &group : replayGroups) {
                const int replayDevice = group.first;
                FastllmCudaSetDevice(replayDevice);
                for (auto &item : group.second) {
                    qwen4::PrepareOutput(
                        *item.convolved, DataType::FLOAT32,
                        {1, committedInputs, qkvChannels}, replayDevice);
                    qwen4::PrepareOutput(
                        *item.coreOutput, DataType::FLOAT32,
                        {1, committedInputs,
                         this->num_v_heads * this->head_v_dim},
                        replayDevice);
                }
                auto &workspace = capture.linearReplayWorkspaces[replayDevice];
                if (FastllmCudaQwen4ReplayLinearAttentionBatch(
                        group.second, workspace.pointers, workspace.cache,
                        committedInputs, this->linearConvKernel, true,
                        this->num_k_heads, this->num_v_heads,
                        this->head_k_dim, this->head_v_dim, 1e-6f / this->head_k_dim,
                        singleDeviceReplay, false)) {
                    for (int layer : replayLayers[replayDevice]) {
                        cudaReplayedLayers[layer] = true;
                    }
                }
            }
            if (synchronize || !singleDeviceReplay) {
                // Pipeline stages restore independent recurrent states. Submit
                // every device before waiting; publishing the caches still
                // requires all replay streams to finish, including fallbacks.
                for (const auto &group : replayGroups) {
                    FastllmCudaSetDevice(group.first);
                    FastllmCudaSyncCurrentThreadStream();
                }
            }
        }
#endif
        for (int layer : linearReplayLayers) {
            if (cudaReplayedLayers[layer]) continue;
            ApplyDeviceMap(this->deviceMap, layer + 1, this->block_cnt);
            Qwen4CopyLinearState(checkpoint.linearFirst[layer], pastKeyValues[layer].first);
            if (linearStateCheckpoints[layer] !=
                &pastKeyValues[layer].second) {
                Qwen4CopyLinearState(*linearStateCheckpoints[layer], pastKeyValues[layer].second);
            }
            Data convInput, alpha, beta;
            Split(capture.linearConvInputs[layer], 1, 0,
                  committedInputs, convInput);
            Split(capture.linearAlphas[layer], 1, 0,
                  committedInputs, alpha);
            Split(capture.linearBetas[layer], 1, 0,
                  committedInputs, beta);
            const std::string linear = languagePrefix + "layers." +
                std::to_string(layer) + ".linear_attn.";
            Data convolved, unusedCore;
            fastllm::CausalDepthwiseConv1DPrefill(
                convInput, this->weight[linear + "conv1d.weight"],
                pastKeyValues[layer].first,
                this->linearConvKernel, true, convolved);
            fastllm::GatedDeltaRuleSequence(
                convolved, alpha, beta,
                this->weight[linear + "A_log"],
                this->weight[linear + "dt_bias"],
                pastKeyValues[layer].second,
                this->num_k_heads, this->num_v_heads,
                this->head_k_dim, this->head_v_dim, 1e-6f / this->head_k_dim,
                unusedCore);
        }
        for (int layer : linearReplayLayers) {
            Data &first = pastKeyValues[layer].first;
            Data &second = pastKeyValues[layer].second;
            first.isKVCache = true;
            first.isLinearAttention = true;
            second.isKVCache = true;
            second.isLinearAttention = true;
            first.isLinearAttentionTransposed =
                checkpoint.linearFirst[layer].isLinearAttentionTransposed;
            first.cacheUid = checkpoint.linearFirst[layer].cacheUid;
            first.expansionDims = first.dims;
            if (!checkpoint.deferredRecurrentStorage) {
                second.isLinearAttentionTransposed = checkpoint.linearSecond[layer].isLinearAttentionTransposed;
                second.cacheUid = checkpoint.linearSecond[layer].cacheUid;
                second.expansionDims = checkpoint.linearSecond[layer].expansionDims;
            }
        }

        // Candidate-completed blocks may contain rejected rows. Each pinned
        // mirror waits for its own producer event before truncating below;
        // unrelated expert-admission streams need not be drained.
        RestoreRequestRuntimeCheckpoint(
            state, checkpoint.request, false, synchronize);

        // Only rank zero owns the TP PLE history. PP can reuse the verifier's
        // normalized rows: rollback needs the convolution history, not its
        // output or another embedding lookup and projection.
        if (threadTpRank <= 0) {
            if (!TryCommitPLEPrefix(
                    state, capture.pleNormalized, candidateTokens,
                    committedInputs)) {
                Data committedIds, committedPleInput, unusedPle;
                Split(candidateIds, 1, 0, committedInputs, committedIds);
                Split(capture.pleInput, 1, 0, committedInputs,
                      committedPleInput);
                ApplyDeviceMap(this->deviceMap, this->pleLayer + 1, this->block_cnt);
                RunPLE(committedPleInput, committedIds, state, unusedPle,
                       &candidateTokens);
            }
        } else {
            state.processedTokens.insert(state.processedTokens.end(),
                candidateTokens.begin(), candidateTokens.begin() + committedInputs);
        }


        for (int layer = 0; layer < this->block_cnt; layer++) {
            if (this->IsLinearAttentionLayer(layer)) {
                continue;
            }
            if (TruncateMultimodalHostQsa(state, layer, checkpoint.keyLengths[layer] + committedInputs)) continue;
            if (!rollbackQsaBlock) {
                const int desiredLength =
                    checkpoint.keyLengths[layer] + committedInputs;
                const int desiredTail =
                    desiredLength % this->indexerCompressRatio;
                const int desiredBlocks =
                    desiredLength / this->indexerCompressRatio;
                std::shared_ptr<Data> &tailKeys =
                    state.indexerTailKeyTensors[layer];
                std::shared_ptr<Data> &tailPositions =
                    state.indexerTailPositionTensors[layer];
                std::shared_ptr<Data> &blockKeys =
                    state.indexerBlockKeyTensors[layer];
                AssertInFastLLM(
                    tailKeys != nullptr && tailPositions != nullptr &&
                    (desiredBlocks == 0 || blockKeys != nullptr),
                    "Qwen4-Exp MTP cannot truncate its QSA cache.");
                tailKeys->Resize(
                    {desiredTail, this->indexerHeadDim});
                tailPositions->Resize(tailPositionShape(desiredTail));
                if (blockKeys != nullptr) {
                    blockKeys->Resize(
                        {desiredBlocks, this->indexerHeadDim});
                }
                state.geometricCacheGrowthReadyLayers.insert(layer);
                continue;
            }
            auto captured = capture.qsaRawKeys.find(layer);
            AssertInFastLLM(
                captured != capture.qsaRawKeys.end() &&
                !captured->second.dims.empty(),
                "Qwen4-Exp MTP QSA capture is incomplete.");
            ApplyDeviceMap(this->deviceMap, layer + 1, this->block_cnt);
            auto &sources = qsaSources[layer];
            Data &rawKeyPrefix = sources.keys, &qsaPositions = sources.positions;
#ifdef USE_CUDA
            const Data &capturedKeys = captured->second;
            if (capturedKeys.dataDevice == CUDA && capturedKeys.cudaData &&
                !capturedKeys.multiDeviceData && capturedKeys.dataType == FLOAT32 &&
                capturedKeys.dims.size() == 2 && capturedKeys.strides.size() == 2 &&
                capturedKeys.strides[0] == this->indexerHeadDim && capturedKeys.strides[1] == 1 &&
                capturedKeys.dataDeviceIds.size() == 1) {
                Qwen4BorrowCudaStorage(rawKeyPrefix, capturedKeys);
                rawKeyPrefix.Resize({committedInputs, this->indexerHeadDim});
                const int device = capturedKeys.dataDeviceIds.front();
                auto &devicePositions = qsaDevicePositions[device];
                if (devicePositions.dims.empty()) {
                    devicePositions.CopyFrom(committedPositions);
                    devicePositions.ToDevice(CUDA, std::vector<int>{device});
                }
                Qwen4BorrowCudaStorage(qsaPositions, devicePositions);
            } else
#endif
            {
                Split(captured->second, 0, 0, committedInputs, rawKeyPrefix);
                qsaPositions.CopyFrom(committedPositions);
#ifdef USE_CUDA
                if (rawKeyPrefix.dataDevice == CUDA)
                    qsaPositions.ToDevice(CUDA, rawKeyPrefix.dataDeviceIds);
#endif
            }

            const int ratio = this->indexerCompressRatio;
            const int previousLength = checkpoint.keyLengths[layer];
            const int oldTail = previousLength % ratio;
            const int previousBlocks = previousLength / ratio;
            const int combinedCount = oldTail + committedInputs;
            const int newBlocks = combinedCount / ratio;
            const int desiredTail = combinedCount % ratio;
            const int desiredBlocks = previousBlocks + newBlocks;

            qsaPositions.Reshape(tailPositionShape(committedInputs));
            Data &hostBaseKeys = sources.baseKeys, &hostBasePositions = sources.basePositions;
            const Data *baseKeyData = nullptr;
            const Data *basePositionData = nullptr;
            if (oldTail > 0) {
                auto baseKeys =
                    checkpoint.request.indexerTailKeyTensors.find(layer);
                auto basePositions = checkpoint.request.
                    indexerTailPositionTensors.find(layer);
                if (baseKeys != checkpoint.request.
                        indexerTailKeyTensors.end() &&
                    baseKeys->second != nullptr &&
                    baseKeys->second->dims ==
                        std::vector<int>({oldTail,
                                          this->indexerHeadDim}) &&
                    basePositions != checkpoint.request.
                        indexerTailPositionTensors.end() &&
                    basePositions->second != nullptr &&
                    basePositions->second->dims ==
                        tailPositionShape(oldTail)) {
                    baseKeyData = baseKeys->second.get();
                    basePositionData = basePositions->second.get();
                } else {
                    const auto hostKeysIt = checkpoint.request.
                        indexerRawKeys.find(layer);
                    const auto hostPositionsIt = checkpoint.request.
                        indexerPositions.find(layer);
                    AssertInFastLLM(
                        hostKeysIt != checkpoint.request.indexerRawKeys.end() &&
                        hostPositionsIt != checkpoint.request.
                            indexerPositions.end(),
                        "Qwen4-Exp MTP host QSA tail is unavailable.");
                    const std::vector<float> &hostKeys = hostKeysIt->second;
                    const std::vector<float> &hostPositions =
                        hostPositionsIt->second;
                    const size_t keyOffset =
                        (size_t)(previousLength - oldTail) *
                            this->indexerHeadDim;
                    AssertInFastLLM(
                        hostKeys.size() >= keyOffset +
                            (size_t)oldTail * this->indexerHeadDim &&
                        hostPositions.size() >=
                            (size_t)previousLength,
                        "Qwen4-Exp MTP host QSA tail is incomplete.");
                    Data hostKeyValues(
                        DataType::FLOAT32,
                        {oldTail, this->indexerHeadDim},
                        std::vector<float>(
                            hostKeys.begin() + keyOffset,
                            hostKeys.begin() + keyOffset +
                                (size_t)oldTail *
                                    this->indexerHeadDim));
                    Data hostPositionValues(
                        DataType::FLOAT32, {oldTail},
                        std::vector<float>(
                            hostPositions.begin() +
                                previousLength - oldTail,
                            hostPositions.begin() + previousLength));
                    hostBaseKeys.CopyFrom(hostKeyValues);
                    hostBasePositions.CopyFrom(hostPositionValues);
#ifdef USE_CUDA
                    if (rawKeyPrefix.dataDevice == DataDevice::CUDA) {
                        hostBaseKeys.ToDevice(
                            DataDevice::CUDA,
                            rawKeyPrefix.dataDeviceIds);
                        hostBasePositions.ToDevice(
                            DataDevice::CUDA,
                            rawKeyPrefix.dataDeviceIds);
                    }
#endif
                    baseKeyData = &hostBaseKeys;
                    basePositionData = &hostBasePositions;
                }
            }
#ifdef USE_CUDA
            if (baseKeyData != nullptr &&
                rawKeyPrefix.dataDevice == DataDevice::CUDA) {
                const int currentDevice = FastllmCudaGetDevice();
                const int targetDevice = rawKeyPrefix.dataDeviceIds.empty()
                    ? currentDevice : rawKeyPrefix.dataDeviceIds[0];
                const int baseDevice = baseKeyData->dataDeviceIds.empty()
                    ? currentDevice : baseKeyData->dataDeviceIds[0];
                if (baseKeyData->dataDevice != DataDevice::CUDA ||
                    baseDevice != targetDevice) {
                    hostBaseKeys.CopyFrom(*baseKeyData);
                    hostBasePositions.CopyFrom(*basePositionData);
                    hostBaseKeys.ToDevice(
                        DataDevice::CUDA,
                        rawKeyPrefix.dataDeviceIds);
                    hostBasePositions.ToDevice(
                        DataDevice::CUDA,
                        rawKeyPrefix.dataDeviceIds);
                    baseKeyData = &hostBaseKeys;
                    basePositionData = &hostBasePositions;
                }
            }
#endif

            std::shared_ptr<Data> &blockCache =
                state.indexerBlockKeyTensors[layer];
            AssertInFastLLM(
                desiredBlocks == 0 ||
                (blockCache != nullptr &&
                 blockCache->dims.size() == 2 &&
                 blockCache->dims[0] >= desiredBlocks &&
                 blockCache->dims[1] == this->indexerHeadDim),
                "Qwen4-Exp MTP QSA block prefix is incomplete.");
            if (blockCache != nullptr) {
                blockCache->Resize(
                    {desiredBlocks, this->indexerHeadDim});
            }

            auto appendRange = [&](const Data &source, int start, int end,
                                   std::shared_ptr<Data> &destination,
                                   int rowWidth) {
                if (end <= start) {
                    return;
                }
                Data view;
                view.FakeFrom(
                    source,
                    (size_t)start * rowWidth * sizeof(float));
                view.Resize(rowWidth == 1 ?
                    std::vector<int>({end - start}) :
                    std::vector<int>({end - start, rowWidth}));
                if (destination == nullptr) {
                    destination = std::make_shared<Data>();
                    destination->CopyFrom(view);
                    destination->Expansion(rowWidth == 1 ?
                        std::vector<int>({ratio}) :
                        std::vector<int>({ratio, rowWidth}));
                    destination->Resize(view.dims);
                } else {
                    const int previous = destination->dims.empty() ? 0 : destination->dims[0];
                    const auto oldShape = destination->dims;
                    const bool compact = destination->dataType == FLOAT32 &&
                        source.dataType == FLOAT32 && source.strides.size() == source.dims.size() &&
                        !source.strides.empty() && source.strides[0] == rowWidth &&
                        destination->strides.size() == oldShape.size() && !oldShape.empty() && destination->strides[0] == rowWidth &&
                        Qwen4AxisCapacity(*destination, 0) >= previous + end - start;
                    if (compact) {
                        destination->Resize(rowWidth == 1 ? std::vector<int>{previous + end - start} :
                            std::vector<int>{previous + end - start, rowWidth});
                        if (qsaCopies.AddRange(*destination, (size_t)previous * rowWidth * sizeof(float),
                                source, (size_t)start * rowWidth * sizeof(float),
                                (size_t)(end - start) * rowWidth * sizeof(float))) return;
                        destination->Resize(oldShape);
                    }
                    CatDirect(*destination, view, 0);
                }
            };
            std::shared_ptr<Data> &tailKeyCache =
                state.indexerTailKeyTensors[layer];
            std::shared_ptr<Data> &tailPositionCache =
                state.indexerTailPositionTensors[layer];
            if (tailKeyCache != nullptr) {
                tailKeyCache->Resize({0, this->indexerHeadDim});
            }
            if (tailPositionCache != nullptr) {
                tailPositionCache->Resize(tailPositionShape(0));
            }
            const int tailStart = newBlocks * ratio;
            if (tailStart < oldTail) {
                appendRange(
                    *baseKeyData, tailStart, oldTail,
                    tailKeyCache, this->indexerHeadDim);
                appendRange(
                    *basePositionData, tailStart, oldTail,
                    tailPositionCache, positionWidth);
            }
            const int rawTailStart = std::max(0, tailStart - oldTail);
            appendRange(
                rawKeyPrefix, rawTailStart, committedInputs,
                tailKeyCache, this->indexerHeadDim);
            appendRange(
                qsaPositions, rawTailStart, committedInputs,
                tailPositionCache, positionWidth);
            AssertInFastLLM(
                (desiredTail == 0 ||
                 (tailKeyCache != nullptr &&
                  tailPositionCache != nullptr)) &&
                (tailKeyCache == nullptr ||
                 tailKeyCache->dims == std::vector<int>({
                     desiredTail, this->indexerHeadDim})) &&
                (tailPositionCache == nullptr ||
                 tailPositionCache->dims ==
                     tailPositionShape(desiredTail)),
                "Qwen4-Exp MTP QSA tail rollback failed.");

            // The pinned mirror below owns the complete raw prefix.  Leave
            // host vectors invalidated so a later snapshot/fallback boundary
            // materializes the newly committed length exactly once.
            state.indexerRawKeys[layer].clear();
            state.indexerPositions[layer].clear();
            state.indexerBlockKeys[layer].clear();
#ifdef USE_CUDA
            if (blockCache && (Qwen4IsPagedIndex(*blockCache) || UsesDirectKvMemIndex(state))) {
                state.geometricCacheGrowthReadyLayers.insert(layer);
                continue;
            }
            auto &transfer = GetQsaHostMirror(state, layer);
            transfer->Rollback(previousLength - oldTail, &qsaMirrorBatch);
            if (newBlocks > 0) {
                int queuedRows = previousLength - oldTail;
                const int completeRows = newBlocks * ratio;
                const int baseRows = std::min(oldTail, completeRows);
                if (baseRows > 0) {
                    Data keyView, positionView;
                    keyView.FakeFrom(*baseKeyData, 0);
                    keyView.Resize(
                        {baseRows, this->indexerHeadDim});
                    positionView.FakeFrom(*basePositionData, 0);
                    positionView.Resize({baseRows});
                    transfer->Queue(
                        keyView, positionView, queuedRows,
                        baseRows, this->indexerHeadDim, &qsaMirrorBatch);
                    queuedRows += baseRows;
                }
                const int rawRows = completeRows - baseRows;
                if (rawRows > 0) {
                    Data keyView, positionView;
                    keyView.FakeFrom(rawKeyPrefix, 0);
                    keyView.Resize(
                        {rawRows, this->indexerHeadDim});
                    positionView.FakeFrom(qsaPositions, 0);
                    positionView.Resize({rawRows});
                    transfer->Queue(
                        keyView, positionView, queuedRows,
                        rawRows, this->indexerHeadDim, &qsaMirrorBatch);
                }
            }
#endif
            state.geometricCacheGrowthReadyLayers.insert(layer);
        }
        // Every destination slice is disjoint. Keep the repair ordered before
        // the next checkpoint without one blocking copy per layer and tail.
        qsaCopies.Copy(synchronize);
    }

#ifdef USE_CUDA
    int Qwen4ExpModel::SampleMtpDraftLogits(MtpRuntimeState &state, const Data &shard,
            bool deviceSampling, int sampledTokenOffset, float *embeddingToken, float *peak) {
        // Draw once from the global vocabulary. Rank zero retains the same q row
        // and sampled ID for rejection sampling. Every shard consumes that ID.
        if (threadTpOwner) {
            AssertInFastLLM(!deviceSampling, "Qwen4 TP sampled drafts require a shared token.");
            threadTpOwner->GatherLogits(threadTpRank, shard);
            if (threadTpRank != 0) {
                ++state.proposalCount;
                return threadTpOwner->BroadcastToken(threadTpRank, -1);
            }
        }
        const Data &logits = threadTpOwner ? threadTpOwner->gatheredLogits : shard;
        const int slot = state.proposalCount;
        AssertInFastLLM(!deviceSampling || sampledTokenOffset == slot,
                        "Qwen4-Exp MTP proposal slot is out of sync.");
        AssertInFastLLM(logits.dataDevice == CUDA && logits.cudaData,
                        "Qwen4-Exp sampled MTP proposals require CUDA logits.");
        const int device = logits.dataDeviceIds.empty() ? FastllmCudaGetDevice() : logits.dataDeviceIds.front();
        Qwen4CudaDeviceGuard guard({device});
        const bool subset = !threadTpOwner && mtpDraftSubsetRows.cudaData;
        const int vocab = subset ? mtpDraftSubsetRows.dims[0] : logits.dims.back();
        auto out = state.PrepareDraftOutput(vocab, device, peak);
        if (embeddingToken) out.floatToken = embeddingToken;
        const float *values = static_cast<const float *>(logits.cudaData);
        AssertInFastLLM(subset
            ? (logits.dims.back() == int(mtpDraftSubsetIds.size()) &&
               FastllmCudaMtpSampleDraftSubset(values, static_cast<const int *>(mtpDraftSubsetRows.cudaData),
                                               vocab, state.proposalTemperature, out))
            : FastllmCudaMtpSampleDraftLogits(values, out.logits, out.logsumexp, out.token, out.floatToken,
                                              &state.proposalTemperature, 1, vocab, out.peakProbability),
            "Qwen4-Exp MTP proposal sampling failed.");
        ++state.proposalCount;
        if (deviceSampling) return -1;
        int sampledProposalToken = -1;
        FastllmCudaCopyFromDeviceToHost(&sampledProposalToken, out.token, sizeof(sampledProposalToken));
        return threadTpOwner ? threadTpOwner->BroadcastToken(threadTpRank, sampledProposalToken) : sampledProposalToken;
    }

    FastllmMtpDraftOutput Qwen4ExpModel::MtpRuntimeState::PrepareDraftOutput(int vocab, int device, float *peak) {
        const int capacity = Qwen4MtpDraftsPerStep();
        const int slot = proposalCount;
        AssertInFastLLM(slot >= 0 && slot < capacity,
            "Qwen4-Exp MTP proposal slot is out of sync.");
        if (!peak && collectDraftPeak) {
            AssertInFastLLM(Qwen4PrepareDecodeGraphWorkspace(proposalPeakProbability,
                DataType::FLOAT32, {1}, device), "Qwen4 MTP confidence buffer allocation failed.");
            peak = static_cast<float*>(proposalPeakProbability.cudaData);
        }
        AssertInFastLLM(
            Qwen4PrepareDecodeGraphWorkspace(proposalLogits,
                DataType::FLOAT32, {capacity, vocab}, device) &&
            Qwen4PrepareDecodeGraphWorkspace(proposalLogsumexp,
                DataType::FLOAT32, {capacity}, device) &&
            Qwen4PrepareDecodeGraphWorkspace(sampledTokenIds,
                DataType::INT32, {capacity}, device) &&
            Qwen4PrepareDecodeGraphWorkspace(sampledTokenValues,
                DataType::FLOAT32, {capacity}, device),
            "Qwen4-Exp MTP proposal buffers could not be allocated.");
        return {static_cast<float*>(proposalLogits.cudaData) + size_t(slot) * vocab,
                static_cast<float*>(proposalLogsumexp.cudaData) + slot,
                static_cast<int*>(sampledTokenIds.cudaData) + slot,
                static_cast<float*>(sampledTokenValues.cudaData) + slot, peak};
    }

    float Qwen4ExpModel::MtpRuntimeState::LastProposalPeak() const {
        AssertInFastLLM(proposalCount > 0 && proposalPeakProbability.cudaData,
            "Qwen4 sampled MTP confidence is missing.");
        float peak = 0.f;
        FastllmCudaCopyFromDeviceToHost(&peak, proposalPeakProbability.cudaData, sizeof(peak));
        return peak;
    }

    std::vector<int> Qwen4ExpModel::SampleThreadTpMtpBatch(const std::vector<MtpRuntimeState*> &states,
                                                          const Data &shard, float *peaks) {
        auto &tp = *threadTpOwner;
        tp.GatherLogits(threadTpRank, shard, [&] {
            std::vector<FastllmMtpDraftOutput> outputs(states.size());
            std::vector<float> temperatures(states.size());
            for (size_t i = 0; i < states.size(); ++i) {
                outputs[i] = states[i]->PrepareDraftOutput(tp.vocabSize, tp.devices.front(), peaks ? peaks + i : nullptr);
                temperatures[i] = states[i]->proposalTemperature;
            }
            tp.sharedProposals.resize(states.size());
            AssertInFastLLM(FastllmCudaMtpSampleDraftLogitsBatch(static_cast<const float*>(tp.gatheredLogits.cudaData),
                outputs.data(), temperatures.data(), tp.sharedProposals.data(), int(states.size()), tp.vocabSize),
                "Qwen4 TP batched MTP proposal sampling failed.");
        }, [&] {
#ifndef USE_ROCM
            if (!tp.peerMtp || states.size() != 1 || !qwen4::CanSampleMtpShards(tp.devices, 0)) return false;
            const int world = int(tp.devices.size());
            for (int r = 0; r < world; ++r) {
                const auto range = qwen4_tp::VocabRange(tp.vocabSize, world, r);
                if (tp.shardLogits[r]->Count(0) != size_t(range.second - range.first)) return false;
                tp.draftShards[r] = {static_cast<const float *>(tp.shardLogits[r]->cudaData), range.first};
            }
            const auto out = states.front()->PrepareDraftOutput(tp.vocabSize, tp.devices.front(), peaks);
            tp.sharedProposals.resize(1);
            AssertInFastLLM(FastllmCudaMtpSampleDraftShards(tp.draftShards.data(), world, out,
                states.front()->proposalTemperature, tp.vocabSize, tp.sharedProposals.data()),
                "Qwen4 TP MTP peer sampling failed.");
            return true;
#else
            return false;
#endif
        });
        for (auto *state : states) ++state->proposalCount;
        auto result = tp.sharedProposals;
        tp.Barrier();
        return result;
    }

    bool Qwen4ExpModel::TryRunMtpDraftFullGraph(
            MtpRuntimeState &state, const Data &targetHidden, const Data &inputEmbeds,
            const Data &positions, int segmentKey, bool deviceSampling,
            Data *sampledTokenIds, Data *sampledTokenValues, int sampledTokenOffset,
            Data *nextMultiHidden, float *topProbability, int &token,
            const Data *tokenIds) {
#if defined(USE_NUMAS) && !defined(USE_ROCM)
        const int sequence = targetHidden.dims[1];
        if (!UseFullHybridGraph() ||
            sequence < 1 || sequence > indexerCompressRatio ||
            indexerCompressRatio <= 0 || indexerBudget <= 0 || GetKVCacheInCPU() ||
            state.key.dims.size() != 3 || state.key.dims[1] <= 0 ||
            !state.draftGraphState || mtpMoeWeights.size() <= 2) return false;
        const int device = FastllmCudaGetDevice();
        const int previousLength = state.key.dims[1];
        const bool hybrid = FastllmCudaUseMoeHybrid(mtpMoeWeights.data(), mtpMoeWeights.size());
        if (hybrid && !FastllmCudaNativeMoeGraphOwner(mtpMoeWeights.data(), mtpMoeWeights.size(), 1))
            return false;
        const bool dense = previousLength < indexerBudget;
        const int sparseWidth = dense ? Qwen4DenseGraphWidth(previousLength + sequence,
            indexerBudget + indexerCompressRatio - 1) : indexerBudget + indexerCompressRatio - 1;
        auto &entry = state.draftGraphState->fullSegments[{segmentKey, dense ? -sparseWidth : 0}];
        if (!entry) entry = std::make_unique<MtpDraftCudaGraphState::FullSegment>();
        auto &full = *entry;
        auto &attention = full.attention;
        const bool graphEmbedding = tokenIds != nullptr;
        if (graphEmbedding) {
            if (sequence > (std::numeric_limits<int>::max() - 1) / 2 ||
                !Qwen4PrepareDecodeGraphWorkspace(full.controlInputs, FLOAT32, {2 * sequence + 1}, device)) return false;
            auto bindControl = [&](Data &view, int offset, DataType type, const std::vector<int> &dims) {
                void *pointer = static_cast<uint8_t *>(full.controlInputs.cudaData) + offset * sizeof(float);
                if (view.cudaData == pointer && view.dataType == type && view.dims == dims) return;
                view.FreeSpace();
                Qwen4BorrowCudaStorage(view, full.controlInputs);
                view.cudaData = pointer;
                view.dataType = type; view.UpdateUnitSize(); view.Resize(dims);
                view.expansionDims = dims; view.expansionSize = view.Count(0);
                view.expansionBytes = view.GetBytes();
            };
            bindControl(full.sourceTokenIds, 0, FLOAT32, {1, sequence});
            bindControl(attention.positionIds, sequence, FLOAT32, {1, sequence});
            bindControl(attention.decodeMeta, 2 * sequence, INT32, {1});
        }
        std::vector<uint64_t> signature;
        if (!PrepareFullAttentionGraphStorage(block_cnt, state.key, state.value,
                state.attentionState, sequence, device, &attention.verification, signature)) return false;
        signature.insert(signature.end(), {(uint64_t)sparseWidth, (uint64_t)hybrid,
            (uint64_t)(uintptr_t)(sampledTokenIds ? sampledTokenIds->cudaData : nullptr),
            (uint64_t)(uintptr_t)(sampledTokenValues ? sampledTokenValues->cudaData : nullptr),
            (uint64_t)(deviceSampling ? sampledTokenOffset + 1 : 0),
            (uint64_t)state.sampleProposal, (uint64_t)graphEmbedding});
        if (full.signature != signature) {
            full.graph.Reset();
            for (auto *piece : {&full.prefix, &full.shared, &full.tail})
                state.draftGraphState->DestroySegment(*piece);
            full.signature = signature;
            full.unavailable = false;
        }
        if (full.unavailable) return false;
        attention.device = device;
        if (!Qwen4PrepareDecodeGraphTensor(full.sourceHidden, targetHidden, device) ||
            !Qwen4PrepareDecodeGraphWorkspace(attention.decodeMeta, INT32, {1}, device) ||
            !Qwen4PrepareDecodeGraphWorkspace(full.greedy, FLOAT32, {2}, device)) return false;
        if (graphEmbedding) {
            if (positions.dataDevice != CPU || positions.dataType != FLOAT32 || !positions.cpuData ||
                tokenIds->dataType != FLOAT32 || tokenIds->Count(0) != (uint64_t)sequence ||
                !Qwen4PrepareDecodeGraphWorkspace(full.sourceTokenIds, FLOAT32, {1, sequence}, device) ||
                !Qwen4PrepareDecodeGraphWorkspace(attention.positionIds, FLOAT32, {1, sequence}, device)) return false;
            // The pinned buffer outlives async uploads and is reused only after
            // its producer event, including a subsequent scheduler worker.
            if (full.inputCopied) FastllmCudaEventSynchronize(full.inputCopied);
            const size_t controlCount = (size_t)sequence * 2 + 1;
            if (full.pinnedCapacity < controlCount) {
                FastllmCudaHostFree(full.pinnedInputs);
                full.pinnedInputs = (float *)FastllmCudaHostMalloc(controlCount * sizeof(float));
                full.pinnedCapacity = controlCount;
            }
            if (!full.pinnedInputs) return false;
            std::memcpy(full.pinnedInputs + sequence, positions.cpuData, sequence * sizeof(float));
            const int32_t previous = previousLength;
            std::memcpy(full.pinnedInputs + 2 * sequence, &previous, sizeof(previous));
            int first = 0;
            if (tokenIds->dataDevice == CPU && tokenIds->cpuData)
                std::memcpy(full.pinnedInputs, tokenIds->cpuData, sequence * sizeof(float));
            else {
                if (tokenIds->dataDevice != CUDA || !tokenIds->cudaData || tokenIds->multiDeviceData ||
                    !FastllmCudaCopyFromDeviceToDeviceAsyncCurrentThread(full.sourceTokenIds.cudaData,
                        tokenIds->cudaData, sequence * sizeof(float))) return false;
                first = sequence;
            }
            // Tokens, positions and cache length share one stable upload.
            if (!FastllmCudaCopyFromPinnedHostToDeviceAsyncCurrentThread(
                    static_cast<uint8_t *>(full.controlInputs.cudaData) + first * sizeof(float),
                    full.pinnedInputs + first, (controlCount - first) * sizeof(float))) return false;
            if (!full.inputCopied) full.inputCopied = FastllmCudaEventCreate();
            FastllmCudaEventRecordCurrentThread(full.inputCopied);
        } else {
            if (!Qwen4PrepareDecodeGraphTensor(full.sourceEmbeds, inputEmbeds, device) ||
                !Qwen4PrepareDecodeGraphTensor(attention.positionIds, positions, device)) return false;
            if (!attention.pinnedDecodeMeta)
                attention.pinnedDecodeMeta = (int32_t *)FastllmCudaHostMalloc(sizeof(int32_t));
            if (!attention.pinnedDecodeMeta) return false;
            attention.pinnedDecodeMeta[0] = previousLength;
            AssertInFastLLM(FastllmCudaCopyFromPinnedHostToDeviceAsyncCurrentThread(
                attention.decodeMeta.cudaData, attention.pinnedDecodeMeta, sizeof(int32_t)),
                "Qwen4 draft graph metadata upload failed");
        }
        const int blocks = Qwen4AxisCapacity(*state.attentionState.indexerBlockKeyTensors[block_cnt], 0);
        if (!Qwen4PrepareDecodeGraphWorkspace(attention.qsaScoreWorkspaces[block_cnt], FLOAT32,
                {sequence, blocks}, device) ||
            !Qwen4PrepareDecodeGraphWorkspace(attention.qsaSelectedWorkspaces[block_cnt], INT32,
                {sequence, dense ? 1 : indexerBudget / indexerCompressRatio}, device)) return false;
        if (dense) {
            auto &indices = attention.denseIndices[sparseWidth];
            if (!indices.cudaData) {
                if (!Qwen4PrepareDecodeGraphWorkspace(indices, INT32, {sequence, sparseWidth}, device)) return false;
                std::vector<int32_t> values(sequence * sparseWidth);
                for (size_t i = 0; i < values.size(); ++i) values[i] = i % sparseWidth;
                FastllmCudaCopyFromHostToDevice(indices.cudaData, values.data(), values.size() * sizeof(int32_t));
            }
        }
        auto &rawKeys = attention.verification.qsaRawKeys[block_cnt];
        rawKeys.Resize({sequence, indexerHeadDim});
        const int oldTail = previousLength % indexerCompressRatio;
        // Preserve the old tail only when replay completes a block for the
        // host mirror. This also covers multi-row speculative recovery.
        if (oldTail && sequence >= indexerCompressRatio - oldTail) {
            auto &keys = attention.qsaTailKeySnapshots[block_cnt];
            auto &pos = attention.qsaTailPositionSnapshots[block_cnt];
            if (!Qwen4PrepareDecodeGraphWorkspace(keys, FLOAT32, {indexerCompressRatio, indexerHeadDim}, device) ||
                !Qwen4PrepareDecodeGraphWorkspace(pos, FLOAT32, {indexerCompressRatio}, device)) return false;
            AssertInFastLLM(FastllmCudaCopyFromDeviceToDeviceAsyncCurrentThread(keys.cudaData,
                state.attentionState.indexerTailKeyTensors[block_cnt]->cudaData,
                oldTail * indexerHeadDim * sizeof(float)) &&
                FastllmCudaCopyFromDeviceToDeviceAsyncCurrentThread(pos.cudaData,
                state.attentionState.indexerTailPositionTensors[block_cnt]->cudaData, oldTail * sizeof(float)),
                "Qwen4 draft QSA snapshot failed");
        }
        const bool subset = state.sampleProposal ? !threadTpOwner : !deviceSampling;
        if (subset) PrepareMtpDraftSubsetHead();
        const bool useSubset = subset && !mtpDraftSubsetIds.empty();
        if (!useSubset) PrepareMtpDraftLmHeadWeight();
        const std::string prefix = "mtp.layers.0.";
        auto runPrefix = [&] {
            if (graphEmbedding) Embedding(full.sourceTokenIds,
                weight[languagePrefix + "embed_tokens.weight"], full.sourceEmbeds);
            Data normEmbeds, projectedEmbeds, normHidden, projectedHidden;
            Data attentionInput, attentionInjection, attentionOutput;
            RMSNorm(full.sourceEmbeds, weight["mtp.pre_fc_norm_embedding.weight"], rms_norm_eps, normEmbeds);
            Linear(normEmbeds, weight["mtp.fc_embedding.weight"], Data(), projectedEmbeds);
            RMSNorm(full.sourceHidden, weight["mtp.pre_fc_norm_hidden.weight"], rms_norm_eps, normHidden);
            normHidden.Reshape({1, sequence * hcCount, embed_dim});
            Linear(normHidden, weight["mtp.fc_hidden.weight"], Data(), projectedHidden);
            projectedHidden.Reshape({1, sequence, hcCount, embed_dim});
            projectedEmbeds.Reshape({1, sequence, 1, embed_dim});
            Qwen4CastLike(projectedEmbeds, projectedHidden);
            RepeatAddTo(projectedHidden, projectedEmbeds, 2, hcCount);
            projectedHidden.Reshape({1, sequence, hcCount * embed_dim});
            HyperRead(projectedHidden,prefix+"attn_hyper_connection.",attentionInput,&attentionInjection,nullptr,nullptr,nullptr,dataType);
            AssertInFastLLM(RunFullAttentionGraph(block_cnt, prefix + "self_attn.", attentionInput,
                state.key, state.value, state.attentionState, &attention, device, sparseWidth,
                dense, false, &attention.verification, attentionOutput), "Qwen4 draft graph attention failed");
            Data lastHidden, lastAttention, lastInjection;
            const Data *hidden = &projectedHidden, *output = &attentionOutput, *injection = &attentionInjection;
            if (sequence > 1) {
                Split(projectedHidden, 1, sequence - 1, sequence, lastHidden);
                Split(attentionOutput, 1, sequence - 1, sequence, lastAttention);
                Split(attentionInjection, 1, sequence - 1, sequence, lastInjection);
                hidden = &lastHidden; output = &lastAttention; injection = &lastInjection;
            }
            HyperRead(*hidden,prefix+"mlp_hyper_connection.",full.mlpInput,&full.mlpInjection,
                output,injection,&full.afterAttention);
            if (hybrid) {
                Data flattened, router;
                flattened.FakeFrom(full.mlpInput, 0); flattened.Resize({1, embed_dim});
                Linear(flattened, weight[prefix + "mlp.gate.weight"], Data(), router);
                ToDataType(router, FLOAT32);
                SelectMoEExperts(router, full.moe.index, full.moe.score);
            }
        };
        auto runShared = [&] {
            Data input, gateUp, hidden, gate, projected;
            input.FakeFrom(full.mlpInput, 0); input.Resize({1, embed_dim});
            RunSharedExpert(prefix + "mlp.", input, gateUp, hidden, gate, projected);
            ToDataType(projected, full.moe.result.sharedOutput, FLOAT32);
        };
        auto runTail = [&] {
            if (hybrid) {
                full.moeOutput.Reshape({1, 1, embed_dim});
                full.moe.result.sharedOutput.Reshape({1, 1, embed_dim});
                AddTo(full.moeOutput, full.moe.result.sharedOutput);
            } else RunMoE(draftMoePlan, full.mlpInput, full.moeOutput);
            Data sampleHidden, top;
            HyperRead(full.afterAttention,"mtp.hyper_connection_mixer.",sampleHidden,nullptr,
                &full.moeOutput,&full.mlpInjection,&full.multiHidden);
            ProjectMtpDraftLogits(sampleHidden, useSubset, full.logits);
            if (state.sampleProposal) return;
            if (deviceSampling) {
                AssertInFastLLM(FastllmCudaGreedySamplingWithFloatOutput((float *)full.logits.cudaData,
                    (int *)sampledTokenIds->cudaData + sampledTokenOffset,
                    (float *)sampledTokenValues->cudaData + sampledTokenOffset, 1, full.logits.dims.back()),
                    "Qwen4 draft graph device sampling failed");
            } else {
                TopK(full.logits, top, 1);
                AssertInFastLLM(FastllmCudaQwen4TopProbabilityFromTopK((float *)full.logits.cudaData,
                    (float *)full.greedy.cudaData, full.logits.dims.back(), (float *)top.cudaData),
                    "Qwen4 draft graph sampling failed");
            }
        };
        if (full.graph) {
            AssertInFastLLM(full.graph.Launch(), "Qwen4 draft full graph replay failed");
        } else {
            // Capture all GPU work, including QSA and selection. Host experts
            // are replaced by the same mailbox child graph as target decode.
            state.draftGraphState->RunPrefix(full.prefix, runPrefix, true);
            if (hybrid) {
                auto shared = [&] { state.draftGraphState->RunPrefix(full.shared, runShared, true); };
                Data output;
                full.moe.outputTarget = &full.moeOutput;
                RunMoE(draftMoePlan, full.mlpInput, output, false, nullptr, &full.moe, shared);
                AssertInFastLLM(full.moe.result.sharedDeferred && !full.moe.result.peerOutput &&
                    Qwen4PrepareDecodeGraphTensor(full.moeOutput, output, device),
                    "Qwen4 draft graph requires an owned hybrid MoE output");
            }
            state.draftGraphState->RunPrefix(full.tail, runTail, true);
            if (full.prefix.captured && full.tail.captured && (!hybrid || full.shared.captured)) {
                FastllmCudaSyncCurrentThreadStream();
                std::vector<const void *> children{full.prefix.graph};
                std::vector<void *> handles;
                if (hybrid) {
                    Data input;
                    input.FakeFrom(full.mlpInput, 0); input.Resize({1, embed_dim});
                    const void *storage = full.moeOutput.cudaData;
                    void *child = nullptr;
                    void *handle = FastllmCudaCreateNativeMoeFullGraph(input, full.moe.index, full.moe.score,
                        full.moeOutput, mtpMoeWeights.data(), mtpMoeWeights.size(), block_cnt,
                        full.shared.graph, &child);
                    AssertInFastLLM(storage == full.moeOutput.cudaData,
                        "Qwen4 draft mailbox graph replaced its captured output");
                    full.moeOutput.Reshape({1, 1, embed_dim});
                    if (handle) handles.push_back(handle);
                    if (child) children.push_back(child);
                    full.unavailable = !handle || !child;
                }
                children.push_back(full.tail.graph);
                if (full.unavailable) {
                    for (void *handle : handles) FastllmCudaReleaseNativeMoeFullGraph(handle);
                } else full.unavailable = !full.graph.Compose(children, std::move(handles));
                if (full.unavailable) {
                    FastllmCudaClearThreadError(); FastllmCudaClearGraphError();
                    std::fprintf(stderr, "[Fastllm] Qwen4 draft full graph unavailable: cuda:%d rows=%d slot=%d.\n",
                        device, sequence, segmentKey);
                } else std::fprintf(stderr, "[Fastllm] Qwen4 draft full graph ready: cuda:%d rows=%d slot=%d dense=%d.\n",
                    device, sequence, segmentKey, int(dense));
            }
        }
        const int length = previousLength + sequence;
        const int completed = ((oldTail + sequence) / indexerCompressRatio) * indexerCompressRatio;
        auto &request = state.attentionState;
        if (completed && !UsesDirectKvMemIndex(request) &&
            !Qwen4IsPagedIndex(*request.indexerBlockKeyTensors[block_cnt])) {
            int queued = previousLength - oldTail;
            auto &transfer = request.indexerHostMirrorTransfers[block_cnt];
            if (oldTail) {
                Data keys, pos;
                keys.FakeFrom(attention.qsaTailKeySnapshots[block_cnt], 0); keys.Resize({oldTail, indexerHeadDim});
                pos.FakeFrom(attention.qsaTailPositionSnapshots[block_cnt], 0); pos.Resize({oldTail});
                transfer->Queue(keys, pos, queued, oldTail, indexerHeadDim);
                queued += oldTail;
            }
            const int rows = completed - oldTail;
            if (rows) {
                Data keys, pos;
                keys.FakeFrom(rawKeys, 0); keys.Resize({rows, indexerHeadDim});
                pos.FakeFrom(attention.positionIds, 0); pos.Resize({rows});
                transfer->Queue(keys, pos, queued, rows, indexerHeadDim);
            }
        }
        Qwen4ResizeKVCache(state.key, length); Qwen4ResizeKVCache(state.value, length);
        request.geometricCacheGrowthReadyLayers.insert(block_cnt);
        request.indexerTailKeyTensors[block_cnt]->Resize({length % indexerCompressRatio, indexerHeadDim});
        request.indexerTailPositionTensors[block_cnt]->Resize({length % indexerCompressRatio});
        request.indexerBlockKeyTensors[block_cnt]->Resize({length / indexerCompressRatio, indexerHeadDim});
        if (nextMultiHidden) {
            nextMultiHidden->FreeSpace(); Qwen4BorrowCudaStorage(*nextMultiHidden, full.multiHidden);
        }
        token = -1;
        if (state.sampleProposal) {
            token = SampleMtpDraftLogits(state, full.logits, deviceSampling, sampledTokenOffset);
        } else if (!deviceSampling) {
            float result[2];
            FastllmCudaCopyFromDeviceToHost(result, full.greedy.cudaData, sizeof(result));
            token = int(result[0] + 1e-3f);
            if (useSubset) {
                AssertInFastLLM(token >= 0 && token < int(mtpDraftSubsetIds.size()), "MTP draft graph token out of range");
                token = mtpDraftSubsetIds[token];
            }
            if (topProbability) *topProbability = result[1];
        }
        return true;
#else
        return false;
#endif
    }
#endif

    void Qwen4ExpModel::RunMtpEmbedding(const Data &tokenIds, Data &embeddings) {
        auto &embeddingWeight = this->weight[languagePrefix + "embed_tokens.weight"];
#ifdef USE_CUDA
        // Target and draft share the embedding table. Query its resident PP
        // device, then transfer only the selected rows to the draft device.
        // Moving the table here makes every verification move it back again.
        if (!threadTpState && threadTpRank < 0 && deviceMap.size() > 1 &&
            embeddingWeight.dataDevice == CUDA && embeddingWeight.cudaData &&
            !embeddingWeight.multiDeviceData && embeddingWeight.dataDeviceIds.size() == 1) {
            std::map<int, int> ratios;
            const auto placement = SelectDeviceFromMap(deviceMap, block_cnt, block_cnt);
            const auto devices = ParseDeviceIds(placement, "cuda", ratios);
            if (devices.size() == 1 && devices.front() != embeddingWeight.dataDeviceIds.front()) {
                const int owner = embeddingWeight.dataDeviceIds.front(), draft = devices.front();
                // Device-generated token IDs can be borrowed slices. Own the
                // tiny input before transferring it across devices.
                Data ids;
                ids.CopyFrom(tokenIds);
                ids.ToDevice(CPU);
                ApplyDeviceMap({{"cuda:" + std::to_string(owner), 1}}, 1, 1);
                FastllmCudaSetDevice(owner);
                Embedding(ids, embeddingWeight, embeddings);
                FastllmCudaSyncCurrentThreadStream();
                embeddings.ToDevice(CUDA, std::vector<int>{draft});
                ApplyDeviceMap(deviceMap, block_cnt, block_cnt);
                FastllmCudaSetDevice(draft);
                return;
            }
        }
#endif
        Embedding(tokenIds, embeddingWeight, embeddings);
    }

    int Qwen4ExpModel::RunMtpDraft(
            MtpRuntimeState &state,
            const Data &targetHiddenStates,
            const std::vector<int> &inputTokens,
            const std::vector<int> &positions,
            Data *nextMultiHidden,
            bool sampleToken,
            const Data *deviceTokenIds,
            Data *sampledTokenIds,
            Data *sampledTokenValues,
            int sampledTokenOffset,
            float *topProbability,
            std::mutex *embeddingMutex) {
        // Rejection replay can finish on an earlier pipeline device.
        ApplyDeviceMap(this->deviceMap, this->block_cnt, this->block_cnt);
        const int sequence = (int)inputTokens.size();
        AssertInFastLLM(
            sequence > 0 && (positions.size() == inputTokens.size() || positions.size() == 3 * inputTokens.size()) &&
            targetHiddenStates.dims.size() == 3 &&
            targetHiddenStates.dims[0] == 1 &&
            targetHiddenStates.dims[1] == sequence &&
            targetHiddenStates.dims[2] == this->hcCount * this->embed_dim,
            "Qwen4-Exp MTP received misaligned target states.");

        std::vector<float> tokenValues(sequence);
        const int axes = positions.size() / sequence;
        std::vector<float> positionValues(positions.size());
        for (int i = 0; i < sequence; i++) {
            tokenValues[i] = (float)inputTokens[i];
            for (int axis = 0; axis < axes; ++axis)
                positionValues[axis * sequence + i] = positions[i * axes + axis];
        }
        Data hostTokenIds(
            DataType::FLOAT32, {1, sequence}, tokenValues);
        Data tokenIdsView;
        Data *tokenIds = &hostTokenIds;
        if (deviceTokenIds != nullptr) {
            AssertInFastLLM(
                sequence == 1 &&
                deviceTokenIds->dataType == DataType::FLOAT32 &&
                deviceTokenIds->dataDevice == DataDevice::CUDA &&
                deviceTokenIds->cudaData != nullptr &&
                deviceTokenIds->Count(0) >= 1,
                "Qwen4-Exp MTP received an invalid device token.");
            tokenIdsView.FakeFrom(*deviceTokenIds, 0);
            tokenIdsView.Resize({1, 1});
            tokenIdsView.dataDeviceIds = deviceTokenIds->dataDeviceIds;
            tokenIds = &tokenIdsView;
        }
        Data mtpPositionIds(
            DataType::FLOAT32, {axes, sequence}, positionValues);

        MtpDraftCudaGraphState::Segment *draftGraphSegment = nullptr;
        std::unique_lock<std::mutex> draftGraphLock;
        bool deviceSampling = false;
        bool hybridDraftGraph = false;
#ifdef USE_CUDA
        deviceSampling = sampleToken && sampledTokenOffset >= 0 &&
            sampledTokenIds != nullptr && sampledTokenValues != nullptr &&
            sampledTokenIds->dataDevice == DataDevice::CUDA &&
            sampledTokenIds->dataType == DataType::INT32 &&
            sampledTokenIds->cudaData != nullptr &&
            sampledTokenIds->Count(0) > (uint64_t)sampledTokenOffset &&
            sampledTokenValues->dataDevice == DataDevice::CUDA &&
            sampledTokenValues->dataType == DataType::FLOAT32 &&
            sampledTokenValues->cudaData != nullptr &&
            sampledTokenValues->Count(0) > (uint64_t)sampledTokenOffset;
        // Mixed TP retains its collective tail boundaries even when this
        // particular draft group is resident. Placement alone is not proof
        // that a full graph is supported by every participating rank.
        const bool gpuDraftPolicy = draftMoePlan.backend == ExecutionMode::Gpu &&
            (threadTpRank < 0 || Qwen4ResidentExperts::Mode(this) == ExecutionMode::Gpu);
        const auto draftPolicy = gpuDraftPolicy
            ? GpuDraftGraphPolicy(sequence) : HybridDraftGraphPolicy(sequence);
        const bool deviceDraftGraph = draftPolicy.device;
        hybridDraftGraph = draftPolicy.hybrid;
        const bool fullHybridGraph = UseFullHybridGraph();
        const bool draftGraphEligible = ThreadTpAllTrue(
            // The full forward graph publishes logits; sampled proposals
            // still run fresh RNG and temperature handling after every replay.
            GetFastllmEnv().cudaGraph && !state.attentionState.UsesMediaPositions() && sampleToken && (!state.sampleProposal || fullHybridGraph || draftPolicy.tp) &&
            (draftPolicy.device || draftPolicy.tp || draftPolicy.hybrid) &&
            targetHiddenStates.dataDevice == DataDevice::CUDA &&
            targetHiddenStates.cudaData != nullptr &&
            std::getenv("FASTLLM_CUDA_SYNC") == nullptr &&
            std::getenv("FASTLLM_PRINT_PROFILE") == nullptr &&
            Qwen4TensorDumpDirectory() == nullptr &&
            Qwen4CudaOnlyDeviceMap(this->deviceMap) &&
            draftPolicy.placementCompatible);
        if (draftGraphEligible) {
            // Pipeline inputs may still belong to an earlier stage. The tail
            // graph owns the draft weights' device; projections move inputs
            // there before graphInputReady validates its captured buffers.
            const auto draftDevices = deviceDraftGraph
                ? this->mtpMoeWeights[2]->dataDeviceIds
                : fullHybridGraph ? std::vector<int>{FastllmCudaGetDevice()}
                                  : targetHiddenStates.dataDeviceIds;
            const int device = draftDevices.empty()
                ? FastllmCudaGetDevice() : draftDevices[0];
            if (device >= 0) {
                if (state.draftGraphState == nullptr) {
                    state.draftGraphState =
                        std::make_shared<MtpDraftCudaGraphState>();
                }
                draftGraphLock = std::unique_lock<std::mutex>(
                    state.draftGraphState->mutex);
                if (state.draftGraphState->device != device) {
                    state.draftGraphState->Reset(device);
                }
                // Device chaining writes a different proposal slot at each
                // step. Keep separate graphs instead of recapturing row 1.
                const int segmentKey = -sequence -
                    4 * (deviceSampling ? sampledTokenOffset + 1 : 0);
                draftGraphSegment = &state.draftGraphState->segments[segmentKey];
            }
        }
#endif

        Data inputEmbeds;
#ifdef USE_CUDA
        const Data &embeddingWeight = this->weight[languagePrefix + "embed_tokens.weight"];
        if (draftGraphSegment && fullHybridGraph && !embeddingMutex &&
            embeddingWeight.dataDevice == CUDA && embeddingWeight.cudaData &&
            !embeddingWeight.multiDeviceData && embeddingWeight.dataDeviceIds ==
                std::vector<int>{state.draftGraphState->device}) {
            int fullGraphToken = -1;
            const int key = -sequence - 4 * (deviceSampling ? sampledTokenOffset + 1 : 0);
            if (TryRunMtpDraftFullGraph(state, targetHiddenStates, inputEmbeds, mtpPositionIds,
                    key, deviceSampling, sampledTokenIds, sampledTokenValues, sampledTokenOffset,
                    nextMultiHidden, topProbability, fullGraphToken, tokenIds)) return fullGraphToken;
        }
#endif
        {
            // The draft and the first PP stage share the CPU embedding pool.
            std::unique_lock<std::mutex> lock;
            if (embeddingMutex) lock = std::unique_lock<std::mutex>(*embeddingMutex);
            RunMtpEmbedding(*tokenIds, inputEmbeds);
        }

#ifdef USE_CUDA
        if (draftGraphSegment && fullHybridGraph) {
            const int device = state.draftGraphState->device;
            inputEmbeds.ToDevice(CUDA, std::vector<int>{device});
            mtpPositionIds.ToDevice(CUDA, std::vector<int>{device});
            int fullGraphToken = -1;
            const int key = -sequence - 4 * (deviceSampling ? sampledTokenOffset + 1 : 0);
            if (TryRunMtpDraftFullGraph(state, targetHiddenStates, inputEmbeds, mtpPositionIds,
                    key, deviceSampling, sampledTokenIds, sampledTokenValues, sampledTokenOffset,
                    nextMultiHidden, topProbability, fullGraphToken)) return fullGraphToken;
            if (state.sampleProposal) {
                draftGraphSegment = nullptr;
                hybridDraftGraph = false;
            }
        }
#endif

        // The embedding lookup stays eager: its device cache is shared with
        // the target model. Stable copies let the pure projection/hyperconnection
        // prefix replay independently of attention's changing KV metadata.
        MtpDraftCudaGraphState::Segment *prefixSegment = nullptr;
#ifdef USE_CUDA
        if (draftGraphSegment && threadTpRank < 0 && !hybridDraftGraph) {
            const int key = sequence + 4 * (deviceSampling ? sampledTokenOffset + 1 : 0);
            auto &prefix = state.draftGraphState->segments[key];
            const int device = state.draftGraphState->device;
            // CPU embedding lookup is also supported. Its small upload belongs
            // outside capture, before the prefix's stable device input copy.
            inputEmbeds.ToDevice(DataDevice::CUDA, std::vector<int>{device});
            if (Qwen4PrepareDecodeGraphTensor(prefix.sourceEmbeds, inputEmbeds, device) &&
                Qwen4PrepareDecodeGraphTensor(prefix.sourceHidden, targetHiddenStates, device)) {
                const std::vector<uint64_t> signature = {
                    (uint64_t)(uintptr_t)prefix.sourceEmbeds.cudaData,
                    (uint64_t)(uintptr_t)prefix.sourceHidden.cudaData,
                    (uint64_t)prefix.sourceEmbeds.dataType,
                    (uint64_t)prefix.sourceHidden.dataType,
                    prefix.sourceEmbeds.Count(0), prefix.sourceHidden.Count(0)};
                if (prefix.inputSignature != signature) {
                    state.draftGraphState->DestroySegment(*draftGraphSegment);
                    state.draftGraphState->DestroySegment(prefix);
                    prefix.projectedHidden.FreeSpace();
                    prefix.attentionInput.FreeSpace();
                    prefix.attentionInjection.FreeSpace();
                    prefix.inputSignature = signature;
                }
                prefixSegment = &prefix;
            }
        }
#endif
        const Data &prefixEmbeds = prefixSegment ? prefixSegment->sourceEmbeds : inputEmbeds;
        const Data &prefixHidden = prefixSegment ? prefixSegment->sourceHidden : targetHiddenStates;
        Data localProjectedHidden, localAttentionInput, localAttentionInjection;
        Data &projectedHidden = prefixSegment ? prefixSegment->projectedHidden :
            draftGraphSegment ? draftGraphSegment->projectedHidden : localProjectedHidden;
        Data &attentionInput = prefixSegment ? prefixSegment->attentionInput : localAttentionInput;
        Data &attentionInjection = prefixSegment ? prefixSegment->attentionInjection :
            draftGraphSegment ? draftGraphSegment->attentionInjection : localAttentionInjection;
        const std::string layerPrefix = "mtp.layers.0.";
        const std::string attentionHyperPrefix = layerPrefix + "attn_hyper_connection.";
        auto runPrefix = [&] {
            Data normalizedEmbeds, projectedEmbeds, normalizedHidden;
            RMSNorm(prefixEmbeds,
                    this->weight["mtp.pre_fc_norm_embedding.weight"],
                    this->rms_norm_eps, normalizedEmbeds);
            Linear(normalizedEmbeds, this->weight["mtp.fc_embedding.weight"], Data(), projectedEmbeds);
            RMSNorm(prefixHidden,
                    this->weight["mtp.pre_fc_norm_hidden.weight"],
                    this->rms_norm_eps, normalizedHidden);
            normalizedHidden.Reshape({1, sequence * this->hcCount, this->embed_dim});
            Linear(normalizedHidden, this->weight["mtp.fc_hidden.weight"], Data(), projectedHidden);
            projectedHidden.Reshape({1, sequence, this->hcCount, this->embed_dim});
            projectedEmbeds.Reshape({1, sequence, 1, this->embed_dim});
            Qwen4CastLike(projectedEmbeds, projectedHidden);
            RepeatAddTo(projectedHidden, projectedEmbeds, 2, this->hcCount);
            projectedHidden.Reshape({1, sequence, this->hcCount * this->embed_dim});
            // The projection has consumed normalizedHidden. Reuse the same
            // wide scratch for the draft attention norm during prompt fill.
            Data separateNorm;
            Data &attentionNorm = !sampleToken && !nextMultiHidden &&
                normalizedHidden.dataType == projectedHidden.dataType &&
                normalizedHidden.dataDevice == projectedHidden.dataDevice &&
                normalizedHidden.dataDeviceIds == projectedHidden.dataDeviceIds
                ? normalizedHidden : separateNorm;
            GroupedRMSNorm(projectedHidden,
                this->weight[attentionHyperPrefix + "hc_norm.weight"], attentionNorm);
            HyperMixNormalized(attentionNorm, attentionHyperPrefix, attentionInput, &attentionInjection);
        };
        if (prefixSegment) {
            const bool wasCaptured = prefixSegment->captured;
            state.draftGraphState->RunPrefix(*prefixSegment, runPrefix,
                !state.attentionState.decodeGraphsFrozen);
            if (!wasCaptured && prefixSegment->captured) {
                // Capturing this prefix reserves its temporary pool buffers.
                // Warm the tail again with those reservations in place before
                // capturing it; its previous warmup could reuse the same blocks.
                state.draftGraphState->DestroySegment(*draftGraphSegment);
            }
        } else runPrefix();

        mtpPositionIds.ToDevice(
            attentionInput.dataDevice,
            attentionInput.dataDeviceIds);
        Data localAttentionOutput;
        Data &attentionOutput = draftGraphSegment == nullptr
            ? localAttentionOutput : draftGraphSegment->attentionOutput;
        // MTP rows are contiguous. The same empty mask as target prefill
        // selects bottom-right causal attention below the QSA budget too.
        Data mtpAttentionMask;
        RunFullAttentionWithPrefix(
            this->block_cnt, layerPrefix + "self_attn.",
            attentionInput, mtpAttentionMask, mtpPositionIds, true,
            state.key, state.value, state.attentionState,
            attentionOutput);

        // Prompt-only draft calls need just the attention/KV state. Later
        // proposals consume only the final row of a committed target prefix;
        // the draft's MoE and hyperconnections do not carry recurrent state.
        if (!sampleToken && nextMultiHidden == nullptr) return -1;
        Data lastProjected, lastAttention, lastInjection;
        const Data *postProjected = &projectedHidden;
        const Data *postAttention = &attentionOutput;
        const Data *postInjection = &attentionInjection;
        if (sequence > 1) {
            Split(projectedHidden, 1, sequence - 1, sequence, lastProjected);
            Split(attentionOutput, 1, sequence - 1, sequence, lastAttention);
            Split(attentionInjection, 1, sequence - 1, sequence, lastInjection);
            postProjected = &lastProjected;
            postAttention = &lastAttention;
            postInjection = &lastInjection;
        }

#ifdef USE_CUDA
        if (draftGraphSegment != nullptr) {
            const int device = state.draftGraphState->device;
            auto graphInputReady = [&](const Data &data) {
                return data.dataDevice == DataDevice::CUDA &&
                    data.cudaData != nullptr && !data.multiDeviceData &&
                    (data.dataDeviceIds.empty() ||
                     data.dataDeviceIds[0] == device);
            };
            if (!ThreadTpAllTrue(graphInputReady(projectedHidden) &&
                graphInputReady(attentionOutput) &&
                graphInputReady(attentionInjection))) {
                draftGraphSegment = nullptr;
            }
        }
#endif

        bool graphHostSampling = false;
#ifdef USE_CUDA
        graphHostSampling = draftGraphSegment != nullptr &&
            (threadTpRank < 0 || threadTpOwner->vocabSize > 0) &&
            !deviceSampling && topProbability != nullptr &&
            Qwen4PrepareDecodeGraphWorkspace(draftGraphSegment->greedyOutput,
                DataType::FLOAT32, {threadTpRank >= 0 ? 3 : 2}, state.draftGraphState->device);
#endif
        const std::string mlpHyperPrefix =
            layerPrefix + "mlp_hyper_connection.";
        const std::string finalPrefix = "mtp.hyper_connection_mixer.";
        const bool graphAfterMoe = hybridDraftGraph && draftGraphSegment != nullptr;
        // The local sampler expands proposal scores back to target token ids.
        // TP sampling and device-chained greedy top-1 still need the full head.
        const bool subsetEligible = sampleToken && (state.sampleProposal
            ? !threadTpOwner : (!deviceSampling && (threadTpRank < 0 || !mtpDraftSubsetIds.empty())));
        if (subsetEligible) PrepareMtpDraftSubsetHead();
        const bool useDraftSubset = subsetEligible && !mtpDraftSubsetIds.empty();
        auto mapDraftToken = [&](int token) {
            if (!useDraftSubset) return token;
            AssertInFastLLM(token >= 0 && token < int(mtpDraftSubsetIds.size()),
                "MTP draft vocabulary result is out of range.");
            return mtpDraftSubsetIds[token];
        };
        Data localAfterAttention, mlpNorm, mlpInput, localMlpInjection, localMlpOutput;
        Data &afterAttention = graphAfterMoe
            ? draftGraphSegment->tailHidden : localAfterAttention;
        Data &mlpInjection = graphAfterMoe
            ? draftGraphSegment->tailInjection : localMlpInjection;
        Data &mlpOutput = graphAfterMoe
            ? draftGraphSegment->tailBranchOutput : localMlpOutput;
        Data localMultiHidden, finalNorm, sampleHidden;
        Data localLogits, top, tpCandidates;
        Data &logits = draftGraphSegment == nullptr
            ? localLogits : draftGraphSegment->logits;
        Data &multiHidden = draftGraphSegment != nullptr
            ? draftGraphSegment->multiHidden
            : (nextMultiHidden != nullptr
                ? *nextMultiHidden : localMultiHidden);

        auto runDraftMoe = [&]() {
            HyperCombineRMSNorm(
                *postProjected, *postAttention, *postInjection,
                this->weight[mlpHyperPrefix + "hc_norm.weight"],
                afterAttention, mlpNorm);
            HyperMixNormalized(mlpNorm, mlpHyperPrefix,
                               mlpInput, &mlpInjection);
            RunMoE(draftMoePlan, mlpInput, mlpOutput);
        };
        // Host expert dispatch stays eager; its outputs have stable storage
        // so the remaining GPU-only draft tail can be captured independently.
        if (graphAfterMoe) runDraftMoe();
        auto runPostAttention = [&]() -> bool {
            if (!graphAfterMoe) runDraftMoe();
            HyperCombineRMSNorm(
                afterAttention, mlpOutput, mlpInjection,
                this->weight[finalPrefix + "hc_norm.weight"],
                multiHidden, finalNorm);
            HyperMixNormalized(
                finalNorm, finalPrefix, sampleHidden, nullptr);
            if (!sampleToken) {
                return false;
            }

            if (!useDraftSubset) PrepareMtpDraftLmHeadWeight();
            ProjectMtpDraftLogits(sampleHidden, useDraftSubset, logits);
#ifdef USE_CUDA
            // Capture only the shard logits. Each replay gets a fresh global draw.
            if (state.sampleProposal) return true;
            if (deviceSampling && logits.dataDevice == DataDevice::CUDA &&
                logits.dataType == DataType::FLOAT32 && logits.cudaData != nullptr) {
                int *sampledId = reinterpret_cast<int *>(
                    sampledTokenIds->cudaData) + sampledTokenOffset;
                float *sampledValue = reinterpret_cast<float *>(
                    sampledTokenValues->cudaData) + sampledTokenOffset;
#ifndef USE_ROCM
                if (threadTpRank >= 0) {
                    auto &tp = *threadTpOwner;
                    const int device = tp.devices[threadTpRank];
                    TopK(logits, top, 1);
                    AssertInFastLLM(Qwen4PrepareDecodeGraphWorkspace(
                        tpCandidates, DataType::FLOAT32,
                        {(int)tp.devices.size(), 2}, device),
                        "Qwen4 TP draft candidates could not be allocated.");
                    const bool capturing = FastllmCudaGraphIsCapturingFast();
                    if (!capturing) tp.Barrier();
                    const bool gathered = FastllmNcclAllGather(
                        top.cudaData, tpCandidates.cudaData, 2,
                        DataType::FLOAT32, device);
                    if (!capturing) tp.Barrier();
                    AssertInFastLLM(gathered && FastllmCudaQwen4MergeTpGreedy(
                        reinterpret_cast<const float *>(tpCandidates.cudaData),
                        sampledId, sampledValue, tp.vocabSize, tp.devices.size()),
                        "Qwen4 TP draft device sampling failed.");
                    return true;
                }
#endif
                if (FastllmCudaGreedySamplingWithFloatOutput(
                        reinterpret_cast<float *>(logits.cudaData),
                        sampledId, sampledValue, 1,
                        logits.dims.back())) {
                    return true;
                }
            }
            if (graphHostSampling) {
                if (FastllmCudaGraphIsCapturingFast() &&
                    (FastllmCudaGetThreadError() || FastllmCudaGetGraphError())) return false;
                TopK(logits, top, 1);
                if (FastllmCudaGraphIsCapturingFast() &&
                    (FastllmCudaGetThreadError() || FastllmCudaGetGraphError())) return false;
                AssertInFastLLM(FastllmCudaQwen4TopProbabilityFromTopK(
                    (const float *)logits.cudaData,
                    (float *)draftGraphSegment->greedyOutput.cudaData,
                    logits.dims.back(), (const float *)top.cudaData),
                    "Qwen4-Exp draft confidence sampling failed.");
                if (threadTpRank >= 0) {
                    // Return id, local probability and maximum in one compact
                    // readback. The same TopK and confidence kernels are part
                    // of the draft graph; no second eager reduction is needed.
                    AssertInFastLLM(FastllmCudaCopyFromDeviceToDeviceAsyncCurrentThread(
                        (float *)draftGraphSegment->greedyOutput.cudaData + 2,
                        (const float *)top.cudaData + 1, sizeof(float)),
                        "Qwen4 TP draft maximum copy failed.");
                }
                return true;
            }
#endif
            // TP graph replay leaves local logits on the device. The usual
            // cross-rank greedy selection below runs once after replay.
            return draftGraphSegment != nullptr;
        };

        bool postAttentionReady = false;
#ifdef USE_CUDA
        if (draftGraphSegment != nullptr) {
            MtpDraftCudaGraphState::Segment &segment =
                *draftGraphSegment;
            const int device = state.draftGraphState->device;
            std::vector<uint64_t> signature = {
                (uint64_t)(uintptr_t)projectedHidden.cudaData,
                (uint64_t)(uintptr_t)attentionOutput.cudaData,
                (uint64_t)(uintptr_t)attentionInjection.cudaData,
                (uint64_t)(uintptr_t)(sampledTokenIds == nullptr ? nullptr : sampledTokenIds->cudaData),
                (uint64_t)(uintptr_t)(sampledTokenValues == nullptr ? nullptr : sampledTokenValues->cudaData),
                (uint64_t)(deviceSampling ? sampledTokenOffset + 1 : 0),
                (uint64_t)(nextMultiHidden != nullptr),
                (uint64_t)graphHostSampling, (uint64_t)state.sampleProposal,
                (uint64_t)(useDraftSubset ? (uintptr_t)mtpDraftSubsetHead.cudaData : 0),
                (uint64_t)projectedHidden.dataType,
                projectedHidden.Count(0),
                attentionOutput.Count(0),
                attentionInjection.Count(0)
            };
            if (graphAfterMoe) {
                signature.push_back((uint64_t)(uintptr_t)afterAttention.cudaData);
                signature.push_back((uint64_t)(uintptr_t)mlpInjection.cudaData);
                signature.push_back((uint64_t)(uintptr_t)mlpOutput.cudaData);
            } else if (sequence > 1) {
                // The last-row views are local to this call. Keep their
                // storage in the graph segment before capturing pure CUDA MoE.
                Qwen4PrepareDecodeGraphTensor(segment.tailHidden, *postProjected, device);
                Qwen4PrepareDecodeGraphTensor(segment.tailInjection, *postInjection, device);
                Qwen4PrepareDecodeGraphTensor(segment.tailBranchOutput, *postAttention, device);
                postProjected = &segment.tailHidden;
                postInjection = &segment.tailInjection;
                postAttention = &segment.tailBranchOutput;
                signature.push_back((uint64_t)(uintptr_t)postProjected->cudaData);
                signature.push_back((uint64_t)(uintptr_t)postInjection->cudaData);
                signature.push_back((uint64_t)(uintptr_t)postAttention->cudaData);
            }
            if (!ThreadTpAllTrue(segment.inputSignature == signature)) {
                state.draftGraphState->DestroySegment(segment);
                segment.inputSignature = signature;
            }
            FastllmCudaSetDevice(device);

            if (segment.captured) {
                postAttentionReady = FastllmCudaGraphLaunch(segment.exec);
                if (threadTpRank >= 0) {
                    AssertInFastLLM(ThreadTpAllTrue(postAttentionReady),
                        "Qwen4 TP draft CUDA graph replay failed.");
                }
            }
            if (!postAttentionReady) {
                if (segment.captured) {
                    state.draftGraphState->DestroySegment(segment);
                    segment.inputSignature = signature;
                    segment.disabled = true;
                    FastllmCudaClearThreadError();
                    FastllmCudaClearGraphError();
                }
                if (segment.disabled || state.attentionState.decodeGraphsFrozen) {
                    postAttentionReady = runPostAttention();
                } else if (!segment.warmed) {
                    FastllmCudaMergeMOEClearGraphUnsafeFallbackFlag();
                    segment.allocationRequests.clear();
                    FastllmCudaAllocationRecorder record(&segment.allocationRequests);
                    postAttentionReady = runPostAttention();
                    segment.warmed = true;
                    segment.disabled = !ThreadTpAllTrue(postAttentionReady &&
                        !FastllmCudaMergeMOEUsedGraphUnsafeFallback());
                } else {
                    void *capturedGraph = nullptr;
                    void *capturedExec = nullptr;
                    bool poolActive = false;
                    bool captureActive = false;
                    bool recaptureWithoutParallelMarkers = false;
                    bool captureOk =
                        ThreadTpAllTrue(FastllmCudaGraphPrepareCaptureDevice());
                    if (captureOk) {
                        ForceDeviceSync();
                        captureOk = ThreadTpAllTrue(!FastllmCudaGetThreadError());
                        if (captureOk) captureOk = ThreadTpAllTrue(
                            FastllmCudaReserveGraphWorkspace(segment.allocationRequests));
                    }
                    if (captureOk) {
                        // The graph pool brackets all TP worker allocations;
                        // rank zero alone owns its begin/end and reservation.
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
                    bool bodyReady = false;
                    if (captureOk) {
                        FastllmCudaMergeMOEClearGraphUnsafeFallbackFlag();
                        const bool markersEnabled =
                            threadTpRank < 0 && !segment.parallelRegionsUnavailable;
                        const bool previousMarkers =
                            FastllmCudaGraphSetParallelMarkersEnabled(
                                markersEnabled);
                        try {
                            bodyReady = runPostAttention();
                        } catch (...) {
                            bodyThrew = true;
                        }
                        FastllmCudaGraphSetParallelMarkersEnabled(
                            previousMarkers);
                        const bool bodyFailed = bodyThrew ||
                            !bodyReady ||
                            FastllmCudaMergeMOEUsedGraphUnsafeFallback() ||
                            FastllmCudaGetThreadError() ||
                            FastllmCudaGetGraphError() ||
                            FastllmCudaGraphCaptureInvalidated();
                        const bool endOk = FastllmCudaGraphEndCapture(
                            &capturedGraph);
                        captureActive = false;
                        captureOk = !bodyFailed && endOk &&
                            capturedGraph != nullptr;
                    }
                    if (captureActive) {
                        void *discardedGraph = nullptr;
                        FastllmCudaGraphEndCapture(&discardedGraph);
                        if (discardedGraph != nullptr) {
                            FastllmCudaGraphDestroy(discardedGraph);
                        }
                    }
                    captureOk = ThreadTpAllTrue(captureOk);
                    if (captureOk && threadTpRank <= 0) {
                        captureOk = FastllmCudaGraphMemoryPoolEnd(
                            segment.reservedPointers);
                        poolActive = false;
                    }
                    captureOk = ThreadTpAllTrue(captureOk);
                    if (poolActive) {
                        FastllmCudaGraphMemoryPoolAbort();
                    }
                    ThreadTpAllTrue(true);
                    if (captureOk && threadTpRank < 0 &&
                        !segment.parallelRegionsUnavailable) {
                        const int optimized =
                            FastllmCudaGraphOptimizeParallelRegions(
                                capturedGraph);
                        if (optimized ==
                            FASTLLM_CUDA_GRAPH_RECAPTURE_WITHOUT_PARALLEL_MARKERS) {
                            segment.parallelRegionsUnavailable = true;
                            recaptureWithoutParallelMarkers = true;
                            captureOk = false;
                        } else if (optimized < 0) {
                            captureOk = false;
                        }
                    }
                    if (captureOk) {
                        captureOk = FastllmCudaGraphInstantiate(
                            capturedGraph, &capturedExec) &&
                            capturedExec != nullptr;
                    }
                    captureOk = ThreadTpAllTrue(captureOk);

                    if (!captureOk) {
                        if (capturedExec != nullptr) {
                            FastllmCudaGraphExecDestroy(capturedExec);
                        }
                        if (capturedGraph != nullptr) {
                            FastllmCudaGraphDestroy(capturedGraph);
                        }
                        if (!segment.reservedPointers.empty()) {
                            FastllmCudaGraphMemoryPoolRelease(
                                segment.reservedPointers);
                            segment.reservedPointers.clear();
                        }
                        if (!recaptureWithoutParallelMarkers) {
                            segment.captureFailures++;
                            if (segment.captureFailures >= 3) {
                                segment.disabled = true;
                            }
                        }
                        FastllmCudaClearThreadError();
                        FastllmCudaClearGraphError();
                        postAttentionReady = runPostAttention();
                        segment.warmed = true;
                    } else {
                        segment.graph = capturedGraph;
                        segment.exec = capturedExec;
                        segment.captured = true;
                        segment.captureFailures = 0;
                        postAttentionReady =
                            FastllmCudaGraphLaunch(segment.exec);
                        if (threadTpRank >= 0) {
                            AssertInFastLLM(ThreadTpAllTrue(postAttentionReady),
                                "Qwen4 TP draft CUDA graph replay failed.");
                        }
                        if (!postAttentionReady) {
                            state.draftGraphState->DestroySegment(
                                segment);
                            segment.inputSignature = signature;
                            segment.disabled = true;
                            FastllmCudaClearThreadError();
                            FastllmCudaClearGraphError();
                            postAttentionReady = runPostAttention();
                        }
                    }
                }
            }
            if (nextMultiHidden != nullptr) {
                nextMultiHidden->FreeSpace();
                Qwen4BorrowCudaStorage(*nextMultiHidden, multiHidden);
            }
        } else
#endif
        {
            postAttentionReady = runPostAttention();
        }

#ifdef USE_CUDA
        if (sampleToken && state.sampleProposal)
            return SampleMtpDraftLogits(state, logits, deviceSampling, sampledTokenOffset);
#endif
        if (!sampleToken || (postAttentionReady && deviceSampling)) {
            // CUDA draft sampling stays chained on the request stream. The
            // host materializes the compact proposal ids only after the
            // complete autoregressive chain.
            return -1;
        }
        auto mergeDraftTop = [&](int localToken, float maximum, float probability) {
            const int offset = useDraftSubset ? mtpDraftSubsetOffset :
                qwen4_tp::VocabRange(threadTpOwner->vocabSize,
                    threadTpOwner->devices.size(), threadTpRank).first;
            return threadTpOwner->MergeDraftTop(threadTpRank,
                useDraftSubset ? mapDraftToken(localToken) : localToken + offset,
                localToken + offset, maximum, probability, topProbability);
        };
#ifdef USE_CUDA
        if (graphHostSampling) {
            float sampled[3];
            FastllmCudaCopyFromDeviceToHost(sampled,
                draftGraphSegment->greedyOutput.cudaData,
                (threadTpRank >= 0 ? 3 : 2) * sizeof(float));
            if (threadTpRank >= 0)
                return mergeDraftTop((int)(sampled[0] + 1e-3f), sampled[2], sampled[1]);
            *topProbability = sampled[1];
            return mapDraftToken((int)(sampled[0] + 1e-3f));
        }
#endif
        int tpToken;
        if (!useDraftSubset && threadTpOwner != nullptr && threadTpOwner->TrySampleLogits(
                threadTpRank, logits, GenerationConfig(), 0, tpToken,
                nullptr, topProbability)) {
            return tpToken;
        }
        TopK(logits, top, 1);
        top.ToDevice(DataDevice::CPU);
        if (threadTpRank >= 0 && useDraftSubset) {
            const float *values = reinterpret_cast<const float *>(top.cpuData);
            return mergeDraftTop((int)(values[0] + 1e-3f), values[1],
                topProbability ? Qwen4TopProbability(logits, values[1]) : 0.0f);
        }
        if (topProbability != nullptr)
            *topProbability = Qwen4TopProbability(logits, reinterpret_cast<float *>(top.cpuData)[1]);
        return mapDraftToken((int)(reinterpret_cast<float *>(top.cpuData)[0] + 1e-3f));
    }

    bool Qwen4ExpModel::TryRunThreadTpPrefixCudaGraph(
            Data &hiddenStates,
            std::vector<std::pair<Data, Data>> &pastKeyValues) {
#if !defined(USE_CUDA) || defined(USE_ROCM)
        return false;
#else
        if (threadTpRank < 0 || !GetFastllmEnv().cudaGraph ||
            this->pleLayer != 1 || !this->IsLinearAttentionLayer(0) ||
            hiddenStates.dims != std::vector<int>({1, 1, this->hcCount * this->embed_dim}) ||
            GetKVCacheInCPU() ||
            Qwen4TensorDumpDirectory() != nullptr ||
            !Qwen4CudaOnlyDeviceMap(this->deviceMap) ||
            !Qwen4CudaOnlyDeviceMap(this->moeDeviceMap) ||
            !Qwen4CudaOnlyDeviceMap(this->layeredMoeDeviceMap)) {
            return false;
        }
        const int device = threadTpOwner->devices[threadTpRank];
        auto onDevice = [&](const Data &data) {
            return data.dataDevice == DataDevice::CUDA && data.cudaData != nullptr &&
                !data.multiDeviceData &&
                (data.dataDeviceIds.empty() || data.dataDeviceIds[0] == device);
        };
        Data &pastConv = pastKeyValues[0].first;
        Data &pastRecurrent = pastKeyValues[0].second;
        // Prefill initializes both recurrent buffers. Hybrid/cache policy
        // decisions stay outside capture and continue on their existing path.
        const bool ready = onDevice(hiddenStates) && onDevice(pastConv) &&
            onDevice(pastRecurrent) && !pastConv.dims.empty() &&
            !pastRecurrent.dims.empty() && !this->weights.empty() &&
            !this->weights[0].empty() &&
            !FastllmCudaUseMoeHybrid(this->weights[0].data(), this->weights[0].size());
        if (!ThreadTpAllTrue(ready)) {
            return false;
        }

        DecodeCudaGraphState *graphState;
        bool captureFrozen = false;
        {
            std::lock_guard<std::mutex> guard(this->stateMutex);
            const auto request = requestStates.find(&pastKeyValues[0].first);
            captureFrozen = request != requestStates.end() && request->second.decodeGraphsFrozen;
            auto &backbone = this->decodeCudaGraphStates[&pastKeyValues[0].first];
            if (!backbone) backbone.reset(new DecodeCudaGraphState());
            if (!backbone->tpPrefix) backbone->tpPrefix.reset(new DecodeCudaGraphState());
            graphState = backbone->tpPrefix.get();
        }
        std::lock_guard<std::mutex> guard(graphState->mutex);
        const std::vector<void*> cachePointers = {pastConv.cudaData, pastRecurrent.cudaData};
        const bool sameStorage = graphState->device == device &&
            graphState->linearCachePointers == cachePointers &&
            graphState->hiddenStates[0].dims == hiddenStates.dims &&
            graphState->hiddenStates[0].dataType == hiddenStates.dataType;
        if (!ThreadTpAllTrue(sameStorage)) {
            graphState->Reset(device);
        }
        graphState->linearCachePointers = cachePointers;
        const bool prepared = Qwen4PrepareDecodeGraphTensor(
            graphState->hiddenStates[0], hiddenStates, device);
        if (!ThreadTpAllTrue(prepared)) {
            return false;
        }

        auto runBody = [&]() {
            Data &input = graphState->hiddenStates[0];
            const std::string prefix = languagePrefix + "layers.0.";
            const std::string attnPrefix = prefix + "attn_hyper_connection.";
            const std::string mlpPrefix = prefix + "mlp_hyper_connection.";
            Data norm, attnInput, attnInjection, attnOutput;
            GroupedRMSNorm(input, this->weight[attnPrefix + "hc_norm.weight"], norm);
            HyperMixNormalized(norm, attnPrefix, attnInput, &attnInjection);
            norm.FreeSpace();
            RunLinearAttention(0, attnInput, pastConv, pastRecurrent, attnOutput);
            if (FastllmCudaGraphIsCapturingFast() && FastllmCudaGetThreadError()) return;
            Data residual, mlpNorm, mlpInput, mlpInjection, mlpOutput;
            HyperCombineRMSNorm(input, attnOutput, attnInjection,
                this->weight[mlpPrefix + "hc_norm.weight"], residual, mlpNorm);
            HyperMixNormalized(mlpNorm, mlpPrefix, mlpInput, &mlpInjection);
            mlpNorm.FreeSpace();
            RunMoE(0, mlpInput, mlpOutput);
            if (FastllmCudaGraphIsCapturingFast() && FastllmCudaGetThreadError()) return;
            HyperCombine(residual, mlpOutput, mlpInjection, graphState->hiddenStates[1]);
        };
        auto &segment = graphState->segments[0];
        if (!segment.captured) {
            FastllmCudaMergeMOEClearGraphUnsafeFallbackFlag();
            if (!segment.warmed || segment.disabled || captureFrozen) {
                runBody();
                segment.warmed = true;
                segment.disabled = !ThreadTpAllTrue(
                    !segment.disabled && !FastllmCudaMergeMOEUsedGraphUnsafeFallback());
            } else {
                void *graph = nullptr, *exec = nullptr;
                bool poolActive = false, captureActive = false;
                bool ok = ThreadTpAllTrue(FastllmCudaGraphPrepareCaptureDevice());
                if (ok) {
                    if (threadTpRank == 0) {
                        poolActive = FastllmCudaGraphMemoryPoolBegin();
                        ok = poolActive;
                    }
                    ok = ThreadTpAllTrue(ok);
                }
                if (ok) {
                    FastllmCudaClearThreadError();
                    FastllmCudaClearGraphError();
                    captureActive = FastllmCudaGraphBeginCapture();
                    ok = captureActive;
                }
                ok = ThreadTpAllTrue(ok);
                if (ok) {
                    bool threw = false;
                    const bool markers = FastllmCudaGraphSetParallelMarkersEnabled(false);
                    try {
                        runBody();
                    } catch (...) {
                        threw = true;
                    }
                    FastllmCudaGraphSetParallelMarkersEnabled(markers);
                    const bool unsafe = FastllmCudaMergeMOEUsedGraphUnsafeFallback();
                    const bool failed = threw || unsafe || FastllmCudaGetThreadError() ||
                        FastllmCudaGetGraphError() || FastllmCudaGraphCaptureInvalidated();
                    ok = FastllmCudaGraphEndCapture(&graph);
                    captureActive = false;
                    ok = ok && !failed && graph != nullptr;
                    segment.disabled = unsafe;
                }
                if (captureActive) {
                    void *discarded = nullptr;
                    FastllmCudaGraphEndCapture(&discarded);
                    if (discarded) FastllmCudaGraphDestroy(discarded);
                }
                ok = ThreadTpAllTrue(ok);
                if (ok && threadTpRank == 0) {
                    ok = FastllmCudaGraphMemoryPoolEnd(segment.reservedPointers);
                    poolActive = false;
                }
                ok = ThreadTpAllTrue(ok);
                if (poolActive) FastllmCudaGraphMemoryPoolAbort();
                ThreadTpAllTrue(true);
                if (ok) {
                    ok = FastllmCudaGraphInstantiate(graph, &exec) && exec != nullptr;
                }
                ok = ThreadTpAllTrue(ok);
                if (ok) {
                    segment.graph = graph;
                    segment.exec = exec;
                    segment.captured = true;
                } else {
                    if (exec) FastllmCudaGraphExecDestroy(exec);
                    if (graph) FastllmCudaGraphDestroy(graph);
                    FastllmCudaGraphMemoryPoolRelease(segment.reservedPointers);
                    segment.reservedPointers.clear();
                    ++segment.captureFailures;
                    segment.disabled = !ThreadTpAllTrue(
                        !segment.disabled && segment.captureFailures < 3);
                    std::fprintf(stderr,
                        "[Fastllm] Qwen4 TP layer-0 graph capture failed on GPU %d "
                        "(attempt %d): %s; using eager fallback.\n",
                        device, segment.captureFailures, FastllmCudaGraphLastError());
                    FastllmCudaClearThreadError();
                    FastllmCudaClearGraphError();
                    FastllmCudaMergeMOEClearGraphUnsafeFallbackFlag();
                    runBody();
                    segment.disabled = !ThreadTpAllTrue(
                        !segment.disabled && !FastllmCudaMergeMOEUsedGraphUnsafeFallback());
                }
            }
        }
        if (segment.captured) {
            // Capturing enqueues no recurrent updates; launch exactly once.
            // A replay error cannot safely rerun a partially submitted layer.
            const bool launched = FastllmCudaGraphLaunch(segment.exec);
            AssertInFastLLM(ThreadTpAllTrue(launched),
                "Qwen4 TP layer-0 CUDA graph replay failed.");
        }
        hiddenStates.FreeSpace();
        hiddenStates.FakeFrom(graphState->hiddenStates[1], 0);
        hiddenStates.Resize(graphState->hiddenStates[1].dims);
        hiddenStates.dataDeviceIds = {device};
        return true;
#endif
    }

    bool Qwen4ExpModel::PrefixSnapshot::MatchesPrefix(
            const std::vector<int> &input, const std::vector<ResponseContext::PrefixImage> &images) const {
        if (tokens.size() != (size_t)cachedLen || tokens.size() > input.size()) return false;
        // A later image cannot affect a causal text prefix. Compare only
        // complete media covered by this checkpoint, including their offsets.
        const auto end = std::lower_bound(images.begin(), images.end(), cachedLen,
            [](const auto &image, int boundary) { return image.first < boundary; });
        return std::equal(images.begin(), end, state.prefixImages.begin(), state.prefixImages.end()) &&
            std::equal(tokens.begin(), tokens.end(), input.begin());
    }

    std::shared_ptr<Qwen4ExpModel::PrefixSnapshot>
    Qwen4ExpModel::FindPrefixSnapshotLocked(
            const std::vector<int> &tokens,
            int maxCachedLen,
            int exactLen, const std::vector<ResponseContext::PrefixImage> &images) const {
        std::shared_ptr<PrefixSnapshot> best;
        for (const auto &snapshot : this->prefixSnapshots) {
            if (!snapshot || snapshot->cachedLen <= 0 || snapshot->cachedLen > maxCachedLen ||
                (exactLen >= 0 && snapshot->cachedLen != exactLen) || !snapshot->MatchesPrefix(tokens, images)) {
                continue;
            }
            if (best == nullptr || snapshot->cachedLen > best->cachedLen ||
                (snapshot->cachedLen == best->cachedLen &&
                 snapshot->timestamp > best->timestamp)) {
                best = snapshot;
            }
        }
        return best;
    }

    std::shared_ptr<Qwen4ExpModel::PrefixSnapshot>
    Qwen4ExpModel::FindCommonPrefixSnapshot(
            const std::vector<Qwen4ExpModel *> &models,
            const std::vector<int> &tokens, int maxCachedLen,
            const std::vector<ResponseContext::PrefixImage> &images) {
        if (models.empty()) return nullptr;
        std::vector<std::unique_lock<std::mutex>> locks;
        for (auto *model : models) locks.emplace_back(model->prefixCacheMutex);
        std::vector<std::shared_ptr<PrefixSnapshot>> shards;
        shards.reserve(models.size());
        // A rank can evict or decline a snapshot independently. Never shorten
        // the prompt until all ranks have the exact same prefix; try an older
        // common boundary if the longest candidate is incomplete.
        while (maxCachedLen > 0) {
            auto first = models[0]->FindPrefixSnapshotLocked(tokens, maxCachedLen, -1, images);
            if (!first) return nullptr;
            shards.clear();
            shards.push_back(first);
            for (size_t rank = 1; rank < models.size(); ++rank) {
                auto shard = models[rank]->FindPrefixSnapshotLocked(
                    tokens, first->cachedLen, first->cachedLen, images);
                if (!shard) break;
                shards.push_back(shard);
            }
            if (shards.size() == models.size()) {
                for (size_t rank = 0; rank < models.size(); ++rank) {
                    shards[rank]->timestamp = ++models[rank]->prefixSnapshotTimestamp;
                }
                auto common = std::make_shared<PrefixSnapshot>();
                common->cachedLen = first->cachedLen;
                common->tokens = first->tokens;
                common->ranks = std::move(shards);
                return common;
            }
            maxCachedLen = first->cachedLen - 1;
        }
        return nullptr;
    }

    // A prompt must leave one token to compute fresh logits under the next
    // request's sampling policy. Keep this boundary instead of two snapshots.
    static bool Qwen4PromptEndpoint(int length, int promptLength) {
        return promptLength > 0 && (length == promptLength - 1 || length == promptLength);
    }

    // One exclusive lane can rewind the same KV backing. Keep a chunk before
    // the chat template tail as well as the prompt and decode boundaries.
    static constexpr int kInplaceKvMemRecords = 3;

    // A length-L target has not consumed the token sampled from its last row.
    // Stop there even when verification accepted more rows in the same round.
    bool Qwen4ExpModel::IsDecodeEnd(const GenerationConfig &config, int length, int token) const {
        return token == eos_token_id || eos_token_ids.count(token) || config.stop_token_ids.count(token) ||
            (config.output_token_limit > 0 && length - config.input_token_length + 1 >= config.output_token_limit) ||
            (max_positions > 0 && length >= max_positions - 1);
    }

    bool Qwen4ExpModel::CanRecordPrefixSnapshot() const {
        return !autoWarmupRunning.load() &&
            !(servingCache && servingCache->preCapturingRows) && PrefixCacheEnabled();
    }

    bool Qwen4ExpModel::FinishVerifiedOutput(const GenerationConfig &config, const MtpRuntimeState &mtp,
            const std::vector<int> &verified, const std::vector<unsigned char> &accepted,
            std::vector<int> &output, AdaptiveDraftWindow *window) const {
        const auto &draft = mtp.proposals;
        const bool greedy = config.IsSimpleGreedy();
        AssertInFastLLM(verified.size() == draft.size() + 1 && (greedy || accepted.size() == draft.size()),
                        "Qwen4-Exp verifier returned an invalid shape.");
        size_t n = 0;
        while (n < draft.size() && (greedy ? verified[n] == draft[n] : accepted[n] != 0)) ++n;
        if (window) {
            if (greedy && mtp.dflashSession)
                mtp.dflashSession->history.Observe(int(draft.size()), int(n));
            else
                window->ObservePrefix(mtp.draftPeaks, int(draft.size()), int(n));
        }
        output.assign(draft.begin(), draft.begin() + n);
        output.push_back(verified[n]);

        if (!config.causalServingCache || config.input_token_length <= 0 || !CanRecordPrefixSnapshot()) return false;
        const int previous = mtp.targetCheckpoint.keyLengths[kvCacheId];
        for (size_t i = 0; i < output.size(); ++i) {
            if (IsDecodeEnd(config, previous + int(i) + 1, output[i])) {
                output.resize(i + 1);
                return true;
            }
        }
        return false;
    }

    int Qwen4ExpModel::MediaPrefixBoundary(const RequestState &state) const {
        if (state.prefixImages.empty()) return 0;
        // A shared lane would require another host KV copy. Hybrid text
        // also needs a host mirror absent from the direct media index.
        if (kvMemConfig.enabled && (maxBatch != 1 || executionMode != ExecutionMode::Gpu ||
                !SupportsDirectQsaIndex() || RecurrentPrefixMaxRecords(1) < kInplaceKvMemRecords ||
                RecurrentPrefixMaxPerRequest() < kInplaceKvMemRecords)) return 0;
        // Leave room for the template wrapper to change on image removal.
        return std::max(0, state.prefixImages.front().first - std::max(2, GetPageLen()));
    }

    bool Qwen4ExpModel::ShouldRecordPrefixSnapshot(
            const std::vector<std::pair<Data, Data>> &pastKeyValues,
            const RequestState &state, int &cachedLen, int promptLength, bool outputEnd) const {
        cachedLen = int(state.processedTokens.size());
        if (cachedLen <= 0 || (state.hasMultimodalInput && state.prefixImages.empty()) ||
            (int)pastKeyValues.size() < block_cnt || !CanRecordPrefixSnapshot()) return false;
        // Never publish a partial image or an intermediate video timestamp.
        const bool beforeMedia = cachedLen < state.mediaEnd;
        if (beforeMedia && cachedLen != MediaPrefixBoundary(state)) return false;
        const int delta = cachedLen - state.lastPrefixSnapshotLen;
        if (kvMemConfig.enabled) {
            if (!state.causalServingCache || !servingCache) return false;
            if (!beforeMedia && !outputEnd && !Qwen4PromptEndpoint(cachedLen, promptLength)) {
                // Extending the last message replaces its closing tokens. Use
                // one existing chunk boundary at least a page before the end.
                // Shared lanes would need another full host KV copy.
                const int tail = promptLength - cachedLen;
                const int page = std::max(2, GetPageLen());
                if (maxBatch != 1 || tail < page || tail - page >= kvMemConfig.prefillTokens ||
                    RecurrentPrefixMaxRecords(1) < kInplaceKvMemRecords ||
                    RecurrentPrefixMaxPerRequest() < kInplaceKvMemRecords) return false;
            }
        }
        if (delta == 1 && cachedLen == promptLength && state.prefixPromptLength == promptLength) return false;
        if (!beforeMedia && delta < RecurrentPrefixInterval(GetPageLen()) &&
            !(delta > 0 && (outputEnd || Qwen4PromptEndpoint(cachedLen, promptLength))) &&
            !(state.hasMultimodalInput && !state.lastPrefixSnapshotLen)) return false;

        // Check the actual KV lengths only at a candidate boundary.
        bool hasAttention = false;
        for (int layer = 0; layer < block_cnt; ++layer) {
            if (IsLinearAttentionLayer(layer)) continue;
            hasAttention = true;
            const Data &key = pastKeyValues[layer].first;
            const Data &value = pastKeyValues[layer].second;
            if (key.dims.size() < 2 || value.dims.size() < 2 ||
                key.dims[1] != cachedLen || value.dims[1] != cachedLen) return false;
        }
        return hasAttention;
    }

    Qwen4ExpModel::PrefixSnapshot::Priority
    Qwen4ExpModel::PrefixSnapshot::AfterExtension(const std::string &session) const {
        if (priority != Priority::LatestPrompt) return Priority::Intermediate;
        return promptOwners.size() == 1 && promptOwners.front() == session
            ? Priority::PreviousPrompt : Priority::LatestPrompt;
    }

    Qwen4ExpModel::PrefixSnapshot::Priority
    Qwen4ExpModel::EvictionPriorityLocked(const PrefixSnapshot &snapshot) const {
        using Priority = PrefixSnapshot::Priority;
        if (snapshot.priority != Priority::LatestPrompt) return snapshot.priority;
        // Rewritten or forked prompts may keep several endpoints for one client.
        // Under pressure give each client one before keeping a second branch.
        for (const auto &owner : snapshot.promptOwners) {
            if (owner.empty()) return Priority::LatestPrompt;
            const bool hasNewer = std::any_of(prefixSnapshots.begin(), prefixSnapshots.end(), [&](const auto &other) {
                return other->priority == Priority::LatestPrompt && other->timestamp > snapshot.timestamp &&
                    std::find(other->promptOwners.begin(), other->promptOwners.end(), owner) != other->promptOwners.end();
            });
            if (!hasNewer) return Priority::LatestPrompt;
        }
        return Priority::AlternateBranch;
    }

    bool Qwen4ExpModel::PlanPrefixUpdateLocked(PrefixUpdate &update) const {
        if (update.existing) return true;
        using Priority = PrefixSnapshot::Priority;
        const auto &next = *update.snapshot;
        size_t maxRecords = RecurrentPrefixMaxRecords(maxBatch);
        const bool inplace = kvMemConfig.enabled && maxBatch == 1;
        if (kvMemConfig.enabled)
            maxRecords = std::min(maxRecords, inplace ? size_t(kInplaceKvMemRecords) : size_t(2) * std::max(1, maxBatch));
        const int maxPerRequest = RecurrentPrefixMaxPerRequest();
        const uint64_t byteLimit = Qwen4PrefixSnapshotByteLimit(threadTpOwner ? threadTpOwner->devices.size() : 1);
        size_t count = prefixSnapshots.size() + 1;
        const int fixedLimit = servingCache ? servingCache->fixedPrefixRecords : 0;
        int fixed = next.linearStorage.empty();
        int owned = 1;
        uint64_t bytes = next.tensorBytes + next.stateBytes;
        for (const auto &item : prefixSnapshots) {
            bytes += item->tensorBytes + item->stateBytes;
            owned += item->requestId == next.requestId;
            fixed += item->linearStorage.empty();
        }
        auto fits = [&] {
            return count <= maxRecords && owned <= maxPerRequest && bytes <= byteLimit &&
                   (!fixedLimit || fixed <= fixedLimit);
        };
        if (fits()) return true;

        // An image edit rewinds farther than the latest prompt/answer pair.
        // Prefer the closest matching pre-image state within the existing
        // budget. Always let a new prompt supersede it under pressure.
        const PrefixSnapshot *mediaBase = nullptr;
        if (!next.state.prefixImages.empty() && maxRecords >= kInplaceKvMemRecords) {
            const int first = next.state.prefixImages.front().first;
            for (const auto &item : prefixSnapshots) {
                if (item->cachedLen <= first && (!mediaBase || item->cachedLen > mediaBase->cachedLen) &&
                    item->MatchesPrefix(next.tokens, next.state.prefixImages)) mediaBase = item.get();
            }
        }
        struct Victim { size_t index; Priority priority; bool unrelated; long long timestamp; };
        std::vector<Victim> victims;
        for (size_t i = 0; i < prefixSnapshots.size(); ++i) {
            const auto &item = prefixSnapshots[i];
            if (item.use_count() != 1) continue;
            if (item.get() == mediaBase) {
                if (update.promptEnd) victims.push_back({i, Priority::LatestPrompt, true, item->timestamp});
                continue;
            }
            // Rewind already discarded divergent positions. Retire the previous
            // turn on this same backing before evicting another lane's tail.
            bool sameLane = inplace;
#ifdef USE_CUDA
            if (next.tiered && next.tiered->lane >= 0 && item->tiered)
                sameLane = item->tiered->lane == next.tiered->lane;
#endif
            if (sameLane && item->requestId != next.requestId && item->cachedLen < next.cachedLen) {
                victims.push_back({i, Priority::Intermediate, false, item->timestamp});
                continue;
            }
            if (!update.promptEnd && item->priority != Priority::Intermediate) continue;
            const bool ancestor = item->cachedLen < next.cachedLen && item->MatchesPrefix(next.tokens, next.state.prefixImages);
            auto priority = update.promptEnd && ancestor ? item->AfterExtension(update.session) : item->priority;
            if (priority == Priority::LatestPrompt) priority = EvictionPriorityLocked(*item);
            // Under pressure prefer a superseded/forked turn of this client to
            // another client's last checkpoint, even after a prompt rewrite.
            const bool sameOwner = !update.session.empty() && item->promptOwners.size() == 1 &&
                item->promptOwners.front() == update.session;
            victims.push_back({i, priority, !(sameOwner || (ancestor && priority != Priority::LatestPrompt)), item->timestamp});
        }
        std::sort(victims.begin(), victims.end(), [](const auto &a, const auto &b) {
            return std::tie(a.priority, a.unrelated, a.timestamp) < std::tie(b.priority, b.unrelated, b.timestamp);
        });
        std::vector<bool> removed(prefixSnapshots.size());
        auto retire = [&](size_t i) {
            removed[i] = true;
            bytes -= prefixSnapshots[i]->tensorBytes + prefixSnapshots[i]->stateBytes;
            --count;
            fixed -= prefixSnapshots[i]->linearStorage.empty();
            owned -= prefixSnapshots[i]->requestId == next.requestId;
            update.victims.push_back(i);
        };
        for (const auto &v : victims) {
            if (owned <= maxPerRequest) break;
            if (prefixSnapshots[v.index]->requestId == next.requestId) retire(v.index);
        }
        for (const auto &v : victims) {
            if (!fixedLimit || fixed <= fixedLimit) break;
            if (!removed[v.index] && prefixSnapshots[v.index]->linearStorage.empty()) retire(v.index);
        }
        for (const auto &v : victims) {
            if (count <= maxRecords && bytes <= byteLimit) break;
            if (!removed[v.index]) retire(v.index);
        }
        return fits();
    }

    void Qwen4ExpModel::ApplyPrefixUpdateLocked(const PrefixUpdate &update) {
        using Priority = PrefixSnapshot::Priority;
        auto &next = *update.snapshot;
        for (auto i : update.victims) prefixSnapshots[i].reset();
        if (!update.victims.empty())
            prefixSnapshots.erase(std::remove(prefixSnapshots.begin(), prefixSnapshots.end(), nullptr), prefixSnapshots.end());
        if (update.promptEnd) {
            auto &owners = next.promptOwners;
            const auto owner = std::find(owners.begin(), owners.end(), update.session);
            if (owner == owners.end()) {
                for (auto &item : prefixSnapshots) {
                    if (item->priority == Priority::Intermediate || item->cachedLen >= next.cachedLen ||
                        !item->MatchesPrefix(next.tokens, next.state.prefixImages)) continue;
                    item->priority = item->AfterExtension(update.session);
                    auto &previousOwners = item->promptOwners;
                    previousOwners.erase(std::remove(previousOwners.begin(), previousOwners.end(), update.session),
                                         previousOwners.end());
                }
            } else {
                owners.erase(owner);
            }
            if (owners.size() >= size_t(RecurrentPrefixMaxRecords(maxBatch))) owners.erase(owners.begin());
            owners.push_back(update.session);
            next.priority = Priority::LatestPrompt;
        }
        next.timestamp = ++prefixSnapshotTimestamp;
        if (!update.existing) prefixSnapshots.push_back(update.snapshot);
    }

    void Qwen4ExpModel::OfferPrefixSnapshotLocked(PrefixUpdate update) {
        if (update.promptEnd && threadTpOwner) {
            // The coordinator publishes all shards after the forward workers join.
            stagedTpPrompt = std::move(update);
        } else if (PlanPrefixUpdateLocked(update)) {
            ApplyPrefixUpdateLocked(update);
        }
    }

    void Qwen4ExpModel::PublishTpPrompt(const std::vector<Qwen4ExpModel *> &models) {
        std::vector<std::unique_lock<std::mutex>> locks;
        std::vector<PrefixUpdate> updates;
        for (auto *model : models) {
            locks.emplace_back(model->prefixCacheMutex);
            updates.push_back(std::move(model->stagedTpPrompt));
            model->stagedTpPrompt = {};
        }
        for (size_t r = 0; r < models.size(); ++r) {
            const auto &candidate = updates[r].snapshot;
            if (!candidate || updates[r].session != updates[0].session) return;
            const auto &first = *updates[0].snapshot;
            if (r && (candidate->cachedLen != first.cachedLen ||
                !candidate->MatchesPrefix(first.tokens, first.state.prefixImages))) return;
            if (!models[r]->PlanPrefixUpdateLocked(updates[r])) return;
        }
        for (size_t r = 0; r < models.size(); ++r) models[r]->ApplyPrefixUpdateLocked(updates[r]);
    }

#ifdef USE_CUDA
    std::vector<std::shared_ptr<void>> Qwen4ExpModel::ServingCache::BorrowPrefixStorage(
            const std::vector<std::pair<Data, Data>> &cache, int chunkRows) const {
        // Use only pages on the tensor's own device. Reserve all runs before
        // copying anything, so fragmentation falls back as a single record.
        std::vector<std::shared_ptr<PagedCacheManager>> pools;
        for (const auto &pair : layers) {
            if (!pair.first || pair.first->isLinearAttention) continue;
            pools.push_back(pair.first);
            pools.push_back(pair.second);
        }
        std::vector<std::shared_ptr<void>> storage;
        size_t cursor = 0;
        auto reserve = [&](const Data &src) {
            if (src.dataDevice != CUDA || !src.cudaData || !src.isLinearAttention) return false;
            for (size_t i = 0; i < pools.size(); ++i) {
                const auto &pool = pools[cursor++ % pools.size()];
                if (!pool || !pool->cudaData || pool->maxPages <= 0 ||
                    pool->dataDeviceIds != src.dataDeviceIds) continue;
                const size_t pageBytes = pool->GetBytes() / pool->maxPages;
                if (!pageBytes || src.GetBytes() > pool->GetBytes()) continue;
                const int pages = int((src.GetBytes() + pageBytes - 1) / pageBytes);
                const int spare = fixedPrefixRecords +
                    (chunkRows + pool->pageLen - 1) / pool->pageLen;
                std::vector<int> ids;
                if (!pool->TryTakeFreePageRun(ids, pages, spare)) continue;
                void *ptr = static_cast<uint8_t *>(pool->cudaData) + ids.front() * pageBytes;
                storage.emplace_back(ptr, [pool, ids = std::move(ids)](void *) {
                    pool->ReleasePageIndices(ids);
                });
                return true;
            }
            return false;
        };
        storage.reserve(2 * layers.size());
        for (size_t layer = 0; layer < layers.size(); ++layer) {
            if (!layers[layer].first || !layers[layer].first->isLinearAttention) continue;
            if (!reserve(cache[layer].first) || !reserve(cache[layer].second)) return {};
        }
        return storage;
    }
#endif

    void Qwen4ExpModel::MaybeRecordPrefixSnapshot(
            std::vector<std::pair<Data, Data>> &pastKeyValues,
            RequestState &state, int promptLength, bool outputEnd) {
        int cachedLen = 0;
        if (!ShouldRecordPrefixSnapshot(
                pastKeyValues, state, cachedLen, promptLength, outputEnd)) {
            return;
        }
#ifdef USE_CUDA
        // The verifier can publish the accepted GDN state on its transfer stream.
        if (state.mtpState && state.mtpState->targetCheckpoint.transfer)
            state.mtpState->targetCheckpoint.transfer->Synchronize();
        FlushDeferredLinearCommit(state, pastKeyValues);
#endif

        {
            std::lock_guard<std::mutex> guard(this->prefixCacheMutex);
            auto existing = FindPrefixSnapshotLocked(
                state.processedTokens, cachedLen, cachedLen, state.prefixImages);
            if (existing != nullptr) {
                OfferPrefixSnapshotLocked({existing, state.prefixSessionKey, Qwen4PromptEndpoint(cachedLen, promptLength), true, {}});
                state.lastPrefixSnapshotLen = cachedLen;
                state.prefixPromptLength = cachedLen + 1 == promptLength ? promptLength : 0;
                return;
            }
        }
        // Snapshot materialization requires the deferred MTP boundary;
        // proposal generation may already have advanced its QSA history.
        if (state.mtpState != nullptr &&
            !CanCloneMtpPrefixState(*state.mtpState, cachedLen)) {
            return;
        }

        // The generic QSA fallback needs raw keys that cannot be recovered from
        // compressed blocks. Full attention KV pages themselves stay on device.
        const auto &pleHistory = state.pleConvHistoryTensors[state.pleConvHistoryIndex];
        for (int layer = 0; layer < this->block_cnt; layer++) {
            const auto index = state.indexerBlockKeyTensors.find(layer);
            if (!kvMemConfig.enabled && !this->IsLinearAttentionLayer(layer) &&
                (index == state.indexerBlockKeyTensors.end() || !index->second || !Qwen4IsPagedIndex(*index->second))) {
                MaterializeQsaHostHistory(layer, cachedLen, state);
            }
        }

        const int tailCount = cachedLen % indexerCompressRatio;
        const int blockCount = cachedLen / indexerCompressRatio;
        const int positionDims = state.UsesMediaPositions() ? 3 : 1;
        struct QsaSnapshotSource {
            const Data *tailKeys, *tailPositions, *blocks;
            bool valid, pagedIndex;
        };
        // Use the same views for budget checks and copying. Paged blocks
        // share the K pages. Only a saved partial group needs a private tail.
        auto qsaSource = [&](int layer) {
            auto lookup = [layer](const auto &map) -> const Data * {
                auto it = map.find(layer);
                return it == map.end() ? nullptr : it->second.get();
            };
            auto valid = [](const Data *tensor, std::initializer_list<int> dims) {
                return tensor && tensor->dataType == FLOAT32 && !tensor->multiDeviceData &&
                    std::equal(dims.begin(), dims.end(), tensor->dims.begin(), tensor->dims.end()) &&
                    ((tensor->dataDevice == CUDA && tensor->cudaData) ||
                     (tensor->dataDevice == CPU && tensor->cpuData));
            };
            QsaSnapshotSource src{lookup(state.indexerTailKeyTensors),
                                  lookup(state.indexerTailPositionTensors),
                                  lookup(state.indexerBlockKeyTensors), false, false};
            src.valid = (!tailCount || (valid(src.tailKeys, {tailCount, indexerHeadDim}) &&
                (state.UsesMediaPositions() ? valid(src.tailPositions, {tailCount, 3})
                                          : valid(src.tailPositions, {tailCount})))) &&
                (!blockCount || valid(src.blocks, {blockCount, indexerHeadDim}));
            src.pagedIndex = src.blocks && Qwen4IsPagedIndex(*src.blocks);
            return src;
        };

        uint64_t tensorBytes = pleHistory ? pleHistory->GetBytes() : 0;
        for (int layer = 0; layer < this->block_cnt; layer++) {
            const Data &first = pastKeyValues[layer].first;
            const Data &second = pastKeyValues[layer].second;
            if (first.dims.empty() || second.dims.empty() ||
                first.multiDeviceData || second.multiDeviceData) {
                return;
            }
            const bool linear = this->IsLinearAttentionLayer(layer);
            tensorBytes += linear
                ? first.GetBytes() + second.GetBytes()
                : Qwen4SnapshotKVBytes(first, state.causalServingCache) +
                  Qwen4SnapshotKVBytes(second, state.causalServingCache);
            if (linear) {
                continue;
            }
            const auto qsa = qsaSource(layer);
            if (qsa.valid) {
                tensorBytes += (uint64_t)tailCount * (indexerHeadDim + positionDims) * sizeof(float);
                if (!qsa.pagedIndex && !kvMemConfig.enabled)
                    tensorBytes += (uint64_t)blockCount * indexerHeadDim * sizeof(float);
                continue;
            }

            const auto raw = state.indexerRawKeys.find(layer);
            const auto positions = state.indexerPositions.find(layer);
            const auto blocks = state.indexerBlockKeys.find(layer);
            const size_t expectedRaw = (size_t)cachedLen * indexerKvHeads * indexerHeadDim;
            const size_t expectedBlocks = (size_t)blockCount * indexerHeadDim;
            if (raw == state.indexerRawKeys.end() ||
                raw->second.size() != expectedRaw ||
                positions == state.indexerPositions.end() ||
                positions->second.size() != (size_t)cachedLen * positionDims ||
                blocks == state.indexerBlockKeys.end() ||
                blocks->second.size() != expectedBlocks) {
                return;
            }
        }

        uint64_t stateBytes =
            (uint64_t)cachedLen * sizeof(int) +
            (uint64_t)state.convHistory.size() * sizeof(float);
        stateBytes += Qwen4FloatVectorMapBytes(state.indexerRawKeys) +
            Qwen4FloatVectorMapBytes(state.indexerPositions) + Qwen4FloatVectorMapBytes(state.indexerBlockKeys);
        if (state.mtpState != nullptr) {
            // Unlike the target request state, the MTP attention state is not
            // visited by the target snapshot validation loop above.  Finish
            // its asynchronous QSA host mirror before dropping the transfer
            // object in CloneMtpPrefixState, so the restored request can seed
            // a new mirror from a complete host history.
            const auto &mtpBlocks = state.mtpState->attentionState.indexerBlockKeyTensors;
            const auto index = mtpBlocks.find(block_cnt);
            const bool pagedIndex = index != mtpBlocks.end() && index->second && Qwen4IsPagedIndex(*index->second);
            if (!kvMemConfig.enabled && !pagedIndex && !HasDFlashDraft()) {
                MaterializeQsaHostHistory(this->block_cnt, std::max(0, cachedLen - 1),
                                          state.mtpState->attentionState);
            }
            if (state.mtpState->dflashSession) {
                for (const auto &kv : state.mtpState->dflashSession->proposal.draftKeyValues)
                    tensorBytes += Qwen4SnapshotKVBytes(kv.first) + Qwen4SnapshotKVBytes(kv.second);
            }
            tensorBytes += Qwen4SnapshotKVBytes(state.mtpState->key) +
                Qwen4SnapshotKVBytes(state.mtpState->value) +
                state.mtpState->deferredTargetHidden.GetBytes();
            const RequestState &mtpAttention =
                state.mtpState->attentionState;
            tensorBytes += Qwen4RuntimeTensorMapBytes(
                mtpAttention.indexerTailKeyTensors);
            tensorBytes += Qwen4RuntimeTensorMapBytes(
                mtpAttention.indexerTailPositionTensors);
            if (!pagedIndex && !kvMemConfig.enabled)
                tensorBytes += Qwen4RuntimeTensorMapBytes(mtpBlocks);
            stateBytes += Qwen4FloatVectorMapBytes(
                mtpAttention.indexerRawKeys);
            stateBytes += Qwen4FloatVectorMapBytes(
                mtpAttention.indexerPositions);
            stateBytes += Qwen4FloatVectorMapBytes(
                mtpAttention.indexerBlockKeys);
        }
        const uint64_t snapshotBytes = tensorBytes + stateBytes;
        const uint64_t maxSnapshotBytes = Qwen4PrefixSnapshotByteLimit(
            threadTpOwner ? threadTpOwner->devices.size() : 1);
        if (snapshotBytes > maxSnapshotBytes) {
            state.lastPrefixSnapshotLen = cachedLen;
            return;
        }

        {
            std::lock_guard<std::mutex> guard(this->prefixCacheMutex);
            if (state.prefixRequestId <= 0) {
                state.prefixRequestId = ++this->prefixRequestCounter;
                if (state.prefixRequestId <= 0) {
                    state.prefixRequestId = 1;
                    this->prefixRequestCounter = 1;
                }
            }
        }

        std::shared_ptr<PrefixSnapshot> snapshot(new PrefixSnapshot());
#ifdef USE_CUDA
        if (kvMemConfig.enabled) {
            snapshot->tiered = std::make_shared<KvMemPrefix>();
            if (!snapshot->tiered->Save(*this, pastKeyValues, state, cachedLen, maxSnapshotBytes - snapshotBytes))
                return;
            stateBytes += snapshot->tiered->bytes;
        }
#endif
        snapshot->cachedLen = cachedLen;
        snapshot->requestId = state.prefixRequestId;
        snapshot->tensorBytes = tensorBytes;
        snapshot->stateBytes = stateBytes;
        snapshot->tokens = state.processedTokens;
        // Save only resumable state. Graph scratch, prefetch tickets and staging
        // buffers belong to the live request. The token vector lives in the key.
        auto &saved = snapshot->state;
        saved.causalServingCache = state.causalServingCache;
        saved.servingCache = state.servingCache;
        saved.previousToken1 = state.previousToken1;
        saved.previousToken2 = state.previousToken2;
        saved.convHistory = state.convHistory;
        Qwen4CopyRuntimeTensor(pleHistory, saved.pleConvHistoryTensors[0]);
        saved.parallelPlePrefillLength = state.parallelPlePrefillLength;
        saved.indexerRawKeys = state.indexerRawKeys;
        saved.indexerPositions = state.indexerPositions;
        saved.indexerBlockKeys = state.indexerBlockKeys;
        saved.denseGraphWidth = state.denseGraphWidth;
        saved.hasMultimodalInput = state.hasMultimodalInput;
        saved.scalarMediaDecode = state.scalarMediaDecode;
        // Keep the actual position layout but never bind a text boundary
        // to pixels that have not entered attention yet.
        if (cachedLen >= state.mediaEnd) {
            saved.prefixImages = state.prefixImages;
            saved.mediaEnd = state.mediaEnd;
        }
        if (state.mtpState) {
            saved.mtpState = CloneMtpPrefixState(*state.mtpState, cachedLen);
            if (!saved.mtpState) return;
        }
        saved.prefixPromptLength = cachedLen + 1 == promptLength ? promptLength : 0;
        snapshot->layers.resize(this->block_cnt);

#ifdef USE_CUDA
        if (servingCache && servingCache->fixedPrefixRecords && state.causalServingCache)
            snapshot->linearStorage = servingCache->BorrowPrefixStorage(pastKeyValues, GetChunkedPrefillSize());
        size_t storageIndex = 0;
#endif
        auto copyTensor = [&](const Data &src, Data &dst) {
#ifdef USE_CUDA
            if (src.isLinearAttention && !snapshot->linearStorage.empty()) {
                Qwen4CudaDeviceGuard guard(src.dataDeviceIds);
                if (!Qwen4BorrowCudaTensor(src, dst, true, false)) return false;
                dst.cudaData = snapshot->linearStorage.at(storageIndex++).get();
                FastllmCudaCopyFromDeviceToDevice(dst.cudaData, src.cudaData, src.GetBytes());
                return true;
            }
#endif
            return Qwen4CopyCompactCacheTensor(src, dst, false, state.causalServingCache);
        };

        for (int layer = 0; layer < this->block_cnt; layer++) {
            PrefixLayerSnapshot &layerSnapshot = snapshot->layers[layer];
            layerSnapshot.linear = this->IsLinearAttentionLayer(layer);
            layerSnapshot.firstDevice =
                pastKeyValues[layer].first.dataDevice;
            layerSnapshot.firstDeviceIds =
                pastKeyValues[layer].first.dataDeviceIds;
            layerSnapshot.secondDevice =
                pastKeyValues[layer].second.dataDevice;
            layerSnapshot.secondDeviceIds =
                pastKeyValues[layer].second.dataDeviceIds;
            if ((layerSnapshot.linear || !snapshot->tiered) &&
                (!copyTensor(pastKeyValues[layer].first, layerSnapshot.first) ||
                 !copyTensor(pastKeyValues[layer].second, layerSnapshot.second))) {
                return;
            }
            if (layerSnapshot.linear) {
                continue;
            }

            const auto qsa = qsaSource(layer);
            if (!qsa.valid) continue;
            layerSnapshot.qsaDeviceCache = true;
            layerSnapshot.pagedIndex = qsa.pagedIndex;
            if ((tailCount > 0 &&
                 (!Qwen4CopyCompactQsaTensor(
                      *qsa.tailKeys,
                      layerSnapshot.qsaTailKeys) ||
                  !Qwen4CopyCompactQsaTensor(
                      *qsa.tailPositions,
                      layerSnapshot.qsaTailPositions))) ||
                (blockCount > 0 && !qsa.pagedIndex && !snapshot->tiered &&
                 !Qwen4CopyCompactQsaTensor(
                     *qsa.blocks,
                     layerSnapshot.qsaBlockKeys))) {
                return;
            }
        }

        {
            std::lock_guard<std::mutex> guard(this->prefixCacheMutex);
            auto existing = FindPrefixSnapshotLocked(
                snapshot->tokens, cachedLen, cachedLen, snapshot->state.prefixImages);
            OfferPrefixSnapshotLocked({existing ? existing : snapshot, state.prefixSessionKey,
                                       Qwen4PromptEndpoint(cachedLen, promptLength), bool(existing), {}});
        }

        state.lastPrefixSnapshotLen = cachedLen;
        state.prefixPromptLength = snapshot->state.prefixPromptLength;
    }

    bool Qwen4ExpModel::TryRestoreHistoryCache(
            std::vector<int> &inputTokens, int &cacheLen) {
        return FindHistoryForRequest(inputTokens, cacheLen, {});
    }

    bool Qwen4ExpModel::TryRestoreMultimodalHistoryCache(ResponseContext *context) {
        if (context->prefixImages.empty()) context->SetMediaPrefixKeys(imageTokenId, videoTokenId);
        return !context->prefixImages.empty() &&
            FindHistoryForRequest(context->currentTokens, context->cacheLen, context->prefixImages);
    }

    bool Qwen4ExpModel::FindHistoryForRequest(std::vector<int> &inputTokens, int &cacheLen,
            const std::vector<ResponseContext::PrefixImage> &images) {
        cacheLen = 0;
        if (!PrefixCacheEnabled() || inputTokens.size() <= 1) {
            return false;
        }

        std::shared_ptr<PrefixSnapshot> snapshot;
        if (threadTpState) {
            // Exclude worker updates and cache teardown. Lookup itself does
            // not allocate CUDA storage or require the scheduler's forward lock.
            std::lock_guard<std::mutex> guard(threadTpState->forwardMutex);
            std::vector<Qwen4ExpModel *> models;
            for (auto &rank : threadTpState->ranks) models.push_back(rank.get());
            snapshot = FindCommonPrefixSnapshot(
                models, inputTokens, (int)inputTokens.size() - 1, images);
        }
        {
            std::lock_guard<std::mutex> guard(this->prefixCacheMutex);
            if (!threadTpState) {
                snapshot = FindPrefixSnapshotLocked(
                    inputTokens, (int)inputTokens.size() - 1, -1, images);
            }
            if (snapshot == nullptr) {
                return false;
            }
            if (!threadTpState) {
                snapshot->timestamp = ++this->prefixSnapshotTimestamp;
            }
            PendingPrefixRestore pending;
            pending.cachedLen = snapshot->cachedLen;
            pending.tokens = inputTokens;
            pending.images = images;
            pending.snapshot = snapshot;
            this->pendingPrefixRestores.push_back(std::move(pending));
            while (this->pendingPrefixRestores.size() > 64) {
                this->pendingPrefixRestores.pop_front();
            }
        }

        cacheLen = snapshot->cachedLen;
        inputTokens.erase(inputTokens.begin(), inputTokens.begin() + cacheLen);
        return true;
    }

    bool Qwen4ExpModel::RestorePrefixSnapshot(
            ResponseContext *context,
            const std::shared_ptr<PrefixSnapshot> &snapshot) {
        if (context == nullptr || (!context->multimodalInput.empty() && context->prefixImages.empty()) ||
            snapshot == nullptr || snapshot->cachedLen != context->cacheLen) {
            return false;
        }
        if (threadTpState) return RestoreThreadTpPrefixSnapshot(context, snapshot);
        if (context->pastKeyValues.empty()) return false;
        auto *key = &context->pastKeyValues.front().first;
        if (!ClaimKvMemPrefixLane(key, snapshot)) return false;
        bool restored = false;
        try {
            restored = RestorePrefixSnapshot(context->pastKeyValues, context->generationConfig, snapshot,
                kvMemConfig.enabled ? KVReservationTokens(*context, kvMemConfig.maxTokens) : 0,
                false, !context->prefixImages.empty());
        } catch (...) {
            ReleaseKvMemPrefixLane(key, true);
            throw;
        }
        // A larger reservation can invalidate an otherwise matching checkpoint.
        // Never publish a partially rewound lane to another request.
        if (!restored) ReleaseKvMemPrefixLane(key, true);
        return restored;
    }

    bool Qwen4ExpModel::RestorePrefixSnapshot(
            std::vector<std::pair<Data, Data>> &pastKeyValues,
            const GenerationConfig &generationConfig,
            const std::shared_ptr<PrefixSnapshot> &snapshot, int requestTokens,
            bool copyBacking, bool hasMedia) {
#ifdef USE_CUDA
        CudaPrefillReservationScope reservation(&prefillReservation);
#endif
        if (snapshot == nullptr || (!hasMedia && !snapshot->state.prefixImages.empty()) ||
            bool(snapshot->tiered) != kvMemConfig.enabled ||
            snapshot->cachedLen <= 0 ||
            (int)snapshot->layers.size() < this->block_cnt ||
            (int)pastKeyValues.size() < this->block_cnt ||
            (int)snapshot->tokens.size() != snapshot->cachedLen) {
            return false;
        }
        if (snapshot->state.mtpState == nullptr &&
            MtpSupportsGenerationConfig(generationConfig)) {
            // A snapshot recorded while MTP was disabled cannot reconstruct
            // the missing draft KV state. Retire it and recompute once; the
            // current MTP request will then record an MTP-capable snapshot.
            std::lock_guard<std::mutex> guard(this->prefixCacheMutex);
            this->prefixSnapshots.erase(
                std::remove(this->prefixSnapshots.begin(),
                            this->prefixSnapshots.end(), snapshot),
                this->prefixSnapshots.end());
            return false;
        }
        for (int layer = 0; layer < this->block_cnt; layer++) {
            const PrefixLayerSnapshot &layerSnapshot = snapshot->layers[layer];
            if (((layerSnapshot.linear || !snapshot->tiered) &&
                 (layerSnapshot.first.dims.empty() || layerSnapshot.second.dims.empty())) ||
                layerSnapshot.linear !=
                    this->IsLinearAttentionLayer(layer)) {
                return false;
            }
            if (layerSnapshot.qsaDeviceCache) {
                const int tailCount =
                    snapshot->cachedLen % this->indexerCompressRatio;
                const int blockCount =
                    snapshot->cachedLen / this->indexerCompressRatio;
                if ((tailCount > 0 &&
                     (layerSnapshot.qsaTailKeys.dims !=
                          std::vector<int>({tailCount,
                                            this->indexerHeadDim}) ||
                      layerSnapshot.qsaTailPositions.dims != (snapshot->state.UsesMediaPositions()
                          ? std::vector<int>{tailCount, 3} : std::vector<int>{tailCount}))) ||
                    (blockCount > 0 && !layerSnapshot.pagedIndex && !snapshot->tiered &&
                     layerSnapshot.qsaBlockKeys.dims !=
                         std::vector<int>({blockCount,
                                           this->indexerHeadDim}))) {
                    return false;
                }
            }
        }

        auto restoreTensor = [&](const Data &source, Data &destination,
                                bool linear, DataDevice targetDevice,
                                const std::vector<int> &targetDeviceIds)
                                -> bool {
#ifdef USE_CUDA
            if (targetDevice == DataDevice::CUDA &&
                source.dataDevice == DataDevice::CUDA &&
                (targetDeviceIds.empty() ||
                 targetDeviceIds == source.dataDeviceIds)) {
                if (Qwen4IsPagedKV(source) && snapshot->state.causalServingCache && !source.cudaData) {
                    Qwen4SharePagedCache(source, destination, false);
                    return true;
                }
                return Qwen4BorrowCudaTensor(
                    source, destination, linear);
            }
#endif
            const long long cacheUid = destination.cacheUid;
            destination.FreeSpace();
            destination.CopyFrom(source);
            destination.cacheUid = cacheUid;
            destination.isKVCache = true;
            destination.isLinearAttention = linear;
            destination.isLinearAttentionTransposed =
                source.isLinearAttentionTransposed;
            destination.isPagedKVCache = false;
            destination.pagedKVCacheData = nullptr;
            destination.pageIndex.clear();
            destination.lastPageLen = 0;
            destination.multiDeviceData = false;
            destination.multiDeviceDatas.clear();
            destination.ClearTensorParallelLayout();
            if (destination.expansionDims.size() != destination.dims.size()) {
                destination.expansionDims = destination.dims;
            }
            if (targetDevice == DataDevice::CUDA) {
                destination.ToDevice(
                    DataDevice::CUDA, targetDeviceIds, true);
                return destination.cudaData != nullptr;
            }
            destination.ToDevice(DataDevice::CPU, true);
            return destination.cpuData != nullptr;
        };

        auto restoreQsaTensor = [](const Data &source,
                                    std::shared_ptr<Data> &destination)
                                    -> bool {
            if (source.dims.empty()) {
                destination.reset();
                return true;
            }
            destination = std::make_shared<Data>();
#ifdef USE_CUDA
            if (source.dataDevice == DataDevice::CUDA &&
                Qwen4BorrowCudaTensor(
                    source, *destination, true)) {
                destination->isKVCache = false;
                destination->isLinearAttention = false;
                return true;
            }
#endif
            destination->CopyFrom(source);
            destination->isKVCache = false;
            destination->isLinearAttention = false;
            destination->multiDeviceData = false;
            destination->multiDeviceDatas.clear();
            destination->ClearTensorParallelLayout();
            return (destination->dataDevice == DataDevice::CUDA &&
                    destination->cudaData != nullptr) ||
                   (destination->dataDevice == DataDevice::CPU &&
                    destination->cpuData != nullptr);
        };

        for (int layer = 0; layer < this->block_cnt; layer++) {
            const PrefixLayerSnapshot &layerSnapshot = snapshot->layers[layer];
            if (snapshot->tiered && !layerSnapshot.linear) continue;
            if (!restoreTensor(
                    layerSnapshot.first,
                    pastKeyValues[layer].first,
                    layerSnapshot.linear,
                    layerSnapshot.firstDevice,
                    layerSnapshot.firstDeviceIds) ||
                !restoreTensor(
                    layerSnapshot.second,
                    pastKeyValues[layer].second,
                    layerSnapshot.linear,
                    layerSnapshot.secondDevice,
                    layerSnapshot.secondDeviceIds)) {
                return false;
            }
        }

        RequestState restored = snapshot->state;
        restored.processedTokens = snapshot->tokens;
        const auto &activeHistory = snapshot->state.pleConvHistoryTensors[0];
        restored.pleConvHistoryTensors[0].reset();
        Qwen4CopyRuntimeTensor(activeHistory, restored.pleConvHistoryTensors[0]);
        if (snapshot->state.mtpState != nullptr) {
            restored.mtpState = CloneMtpPrefixState(
                *snapshot->state.mtpState, snapshot->cachedLen);
            if (restored.mtpState == nullptr) {
                return false;
            }
        }
#ifdef USE_CUDA
        if (snapshot->tiered) {
            if (!snapshot->tiered->Restore(*this, pastKeyValues, restored, snapshot->cachedLen,
                                           requestTokens, copyBacking))
                return false;
            RetireKvMemSuffix(snapshot->cachedLen);
        }
#endif
        restored.mtpDisabled = !restored.mtpState;
        restored.borrowedPrefixSnapshot = snapshot;
        for (int layer = 0; layer < this->block_cnt; layer++) {
            const PrefixLayerSnapshot &layerSnapshot =
                snapshot->layers[layer];
            if (!layerSnapshot.qsaDeviceCache) {
                continue;
            }
            std::shared_ptr<Data> tailKeys;
            std::shared_ptr<Data> tailPositions;
            std::shared_ptr<Data> blockKeys;
            if (!restoreQsaTensor(
                    layerSnapshot.qsaTailKeys, tailKeys) ||
                !restoreQsaTensor(
                    layerSnapshot.qsaTailPositions,
                    tailPositions) ||
                !restoreQsaTensor(
                    layerSnapshot.qsaBlockKeys, blockKeys)) {
                return false;
            }
            if (tailKeys != nullptr) {
                restored.indexerTailKeyTensors[layer] =
                    tailKeys;
            }
            if (tailPositions != nullptr) {
                restored.indexerTailPositionTensors[layer] =
                    tailPositions;
            }
            if (layerSnapshot.pagedIndex) {
                Qwen4BindPagedIndex(pastKeyValues[layer].first, snapshot->cachedLen, PagedIndexTokenLimit(), blockKeys);
            }
            if (blockKeys != nullptr) {
                restored.indexerBlockKeyTensors[layer] =
                    blockKeys;
            }
        }
        {
            std::lock_guard<std::mutex> guard(this->prefixCacheMutex);
            restored.prefixRequestId = ++this->prefixRequestCounter;
            if (restored.prefixRequestId <= 0) {
                restored.prefixRequestId = 1;
                this->prefixRequestCounter = 1;
            }
        }
        // Choose the destination layout once, including on every TP rank.
        // A pre-image checkpoint can serve either text or another attachment.
        SetPositionLayout(restored, hasMedia ? PositionLayout::Media : PositionLayout::Text);
        restored.lastPrefixSnapshotLen = snapshot->cachedLen;
        {
            std::lock_guard<std::mutex> guard(this->stateMutex);
            this->requestStates[&pastKeyValues[0].first] =
                std::move(restored);
        }
        return true;
    }

    void Qwen4ExpModel::SetPositionLayout(RequestState &state, PositionLayout layout) {
        const bool media = layout != PositionLayout::Text;
        const bool threeAxes = layout == PositionLayout::Media;
        const bool convertTail = state.UsesMediaPositions() != threeAxes;
        if (!convertTail && state.hasMultimodalInput == media) return;

        // Only a text prefix can cross the text/media boundary. Host QSA
        // stores interleaved T/H/W throughout a media request, even after
        // its device tail was compacted for decode.
        if (state.hasMultimodalInput != media) {
            for (auto &item : state.indexerPositions) {
                auto &positions = item.second;
                if (media) {
                    const size_t rows = positions.size();
                    positions.resize(rows * 3);
                    for (size_t i = rows; i > 0; --i) {
                        const float position = positions[i - 1];
                        std::fill_n(positions.data() + 3 * (i - 1), 3, position);
                    }
                } else {
                    for (size_t i = 0; i < positions.size() / 3; ++i) positions[i] = positions[3 * i];
                    positions.resize(positions.size() / 3);
                }
            }
        }
        state.hasMultimodalInput = media;
        state.scalarMediaDecode = layout == PositionLayout::CompactMedia;
        if (auto &mtp = state.mtpState) {
#ifdef USE_CUDA
            if (mtp->targetCheckpoint.transfer) mtp->targetCheckpoint.transfer->Synchronize();
#endif
            mtp->targetCheckpointPrepared = false;
            mtp->targetCheckpoint.request.indexerTailPositionTensors.clear();
            if (mtp->hasDeferredTargetHidden && !mtp->deferredPosition.empty()) {
                const int pos = mtp->deferredPosition.back();
                mtp->deferredPosition.assign(threeAxes ? 3 : 1, pos);
            }
            SetPositionLayout(mtp->attentionState, layout);
        }
        if (!convertTail) return;
        for (auto &item : state.indexerTailPositionTensors) {
            auto &tail = item.second;
            if (!tail || tail->dims.empty()) continue;
            const int rows = tail->dims.front();
            const int oldAxes = threeAxes ? 1 : 3, newAxes = threeAxes ? 3 : 1;
            auto shape = [rows](int axes) {
                return axes == 1 ? std::vector<int>{rows} : std::vector<int>{rows, axes};
            };
            AssertInFastLLM(tail->dataType == FLOAT32 && tail->dims == shape(oldAxes),
                            "Qwen4 media QSA position tail has an unexpected shape.");
            auto next = std::make_shared<Data>(FLOAT32, shape(newAxes));
            next->ToDevice(tail->dataDevice, tail->dataDeviceIds, false);
            if (rows) next->Allocate();
            // Every remaining row is generated text or trailing prompt text. Its
            // three coordinates coincide. Compressed visual keys stay untouched.
#ifdef USE_CUDA
            if (rows && tail->dataDevice == CUDA) {
                Qwen4CudaDeviceGuard guard(tail->dataDeviceIds);
                for (int axis = 0; axis < newAxes; ++axis)
                    FastllmCudaMemcpy2DDeviceToDevice(static_cast<float *>(next->cudaData) + axis,
                        newAxes * sizeof(float), tail->cudaData, oldAxes * sizeof(float), sizeof(float), rows);
            } else
#endif
            {
                for (int row = 0; row < rows; ++row)
                    std::fill_n(reinterpret_cast<float *>(next->cpuData) + row * newAxes, newAxes,
                                reinterpret_cast<const float *>(tail->cpuData)[row * oldAxes]);
            }
            tail = std::move(next);
        }
    }

    bool Qwen4ExpModel::PrepareMediaDecode(ResponseContext &context, Data &position) {
        return context.curTokens && PrepareMediaDecode(context.pastKeyValues, context.multimodalInput, position);
    }

    bool Qwen4ExpModel::PrepareMediaDecode(std::vector<std::pair<Data, Data>> &cache,
            const std::map<std::string, std::vector<Data *>> &media, Data &position) {
#ifndef USE_CUDA
        return false;
#else
        if (!GetFastllmEnv().cudaGraph || executionMode != ExecutionMode::Gpu ||
            !RequestAdmissionCache() || GetKVCacheInCPU() || kvCacheId < 0 || size_t(kvCacheId) >= cache.size() ||
            position.dataDevice != CPU || position.dataType != FLOAT32 || !position.cpuData ||
            position.Count(0) != 1) return false;
        auto delta = media.find("mrope_position_delta");
        if (delta == media.end() || delta->second.size() != 1) return false;
        const Data *offset = delta->second.front();
        if (!offset || offset->dataType != FLOAT32 || offset->dataDevice != CPU ||
            !offset->cpuData || offset->Count(0) != 1) return false;
        const auto &key = cache[kvCacheId].first;
        const Data *owner = &cache.front().first;
        std::unique_lock<std::mutex> tpGuard;
        if (threadTpState) tpGuard = std::unique_lock<std::mutex>(threadTpState->forwardMutex);
        std::lock_guard<std::mutex> lock(stateMutex);
        auto found = requestStates.find(owner);
        if (found == requestStates.end() || !found->second.hasMultimodalInput) return false;
        auto &state = found->second;
        if (!state.scalarMediaDecode) {
            if (key.dims.size() != 3 || indexerCompressRatio <= 0 || state.mediaEnd <= 0 ||
                key.dims[1] - key.dims[1] % indexerCompressRatio < state.mediaEnd) return false;
            auto hasDeviceIndex = [&](const RequestState &local, int layer) {
                const auto index = local.indexerBlockKeyTensors.find(layer);
                return index != local.indexerBlockKeyTensors.end() && index->second &&
                    (Qwen4IsPagedIndex(*index->second) || (kvMemConfig.enabled && index->second->cudaData));
            };
            auto canCompact = [&](const RequestState &local) {
                if (!local.causalServingCache || !local.servingCache || !local.hasMultimodalInput) return false;
                for (int layer = 0; layer < block_cnt; ++layer)
                    if (!IsLinearAttentionLayer(layer) && !hasDeviceIndex(local, layer)) return false;
                const auto &mtp = local.mtpState;
                if (!mtp || mtp->key.dims.empty()) return true;
                return mtp->key.dims.size() == 3 && hasDeviceIndex(mtp->attentionState, block_cnt) &&
                    mtp->key.dims[1] - mtp->key.dims[1] % indexerCompressRatio >= state.mediaEnd;
            };
            if (threadTpState) {
                auto &tp = *threadTpState;
                auto entry = tp.caches.find(owner);
                if (entry == tp.caches.end() || !entry->second || entry->second->failed) return false;
                auto &slot = *entry->second;
                if (tp.ranks.empty() || slot.ranks.size() != tp.ranks.size()) return false;
                std::vector<RequestState *> states;
                for (size_t r = 0; r < tp.ranks.size(); ++r) {
                    const auto &local = r == 0 && !slot.ownsRankZero ? cache : slot.ranks[r];
                    if (local.empty()) return false;
                    auto &requests = tp.ranks[r]->requestStates;
                    auto it = requests.find(&local.front().first);
                    if (it == requests.end() || !canCompact(it->second)) return false;
                    states.push_back(&it->second);
                }
                tp.RunRanks([&](int r) { SetPositionLayout(*states[r], PositionLayout::CompactMedia); });
            } else if (!canCompact(state)) return false;
            SetPositionLayout(state, PositionLayout::CompactMedia);
        }
        *reinterpret_cast<float *>(position.cpuData) += *reinterpret_cast<const float *>(offset->cpuData);
        return true;
#endif
    }

    static void Qwen4SplitCpu(const Data &input, int axis, int start, int end, Data &output) {
        ((Executor*)GetExecutor())->RunOnDevice("cpu", "Split",
            {{"input", const_cast<Data*>(&input)}, {"output", &output}},
            {}, {{"axis", axis}, {"start", start}, {"end", end}});
    }

    std::vector<int> Qwen4ExpModel::ForwardMultimodal(
            const Data &inputIds, const Data &attentionMask,
            const Data &positionIds,
            std::vector<std::pair<Data, Data>> &pastKeyValues,
            const std::map<std::string, std::vector<Data *>> &multimodalInput,
            const GenerationConfig &generationConfig,
            const LastTokensManager &lastTokens,
            std::vector<std::vector<float> *> *retLogits) {
        if (const char *error = MultimodalRequestError()) throw std::invalid_argument(error);
        AssertInFastLLM(
            inputIds.dims.size() == 2 && inputIds.dims[0] == 1,
            "Qwen4-Exp multimodal inference supports one request at a time.");
        AssertInFastLLM(
            (int)pastKeyValues.size() >= this->block_cnt,
            "Qwen4-Exp multimodal inference received too few cache slots.");

        RequestState *requestState;
        {
            std::lock_guard<std::mutex> guard(stateMutex);
            requestState = &requestStates[&pastKeyValues[0].first];
            requestState->hasMultimodalInput = true;
        }
        const bool rawMedia = multimodalInput.count("image_frames") || multimodalInput.count("video_frames");
        const bool newMedia = rawMedia && !multimodalInput.count("mrope_position_delta");
        const int restored = newMedia && !requestState->prefixImages.empty() ? (int)requestState->processedTokens.size() : 0;
        if (!restored && !pastKeyValues[0].second.dims.empty()) {
            Data positions;
            auto delta = multimodalInput.find("mrope_position_delta");
            if (delta != multimodalInput.end() && !delta->second.empty() && delta->second[0]) {
                const bool singlePosition = inputIds.dims[1] == 1 && positionIds.Count(0) == 1;
                if (singlePosition) positions.CopyFrom(positionIds);
                if (!singlePosition || !PrepareMediaDecode(pastKeyValues, multimodalInput, positions))
                    AdjustPositionIdsWithDelta(positionIds, *delta->second[0], positions);
            } else {
                // Direct callers can supply their own scalar decode positions.
                return {Forward(inputIds, attentionMask, positionIds, pastKeyValues, generationConfig,
                    lastTokens, retLogits && !retLogits->empty() ? retLogits->front() : nullptr)};
            }
            return ForwardPrepared(1, inputIds, attentionMask, positions, pastKeyValues,
                generationConfig, lastTokens, retLogits, nullptr);
        }
        PrepareWeights();

        auto &mutableInputs = const_cast<
            std::map<std::string, std::vector<Data *>> &>(multimodalInput);
        auto imageFrames = multimodalInput.find("image_frames");
        auto videoFrames = multimodalInput.find("video_frames");
        auto imageGrid = multimodalInput.find("image_grid_thw");
        auto videoGrid = multimodalInput.find("video_grid_thw");
        const bool hasRawMedia =
            (imageFrames != multimodalInput.end() &&
             !imageFrames->second.empty()) ||
            (videoFrames != multimodalInput.end() &&
             !videoFrames->second.empty());

        Data imageFeatures, videoFeatures;
        const Data *imageEmbeds = nullptr;
        const Data *videoEmbeds = nullptr;
        auto modalityTypes = multimodalInput.find("mm_token_type_ids");
        auto mropePositions = multimodalInput.find("mrope_position_ids");
        if (hasRawMedia) {
            // Only the position builder and the cached feature count should
            // ignore literal pad IDs. Keep the actual text embeddings and
            // prefix tokens byte-for-byte identical to a text-only request.
            Data originalIds;
            const auto literals = multimodalInput.find("media_literal_positions");
            int cachedImages = 0, cachedVideo = 0;
            if (restored || literals != multimodalInput.end()) {
                Data suffix(inputIds);
                suffix.ToDevice(CPU);
                ToDataTypeForceCPU(suffix, FLOAT32);
                std::vector<float> ids;
                if (restored) ids.assign(requestState->processedTokens.begin(), requestState->processedTokens.end());
                const auto *values = (const float *)suffix.cpuData;
                ids.insert(ids.end(), values, values + suffix.Count(0));
                if (literals != multimodalInput.end()) {
                    const Data *positions = literals->second.size() == 1 ? literals->second.front() : nullptr;
                    if (!positions || positions->dataType != INT32 || positions->dataDevice != CPU ||
                        !positions->cpuData || positions->dims.size() != 2 || positions->dims[1] != 1)
                        throw std::invalid_argument("Invalid Qwen4 literal media positions.");
                    const auto *rows = reinterpret_cast<const int *>(positions->cpuData);
                    for (int i = 0; i < positions->dims[0]; ++i) {
                        if ((size_t)rows[i] >= ids.size() ||
                            (ids[rows[i]] != imageTokenId && ids[rows[i]] != videoTokenId))
                            throw std::invalid_argument("Qwen4 literal media position does not match prompt.");
                        ids[rows[i]] = 0;
                    }
                }
                cachedImages = std::count(ids.begin(), ids.begin() + restored, imageTokenId);
                cachedVideo = std::count(ids.begin(), ids.begin() + restored, videoTokenId);
                originalIds.CopyFrom(Data(FLOAT32, {1, (int)ids.size()}, ids));
            }
            std::vector<std::vector<int>> imageGrids, videoGrids;
            auto encode = [&](auto frames, auto grid, bool video, Data &features, std::vector<std::vector<int>> &grids) {
                if (frames == multimodalInput.end()) return;
                const int cachedRows = video ? cachedVideo : cachedImages;
                const auto keys = multimodalInput.find(video ? "video_cache_keys" : "image_cache_keys");
                EncodeVisualItems(frames->second,
                    grid != multimodalInput.end() && !grid->second.empty() ? grid->second[0] : nullptr,
                    video, features, grids,
                    keys != multimodalInput.end() && keys->second.size() == 1 ? keys->second[0] : nullptr, cachedRows);
            };
            encode(imageFrames, imageGrid, false, imageFeatures, imageGrids);
            encode(videoFrames, videoGrid, true, videoFeatures, videoGrids);

            Data computedTypes, computedPositions, computedDelta;
            BuildMultimodalPositionData(originalIds.dims.empty() ? inputIds : originalIds, imageGrids, videoGrids,
                computedTypes, computedPositions, computedDelta);
            auto publish = [&](const char *name, Data &value, bool slice) {
                auto &slot = mutableInputs[name];
                if (slot.empty()) slot.push_back(new Data());
                if (slice && restored) Qwen4SplitCpu(value, 1, restored, value.dims[1], *slot[0]);
                else slot[0]->CopyFrom(value);
            };
            publish("mm_token_type_ids", computedTypes, true);
            publish("mrope_position_ids", computedPositions, true);
            publish("mrope_position_delta", computedDelta, false);
            const float *types = (const float *)computedTypes.cpuData;
            for (int i = computedTypes.dims[1]; i > 0; --i) {
                if (types[i-1] != 0) { requestState->mediaEnd = i; break; }
            }
            modalityTypes = mutableInputs.find("mm_token_type_ids");
            mropePositions = mutableInputs.find("mrope_position_ids");
            imageEmbeds = imageFeatures.dims.empty()
                ? nullptr : &imageFeatures;
            videoEmbeds = videoFeatures.dims.empty()
                ? nullptr : &videoFeatures;
        } else {
            auto images = multimodalInput.find("image_embeds");
            if (images != multimodalInput.end() && !images->second.empty()) {
                imageEmbeds = images->second[0];
            }
            auto videos = multimodalInput.find("video_embeds");
            if (videos != multimodalInput.end() && !videos->second.empty()) {
                videoEmbeds = videos->second[0];
            }
        }
        AssertInFastLLM(
            modalityTypes != mutableInputs.end() &&
                !modalityTypes->second.empty() &&
                mropePositions != mutableInputs.end() &&
                !mropePositions->second.empty(),
            "Qwen4-Exp multimodal inference needs modality and M-RoPE positions.");

        Data types(*modalityTypes->second[0]), positions(*mropePositions->second[0]);
        types.ToDevice(CPU);
        positions.ToDevice(CPU);
        ToDataTypeForceCPU(types, FLOAT32);
        ToDataTypeForceCPU(positions, FLOAT32);
        const int length = inputIds.dims[1];
        const int chunk = GetChunkedPrefillSize() > 0 ? GetChunkedPrefillSize() : length;
        const float *tags = (const float *)types.cpuData;
        int imageRow = 0, videoRow = 0;
        GenerationConfig stepConfig = generationConfig;
        stepConfig.input_token_length = std::max(restored + length, generationConfig.input_token_length);
        std::vector<int> result;
        // TP transfers ownership of the embedding table to its ranks during loading.
        auto &embeddingOwner = threadTpState ? *threadTpState->ranks.front() : *this;
        Data &weight = embeddingOwner.weight[languagePrefix + "embed_tokens.weight"];
        // A nearby restored checkpoint already covers this edit.
        const int gap = CanRecordPrefixSnapshot() ? MediaPrefixBoundary(*requestState) - restored : 0;
        const int mediaCut = gap >= std::max(2, GetPageLen()) ? gap : 0;
        for (int start = 0; start < length;) {
            int end = std::min(start + chunk, length);
            if (start < mediaCut) end = std::min(end, mediaCut);
            // Never split a visual item to create the last-token boundary.
            if (PrefixCacheEnabled() && !requestState->prefixImages.empty() && end == length &&
                end - start > 1 && restored + end - 1 >= requestState->mediaEnd) --end;
            Data ids, pos, tokenTypes, embedding, images, videos, mask;
            Qwen4SplitCpu(inputIds, 1, start, end, ids);
            Qwen4SplitCpu(positions, 1, start, end, pos);
            Qwen4SplitCpu(types, 1, start, end, tokenTypes);
            auto take = [&](const Data *values, int type, int &row, Data &part) -> const Data* {
                const int count = std::count(tags + start, tags + end, (float)type);
                if (!count) return nullptr;
                AssertInFastLLM(values && values->dims.size() >= 2, "Qwen4 media features missing.");
                const int axis = values->dims.size() - 2;
                AssertInFastLLM(row + count <= values->dims[axis], "Qwen4 media features too short.");
                Qwen4SplitCpu(*values, axis, row, row + count, part);
                row += count;
                return &part;
            };
            // Vision can run on another GPU. Look up text on its language rank
            // so the executor does not migrate that rank's embedding table.
            ApplyDeviceMap(embeddingOwner.deviceMap, 1, embeddingOwner.block_cnt);
            Embedding(ids, weight, embedding);
            MergeMultimodalFeaturesIntoText(tokenTypes, take(imageEmbeds, 1, imageRow, images),
                take(videoEmbeds, 2, videoRow, videos), embedding);
            if (!threadTpState && weight.dataDevice != CPU) embedding.ToDevice(weight.dataDevice, weight.dataDeviceIds);
            if (!attentionMask.dims.empty()) {
                Data rows;
                Split(attentionMask, -2, start, end, rows);
                Split(rows, -1, 0, restored + end, mask);
            }
            result = ForwardPrepared(1, ids, mask, pos, pastKeyValues, stepConfig,
                lastTokens, end == length ? retLogits : nullptr, &embedding);
            start = end;
        }
        return result;
    }

    int Qwen4ExpModel::Forward(
            const Data &inputIds,
            const Data &attentionMask,
            const Data &positionIds,
            std::vector<std::pair<Data, Data>> &pastKeyValues,
            const GenerationConfig &generationConfig,
            const LastTokensManager &lastTokens,
            std::vector<float> *retLogits) {
        std::vector<std::vector<float> *> batchLogits = {retLogits};
        return ForwardBatch(1, inputIds, attentionMask, positionIds,
                            pastKeyValues, generationConfig, lastTokens,
                            &batchLogits)[0];
    }

    void Qwen4ExpModel::ResetDecodeServingState(RequestState &state, bool freezeGraphs) {
#ifdef USE_CUDA
        Qwen4CudaDeviceGuard deviceGuard;
#endif
        RequestState fresh;
        fresh.reusableGraphRequest = true;
        fresh.servingSlot = state.servingSlot;
        fresh.batchState = state.batchState;
        fresh.decodeGraphsFrozen = freezeGraphs;
        fresh.servingCache = state.servingCache;
#ifdef USE_CUDA
        fresh.deferredLinearUpdates[0] = std::move(state.deferredLinearUpdates[0]);
        fresh.deferredLinearUpdates[1] = std::move(state.deferredLinearUpdates[1]);
        fresh.deferredLinearSlot = 0;
        fresh.deferredLinearPendingSlot = 0;
        fresh.deferredLinearCommitted = 0;
        fresh.deferredLinearDevice = -1;
        // PLE is part of the captured backbone. Keep its owned history
        // addresses across requests, but erase both buffers before reusing
        // the slot so neither ordinary decode nor MTP sees prior tokens.
        if (UseFullHybridGraph() || state.batchState) {
            std::map<int, std::pair<std::vector<void*>, std::vector<size_t>>> pleZeros;
            for (int index = 0; index < 2; ++index) {
                auto &history = state.pleConvHistoryTensors[index];
                if (history && history->dataDevice == CUDA && history->cudaData &&
                    !history->isFake && !history->cudaDataBorrowed) {
                    const int dev = history->dataDeviceIds.empty() ? -1 : history->dataDeviceIds.front();
                    pleZeros[dev].first.push_back(history->cudaData);
                    pleZeros[dev].second.push_back(history->GetBytes());
                    fresh.pleConvHistoryTensors[index] = std::move(history);
                }
            }
            for (auto &kv : pleZeros) {
                if (kv.first >= 0) FastllmCudaSetDevice(kv.first);
                qwen4::Memset0BatchAsync(kv.second.first.data(), kv.second.second.data(),
                                         (int)kv.second.first.size());
            }
        }
#endif
        fresh.indexerTailKeyTensors.swap(state.indexerTailKeyTensors);
        fresh.indexerTailPositionTensors.swap(state.indexerTailPositionTensors);
        fresh.indexerBlockKeyTensors.swap(state.indexerBlockKeyTensors);
        fresh.indexerHostMirrorTransfers.swap(state.indexerHostMirrorTransfers);
        for (auto *tensors : {&fresh.indexerTailKeyTensors,
                              &fresh.indexerTailPositionTensors,
                              &fresh.indexerBlockKeyTensors}) {
            for (auto &item : *tensors) {
                if (item.second && !item.second->dims.empty()) {
                    auto dims = item.second->dims;
                    dims[0] = 0;
                    item.second->Resize(dims);
                }
            }
        }
        for (auto &item : fresh.indexerHostMirrorTransfers) {
#ifdef USE_CUDA
            if (item.second) {
                item.second->MarkDeviceSynchronized();
                item.second->Rollback(0);
            }
#endif
        }
        fresh.mtpState = std::move(state.mtpState);
        if (fresh.mtpState) {
            auto &mtp = *fresh.mtpState;
            ResetDecodeServingState(mtp.attentionState, freezeGraphs);
            for (Data *tensor : {&mtp.key, &mtp.value}) {
#ifdef USE_CUDA
                if (!tensor->dataDeviceIds.empty()) FastllmCudaSetDevice(tensor->dataDeviceIds.front());
#endif
                if (!tensor->dims.empty()) Qwen4ResizeKVCache(*tensor, 0);
            }
            mtp.dflashSession.reset();
            mtp.proposals.clear();
            mtp.pendingOutputTokens.clear();
            mtp.proposalCount = 0;
            mtp.sampleProposal = false;
            mtp.proposalTemperature = 1.0f;
            mtp.deferredPosition.clear();
            mtp.hasDeferredTargetHidden = false;
            mtp.targetCheckpointPrepared = false;
            // Keep checkpoint allocations and graph inputs at their captured
            // addresses. The first new checkpoint overwrites their contents.
        }
        state = std::move(fresh);
    }

    void Qwen4ExpModel::ReleaseDecodeServingSlot(
            std::unique_ptr<DecodeServingSlot> &slot) {
        if (!slot) return;
#ifdef USE_CUDA
        Qwen4CudaDeviceGuard deviceGuard;
        for (int device : slot->devices) {
            FastllmCudaSetDevice(device);
            ForceDeviceSync();
        }
#endif
        if (!slot->cache.empty()) {
            InvalidateServingBatchGraphs(&slot->cache.front().first);
            std::lock_guard<std::mutex> guard(stateMutex);
            const Data *key = &slot->cache.front().first;
            decodeCudaGraphStates.erase(key);
            requestStates.erase(key);
            if (requestStates.empty()) peakVerifyBatch.store(0, std::memory_order_relaxed);
        }
        slot.reset();
    }

    void Qwen4ExpModel::RemoveDecodeServingRequest(const Data *key, bool reusable) {
        std::lock_guard<std::mutex> guard(decodeServingMutex);
        auto found = decodeServingSlots.find(key);
        if (found == decodeServingSlots.end()) {
            // TP retires rank-local owners in ReleaseCache. Multi-slot KVMem
            // on one device binds graphs directly to the scheduler request.
            if (kvMemConfig.enabled && maxBatch > 1 && !threadTpState)
                InvalidateServingBatchGraphs(key);
            return;
        }
        auto &slot = found->second;
        if (!slot) {
            decodeServingSlots.erase(found);
            return;
        }
        if (reusable && !slot->failed && idleDecodeServingSlots.size() < size_t(std::max(1, maxBatch))) {
#ifdef USE_CUDA
            Qwen4CudaDeviceGuard deviceGuard;
            for (int device : slot->devices) {
                FastllmCudaSetDevice(device);
                ForceDeviceSync();
            }
#endif
            // The scheduler checks free pages before calling ForwardBatch.
            // Release logical KV occupancy now, while keeping page tables and
            // graph-owned storage alive; an idle long request must not block
            // admission of the next request into this same bounded pool.
            {
                std::lock_guard<std::mutex> stateGuard(stateMutex);
                // Short generations may not reach every capture shape.
                // Single-device and full hybrid graphs can finish on reuse.
                const bool freezeGraphs = slot->devices.size() != 1 && !UseFullHybridGraph();
                ResetDecodeServingState(requestStates[&slot->cache.front().first], freezeGraphs);
            }
            for (int layer = 0; layer < block_cnt; ++layer) {
                if (IsLinearAttentionLayer(layer)) continue;
                for (Data *tensor : {&slot->cache[layer].first, &slot->cache[layer].second}) {
#ifdef USE_CUDA
                    if (!tensor->dataDeviceIds.empty()) FastllmCudaSetDevice(tensor->dataDeviceIds.front());
#endif
                    if (!tensor->dims.empty()) Qwen4ResizeKVCache(*tensor, 0);
                }
            }
            idleDecodeServingSlots.push_back(std::move(slot));
        } else ReleaseDecodeServingSlot(slot);
        decodeServingSlots.erase(found);
        if (decodeServingSlots.empty()) peakVerifyBatch.store(0, std::memory_order_relaxed);
    }

    std::vector<int> Qwen4ExpModel::ForwardBatch(
            int batch, const Data &inputIds, const Data &attentionMask,
            const Data &positionIds, std::vector<std::pair<Data, Data>> &pastKeyValues,
            const GenerationConfig &generationConfig, const LastTokensManager &lastTokens,
            std::vector<std::vector<float> *> *retLogits) {
        return ForwardPrepared(batch, inputIds, attentionMask, positionIds, pastKeyValues,
            generationConfig, lastTokens, retLogits, nullptr);
    }

    std::vector<int> Qwen4ExpModel::ForwardPrepared(
            int batch, const Data &inputIds, const Data &attentionMask,
            const Data &positionIds, std::vector<std::pair<Data, Data>> &pastKeyValues,
            const GenerationConfig &generationConfig, const LastTokensManager &lastTokens,
            std::vector<std::vector<float> *> *retLogits, const Data *embedding) {
#ifdef USE_CUDA
        CudaPrefillReservationScope reservation(&prefillReservation);
#endif
        AssertInFastLLM(batch == 1 && inputIds.dims.size() == 2 &&
                        inputIds.dims[0] == 1,
                        "Qwen4-Exp currently runs one request per Forward call.");
        AssertInFastLLM((int)pastKeyValues.size() >= this->block_cnt,
                        "Qwen4-Exp received too few cache slots.");
        {
            std::lock_guard<std::mutex> guard(stateMutex);
            requestStates[&pastKeyValues.front().first].cacheOwner = &pastKeyValues;
        }
        std::vector<int> result;
        WithDecodeServingCache(pastKeyValues, [&](auto &cache) {
            result = ForwardBatchInternal(batch, inputIds, attentionMask, positionIds,
                cache, generationConfig, lastTokens, retLogits, nullptr, embedding);
            return true;
        });
        return result;
    }

#ifdef USE_CUDA
    // SetMaxPages allocates a trie even for a request that never caches prefixes.
    struct Qwen4PagePool final : PagedCacheManager {
        ~Qwen4PagePool() {
            if (trieRoot) EvictTrieSubtree(trieRoot);
        }
    };

    // A bounded request that cannot evict a page can use the ordinary
    // device-only KV layout for its entire lifetime. The slot owns the page
    // tables and index. Only the payload aliases the retained hot allocation.
    static bool Qwen4BindResidentPlane(Data &tensor, const std::shared_ptr<Qwen4KvMem> &storage,
                                       bool value, int pages, int page, int ratio, int indexDim, DataType type) {
        auto pool = std::make_shared<Qwen4PagePool>();
        pool->type = PagedCacheManager::PAGED_CACHE_MANAGER_TYPE_KV_CACHE;
        pool->pageLen = page;
        pool->dataType = type;
        pool->UpdateUnitSize();
        pool->dataDevice = CUDA;
        pool->dataDeviceIds = {FastllmCudaGetDevice()};
        pool->Resize({pages, page, storage->heads, storage->dim});
        pool->cudaData = value ? storage->deviceValue : storage->deviceKey;
        pool->cudaDataBorrowed = true;
        pool->kvStorageOwner = storage;
        pool->SetMaxPages(pages);
        if (!value) {
            auto &aux = pool->auxiliaryPages;
            aux = std::make_unique<Data>(FLOAT32);
            aux->dataDevice = CUDA;
            aux->dataDeviceIds = pool->dataDeviceIds;
            aux->Resize({pages, page / ratio, indexDim});
            const auto result = FastllmCudaTryMalloc(&aux->cudaData, aux->GetBytes());
            if (result == FASTLLM_CUDA_TRY_MALLOC_CAPACITY_FAILURE) return false;
            AssertInFastLLM(result == FASTLLM_CUDA_TRY_MALLOC_SUCCESS, "Qwen4 resident index allocation failed.");
        }
        Qwen4AttachPagedCache(*pool, tensor);
        tensor.kvStorageOwner = pool;
        return true;
    }

    int Qwen4ExpModel::ResidentKvTokens(int requestTokens) const {
        if (!kvMemConfig.enabled || requestTokens <= 0 || maxBatch != 1 || PrefixCacheEnabled()) return 0;
        const int page = std::max(1, GetPageLen());
        const int resident = std::min(kvMemConfig.residentTokens, kvMemConfig.maxTokens) / page * page;
        if (!SupportsPagedQsaIndex(page) || resident < indexerBudget ||
            int64_t(requestTokens) + KvMemLookahead() > resident) return 0;

        // The reservation and draft lookahead are shared. Each rank owns its KV payload.
        auto ready = [](const Qwen4ExpModel &model) {
            return model.executionMode == ExecutionMode::Gpu && model.deviceMap.size() == 1 &&
                   model.servingCache && !model.servingCache->kvMemStorage.empty();
        };
        if (!threadTpState) return ready(*this) ? resident : 0;
        const auto &ranks = threadTpState->ranks;
        for (const auto &rank : ranks)
            if (!ready(*rank)) return 0;
        return ranks.empty() ? 0 : resident;
    }

    bool Qwen4ExpModel::BindResidentPages(std::vector<std::pair<Data, Data>> &cache,
                                          int device, int resident) const {
        Qwen4CudaDeviceGuard guard({device});
        const auto &stores = servingCache->kvMemStorage;
        const int page = std::max(1, GetPageLen());
        const int pages = resident / page;
        const int ratio = indexerCompressRatio, dim = indexerHeadDim;
        const int64_t bytes = stores.size() * (size_t(resident / ratio) * dim * sizeof(float) +
                                                2 * size_t(pages) * sizeof(int));
        if (bytes > Qwen4KvAvailableBytes(device)) return false;
        for (int layer = 0; layer < block_cnt; ++layer) {
            if (IsLinearAttentionLayer(layer)) continue;
            auto it = stores.find(layer);
            auto storage = it == stores.end() ? nullptr : it->second;
            auto &kv = cache[layer];
            if (storage && storage->resident >= resident &&
                Qwen4BindResidentPlane(kv.first, storage, false, pages, page, ratio, dim, kvCacheDataType) &&
                Qwen4BindResidentPlane(kv.second, storage, true, pages, page, ratio, dim, kvCacheDataType)) continue;
            // The graph must see just one layout, even if allocation failed halfway through.
            for (auto &pair : cache) {
                if (Qwen4IsPagedKV(pair.first)) Qwen4ResetCacheTensor(pair.first, false);
                if (Qwen4IsPagedKV(pair.second)) Qwen4ResetCacheTensor(pair.second, false);
            }
            return false;
        }
        return true;
    }
#endif

    // Caller holds decodeServingMutex. The scheduler owns logical request
    // metadata; persistent slots own the addresses captured by CUDA graphs.
    std::vector<std::pair<Data, Data>> &Qwen4ExpModel::BindDecodeServingCache(
            std::vector<std::pair<Data, Data>> &cache) {
#ifdef USE_CUDA
        bool reusable = false;
        int kvMemTokens = 0;
        if (!cache.empty() && threadTpRank < 0 && !threadTpState) {
            std::lock_guard<std::mutex> guard(stateMutex);
            auto state = requestStates.find(&cache.front().first);
            if (state != requestStates.end()) {
                if (state->second.servingSlot) return cache;
                reusable = state->second.reusableGraphRequest;
                kvMemTokens = state->second.kvMemTokens;
            }
        }
        if (reusable) {
            auto &slot = decodeServingSlots[&cache.front().first];
            if (!slot) {
                const int resident = ResidentKvTokens(kvMemTokens);
                // Direct graphs capture refill tables, paged graphs capture a
                // different layout. Retire the old slot before changing modes.
                if (kvMemConfig.enabled && maxBatch == 1 && !idleDecodeServingSlots.empty() &&
                    Qwen4IsPagedKV(idleDecodeServingSlots.front()->cache[kvCacheId].first) != (resident > 0)) {
                    if (resident) {
                        std::lock_guard<std::mutex> guard(stateMutex);
                        RecycleQsaHostMirrors(&idleDecodeServingSlots.front()->cache.front().first);
                    }
                    ReleaseDecodeServingSlot(idleDecodeServingSlots.front());
                    idleDecodeServingSlots.clear();
                }
                auto idle = std::min_element(idleDecodeServingSlots.begin(), idleDecodeServingSlots.end(),
                    [](const auto &a, const auto &b) { return a->id < b->id; });
                const bool reused = idle != idleDecodeServingSlots.end();
                if (reused) { slot = std::move(*idle); idleDecodeServingSlots.erase(idle); }
                else {
                    slot = std::make_unique<DecodeServingSlot>();
                    slot->id = nextDecodeServingSlot++;
                    slot->cache.reserve(block_cnt);
                    for (int layer = 0; layer < block_cnt; ++layer)
                        slot->cache.emplace_back(Data(cache[layer].first.dataType), Data(cache[layer].second.dataType));
                    std::set<int> devices;
                    for (const auto &layer : servingCache->layers)
                        for (const auto &pool : {layer.first, layer.second})
                            if (pool) devices.insert(pool->dataDeviceIds.front());
                    if (servingCache->mtp.first) devices.insert(servingCache->mtp.first->dataDeviceIds.front());
                    slot->devices.assign(devices.begin(), devices.end());
                    if (resident && slot->devices.size() == 1)
                        BindResidentPages(slot->cache, slot->devices.front(), resident);
                }
                Qwen4CudaDeviceGuard deviceGuard;
                for (int device : slot->devices) { FastllmCudaSetDevice(device); if (reused) ForceDeviceSync(); }
                {
                    std::lock_guard<std::mutex> guard(stateMutex);
                    auto &state = requestStates[&slot->cache.front().first];
                    ResetDecodeServingState(state, reused && slot->devices.size() != 1 && !UseFullHybridGraph());
                    state.kvMemTokens = kvMemTokens;
                    state.servingSlot = slot.get();
                }
                std::map<int, std::pair<std::vector<void*>, std::vector<size_t>>> linearZeros;
                for (int layer = 0; reused && layer < block_cnt; ++layer)
                    for (Data *tensor : {&slot->cache[layer].first, &slot->cache[layer].second}) {
                        if (IsLinearAttentionLayer(layer)) {
                            if (tensor->dataDevice == DataDevice::CUDA && tensor->cudaData && tensor->expansionBytes > 0) {
                                const uint64_t bytes = tensor->expansionDims.empty() &&
                                    !tensor->isModelWeight && !tensor->isKVCache
                                    ? std::min(tensor->GetBytes(), tensor->expansionBytes)
                                    : tensor->expansionBytes;
                                const int dev = tensor->dataDeviceIds.empty() ? -1 : tensor->dataDeviceIds.front();
                                linearZeros[dev].first.push_back(tensor->cudaData);
                                linearZeros[dev].second.push_back((size_t)bytes);
                            } else {
                                if (!tensor->dataDeviceIds.empty()) FastllmCudaSetDevice(tensor->dataDeviceIds.front());
                                tensor->Allocate(0.0f);
                            }
                        } else if (!tensor->dims.empty()) {
                            if (!tensor->dataDeviceIds.empty()) FastllmCudaSetDevice(tensor->dataDeviceIds.front());
                            Qwen4ResizeKVCache(*tensor, 0);
                        }
                    }
                for (auto &kv : linearZeros) {
                    if (kv.first >= 0) FastllmCudaSetDevice(kv.first);
                    qwen4::Memset0BatchAsync(kv.second.first.data(), kv.second.second.data(),
                                             (int)kv.second.first.size());
                }
            }
            if (slot->asyncReadyPending && slot->asyncReadyEvent) {
                Qwen4CudaDeviceGuard deviceGuard;
                if (slot->asyncReadyDevice >= 0) FastllmCudaSetDevice(slot->asyncReadyDevice);
                FastllmCudaCurrentThreadStreamWaitEvent(slot->asyncReadyEvent);
                if (slot->asyncTransfer) {
                    slot->asyncTransfer->WaitOnCurrentStream();
                    slot->asyncTransfer.reset();
                }
                slot->asyncReadyPending = false;
            }
            return slot->cache;
        }
        // Incompatible requests must still be able to allocate the bounded
        // page pool. Retire graph references before releasing idle storage.
        if (!threadTpState && threadTpRank < 0) {
            for (auto &slot : idleDecodeServingSlots) ReleaseDecodeServingSlot(slot);
            idleDecodeServingSlots.clear();
        }
#endif
        return cache;
    }

    void Qwen4ExpModel::PublishDecodeServingCache(std::vector<std::pair<Data, Data>> &cache,
                                                 std::vector<std::pair<Data, Data>> &source) {
#ifdef USE_CUDA
        if (&cache == &source) return;
        auto &slot = *decodeServingSlots.at(&cache.front().first);
        std::shared_ptr<Qwen4RuntimeTensorTransfer> transfer;
        bool asyncDFlashInFlight = false;
        {
            std::lock_guard<std::mutex> guard(stateMutex);
            auto request = requestStates.find(&source.front().first);
            if (request != requestStates.end() && request->second.mtpState) {
                transfer = request->second.mtpState->targetCheckpoint.transfer;
                if (dflash && request->second.mtpState->dflashSession && slot.devices.size() == 1) {
                    asyncDFlashInFlight = dflash->PendingProposal(*request->second.mtpState->dflashSession).pending;
                }
            }
        }
        if (asyncDFlashInFlight) {
            const int dev = slot.devices.front();
            Qwen4CudaDeviceGuard deviceGuard({dev});
            if (!slot.asyncReadyEvent) {
                slot.asyncReadyEvent = FastllmCudaEventCreate();
                slot.asyncReadyDevice = dev;
            }
            FastllmCudaEventRecordCurrentThread(slot.asyncReadyEvent);
            slot.asyncTransfer = transfer;
            slot.asyncReadyPending = true;
        } else {
            // Publish to the next scheduler worker only after the independent
            // target-state transfer and this worker's draft stream complete.
            if (transfer) transfer->Synchronize();
            for (int device : slot.devices) {
                FastllmCudaSetDevice(device);
                FastllmCudaSyncCurrentThreadStream();
            }
            slot.asyncTransfer.reset();
            slot.asyncReadyPending = false;
        }
        for (int layer = 0; layer < block_cnt; ++layer) {
            const bool linear = IsLinearAttentionLayer(layer);
            AssertInFastLLM(Qwen4BorrowCudaTensor(source[layer].first, cache[layer].first, linear, false) &&
                Qwen4BorrowCudaTensor(source[layer].second, cache[layer].second, linear, false),
                "Qwen4 reusable graph slot cannot publish cache metadata.");
        }
#endif
    }

    bool Qwen4ExpModel::WithDecodeServingCache(std::vector<std::pair<Data, Data>> &cache,
            const std::function<bool(std::vector<std::pair<Data, Data>> &)> &forward) {
        std::lock_guard<std::mutex> guard(decodeServingMutex);
        try {
            auto &bound = BindDecodeServingCache(cache);
            if (!forward(bound)) return false;
            PublishDecodeServingCache(cache, bound);
            return true;
        } catch (...) {
            if (!cache.empty()) {
                auto slot = decodeServingSlots.find(&cache.front().first);
                if (slot != decodeServingSlots.end() && slot->second) slot->second->failed = true;
            }
            throw;
        }
    }

    static double Qwen4DraftClock() {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
    }

    float Qwen4ExpModel::DraftMinProbability(bool *adaptive, bool ignoreWarmup) const {
        if (adaptive) *adaptive = false;
        // Warm the maximum workspace before admitting smaller live shapes.
        if (!ignoreWarmup && ((servingCache && servingCache->preCapturingRows) || autoWarmupRunning.load()))
            return 0.f;
        const char *value = std::getenv("FASTLLM_QWEN4_MTP_MIN_P");
        if (!value || !*value) return 0.f;
        if (std::strcmp(value, "auto") == 0) {
#ifdef USE_CUDA
            // DP verification wave sizes are coordinated by the DP scheduler.
            if (adaptive) *adaptive = attentionDpRank < 0 && executionMode != ExecutionMode::Cpu;
#endif
            return 0.f;
        }
        char *end = nullptr;
        const float probability = std::strtof(value, &end);
        AssertInFastLLM(end != value && *end == '\0' &&
            std::isfinite(probability) && probability >= 0 && probability <= 1,
            "FASTLLM_QWEN4_MTP_MIN_P must be auto or in [0, 1].");
        return probability;
    }

    int Qwen4ExpModel::ConfidentDrafts(const MtpRuntimeState &mtp, int limit, float minProbability,
                                       std::vector<float> *peaks) const {
        limit = std::min(limit, int(mtp.proposals.size()));
        if (peaks) peaks->clear();
#ifdef USE_CUDA
        if (limit <= 1 || (threadTpRank > 0 && attentionDpRank < 0)) return limit;
        // The decision for position i uses its distribution, independent of the
        // draw at i. The unchanged q is subsequently used for rejection sampling.
        const float *probs = nullptr;
        int stride = 1;
        if (dflash && mtp.dflashSession) {
            auto &session = *mtp.dflashSession;
            auto pv = dflash->PendingProposal(session);
            stride = dflash->SelectorTopK();
            if (pv.pending) {
                AssertInFastLLM(pv.hostProbs && pv.readyEvent && pv.slots >= limit && pv.topK == stride,
                    "Qwen4 DFlash confidence view is incomplete.");
                FastllmCudaEventSynchronize(pv.readyEvent);
                probs = pv.hostProbs;
            } else if (session.proposal.proposalCandidateProbs.size() >= size_t(limit) * stride) {
                probs = session.proposal.proposalCandidateProbs.data();
            }
        }
        if (probs) {
            // Keep one proposal so even an uncertain lane uses the verifier
            // graph and its normal bonus/rollback path.
            for (int i = 0; i < limit; ++i) {
                const float *row = probs + i * stride;
                const float peak = *std::max_element(row, row + stride);
                if (peaks) peaks->push_back(peak);
                else if (!(peak >= minProbability)) return std::max(1, i);
            }
        }
#endif
        return limit;
    }

    void Qwen4ExpModel::GenerateMtpProposals(MtpRuntimeState &mtp, const GenerationConfig &generationConfig,
            const Data &targetHidden, const std::vector<int> &tokens, const std::vector<int> &positions,
            AdaptiveDraftWindow *window) {
        const int draftCount = Qwen4MtpDraftsPerStep();
        const float minProbability = DraftMinProbability();
        const bool checkGreedyProbability = (minProbability > 0.f || window) && generationConfig.IsSimpleGreedy();

        auto resizeMtpCache = [](Data &cache, int length) {
            if (cache.dims.size() < 2) {
                return;
            }
            Qwen4ResizeKVCache(cache, length);
        };

        mtp.proposals.clear();
        mtp.sampleProposal = !generationConfig.IsSimpleGreedy();
        mtp.collectDraftPeak = minProbability > 0.f || window;
        if (window) mtp.draftPeaks.clear();
        mtp.proposalTemperature = generationConfig.temperature;
        mtp.proposalCount = 0;
        std::vector<Data> hiddenStates(2);
        int currentHidden = 0;
        Data &sampledTokenIds = mtp.sampledTokenIds;
        Data &sampledTokenValues = mtp.sampledTokenValues;
        bool deviceChain = false;
#ifdef USE_CUDA
        Data &tokenEmbedding = this->weight[
            languagePrefix + "embed_tokens.weight"];
        bool chainBackend = threadTpRank < 0;
#ifndef USE_ROCM
        chainBackend = chainBackend ||
            (!mtp.sampleProposal && threadTpOwner != nullptr && threadTpOwner->vocabSize > 0 &&
             Qwen4CudaOnlyDeviceMap(this->deviceMap) &&
             Qwen4CudaOnlyDeviceMap(this->moeDeviceMap) &&
             Qwen4CudaOnlyDeviceMap(this->layeredMoeDeviceMap) &&
             !this->mtpMoeWeights.empty() &&
             !FastllmCudaUseMoeHybrid(this->mtpMoeWeights.data(), this->mtpMoeWeights.size()));
#endif
        if (!checkGreedyProbability && chainBackend && draftCount > 0 &&
            targetHidden.dataDevice == DataDevice::CUDA &&
            targetHidden.cudaData != nullptr &&
            tokenEmbedding.dataDevice == DataDevice::CUDA &&
            tokenEmbedding.cudaData != nullptr) {
            const int device = targetHidden.dataDeviceIds.empty()
                ? FastllmCudaGetDevice()
                : targetHidden.dataDeviceIds[0];
            deviceChain = device >= 0 &&
                Qwen4PrepareDecodeGraphWorkspace(
                    sampledTokenIds, DataType::INT32,
                    {draftCount}, device) &&
                Qwen4PrepareDecodeGraphWorkspace(
                    sampledTokenValues, DataType::FLOAT32,
                    {draftCount}, device);
        }
        deviceChain = ThreadTpAllTrue(deviceChain);
#endif
        float probability = 0;
        if (window && threadTpRank <= 0) window->BeginSequence(1, Qwen4DraftClock());
        const int first = RunMtpDraft(
            mtp, targetHidden, tokens, positions,
            &hiddenStates[currentHidden], true, nullptr,
            deviceChain ? &sampledTokenIds : nullptr,
            deviceChain ? &sampledTokenValues : nullptr, 0,
            checkGreedyProbability ? &probability : nullptr);
        bool finish = false;
        auto meetsThreshold = [&] {
#ifdef USE_CUDA
            if (window) {
                using Action = AdaptiveDraftWindow::Action;
                Action choice = Action::Finish;
                if (threadTpRank <= 0) {
                    const float peak = checkGreedyProbability ? probability : mtp.LastProposalPeak();
                    choice = window->Step(int(mtp.draftPeaks.size()), &peak, Qwen4DraftClock());
                    if (choice != Action::Discard) mtp.draftPeaks.push_back(peak);
                }
                if (threadTpOwner) choice = Action(threadTpOwner->BroadcastToken(threadTpRank, int(choice)));
                finish = choice == Action::Finish;
                return choice != Action::Discard;
            }
#endif
            if (minProbability <= 0.f) return true;
            if (checkGreedyProbability) return ThreadTpAllTrue(probability >= minProbability);
#ifdef USE_CUDA
            return ThreadTpAllTrue(threadTpRank > 0 || mtp.LastProposalPeak() >= minProbability);
#else
            return true;
#endif
        };
        const bool firstConfident = (mtp.sampleProposal && draftCount == 1) || meetsThreshold();
        if (!firstConfident && !mtp.sampleProposal) {
            // The first draft has consumed only committed input. Keep its
            // state, but the next ordinary target step invalidates the old
            // verifier checkpoint even though no draft was admitted.
            mtp.targetCheckpointPrepared = false;
            return;
        }
        if (draftCount <= 1 || !firstConfident || finish) {
            if (first >= 0) {
                mtp.proposals.push_back(first);
            } else {
#ifdef USE_CUDA
                mtp.proposals.resize(1);
                FastllmCudaCopyFromDeviceToHost(
                    mtp.proposals.data(), sampledTokenIds.cudaData,
                    sizeof(int));
#endif
            }
            return;
        }

        const int committedKeyLength =
            mtp.key.dims.size() > 1 ? mtp.key.dims[1] : 0;
        const int committedValueLength =
            mtp.value.dims.size() > 1 ? mtp.value.dims[1] : 0;
        RequestRuntimeCheckpoint committedState;
        CaptureRequestRuntimeCheckpoint(
            mtp.attentionState,
            {{this->block_cnt, committedKeyLength}},
            committedState);
        bool committedStateRestored = false;
        auto restoreCommittedDraftState = [&]() {
            resizeMtpCache(mtp.key, committedKeyLength);
            resizeMtpCache(mtp.value, committedValueLength);
            RestoreRequestRuntimeCheckpoint(
                mtp.attentionState, committedState);
            committedStateRestored = true;
        };
        auto finishHostChain = [&](int beginDraft, int previous,
                                   int nextPosition) {
            for (int draft = beginDraft;
                 draft < draftCount && !finish; draft++) {
                const int nextHidden = 1 - currentHidden;
                const int token = RunMtpDraft(
                    mtp, hiddenStates[currentHidden],
                    {previous}, {nextPosition},
                    &hiddenStates[nextHidden], true, nullptr, nullptr, nullptr, 0,
                    checkGreedyProbability ? &probability : nullptr);
                if (!meetsThreshold()) break;
                mtp.proposals.push_back(token);
                currentHidden = nextHidden;
                previous = token;
                nextPosition++;
            }
        };

        const size_t axes = positions.size() / tokens.size();
        const int followingPosition = *std::max_element(positions.end() - axes, positions.end()) + 1;
        if (first >= 0) {
            // CPU and mixed-device fallback retain the established
            // per-token sampling behavior, while alternating hidden
            // buffers avoids the old inter-draft D2D copies.
            mtp.proposals.push_back(first);
            finishHostChain(1, first, followingPosition);
        } else {
#ifdef USE_CUDA
            bool completedOnDevice = true;
            int kept = 1;
            int nextPosition = followingPosition;
            for (int draft = 1; draft < draftCount && !finish; draft++) {
                Data deviceToken;
                deviceToken.FakeFrom(
                    sampledTokenValues,
                    (size_t)(draft - 1) * sizeof(float));
                deviceToken.Resize({1, 1});
                deviceToken.dataDeviceIds =
                    sampledTokenValues.dataDeviceIds;
                const int nextHidden = 1 - currentHidden;
                const int token = RunMtpDraft(
                    mtp, hiddenStates[currentHidden],
                    {0}, {nextPosition},
                    &hiddenStates[nextHidden], true,
                    &deviceToken, &sampledTokenIds,
                    &sampledTokenValues, draft);
                if (!meetsThreshold()) break;
                ++kept;
                currentHidden = nextHidden;
                nextPosition++;
                if (token >= 0) {
                    // A backend that cannot provide device-side greedy
                    // output can still complete correctly without
                    // discarding the already-computed prefix.
                    mtp.proposals.resize(draft);
                    FastllmCudaCopyFromDeviceToHost(
                        mtp.proposals.data(),
                        sampledTokenIds.cudaData,
                        (size_t)draft * sizeof(int));
                    mtp.proposals.push_back(token);
                    finishHostChain(
                        draft + 1, token, nextPosition);
                    completedOnDevice = false;
                    break;
                }
            }
            if (completedOnDevice) {
                // Queue the speculative-state rollback before the one
                // synchronizing D2H.  The rollback does not depend on
                // proposal values, and the shared CUDA stream preserves
                // device ordering, so its host-side bookkeeping overlaps
                // the final draft head instead of forming a serial gap.
                restoreCommittedDraftState();
                mtp.proposals.resize(kept);
                FastllmCudaCopyFromDeviceToHost(
                    mtp.proposals.data(),
                    sampledTokenIds.cudaData,
                    (size_t)kept * sizeof(int));
            }
#else
            AssertInFastLLM(
                false,
                "Qwen4-Exp MTP returned a device token without CUDA.");
#endif
        }
        if (!committedStateRestored) {
            restoreCommittedDraftState();
        }
    }

#ifdef USE_CUDA
    static bool Qwen4NeedsOrderedDecode(const GenerationConfig &cfg) {
        return cfg.output_logits || !cfg.do_sample || cfg.top_k <= 1 || !(cfg.temperature > 0.f);
    }
#endif

    // MTP pairs hidden[i] with token[i+1]. Consume only the known pairs,
    // then checkpoint the last hidden row before the next proposal advances
    // draft QSA. Prefill and committed decode use the same restore format.
    void Qwen4ExpModel::RecordMtpBoundary(std::vector<std::pair<Data, Data>> &cache,
            RequestState &state, const GenerationConfig &config, Data &hidden,
            std::vector<int> &tokens, std::vector<int> &positions, bool outputEnd) {
        auto &mtp = *state.mtpState;
        const int rows = int(tokens.size());
        AssertInFastLLM(rows > 0 && hidden.dims.size() == 3 && hidden.dims[1] == rows &&
            (positions.size() == tokens.size() || positions.size() == 3 * tokens.size()),
            "Qwen4-Exp MTP prefix snapshot boundary is misaligned.");
        const size_t axes = positions.size() / rows;
        mtp.proposals.clear();
        if (rows > 1) {
            Data prefix;
            Split(hidden, 1, 0, rows - 1, prefix);
            RunMtpDraft(mtp, prefix, std::vector<int>(tokens.begin(), tokens.end() - 1),
                        std::vector<int>(positions.begin(), positions.end() - axes), nullptr, false);
            Split(hidden, 1, rows - 1, rows, mtp.deferredTargetHidden);
            if (!outputEnd) hidden.CopyFrom(mtp.deferredTargetHidden);
            tokens.erase(tokens.begin(), tokens.end() - 1);
            positions.erase(positions.begin(), positions.end() - axes);
        } else {
            mtp.deferredTargetHidden.CopyFrom(hidden);
        }
        // Generated text has identical coordinates on all three media axes.
        mtp.deferredPosition = positions;
        if (state.UsesMediaPositions() && axes == 1)
            mtp.deferredPosition.assign(3, positions.back());
        mtp.hasDeferredTargetHidden = true;
        MaybeRecordPrefixSnapshot(cache, state, config.input_token_length, outputEnd);
        mtp.hasDeferredTargetHidden = false;
        mtp.deferredPosition.clear();
        mtp.deferredTargetHidden.FreeSpace();
        mtp.deferredTargetHidden = Data();
#ifdef USE_CUDA
        // The snapshot can now share the partially filled draft page.
        if (servingCache && servingCache->mtp.first && !outputEnd) {
            Qwen4PagedAppendBatch pages;
            pages.Add(mtp.key, Qwen4MtpDraftsPerStep());
            pages.Add(mtp.value, Qwen4MtpDraftsPerStep());
            CommitServingPages(pages);
        }
#endif
    }

    // Read scheduler-owned CPU IDs directly in both scalar and batched MTP.
    static std::vector<int> Qwen4HostInts(const Data &input) {
        Data converted;
        const Data *host = &input;
        if (input.dataDevice != CPU || input.dataType != FLOAT32 || !input.cpuData ||
            input.multiDeviceData || input.strides.empty() || input.strides.back() != 1 ||
            input.Count(0) != uint64_t(input.dims.back())) {
            ToDataType(input, converted, FLOAT32);
            converted.ToDevice(CPU);
            host = &converted;
        }
        std::vector<int> values(host->Count(0));
        for (size_t i = 0; i < values.size(); ++i)
            values[i] = int(reinterpret_cast<const float*>(host->cpuData)[i] + .01f);
        return values;
    }

    std::vector<int> Qwen4ExpModel::ForwardBatchInternal(
            int batch,
            const Data &inputIds,
            const Data &attentionMask,
            const Data &positionIds,
            std::vector<std::pair<Data, Data>> &pastKeyValues,
            const GenerationConfig &generationConfig,
            const LastTokensManager &lastTokens,
            std::vector<std::vector<float> *> *retLogits,
            PrefillStageContext *prefill, const Data *precomputedEmbedding) {
        AssertInFastLLM(batch == 1 && inputIds.dims.size() == 2 &&
                        inputIds.dims[0] == 1,
                        "Qwen4-Exp currently runs one request per Forward call.");
        AssertInFastLLM((int)pastKeyValues.size() >= this->block_cnt,
                        "Qwen4-Exp received too few cache slots.");
        // Split only the last text chunk, before TP fans out. Run the prefix
        // through the usual intermediate path so GDN, QSA, PLE and the shifted
        // draft state all refer to the same position. No virtual KV rollback.
        const int rows = inputIds.dims[1];
        const int prompt = generationConfig.input_token_length;
        if (rows > 1 && prompt >= rows && threadTpRank < 0 && !prefill && !precomputedEmbedding &&
            generationConfig.causalServingCache && CanRecordPrefixSnapshot() &&
            inputIds.dataDevice == CPU && inputIds.cpuData && positionIds.dataDevice == CPU &&
            positionIds.dataType == FLOAT32 && positionIds.cpuData && positionIds.Count(0) == rows &&
            positionIds.dims.size() == 2 && positionIds.dims[1] == rows &&
            ((const float *)positionIds.cpuData)[rows - 1] == prompt - 1 &&
            (attentionMask.dims.empty() || (attentionMask.dataDevice == CPU && attentionMask.cpuData &&
             attentionMask.dims.size() >= 2 && attentionMask.dims[attentionMask.dims.size() - 2] == rows &&
             attentionMask.dims.back() == prompt))) {
            auto run = [&](int start, int end, bool last) {
                Data ids, pos, mask;
                Qwen4SplitCpu(inputIds, 1, start, end, ids);
                Qwen4SplitCpu(positionIds, 1, start, end, pos);
                if (!attentionMask.dims.empty()) {
                    Data part;
                    Qwen4SplitCpu(attentionMask, -2, start, end, part);
                    const int keys = prompt - rows + end;
                    // A single visible query needs no explicit mask. Keep the same
                    // paged attention path as a chunk ending in a single token.
                    const bool unmasked = end == start + 1 && part.dims.size() == 2 &&
                        part.cpuData && (part.dataType == FLOAT16 || part.dataType == BFLOAT16 ||
                                         part.dataType == FLOAT32) &&
                        std::all_of(part.cpuData, part.cpuData + size_t(keys) * part.unitSize,
                                    [](uint8_t byte) { return byte == 0; });
                    if (!unmasked) Qwen4SplitCpu(part, -1, 0, keys, mask);
                }
                GenerationConfig step = generationConfig;
                if (!last) step.output_logits = false;
                return ForwardBatchInternal(1, ids, mask, pos, pastKeyValues, step, lastTokens,
                                            last ? retLogits : nullptr, nullptr, nullptr);
            };
            run(0, rows - 1, false);
            return run(rows - 1, rows, true);
        }
#if defined(USE_CUDA) && !defined(USE_ROCM)
        qwen4::PrefillL2Scope prefillL2;
        if (inputIds.dims[1] > 1 && !prefill && threadTpRank < 0) {
            const auto &reserved = threadTpState && !threadTpState->ranks.empty()
                ? threadTpState->ranks.front()->servingCache : servingCache;
            if (reserved && reserved->prefillL2 && reserved->prefillL2->rows == inputIds.dims[1])
                prefillL2.Enter(*reserved->prefillL2);
        }
#endif
        if (threadTpState) {
            return ForwardThreadTp(batch, inputIds, attentionMask, positionIds,
                pastKeyValues, generationConfig, lastTokens, retLogits, precomputedEmbedding);
        }
        PrepareWeights();

        RequestState *requestState = prefill ? prefill->state : nullptr;
        if (!requestState) {
            std::lock_guard<std::mutex> guard(this->stateMutex);
            requestState = &this->requestStates[&pastKeyValues[0].first];
        }
        // Target verification may have advanced several accepted inputs at
        // once. The ordinary scheduler still consumes one output per call;
        // drain those already-verified outputs without touching model state.
        if (requestState->mtpState != nullptr &&
            !requestState->mtpState->pendingOutputTokens.empty()) {
            const int token =
                requestState->mtpState->pendingOutputTokens.front();
            requestState->mtpState->pendingOutputTokens.pop_front();
            return {token};
        }

#if defined(USE_CUDA) && defined(USE_NUMAS) && !defined(USE_ROCM) && defined(__linux__)
        // Keep the whole MTP iteration on the same spare cores as ordinary
        // PP decode, including draft generation and recurrent-state replay.
        std::optional<HybridExecutionScope> hybridScope;
        if (executionMode == ExecutionMode::Hybrid && !prefill) hybridScope.emplace(*this, inputIds, false, true);
#endif

        // Resident decode shares the same graph, checkpoint and sampling
        // implementation as a scheduler batch. Unsupported contexts retain the
        // established scalar path, including prefill and tensor parallelism.
        int batchedToken;
        if (!prefill && !precomputedEmbedding && TryForwardDecodeBatch(inputIds, attentionMask, positionIds,
                pastKeyValues, *requestState, generationConfig, lastTokens, retLogits, batchedToken))
            return {batchedToken};
#if defined(USE_CUDA) && !defined(USE_ROCM)
        // With graph replay disabled, one-token decode bypasses ForwardMtpBatch.
        std::optional<qwen4::Sm75ReductionScope> reductions;
        if (!GetFastllmEnv().cudaGraph && !prefill && !precomputedEmbedding && rows == 1 &&
            !pastKeyValues.front().first.dims.empty()) {
            reductions.emplace(Qwen4NeedsOrderedDecode(generationConfig));
        }
#endif
#ifdef USE_CUDA
        if (requestState->deferredLinearCommitted > 0) {
            FlushDeferredLinearCommit(*requestState, pastKeyValues);
        }
#endif

        if (requestState->mtpDisabled ||
            !MtpSupportsGenerationConfig(generationConfig)) {
            if (requestState->mtpState != nullptr) {
                requestState->mtpState->proposals.clear();
                requestState->mtpState->targetCheckpointPrepared = false;
            }
            auto result = ForwardTarget(
                batch, inputIds, attentionMask, positionIds,
                pastKeyValues, generationConfig, lastTokens, retLogits,
                nullptr, nullptr, nullptr, nullptr,
                true, !requestState->UsesMediaPositions(), false, nullptr, false, precomputedEmbedding);
            return result;
        }

        if (requestState->mtpState == nullptr) {
            requestState->mtpState = std::make_shared<MtpRuntimeState>();
            requestState->mtpState->attentionState.kvMemTokens = requestState->kvMemTokens;
        }
        MtpRuntimeState &mtp = *requestState->mtpState;
        mtp.attentionState.hasMultimodalInput = requestState->hasMultimodalInput;
        mtp.attentionState.scalarMediaDecode = requestState->scalarMediaDecode;
        if (dflash && !mtp.dflashSession) {
            mtp.dflashSession = std::make_shared<QwenDFlashSession>();
        }
        auto prefixSnapshotDue = [&](bool outputEnd) {
            int cachedLen = 0;
            bool due = ShouldRecordPrefixSnapshot(
                pastKeyValues, *requestState, cachedLen, generationConfig.input_token_length, outputEnd);
            if (due && !outputEnd && cachedLen != generationConfig.input_token_length) {
                std::lock_guard<std::mutex> guard(this->prefixCacheMutex);
                due = FindPrefixSnapshotLocked(
                    requestState->processedTokens, cachedLen, cachedLen, requestState->prefixImages) == nullptr;
            }
            // Splitting the MTP sequence at a snapshot boundary changes its
            // collective sequence. Independent rank eviction must never let
            // only some ranks enter this branch.
            return ThreadTpAllTrue(due);
        };

        if (threadTpRank >= 0 && !requestState->UsesMediaPositions() && GetFastllmEnv().cudaGraph &&
            !mtp.proposals.empty() && inputIds.dims[1] == 1) {
            const int previous = pastKeyValues[this->kvCacheId].first.dims[1];
            const int remaining = std::min(requestState->denseGraphWidth,
                this->indexerBudget) - previous;
            // A dense verifier must not move earlier rows to the next padded
            // attention reduction width. Commit up to the same boundary as
            // single-token decode, then generate a fresh proposal chain.
            if (previous < this->indexerBudget && remaining > 0 &&
                remaining <= (int)mtp.proposals.size()) {
                mtp.proposals.resize(remaining - 1);
                if (mtp.proposals.empty()) mtp.targetCheckpointPrepared = false;
            }
        }
        if (mtp.proposals.empty()) {
            if (HasDFlashDraft()) {
                auto result = ForwardTarget(batch, inputIds, attentionMask, positionIds, pastKeyValues,
                    generationConfig, lastTokens, retLogits, nullptr, nullptr, nullptr, nullptr,
                    false, false, false, nullptr, false, precomputedEmbedding, prefill);
#ifdef USE_CUDA
                if (threadTpOwner && threadTpOwner->hasDFlash) {
                    if (threadTpRank == 0 && dflash) {
                        Qwen4DraftCaptureScope allowDraft;
                        const bool ready = prefill ? prefill->sampleOutput : generationConfig.input_token_length <= 0 ||
                            int(requestState->processedTokens.size()) >= generationConfig.input_token_length;
                        mtp.proposals = dflash->Advance(*this, *mtp.dflashSession, inputIds.dims[1],
                            ready ? result.back() : -1, generationConfig);
                        threadTpOwner->sharedProposals = mtp.proposals;
                    }
                    threadTpOwner->Barrier();
                    if (threadTpRank > 0) {
                        mtp.proposals = threadTpOwner->sharedProposals;
                    }
                    threadTpOwner->Barrier();
                } else
#endif
                if (dflash) {
#ifdef USE_CUDA
                    std::optional<Qwen4DraftCaptureScope> dpDraftCapture;
                    if (attentionDpRank >= 0) dpDraftCapture.emplace();
#endif
                    const bool ready = prefill ? prefill->sampleOutput : (!this->isIntermediateChunkedPrefill &&
                        (generationConfig.input_token_length <= 0 ||
                         int(requestState->processedTokens.size()) >= generationConfig.input_token_length));
                    mtp.proposals = dflash->Advance(*this, *mtp.dflashSession, inputIds.dims[1],
                        ready ? result.back() : -1, generationConfig);
                }
                if (!prefill) MaybeRecordPrefixSnapshot(pastKeyValues, *requestState, generationConfig.input_token_length);
                return result;
            }
            Data targetHidden;
            std::vector<int> result = ForwardTarget(
                batch, inputIds, attentionMask, positionIds,
                pastKeyValues, generationConfig, lastTokens, retLogits,
                &targetHidden, nullptr, nullptr, nullptr,
                false, prefill == nullptr && !requestState->UsesMediaPositions(), false, nullptr, false, precomputedEmbedding, prefill);

            const std::vector<int> ids = Qwen4HostInts(inputIds);
            const std::vector<int> currentPositions =
                Qwen4HostInts(positionIds);
            const int sequence = inputIds.dims[1];
            const int axes = requestState->UsesMediaPositions() ? 3 : 1;
            AssertInFastLLM(currentPositions.size() == size_t(sequence) ||
                currentPositions.size() == size_t(sequence * axes), "Invalid MTP prompt positions.");
            auto appendPosition = [&](std::vector<int> &dst, int row) {
                for (int axis = 0; axis < axes; ++axis)
                    dst.push_back(currentPositions[(currentPositions.size() == size_t(sequence) ? 0 : axis * sequence) + row]);
            };
            // PLE history belongs to rank 0; use the replicated cache length
            // so every TP rank takes the same prompt/draft branch.
            const int processedLength = threadTpRank >= 0
                ? pastKeyValues[this->kvCacheId].first.dims[1]
                : (int)requestState->processedTokens.size();
            const bool finalPromptChunk =
                prefill ? prefill->sampleOutput :
                (generationConfig.input_token_length <= 0 ||
                 processedLength >= generationConfig.input_token_length);
            if (finalPromptChunk && threadTpOwner && !generationConfig.IsSimpleGreedy())
                result.back() = threadTpOwner->BroadcastToken(threadTpRank, result.back());
            std::vector<int> mtpTokens;
            std::vector<int> mtpPositions;
            const int pairedCurrentRows = sequence - (finalPromptChunk ? 0 : 1);
            Data pairedHidden;
            if (mtp.hasDeferredTargetHidden) {
                if (pairedCurrentRows > 0) {
                    // Pair the previous tail directly with the current rows. A
                    // contiguous single prompt needs no chunk-sized Split copy.
                    Data current;
                    if (Qwen4PackedPromptRows(targetHidden) && targetHidden.dims[1] == sequence) {
                        Qwen4BatchView(current, targetHidden, 0, pairedCurrentRows);
                    } else {
                        Split(targetHidden, 1, 0, pairedCurrentRows, current);
                    }
                    Cat(mtp.deferredTargetHidden, current, 1, pairedHidden);
                } else {
                    pairedHidden.CopyFrom(mtp.deferredTargetHidden);
                }
                mtpTokens.push_back(ids.front());
                mtpPositions.insert(mtpPositions.end(), mtp.deferredPosition.begin(), mtp.deferredPosition.end());
                mtp.hasDeferredTargetHidden = false;
                // Data assignment does not release the owned chunk-tail buffer.
                // Retire it after pairing, before resetting the metadata.
                mtp.deferredTargetHidden.FreeSpace();
                mtp.deferredTargetHidden = Data();
            } else if (pairedCurrentRows > 0) {
                Split(targetHidden, 1, 0, pairedCurrentRows, pairedHidden);
            }

            for (int row = 0; row < pairedCurrentRows; row++) {
                mtpTokens.push_back(row + 1 < sequence ? ids[row + 1] : result.back());
                appendPosition(mtpPositions, row);
            }

            if (!finalPromptChunk) {
                Split(targetHidden, 1, sequence - 1, sequence,
                      mtp.deferredTargetHidden);
                mtp.deferredPosition.clear();
                appendPosition(mtp.deferredPosition, sequence - 1);
                mtp.hasDeferredTargetHidden = true;
            }
            targetHidden.FreeSpace();
            if (!finalPromptChunk) {
                if (!mtpTokens.empty()) {
                    RunMtpDraft(
                        mtp, pairedHidden, mtpTokens, mtpPositions,
                        nullptr, false, nullptr, nullptr, nullptr, 0, nullptr,
                        prefill ? prefill->hostExpertMutex : nullptr);
                }
                // Prefix snapshot materialization can synchronize and
                // rematerialize target recurrent state.  Keep it after the
                // independent draft state has consumed this prompt chunk so
                // snapshot bookkeeping cannot perturb prompt alignment.
                if (!prefill) MaybeRecordPrefixSnapshot(pastKeyValues, *requestState, generationConfig.input_token_length);
                return result;
            }

            AssertInFastLLM(
                !pairedHidden.dims.empty() && !mtpTokens.empty(),
                "Qwen4-Exp MTP failed to align its prompt states.");
            const bool save = prefixSnapshotDue(false);
            if (save) {
                RecordMtpBoundary(pastKeyValues, *requestState, generationConfig,
                                  pairedHidden, mtpTokens, mtpPositions, false);
            }
            mtp.greedyStreak = {};
            mtp.draftPeaks.clear();
            GenerateMtpProposals(mtp, generationConfig, pairedHidden, mtpTokens, mtpPositions);
            if (!save) {
                MaybeRecordPrefixSnapshot(
                    pastKeyValues, *requestState, generationConfig.input_token_length);
            }
#ifdef USE_CUDA
            // Proposal state can be produced by executor workers with
            // different per-thread streams. Publish it before the scheduler
            // starts verification on a later host worker.
            ForceDeviceSync();
#endif
            return result;
        }

        // A proposal is created only after the final prompt token, so target
        // verification always starts from one scheduler-provided anchor.
        if (inputIds.dims[1] != 1) {
#ifdef USE_CUDA
            if (dflash && mtp.dflashSession) dflash->ClearPendingProposal(*mtp.dflashSession);
            if (mtp.targetCheckpoint.transfer) mtp.targetCheckpoint.transfer->Synchronize();
#endif
            mtp.proposals.clear();
            mtp.targetCheckpointPrepared = false;
            return ForwardTarget(
                batch, inputIds, attentionMask, positionIds,
                pastKeyValues, generationConfig, lastTokens, retLogits,
                nullptr, nullptr, nullptr, nullptr,
                true, !requestState->UsesMediaPositions(), false, nullptr, false, precomputedEmbedding);
        }

        const int anchor = Qwen4HostInts(inputIds).front();
        const int firstPosition = Qwen4HostInts(positionIds).front();
        bool adaptive;
        const float minP = DraftMinProbability(&adaptive);
        const bool blockDraft = HasDFlashDraft();
        const bool longGreedy = adaptive && !blockDraft && generationConfig.IsSimpleGreedy() &&
            maxBatch == 1 && generationConfig.input_token_length >= 8192 && Qwen4MtpDraftsPerStep() > 1;
        auto *window = adaptive && (!generationConfig.IsSimpleGreedy() || longGreedy) ? DraftWindow(1) : nullptr;
        const double verifyStart = window && threadTpRank <= 0 ? Qwen4DraftClock() : 0;
        auto *greedyWindow = adaptive && blockDraft && generationConfig.IsSimpleGreedy() ? DraftWindow(1) : nullptr;
        if (minP > 0.f || (window && blockDraft) || greedyWindow) {
            int width = int(mtp.proposals.size());
            if (greedyWindow) {
                if (threadTpRank <= 0 && mtp.dflashSession)
                    width = greedyWindow->SelectWidth(1, DraftWidths::Block(width),
                        [&](int) -> const DraftHistory & { return mtp.dflashSession->history; }, true);
            } else {
                width = ConfidentDrafts(mtp, width, minP, window ? &mtp.draftPeaks : nullptr);
            }
            if (window && int(mtp.draftPeaks.size()) == width)
                width = window->BlockWidth(1, width, [&](int, int pos) { return mtp.draftPeaks[pos]; });
#ifdef USE_CUDA
            if (threadTpOwner && threadTpOwner->hasDFlash && attentionDpRank < 0)
                width = threadTpOwner->BroadcastToken(threadTpRank, width);
#endif
            mtp.proposals.resize(width);
        }
        bool useAsyncDeviceProposal = false;
        DFlashDeviceProposalView asyncProposalView{};
#if defined(USE_CUDA) && !defined(USE_ROCM)
        if (dflash && mtp.dflashSession) {
            asyncProposalView = dflash->PendingProposal(*mtp.dflashSession);
            if (asyncProposalView.pending) {
                const bool okAsync = HasDeviceEmbedding() && !generationConfig.IsSimpleGreedy() &&
                    pinnedPleCtx != nullptr && Qwen4HasDraftEmbedding(weight, languagePrefix, embed_dim) &&
                    asyncProposalView.tokensCuda != nullptr && asyncProposalView.hostTokens != nullptr &&
                    asyncProposalView.hostIds != nullptr && asyncProposalView.hostProbs != nullptr &&
                    asyncProposalView.slots >= int(mtp.proposals.size());
                if (okAsync) {
                    asyncProposalView.slots = int(mtp.proposals.size());
                    useAsyncDeviceProposal = true;
                    if (requestState->servingSlot == nullptr && mtp.targetCheckpoint.transfer) {
                        mtp.targetCheckpoint.transfer->WaitOnCurrentStream();
                    }
                } else {
                    if (mtp.targetCheckpoint.transfer) mtp.targetCheckpoint.transfer->Synchronize();
                    dflash->MaterializePendingPrefix(*mtp.dflashSession, mtp.proposals);
                }
            }
        }
#endif
        std::vector<int> candidateTokens;
        candidateTokens.reserve(1 + mtp.proposals.size());
        candidateTokens.push_back(anchor);
        candidateTokens.insert(candidateTokens.end(),
                               mtp.proposals.begin(),
                               mtp.proposals.end());
        std::vector<int> candidatePositions(candidateTokens.size());
        for (int i = 0; i < (int)candidatePositions.size(); i++) {
            candidatePositions[i] = firstPosition + i;
        }
        std::vector<float> candidateTokenValues(candidateTokens.begin(),
                                                candidateTokens.end());
        const int positionAxes = requestState->UsesMediaPositions() ? 3 : 1;
        std::vector<float> candidatePositionValues;
        candidatePositionValues.reserve(positionAxes * candidatePositions.size());
        for (int axis = 0; axis < positionAxes; ++axis)
            candidatePositionValues.insert(candidatePositionValues.end(), candidatePositions.begin(), candidatePositions.end());
        Data candidateIds(DataType::FLOAT32,
                          {1, (int)candidateTokens.size()},
                          candidateTokenValues);
        Data candidatePositionIds(
            DataType::FLOAT32,
            {positionAxes, (int)candidatePositions.size()},
            candidatePositionValues);

        if (mtp.targetCheckpointPrepared) {
            // The preceding verifier captured this exact committed target
            // state before it started the independent MTP draft chain.
            mtp.targetCheckpointPrepared = false;
        } else {
            CaptureTargetRuntimeCheckpoint(
                pastKeyValues, *requestState, mtp.targetCheckpoint);
        }
        if (mtp.targetCheckpoint.deferredRecurrentStorage) {
            FlushDeferredLinearCommit(*requestState, pastKeyValues);
            EnsureTargetRecurrentStorage(pastKeyValues, mtp.targetCheckpoint);
        }
        Data candidateMask;
        Data targetHidden;
        std::vector<int> targetTokens;
        std::vector<unsigned char> verificationAccepted;
        mtp.targetCapture.runtimeCheckpoint = &mtp.targetCheckpoint;
        requestState->activeDeviceProposalTokens = useAsyncDeviceProposal ? asyncProposalView.tokensCuda : nullptr;
        requestState->activeDeviceProposalAnchor = anchor;
        requestState->deferredPinnedPleAdvance = false;
        ForwardTarget(
            1, candidateIds, candidateMask, candidatePositionIds,
            pastKeyValues, generationConfig, lastTokens, nullptr,
            blockDraft ? nullptr : &targetHidden, &targetTokens, &verificationAccepted,
            &mtp.targetCapture,
            false, !blockDraft && !requestState->UsesMediaPositions(), true, &candidateTokens, true);
        requestState->activeDeviceProposalTokens = nullptr;
        if (threadTpOwner && (threadTpOwner->hasDFlash || !generationConfig.IsSimpleGreedy()))
            threadTpOwner->ShareVerification(threadTpRank, targetTokens, verificationAccepted);
#if defined(USE_CUDA) && !defined(USE_ROCM)
        if (useAsyncDeviceProposal) {
            mtp.proposals.assign(asyncProposalView.hostTokens,
                                 asyncProposalView.hostTokens + asyncProposalView.slots);
            auto *idFloats = reinterpret_cast<float *>(candidateIds.cpuData);
            for (int i = 0; i < asyncProposalView.slots; ++i) {
                candidateTokens[i + 1] = mtp.proposals[i];
                if (idFloats) idFloats[i + 1] = float(mtp.proposals[i]);
            }
            if (requestState->deferredPinnedPleAdvance) {
                int p1 = requestState->previousToken1 < 0 ? eosToken : requestState->previousToken1;
                int p2 = requestState->previousToken2 < 0 ? eosToken : requestState->previousToken2;
                for (int tok : candidateTokens) AdvancePLEHistory(tok, eosToken, p1, p2);
                requestState->previousToken1 = p1;
                requestState->previousToken2 = p2;
                requestState->processedTokens.insert(requestState->processedTokens.end(),
                    candidateTokens.begin(), candidateTokens.end());
                requestState->deferredPinnedPleAdvance = false;
            }
            dflash->ClearPendingProposal(*mtp.dflashSession);
        }
#endif

        const int verifiedWidth = int(mtp.proposals.size());
        if (window && threadTpRank <= 0 && !blockDraft)
            window->ObserveTime(verifiedWidth, Qwen4DraftClock() - verifyStart);
        std::vector<int> verifiedOutputs;
        const bool outputEnd = FinishVerifiedOutput(generationConfig, mtp, targetTokens,
            verificationAccepted, verifiedOutputs, threadTpRank <= 0 ? (greedyWindow ? greedyWindow : window) : nullptr);
        const int committedInputs = int(verifiedOutputs.size());
        if (longGreedy) {
            mtp.greedyStreak.Observe(Qwen4MtpDraftsPerStep(), verifiedWidth, committedInputs - 1);
            if (mtp.greedyStreak.Active()) window = nullptr;
            mtp.draftPeaks.clear();
        }
        auto finishDFlash = [&] {
            MaybeRecordPrefixSnapshot(pastKeyValues, *requestState, generationConfig.input_token_length, outputEnd);
            mtp.pendingOutputTokens.assign(verifiedOutputs.begin() + 1, verifiedOutputs.end());
        };

#ifdef USE_CUDA
        if (threadTpOwner && threadTpOwner->hasDFlash) {
            FinishTargetVerification(candidateIds, candidatePositionIds, candidateTokens, committedInputs,
                pastKeyValues, *requestState, requestState->servingSlot == nullptr && !dflash);
            if (threadTpRank == 0 && dflash) {
                Qwen4DraftCaptureScope allowDraft;
                mtp.proposals = dflash->Advance(*this, *mtp.dflashSession, committedInputs,
                    verifiedOutputs.back(), generationConfig, false);
                threadTpOwner->sharedProposals = mtp.proposals;
            }
            finishDFlash();
            threadTpOwner->Barrier();
            if (threadTpRank > 0) {
                mtp.proposals = threadTpOwner->sharedProposals;
            }
            if (requestState->servingSlot == nullptr && mtp.targetCheckpoint.transfer) {
                mtp.targetCheckpoint.transfer->Synchronize();
            }
            threadTpOwner->Barrier();
            if (window && threadTpRank <= 0)
                window->ObserveTime(verifiedWidth, Qwen4DraftClock() - verifyStart);
            return {verifiedOutputs.front()};
        }
#endif
        if (dflash) {
            bool allowAsyncDraft = false;
#if defined(USE_CUDA) && !defined(USE_ROCM)
            allowAsyncDraft = pinnedPleCtx != nullptr && Qwen4HasDraftEmbedding(weight, languagePrefix, embed_dim) && !generationConfig.IsSimpleGreedy() &&
                threadTpRank < 0 && !threadTpState && executionMode == ExecutionMode::Gpu &&
                !kvMemConfig.enabled && !GetKVCacheInCPU() && GetFastllmEnv().cudaGraph &&
                HasDeviceEmbedding();
#endif
#ifdef USE_CUDA
            if (!mtp.targetCheckpoint.transfer) {
                mtp.targetCheckpoint.transfer.reset(new Qwen4RuntimeTensorTransfer());
            }
            mtp.targetCheckpoint.transfer->MarkVerifyReady(FastllmCudaGetDevice());
#endif
            mtp.proposals = dflash->Advance(*this, *mtp.dflashSession, committedInputs,
                verifiedOutputs.back(), generationConfig, allowAsyncDraft);
            FinishTargetVerification(candidateIds, candidatePositionIds, candidateTokens, committedInputs,
                pastKeyValues, *requestState, false);
            bool outgoingAsync = false;
#if defined(USE_CUDA) && !defined(USE_ROCM)
            const auto pv = dflash->PendingProposal(*mtp.dflashSession);
            if (pv.pending && pv.slots > 0) {
                mtp.proposals.assign(pv.slots, -1);
                outgoingAsync = true;
            } else if (requestState->servingSlot == nullptr && mtp.targetCheckpoint.transfer) {
                mtp.targetCheckpoint.transfer->Synchronize();
            }
#elif defined(USE_CUDA)
            if (requestState->servingSlot == nullptr && mtp.targetCheckpoint.transfer) {
                mtp.targetCheckpoint.transfer->Synchronize();
            }
#endif
            if (window && threadTpRank <= 0 && !(outgoingAsync && !useAsyncDeviceProposal))
                window->ObserveTime(verifiedWidth, Qwen4DraftClock() - verifyStart);
            finishDFlash();
            return {verifiedOutputs.front()};
        }
        FinishTargetVerification(candidateIds, candidatePositionIds, candidateTokens, committedInputs,
            pastKeyValues, *requestState, requestState->servingSlot == nullptr);
        Data committedTargetHidden;
#ifdef USE_CUDA
        if (threadTpRank < 0 && targetHidden.dataDevice == DataDevice::CUDA &&
            targetHidden.cudaData != nullptr && !targetHidden.multiDeviceData) {
            // The committed prefix is contiguous and draft generation only
            // reads it. Keep it on the target's final device until the draft
            // completes, even if checkpoint restore selected an earlier GPU.
            Qwen4BorrowCudaStorage(committedTargetHidden, targetHidden);
            committedTargetHidden.Resize(
                {1, committedInputs, targetHidden.dims.back()});
        } else
#endif
        if (committedInputs == (int)candidateTokens.size()) {
            committedTargetHidden.CopyFrom(targetHidden);
        } else {
            Split(targetHidden, 1, 0, committedInputs,
                  committedTargetHidden);
        }
        candidatePositions.resize(committedInputs);
        std::vector<int> pairedTokens;
        const bool save = prefixSnapshotDue(outputEnd);
        if (save) {
            pairedTokens = verifiedOutputs;
            RecordMtpBoundary(pastKeyValues, *requestState, generationConfig, committedTargetHidden,
                              pairedTokens, candidatePositions, outputEnd);
        }
        if (!outputEnd) {
            GenerateMtpProposals(mtp, generationConfig, committedTargetHidden,
                                 save ? pairedTokens : verifiedOutputs, candidatePositions, window);
        }
#ifdef USE_CUDA
        // Persistent serving slots publish target and draft state on every
        // participating device in PublishDecodeServingCache. It waits for the
        // checkpoint transfer event as well as the draft's per-thread streams.
        // A device-wide barrier here would additionally drain independent
        // expert-cache admission, preventing overlap with the next verifier.
        // Direct/non-serving callers retain their existing publication fence.
        if (requestState->servingSlot == nullptr) ForceDeviceSync();
#endif
        mtp.pendingOutputTokens.assign(verifiedOutputs.begin() + 1, verifiedOutputs.end());
        return {verifiedOutputs.front()};
    }

    // Per-call tensor state shared by the math blocks. Execution order lives
    // in the GPU/Hybrid forward and graph strategies; this workspace owns math state.
    struct Qwen4ExpModel::ForwardWorkspace {
        Qwen4ExpModel &model;
        ExecutionMode graphMode;
        Qwen4ResidentExperts residentExperts;
        int batch;
        const Data &inputIds;
        const Data &attentionMask;
        const Data &positionIds;
        std::vector<std::pair<Data, Data>> &pastKeyValues;
        const GenerationConfig &generationConfig;
        const LastTokensManager &lastTokens;
        std::vector<std::vector<float> *> *retLogits;
        Data *targetMultiHidden;
        std::vector<int> *allVerificationTokens;
        std::vector<unsigned char> *verificationAccepted;
        TargetVerificationCapture *verificationCapture;
#ifdef USE_CUDA
        BatchedRequest *pendingMtpInput = nullptr;
        int MinOutputRows() const {
            const auto &cfg = generationConfig;
            if (cfg.output_token_least <= 0) return 0;
            const int64_t remaining = int64_t(cfg.output_token_least) + cfg.input_token_length - qsaPreviousLength - 1;
            return int(std::clamp<int64_t>(remaining, 0, inputIds.dims[1]));
        }

        int CandidateMaskSize(bool includeEos) const {
            const auto &cfg = generationConfig;
            const size_t eos = includeEos && MinOutputRows() > 0
                ? 1 + model.eos_token_ids.size() + cfg.stop_token_ids.size() : 0;
            return int(eos + (cfg.thinking ? cfg.thinking->blocked.size() : 0));
        }

        // The sparse sampler materializes the proposal before reading candidates.
        bool MaskedCandidate(int row, int id, int minRows) const {
            const auto &cfg = generationConfig;
            if (row < minRows && (id == model.eos_token_id || model.eos_token_ids.count(id) ||
                                  cfg.stop_token_ids.count(id))) return true;
            return cfg.thinking && cfg.thinking->Blocks(id) &&
                   (row == 0 || row < cfg.thinking->MaskedRows(hostInputTokens->data() + 1, row));
        }

        int ThinkingRows() const {
            if (!generationConfig.thinking) return 0;
            if (!allVerificationTokens) return 1;
            const int count = inputIds.dims[1] - 1;
            AssertInFastLLM(hostInputTokens && int(hostInputTokens->size()) == count + 1,
                            "Qwen4 missing verification tokens.");
            const int *draft = hostInputTokens->data() + 1;
#ifndef USE_ROCM
            // Dense DFlash verification can still have placeholders on the host.
            if (requestState->activeDeviceProposalTokens && model.dflash &&
                requestState->mtpState && requestState->mtpState->dflashSession) {
                auto pv = model.dflash->PendingProposal(*requestState->mtpState->dflashSession);
                if (pv.pending) {
                    AssertInFastLLM(pv.hostTokens && pv.slots >= count, "Qwen4 missing DFlash prefix.");
                    if (pv.readyEvent) FastllmCudaEventSynchronize(pv.readyEvent);
                    draft = pv.hostTokens;
                }
            }
#endif
            return generationConfig.thinking->MaskedRows(draft, count);
        }

        // The CUDA kernel takes up to 16 IDs and a 32-bit row mask per launch.
        static void MaskPrefix(float *logits, int width, int rows, const std::vector<int> &ids) {
            for (int r = 0; r < rows; r += 32) {
                const int n = std::min(rows - r, 32);
                for (int i = 0; i < int(ids.size()); i += 16) {
                    AssertInFastLLM(::FastllmCudaQwen4MaskEosLogits(
                        logits + size_t(r) * width, n, width, ids.data() + i,
                        std::min(16, int(ids.size()) - i), UINT32_MAX >> (32 - n)),
                        "Qwen4 verification logit mask failed.");
                }
            }
        }

        std::vector<int> MinimumIds(int width, int offset) const {
            std::vector<int> ids;
            auto add = [&](int id) {
                if (id >= offset && id - offset < width) ids.push_back(id - offset);
            };
            add(model.eos_token_id);
            for (int id : model.eos_token_ids) add(id);
            for (int id : generationConfig.stop_token_ids) add(id);
            return ids;
        }

        void AppendThinkingIds(std::vector<int> &ids, int width, int offset) const {
            if (generationConfig.thinking) {
                for (int id : generationConfig.thinking->blocked)
                    if (id >= offset && id - offset < width) ids.push_back(id - offset);
            }
        }

        void MaskMinimumLogits(float *logits, int width, int offset = 0) const {
            const int rows = MinOutputRows();
            if (rows) MaskPrefix(logits, width, rows, MinimumIds(width, offset));
        }

        void MaskVerificationLogits(float *logits, int width) const {
            if (generationConfig.thinking)
                MaskPrefix(logits, width, ThinkingRows(), generationConfig.thinking->blocked);
            MaskMinimumLogits(logits, width);
        }

        FastllmMtpProposalView ProposalView() const {
            const auto &q = *requestState->mtpState;
            return {static_cast<const float*>(q.proposalLogits.cudaData),
                    static_cast<const float*>(q.proposalLogsumexp.cudaData),
                    static_cast<const int*>(q.sampledTokenIds.cudaData)};
        }
#endif
        std::function<void()> samplingSubmitted;
        bool recordPrefixSnapshot;
        bool allowDecodeCudaGraph;
        bool decodeEquivalentGdn;
        const std::vector<int> *hostInputTokens;
        std::vector<int> ownedHostTokens;
        bool materializeCausalMaskOnGraphFallback;
        const Data *precomputedEmbedding;
        PrefillStageContext *prefill;
        int firstLayer = 0;
        int endLayer = 0;
        RequestState *requestState = nullptr;
        DiskEmbeddingRowReader::Ticket plePrefetch;
#if defined(USE_CUDA) && !defined(USE_ROCM)
        std::unique_ptr<PrefillWorkspaceScope> prefillWorkspace;
#endif
        Data pleGraphEmbedding;
#if defined(USE_CUDA) && !defined(USE_ROCM)
        Data pleAsyncEmbedding;
        bool pleAsyncPending = false;
        int pleAsyncNextP1 = -1;
        int pleAsyncNextP2 = -1;
        std::vector<int> pleAsyncTokens;
#endif
        Data embedding;
        Data hiddenBuffers[2];
        Data *hiddenStates = nullptr;
        Data *nextHiddenStates = nullptr;
        Data carriedAttentionNorm;
        Data carriedAttentionProjection;
        // A tiled HC read may consume these two tensors in the next layer.
        // Keep their owning Data objects alive across the layer boundary.
        struct MlpBlock { Data injection, output; };
        std::optional<MlpBlock> mlpBlock;
        Data finalHyperNorm;
        bool hasCarriedAttentionNorm = false;
        bool hasCarriedAttentionProjection = false;
        bool hasFinalHyperNorm = false;
        bool hcSeqParallel = false;
        bool usedDecodeCudaGraph = false;
        bool logitsReady = false;
        bool packedEmbeddingReady = false;
        bool verificationPrecomputed = false;
        std::shared_ptr<void> *mtpVerifierSlot = nullptr;
        std::optional<int> batchSampledToken;
        Data logits;
        int qsaPreviousLength = 0;
        std::optional<Qwen4KvPrefetch> kvPrefetch;
        std::unique_ptr<Data> fallbackCausalMask;
        const Data *effectiveAttentionMask = nullptr;
        bool qsaDeviceCompatibleMask = false;
        int decodeReserveTokens = 0;
        std::map<int, Data> cudaPositionIds;
        struct LayerWorkspace {
            // Preserve the original stack declaration/destruction order. The
            // CUDA temporary allocator reuses these buffers across layers.
            Data attentionNorm, attentionInput, attentionInjection, attentionOutput;
            Data mlpNorm, mlpProjection;
            Data mlpInput, mlpHalfInput;
            // Match default-initialized stack Data objects: optional::emplace
            // must not zero the whole aggregate before each Data constructor.
            LayerWorkspace() {}
        };
        std::optional<LayerWorkspace> layerData;
        Qwen4MtpGdnModeGuard mtpGdnMode;
        Qwen38ForwardScope qwenDispatch;
#if defined(USE_CUDA) && !defined(USE_ROCM)
        std::optional<qwen4::HyperShardScope> hyperShard;
        // Scalar warmup must use the same weight layout as batched verification.
        qwen4::DirectVerifyWeights directWeights{graphMode == ExecutionMode::Hybrid &&
            model.dflash && model.threadTpRank < 0 && !model.threadTpState && model.deviceMap.size() == 1};
#endif
        std::optional<HybridExecutionScope> hybridStep;
#ifdef USE_CUDA
        int previousLinearExactBatchThreshold = FastllmCudaGetLinearExactBatchThreshold();
#endif
        ForwardWorkspace(Qwen4ExpModel &model, ExecutionMode graphMode,
            int batch,
            const Data &inputIds,
            const Data &attentionMask,
            const Data &positionIds,
            std::vector<std::pair<Data, Data>> &pastKeyValues,
            const GenerationConfig &generationConfig,
            const LastTokensManager &lastTokens,
            std::vector<std::vector<float> *> *retLogits,
            Data *targetMultiHidden,
            std::vector<int> *allVerificationTokens,
            std::vector<unsigned char> *verificationAccepted,
            TargetVerificationCapture *verificationCapture,
            bool recordPrefixSnapshot,
            bool allowDecodeCudaGraph,
            bool decodeEquivalentGdn,
            const std::vector<int> *hostInputTokens,
            bool materializeCausalMaskOnGraphFallback,
            const Data *precomputedEmbedding, PrefillStageContext *prefill)
            : model(model), graphMode(graphMode), batch(batch), inputIds(inputIds), attentionMask(attentionMask), positionIds(positionIds), pastKeyValues(pastKeyValues), generationConfig(generationConfig), lastTokens(lastTokens), retLogits(retLogits), targetMultiHidden(targetMultiHidden), allVerificationTokens(allVerificationTokens), verificationAccepted(verificationAccepted), verificationCapture(verificationCapture), recordPrefixSnapshot(recordPrefixSnapshot), allowDecodeCudaGraph(allowDecodeCudaGraph), decodeEquivalentGdn(decodeEquivalentGdn), hostInputTokens(hostInputTokens), materializeCausalMaskOnGraphFallback(materializeCausalMaskOnGraphFallback), precomputedEmbedding(precomputedEmbedding), prefill(prefill), mtpGdnMode(decodeEquivalentGdn) {}
        void EnsureFallbackCausalMask() {
            if (!materializeCausalMaskOnGraphFallback ||
                !effectiveAttentionMask->dims.empty()) {
                return;
            }
            fallbackCausalMask = std::make_unique<Data>(
                Qwen4BuildCausalMask(
                    qsaPreviousLength, inputIds.dims[1]));
            effectiveAttentionMask = fallbackCausalMask.get();
        }
        const Data &PositionsFor(const Data &reference) {
#ifdef USE_CUDA
            if (reference.dataDevice == DataDevice::CUDA) {
                const int device = reference.dataDeviceIds.empty()
                    ? FastllmCudaGetDevice()
                    : reference.dataDeviceIds[0];
                if (positionIds.dataDevice == DataDevice::CUDA &&
                    positionIds.dataType == DataType::FLOAT32 &&
                    (positionIds.dataDeviceIds.empty() ||
                     positionIds.dataDeviceIds[0] == device)) {
                    return positionIds;
                }
                Data &cached = cudaPositionIds[device];
                if (cached.dims.empty()) {
                    // The scheduler reuses CPU scalar views across decode steps.
                    // A conversion op may move its input to CUDA, leaving the
                    // next step reading the previous position from that device.
                    if (positionIds.dataDevice == CPU && positionIds.dataType == FLOAT32) {
                        CudaDeviceScope guard({device});
                        cached.dataDevice = CUDA;
                        cached.dataDeviceIds = {device};
                        cached.Resize(positionIds.dims);
                        cached.Allocate(false);
                        const auto bytes = cached.GetBytes();
                        if (FastllmCudaGraphIsCapturingFast() ||
                            !FastllmCudaUploadHostSnapshot(cached.cudaData, positionIds.cpuData, bytes)) {
                            FastllmCudaCopyFromHostToDevice(cached.cudaData, positionIds.cpuData, bytes);
                        }
                    } else {
                        ToDataType(positionIds, cached, FLOAT32);
                        cached.ToDevice(CUDA, std::vector<int>{device});
                    }
                }
                return cached;
            }
#endif
            return positionIds;
        }

        Data *ProjectionStorage(const std::string &prefix, Data &storage) {
#ifdef USE_CUDA
            if (!verificationCapture && qwen4::UseHyperProjectionStorage(*hiddenStates,
                    model.weight[prefix + "input_mix_weight_down.weight"],
                    model.weight[prefix + "block_inject_weight.weight"], inputIds.dims[1])) {
                return &storage;
            }
#endif
            return nullptr;
        }

        void AdvanceHyperResidual(const Data &block, const Data &injection, Data &weight,
                                  Data &normalized, Data *projection = nullptr) {
#if defined(USE_CUDA) && !defined(USE_ROCM)
            if (projection && !qwen4MtpDecodeEquivalentTarget) {
                // Each CTA reads and updates its own residual row. Only consume
                // local workspace storage; a pipeline or verifier may retain its input.
                const bool consume = !verificationCapture && !targetMultiHidden &&
                    (hiddenStates == &hiddenBuffers[0] || hiddenStates == &hiddenBuffers[1]) &&
                    !hiddenStates->isFake && !hiddenStates->cudaDataBorrowed;
                Data &dest = consume ? *hiddenStates : *nextHiddenStates;
                if (qwen4::TryFactoredNorm(*hiddenStates, block, injection, weight, model.hcCount,
                                           model.rms_norm_eps, dest, normalized, *projection)) {
                    if (!consume) std::swap(hiddenStates, nextHiddenStates);
                    return;
                }
            }
#endif
            model.HyperCombineRMSNorm(*hiddenStates, block, injection, weight, *nextHiddenStates, normalized, projection);
            std::swap(hiddenStates, nextHiddenStates);
        }

        bool TryTiledFactoredHyperRead(const Data &block, const Data &prevInjection,
                                       const std::string &prefix, Data &mixedOut,
                                       Data &injectionOut, DataType mixedType,
                                       bool preserveFp8Float = true, Data *mixedHalfOut = nullptr) {
#if defined(USE_CUDA) && !defined(USE_ROCM)
            const int tileRowsCfg = qwen4::HyperPrefillTileRows;
            if (qwen4MtpDecodeEquivalentTarget ||
                verificationCapture != nullptr || (targetMultiHidden && !hcSeqParallel) ||
                !hiddenStates || hiddenStates->dataDevice != DataDevice::CUDA ||
                hiddenStates->dataType != DataType::FLOAT32 ||
                hiddenStates->dims.size() != 3 || hiddenStates->dims[0] != 1) {
                return false;
            }
            const int rows = hiddenStates->dims[1];
            const int fullWidth = hiddenStates->dims[2];
            const bool fusedHc = qwen4::CanFuseHyperPrefill(*hiddenStates, model.hcCount);
            if (rows < (hcSeqParallel ? 64 : (fusedHc ? 128 : tileRowsCfg * 2)) || model.hcCount != 4 || (fullWidth % 16) != 0) {
                return false;
            }
            const int width = fullWidth / model.hcCount;
            if (block.dataDevice != DataDevice::CUDA || prevInjection.dataDevice != DataDevice::CUDA ||
                block.Count(0) != size_t(rows) * width ||
                prevInjection.Count(0) != size_t(rows) * model.hcCount ||
                hiddenStates->dataDeviceIds.size() != 1) {
                return false;
            }
            const int device = hiddenStates->dataDeviceIds.front();
            if (device != FastllmCudaGetDevice()) return false;
            Data &normWeight = model.weight[prefix + "hc_norm.weight"];
            if (normWeight.dataDevice != DataDevice::CUDA || normWeight.dataType != DataType::FLOAT32) return false;
            Data &rawDown = model.weight[prefix + "input_mix_weight_down.weight"];
            Data &rawUp = model.weight[prefix + "input_mix_weight_up.weight"];
            Data &rawInject = model.weight[prefix + "block_inject_weight.weight"];
            const bool consume = (hiddenStates == &hiddenBuffers[0] || hiddenStates == &hiddenBuffers[1]) &&
                !hiddenStates->isFake && !hiddenStates->cudaDataBorrowed;
            Data &dest = consume ? *hiddenStates : *nextHiddenStates;
            auto prepFull = [&](Data &d, DataType dt, const std::vector<int> &dims) {
                if (d.dataDevice != DataDevice::CUDA || d.dataType != dt || d.dims != dims ||
                    !d.cudaData || d.dataDeviceIds != std::vector<int>{device} ||
                    d.expansionBytes < size_t(dims[0]) * dims[1] * dims[2] * (dt == DataType::FLOAT32 ? 4 : 2)) {
                    d.FreeSpace();
                    d.dataType = dt;
                    d.UpdateUnitSize();
                    d.Resize(dims);
                    d.ToDevice(DataDevice::CUDA, {device}, false);
                    d.Allocate(false);
                }
            };
            if (fullWidth == 8192 &&
                rawDown.dataDevice == DataDevice::CUDA && rawDown.dataType == DataType::BFLOAT16 &&
                rawUp.dataDevice == DataDevice::CUDA && rawUp.dataType == DataType::BFLOAT16 &&
                rawInject.dataDevice == DataDevice::CUDA && rawInject.dataType == DataType::BFLOAT16 &&
                (mixedType == DataType::BFLOAT16 || mixedType == DataType::FLOAT32)) {
                if (!consume) prepFull(dest, DataType::FLOAT32, hiddenStates->dims);
                prepFull(mixedOut, mixedType, {1, rows, width});
                prepFull(injectionOut, DataType::FLOAT32, {1, rows, model.hcCount});
                if (mixedHalfOut) mixedHalfOut->FreeSpace();
                if (FastllmCudaQwen4HyperReadBf16(*hiddenStates, &block, &prevInjection, normWeight,
                        rawDown, rawUp, &rawInject, &dest, mixedOut, &injectionOut,
                        model.hcCount, model.rms_norm_eps)) {
                    if (!consume) std::swap(hiddenStates, nextHiddenStates);
                    return true;
                }
            }
            Data downScratch, injectScratch, upScratch;
            auto *inject = qwen4::HyperPrefillWeight(model.weight[prefix + "block_inject_weight.weight"], injectScratch, device);
            if (!inject) return false;
            if (!consume) prepFull(dest, DataType::FLOAT32, hiddenStates->dims);
            const DataType effectiveMixType = (fusedHc && !preserveFp8Float)
                ? mixedType : qwen4::HyperPrefillMixType(*inject, mixedType);
            prepFull(mixedOut, effectiveMixType, {1, rows, width});
            const bool wantDualHalf = (mixedHalfOut != nullptr && effectiveMixType == DataType::FLOAT32 &&
                                       inject->dataType == DataType::FP8_E4M3 && fusedHc);
            if (wantDualHalf) prepFull(*mixedHalfOut, DataType::FLOAT16, {1, rows, width});
            else if (mixedHalfOut) mixedHalfOut->FreeSpace();
            prepFull(injectionOut, DataType::FLOAT32, {1, rows, model.hcCount});

            auto makeRowView = [&](Data &v, const Data &src, int firstRow, int cnt, int cols) {
                const size_t elemBytes = (src.dataType == DataType::FLOAT32) ? 4 : 2;
                v.isFake = false;
                v.cudaDataBorrowed = true;
                v.multiDeviceData = false;
                v.dataDevice = DataDevice::CUDA;
                v.dataDeviceIds = {device};
                v.dataType = src.dataType;
                v.UpdateUnitSize();
                v.dims = {1, cnt, cols};
                v.strides = {size_t(cnt) * cols, size_t(cols), 1};
                v.expansionDims = v.dims;
                v.expansionSize = size_t(cnt) * cols;
                v.expansionBytes = v.expansionSize * elemBytes;
                v.cudaData = static_cast<uint8_t *>(src.cudaData) + size_t(firstRow) * cols * elemBytes;
            };

            Data tileScales, tileProj;
            // One batch amortizes the low-rank GEMM and per-token conversions. The backend
            // declines before updating the residual if its full-size scratch cannot be reserved.
            if (qwen4::TryPackedHyperPrefill(*hiddenStates, block, prevInjection, model.rms_norm_eps, dest, tileScales,
                                   normWeight, model.weight[prefix + "input_mix_weight_down.weight"],
                                   model.weight[prefix + "input_mix_weight_up.weight"], *inject, mixedOut, injectionOut)) {
                if (!consume) std::swap(hiddenStates, nextHiddenStates);
                return true;
            }
            auto *down = qwen4::HyperPrefillWeight(model.weight[prefix + "input_mix_weight_down.weight"], downScratch, device);
            auto *up = qwen4::HyperPrefillWeight(model.weight[prefix + "input_mix_weight_up.weight"], upScratch, device);
            if (!down || !up) return false;
            if (fusedHc && qwen4::TryFusedHyperPrefill(*hiddenStates, &block, &prevInjection,
                    normWeight, *down, *up, inject, model.hcCount, model.rms_norm_eps,
                    dest, mixedOut, &injectionOut, wantDualHalf ? mixedHalfOut : nullptr)) {
                if (!consume) std::swap(hiddenStates, nextHiddenStates);
                return true;
            }
            if (wantDualHalf) mixedHalfOut->FreeSpace();
            // The tiled fallback updates the residual in place before projecting it.
            if (down->dataType != FLOAT16 || up->dataType != FLOAT16 || inject->dataType != FLOAT16) {
                if (effectiveMixType != DataType::FLOAT32) mixedOut.FreeSpace();
                return false;
            }
            for (int first = 0; first < rows; ) {
                const int rem = rows - first;
                const int cnt = (rem <= tileRowsCfg + 32) ? rem : tileRowsCfg;
                Data inV, blkV, prevInjV, dstV, mixV, injV;
                makeRowView(inV, *hiddenStates, first, cnt, fullWidth);
                makeRowView(blkV, block, first, cnt, width);
                makeRowView(prevInjV, prevInjection, first, cnt, model.hcCount);
                makeRowView(dstV, dest, first, cnt, fullWidth);
                makeRowView(mixV, mixedOut, first, cnt, width);
                makeRowView(injV, injectionOut, first, cnt, model.hcCount);
                if (qwen4::TryPackedHyperPrefill(inV, blkV, prevInjV, model.rms_norm_eps, dstV, tileScales, normWeight,
                                       model.weight[prefix + "input_mix_weight_down.weight"],
                                       model.weight[prefix + "input_mix_weight_up.weight"], *inject, mixV, injV)) {
                    first += cnt;
                    continue;
                }
                if (!qwen4::TryFactoredNorm(inV, blkV, prevInjV, normWeight, model.hcCount,
                                            model.rms_norm_eps, dstV, tileScales, tileProj) ||
                    !qwen4::TryFactoredHyperMix(dstV, tileProj, tileScales, normWeight,
                                                *down, *inject, *up, model.hcCount,
                                                mixV, injV, mixedType)) {
                    AssertInFastLLM(first == 0, "Qwen tiled prefill HC failed mid-sequence.");
                    return false;
                }
                first += cnt;
            }
            if (!consume) std::swap(hiddenStates, nextHiddenStates);
            return true;
#else
            (void)block; (void)prevInjection; (void)prefix; (void)mixedOut; (void)injectionOut; (void)mixedType;
            return false;
#endif
        }

        ~ForwardWorkspace() {
#if defined(USE_CUDA) && !defined(USE_ROCM)
            if (pleAsyncPending && model.pinnedPleCtx) {
                FastllmCudaQwen4SyncPinnedPleAsync(model.pinnedPleCtx);
                pleAsyncPending = false;
            }
#endif
#ifdef USE_CUDA
            FastllmCudaSetLinearExactBatchThreshold(previousLinearExactBatchThreshold);
#endif
        }
    };

    Qwen4ExpModel::ForwardState::ForwardState(Qwen4ExpModel &model, ExecutionMode graphMode,
            int batch,
            const Data &inputIds,
            const Data &attentionMask,
            const Data &positionIds,
            std::vector<std::pair<Data, Data>> &pastKeyValues,
            const GenerationConfig &generationConfig,
            const LastTokensManager &lastTokens,
            std::vector<std::vector<float> *> *retLogits,
            Data *targetMultiHidden,
            std::vector<int> *allVerificationTokens,
            std::vector<unsigned char> *verificationAccepted,
            TargetVerificationCapture *verificationCapture,
            bool recordPrefixSnapshot,
            bool allowDecodeCudaGraph,
            bool decodeEquivalentGdn,
            const std::vector<int> *hostInputTokens,
            bool materializeCausalMaskOnGraphFallback,
            const Data *precomputedEmbedding, PrefillStageContext *prefill)
        : work(new ForwardWorkspace(model, graphMode, batch, inputIds, attentionMask, positionIds, pastKeyValues, generationConfig, lastTokens, retLogits, targetMultiHidden, allVerificationTokens, verificationAccepted, verificationCapture, recordPrefixSnapshot, allowDecodeCudaGraph, decodeEquivalentGdn, hostInputTokens, materializeCausalMaskOnGraphFallback, precomputedEmbedding, prefill)) {
    }
    void Qwen4ExpModel::ForwardState::Prepare() { work->model.PrepareForward(*work); }
    Qwen4ExpModel::ForwardState::~ForwardState() = default;
    int Qwen4ExpModel::ForwardState::FirstLayer() const { return work->firstLayer; }
    int Qwen4ExpModel::ForwardState::EndLayer() const { return work->endLayer; }
    int Qwen4ExpModel::ForwardState::BeginLayer(int &layer) { return work->model.BeginForwardLayer(*work, layer); }
    Qwen4ExpModel::ForwardState::Action Qwen4ExpModel::ForwardState::RunAttention(int layer) {
        return work->model.RunForwardAttention(*work, layer) ? Complete : Continue;
    }
    void Qwen4ExpModel::ForwardState::EndLayer(int layer) { work->model.EndForwardLayer(*work, layer); }
    std::vector<int> Qwen4ExpModel::ForwardState::Finish() {
        auto &f = *work;
        auto result = f.model.FinishForward(f);
        if (f.recordPrefixSnapshot) {
            const auto &config = f.generationConfig;
            // A peer can still be waiting for rank zero's PLE history. Use
            // the replicated KV length to make the broadcast decision.
            const int length = f.qsaPreviousLength + f.inputIds.dims[1];
            bool outputEnd = false;
            if (config.causalServingCache && config.input_token_length > 0 && length > config.input_token_length &&
                !result.empty() && f.model.CanRecordPrefixSnapshot()) {
                // Only rank zero necessarily has the sampled token for ordinary TP decode.
                int token = result.front();
                if (f.model.threadTpOwner && (!config.IsSimpleGreedy() || config.output_logits))
                    token = f.model.threadTpOwner->BroadcastToken(f.model.threadTpRank, token);
                outputEnd = f.model.IsDecodeEnd(config, length, token);
            }
            f.model.MaybeRecordPrefixSnapshot(f.pastKeyValues, *f.requestState, config.input_token_length, outputEnd);
        }
        return result;
    }
    void Qwen4ExpModel::ForwardState::RunExperts(int layer) {
        Qwen4ReduceScatterScope spGuard(work->hcSeqParallel);
        const Data *mlpHalf = work->layerData->mlpHalfInput.cudaData ? &work->layerData->mlpHalfInput : nullptr;
        work->model.RunMoE(layer, work->layerData->mlpInput,
                          work->mlpBlock->output, true, work->prefill, nullptr, {}, nullptr, mlpHalf);
#ifdef USE_CUDA
        if (mlpHalf && Qwen4ReusePrefillWorkspace(work->inputIds.dims[1]) && !work->verificationCapture) {
            ReleasePrefillTemporary(work->layerData->mlpHalfInput);
        } else
#endif
        if (mlpHalf) {
            work->layerData->mlpHalfInput.FreeSpace();
        }
    }

    void Qwen4ExpModel::ForwardState::BeginHybridStep() {
        work->hybridStep.emplace(work->model, work->inputIds, work->prefill != nullptr,
                                false, work->verificationCapture != nullptr);
    }
    void Qwen4ExpModel::ForwardState::PrefetchExperts(int layer) {
        work->model.PrefetchHybridExperts(work->inputIds, work->prefill != nullptr, layer, work->endLayer);
    }
    void Qwen4ExpModel::PrepareForward(ForwardWorkspace &f, Qwen4PagedAppendBatch *pages) {
        auto &batch = f.batch;
        auto &inputIds = f.inputIds;
        auto &attentionMask = f.attentionMask;
        auto &positionIds = f.positionIds;
        auto &pastKeyValues = f.pastKeyValues;
        auto &generationConfig = f.generationConfig;
        auto &verificationCapture = f.verificationCapture;
        auto &allowDecodeCudaGraph = f.allowDecodeCudaGraph;
        auto &hostInputTokens = f.hostInputTokens;
        auto &materializeCausalMaskOnGraphFallback = f.materializeCausalMaskOnGraphFallback;
        auto &precomputedEmbedding = f.precomputedEmbedding;
        auto &prefill = f.prefill;
        auto &firstLayer = f.firstLayer;
        auto &endLayer = f.endLayer;
        auto &requestState = f.requestState;
        auto &plePrefetch = f.plePrefetch;
        auto &embedding = f.embedding;
        auto &hiddenBuffers = f.hiddenBuffers;
        auto &hiddenStates = f.hiddenStates;
        auto &nextHiddenStates = f.nextHiddenStates;
        auto &qsaPreviousLength = f.qsaPreviousLength;
        auto &effectiveAttentionMask = f.effectiveAttentionMask;
        auto &qsaDeviceCompatibleMask = f.qsaDeviceCompatibleMask;
        auto &decodeReserveTokens = f.decodeReserveTokens;
#ifdef USE_CUDA
        auto &previousLinearExactBatchThreshold = f.previousLinearExactBatchThreshold;
#endif
        AssertInFastLLM(batch == 1 && inputIds.dims.size() == 2 &&
                        inputIds.dims[0] == 1,
                        "Qwen4-Exp currently runs one request per Forward call.");
        AssertInFastLLM((int)pastKeyValues.size() >= this->block_cnt,
                        "Qwen4-Exp received too few cache slots.");
        PrepareWeights();
#ifdef USE_CUDA
        // A verifier batch is still decode: keep every small FP16 projection
        // on the row-independent native path.  Besides preserving the
        // one-token reduction tree, that specialization replaces the last
        // five CTA barriers with the equivalent warp-shuffle tree.
        previousLinearExactBatchThreshold = FastllmCudaGetLinearExactBatchThreshold();
        const char *exactVerifyEnv = std::getenv("FASTLLM_CUDA_DFLASH_EXACT_VERIFY");
        const bool forceExactVerify = exactVerifyEnv != nullptr && exactVerifyEnv[0] == '1';
        const int maxExactVerifyRows = qwen4::DecodeFusion::Current().exactVerifyRows();
        if (verificationCapture != nullptr && inputIds.dims[1] > 1 &&
            inputIds.dims[1] <= maxExactVerifyRows &&
            (generationConfig.IsSimpleGreedy() || forceExactVerify)) {
            FastllmCudaSetLinearExactBatchThreshold(std::max(
                previousLinearExactBatchThreshold,
                inputIds.dims[1] + 1));
        }
#endif
        if (verificationCapture != nullptr) {
#ifdef USE_CUDA
            if (verificationCapture->commitPlan) verificationCapture->commitPlan->ready = false;
#endif
            verificationCapture->linearConvInputs.resize(this->block_cnt);
            verificationCapture->linearAlphas.resize(this->block_cnt);
            verificationCapture->linearBetas.resize(this->block_cnt);
            verificationCapture->linearUpdates.resize(this->block_cnt);
#ifdef USE_CUDA
            // A later length or eager fallback must not write through views
            // borrowed from the preceding verifier's graph buffers.
            auto releaseView = [](Data &data) {
                if (data.cudaDataBorrowed) {
                    data.FreeSpace();
                    data.dims.clear();
                    data.strides.clear();
                    data.expansionDims.clear();
                }
            };
            for (auto *captures : {&verificationCapture->linearConvInputs,
                    &verificationCapture->linearAlphas, &verificationCapture->linearBetas,
                    &verificationCapture->linearUpdates}) {
                for (Data &data : *captures) releaseView(data);
            }
            for (auto &item : verificationCapture->qsaRawKeys) releaseView(item.second);
            releaseView(verificationCapture->pleInput);
            releaseView(verificationCapture->pleNormalized);
#endif
            for (int layer = 0; layer < this->block_cnt; layer++) {
                if (!this->IsLinearAttentionLayer(layer)) {
                    Data &rawKeys = verificationCapture->qsaRawKeys[layer];
                    if (!rawKeys.dims.empty()) {
                        // Batch graph publication gives the request an owned,
                        // compact capture. A later scalar verifier appends
                        // into it after resetting the logical length, so keep
                        // capacity metadata and reserve its actual row count.
                        const int capacity = std::max({
                            Qwen4AxisCapacity(rawKeys, 0), inputIds.dims[1],
                            Qwen4MtpDraftsPerStep() + 1});
                        rawKeys.Expansion({capacity, this->indexerHeadDim});
                        rawKeys.expansionDims = {capacity, this->indexerHeadDim};
                        rawKeys.Resize({0, this->indexerHeadDim});
                    }
                }
            }
        }

#if defined(USE_CUDA) && !defined(USE_ROCM)
        if (f.graphMode == ExecutionMode::Hybrid && !prefill && !verificationCapture &&
            batch == 1 && maxBatch == 1 && !threadTpState && threadTpRank < 0 && deviceMap.size() == 1 &&
            Qwen4ReusePrefillWorkspace(inputIds.dims[1]) && inputIds.dims[1] >= 256 && !weights.empty()) {
            ApplyDeviceMap(this->deviceMap, 1, this->block_cnt);
            const size_t rows = inputIds.dims[1];
            // Bound residual/layer tensors plus the host-expert workspace.
            // KV and captured decode/verification buffers never use this arena.
            const size_t residual = rows * size_t(hcCount) * embed_dim * 8 * 4;
            const size_t experts = rows * (size_t(hcCount) * embed_dim * 2 +
                size_t(num_experts_per_tok) * (embed_dim + weights[0][3]->dims[1])) * 4;
            const size_t bytes = std::max(residual, experts) + (size_t(384) << 20);
            auto arena = FastllmCudaBorrowMoeWorkspace(weights[0].data(), weights[0].size(), bytes);
            if (arena) {
                f.prefillWorkspace.reset(new PrefillWorkspaceScope(std::move(arena)));
                Qwen4PrefillTemporaries({&f.embedding, &f.hiddenBuffers[0], &f.hiddenBuffers[1],
                    &f.carriedAttentionNorm, &f.carriedAttentionProjection, &f.finalHyperNorm});
            }
        }
#endif
        firstLayer = prefill ? prefill->firstLayer : 0;
        endLayer = prefill ? prefill->endLayer : block_cnt;
        requestState = prefill ? prefill->state : nullptr;
        if (!requestState) {
            std::lock_guard<std::mutex> guard(this->stateMutex);
            requestState = &this->requestStates[&pastKeyValues[0].first];
        }

        const bool restoredPrefixSnapshot =
            requestState->borrowedPrefixSnapshot != nullptr;
        if (restoredPrefixSnapshot) {
#ifdef USE_CUDA
            // Detach the compact linear/QSA snapshot tensors before updating
            // them. Paged KV keeps its shared prefix and performs tail-page COW
            // when the next append is reserved.
            for (int layer = 0; layer < this->block_cnt; layer++) {
                Qwen4DetachBorrowedCudaTensor(
                    pastKeyValues[layer].first);
                Qwen4DetachBorrowedCudaTensor(
                    pastKeyValues[layer].second);
            }
            auto detach = [](auto &tensors) {
                for (auto &item : tensors)
                    if (item.second) Qwen4DetachBorrowedCudaTensor(*item.second, false);
            };
            detach(requestState->indexerTailKeyTensors);
            detach(requestState->indexerTailPositionTensors);
            // A mapped KVMem index is already writable by its owning lane.
            if (!kvMemConfig.enabled) detach(requestState->indexerBlockKeyTensors);
#endif
            requestState->borrowedPrefixSnapshot.reset();
        }
        // Row selection depends only on tokens, so issue before embedding and
        // layer 0. The ticket owns its buffers; no request history is advanced
        // until RunPLE consumes the result (including speculative forwards).

        if (!hostInputTokens && inputIds.dims.size() == 2 && inputIds.dims[0] == 1 && inputIds.dims[1] > 1 &&
            inputIds.dataDevice == DataDevice::CPU && inputIds.cpuData &&
            (inputIds.dataType == DataType::FLOAT32 || inputIds.dataType == DataType::FLOAT16)) {
            const int seq = inputIds.dims[1];
            f.ownedHostTokens.resize(seq);
            if (inputIds.dataType == DataType::FLOAT32) {
                const float *src = reinterpret_cast<const float *>(inputIds.cpuData);
                for (int s = 0; s < seq; ++s) f.ownedHostTokens[s] = int(src[s] + 0.01f);
            } else {
                const uint16_t *src = reinterpret_cast<const uint16_t *>(inputIds.cpuData);
                for (int s = 0; s < seq; ++s) f.ownedHostTokens[s] = int(half_to_float(src[s]) + 0.01f);
            }
            f.hostInputTokens = &f.ownedHostTokens;
            hostInputTokens = &f.ownedHostTokens;
        }
        if (firstLayer <= pleLayer && pleLayer < endLayer &&
            pleDiskReader && threadTpRank <= 0 && inputIds.dims[0] == 1 && inputIds.dims[1] >= 1 &&
            this->pleLayer > 0 &&
            ((hostInputTokens && int(hostInputTokens->size()) >= inputIds.dims[1]) ||
             (inputIds.dataDevice == DataDevice::CPU && inputIds.cpuData &&
              (inputIds.dataType == DataType::FLOAT32 || inputIds.dataType == DataType::FLOAT16)))) {
            const int seq = inputIds.dims[1];
            int p1 = requestState->previousToken1 < 0 ? eosToken : requestState->previousToken1;
            int p2 = requestState->previousToken2 < 0 ? eosToken : requestState->previousToken2;
            std::vector<int32_t> rows;
            rows.reserve(size_t(seq) * this->ngramHeads);
            for (int s = 0; s < seq; ++s) {
                const int tok = (hostInputTokens && int(hostInputTokens->size()) >= seq)
                    ? (*hostInputTokens)[s]
                    : (int)((inputIds.dataType == DataType::FLOAT32
                        ? reinterpret_cast<const float *>(inputIds.cpuData)[s]
                        : half_to_float(reinterpret_cast<const uint16_t *>(inputIds.cpuData)[s])) + 0.01f);
                AppendPLEDiskRows(tok, p1, p2, rows);
            }
            if (requestState->pleHint.read.values.valid() &&
                requestState->pleHint.read.rows == rows) {
                plePrefetch = std::move(requestState->pleHint.read);
            } else {
                requestState->pleHint.read = DiskEmbeddingRowReader::Ticket{};
                plePrefetch = pleDiskReader->ReadAsync(rows);
            }
        }
        requestState->causalServingCache |= generationConfig.causalServingCache || autoWarmupRunning.load();
        if (requestState->mtpState)
            requestState->mtpState->attentionState.causalServingCache = requestState->causalServingCache;
        if (!prefill) AcquireServingCache(pastKeyValues, *requestState, inputIds.dims[1], pages);
#ifdef USE_CUDA
#ifndef USE_ROCM
        // Bind only after this forward owns all its KV pages. TP workers
        // with different local placements must make the same decision.
        if (f.graphMode == ExecutionMode::Hybrid && !pages && !prefill && attentionDpRank < 0 &&
            ThreadTpAllTrue(CanBatchKvMem() && CanUseResidentExperts()) && EnterResidentExperts(f.residentExperts))
            f.graphMode = ExecutionMode::Gpu;
#endif
        if (!servingCache && !verificationCapture && inputIds.dims[1] > 1) {
            Qwen4ReservePrefillPages(pastKeyValues, firstLayer, endLayer, inputIds.dims[1]);
        }
#endif

        hiddenStates = prefill ? prefill->hidden : &hiddenBuffers[0];
        nextHiddenStates = &hiddenBuffers[1];
        // The previous request/chunk may have left the last layer's device
        // selected. Expand the embedding on the first layer's device.
        if (firstLayer == 0 && !f.packedEmbeddingReady) {
            ApplyDeviceMap(this->deviceMap, 1, this->block_cnt);
            DumpTensorIfRequested("input_ids", inputIds);
            DumpTensorIfRequested("position_ids", positionIds);
            bool repeatedEmbedding = false;
#ifdef USE_CUDA
            auto &embeddingWeight = this->weight[languagePrefix + "embed_tokens.weight"];
            if (UseFullHybridGraph() && !prefill && !precomputedEmbedding &&
                inputIds.dims[1] == 1 && inputIds.dataType == FLOAT32 &&
                HasDeviceEmbedding() && !embeddingWeight.lockInCPU &&
                embeddingWeight.dataDevice == CUDA && embeddingWeight.dataType == DATA_GGUF_FORMAT &&
                !embeddingWeight.multiDeviceData && embeddingWeight.dataDeviceIds.size() == 1 &&
                embeddingWeight.dataDeviceIds[0] == FastllmCudaGetDevice() &&
                !embeddingWeight.IsRepacked && embeddingWeight.dims.size() == 2 &&
                GGUFSupportsCudaEmbedding((ggml_type)embeddingWeight.ggmlType) &&
                embeddingWeight.dims[1] % ggml_blck_size((ggml_type)embeddingWeight.ggmlType) == 0) {
                const auto &deviceIds = embeddingWeight.dataDeviceIds;
                // Match Embedding's device migration of its const input view.
                const_cast<Data &>(inputIds).ToDevice(CUDA, deviceIds);
                hiddenStates->dataType = FLOAT32;
                hiddenStates->Resize({batch, 1, hcCount * embed_dim});
                hiddenStates->ToDevice(CUDA, deviceIds, false);
                hiddenStates->Allocate(false);
                AssertInFastLLM(FastllmCudaGGUFEmbeddingRepeat(inputIds, embeddingWeight, *hiddenStates, hcCount),
                               "Qwen4 packed embedding repeat failed");
                repeatedEmbedding = true;
            }
            if (!repeatedEmbedding && !precomputedEmbedding &&
                (inputIds.dataType == FLOAT32 || inputIds.dataType == INT32) &&
                HasDeviceEmbedding() && !embeddingWeight.lockInCPU &&
                embeddingWeight.dataDevice == CUDA &&
                (embeddingWeight.dataType == BFLOAT16 || embeddingWeight.dataType == FLOAT16 ||
                 embeddingWeight.dataType == FLOAT32) &&
                !embeddingWeight.multiDeviceData && embeddingWeight.dataDeviceIds.size() == 1 &&
                embeddingWeight.dataDeviceIds[0] == FastllmCudaGetDevice() &&
                embeddingWeight.dims.size() == 2 && embeddingWeight.dims[1] == this->embed_dim) {
                const auto &deviceIds = embeddingWeight.dataDeviceIds;
                const_cast<Data &>(inputIds).ToDevice(CUDA, deviceIds);
                hiddenStates->dataType = FLOAT32;
                hiddenStates->Resize({batch, inputIds.dims[1], hcCount * embed_dim});
                hiddenStates->ToDevice(CUDA, deviceIds, false);
                hiddenStates->Allocate(false);
                if (qwen4::RepeatDecodeEmbedding(inputIds, embeddingWeight, *hiddenStates, hcCount)) {
                    repeatedEmbedding = true;
                }
            }
#endif
            if (precomputedEmbedding != nullptr) {
                AssertInFastLLM(
                    precomputedEmbedding->dims ==
                        std::vector<int>({batch, inputIds.dims[1],
                                          this->embed_dim}),
                    "Qwen4-Exp precomputed embedding shape is invalid.");
                embedding.CopyFrom(*precomputedEmbedding);
            } else if (!repeatedEmbedding) {
                std::unique_lock<std::mutex> hostEmbedding;
                if (prefill && prefill->hostExpertMutex)
                    hostEmbedding = std::unique_lock<std::mutex>(*prefill->hostExpertMutex);
                Embedding(
                    inputIds,
                    this->weight[languagePrefix + "embed_tokens.weight"],
                    embedding);
            }
            if (!repeatedEmbedding) {
                embedding.Reshape({batch, inputIds.dims[1], 1, this->embed_dim});
                Repeat(embedding, 2, this->hcCount, *hiddenStates);
            }
            hiddenStates->Reshape({batch, inputIds.dims[1],
                                   this->hcCount * this->embed_dim});
            DumpTensorIfRequested("embedding", *hiddenStates);
#ifdef USE_CUDA
            if (Qwen4ReusePrefillWorkspace(inputIds.dims[1]) && !verificationCapture)
                ReleasePrefillTemporary(embedding);
#endif
        }

#ifdef USE_CUDA
        if (UseFullHybridGraph() && f.graphMode == ExecutionMode::Hybrid && allowDecodeCudaGraph && !prefill &&
            firstLayer <= pleLayer && pleLayer < endLayer &&
            (inputIds.dims[1] == 1 || (verificationCapture && f.decodeEquivalentGdn &&
                                     inputIds.dims[1] <= indexerCompressRatio))) {
            // Hash/host lookup depends only on tokens. Stage it before layer 0
            // so PLE's GPU projection and history update can join that graph.
            if (!threadTpState && threadTpRank < 0 && hiddenStates->dataDevice == CUDA)
                AssertInFastLLM(Qwen4PrepareDecodeGraphWorkspace(f.pleGraphEmbedding, FLOAT32,
                    {batch, inputIds.dims[1], ngramHeads * ngramHeadDim}, FastllmCudaGetDevice()),
                    "Qwen4 graph PLE input allocation failed.");
            PreparePLEEmbedding(*hiddenStates, inputIds, *requestState, f.pleGraphEmbedding,
                                hostInputTokens, &plePrefetch);
        }
#endif

        for (int layer = firstLayer; layer < endLayer; layer++) {
            if (!this->IsLinearAttentionLayer(layer)) {
                const Data &pastKey = pastKeyValues[layer].first;
                qsaPreviousLength = pastKey.dims.empty()
                    ? 0 : pastKey.dims[1];
                break;
            }
        }

        effectiveAttentionMask = &attentionMask;
        qsaDeviceCompatibleMask =
            materializeCausalMaskOnGraphFallback ||
            attentionMask.dims.empty() ||
            ((requestState->causalServingCache || threadTpRank >= 0 || restoredPrefixSnapshot || verificationCapture != nullptr) &&
             Qwen4IsContiguousCausalMask(
                 attentionMask, qsaPreviousLength, inputIds.dims[1]));
        if (threadTpRank >= 0 && GetFastllmEnv().cudaGraph &&
            indexerBudget > 0 &&
            generationConfig.input_token_length < indexerBudget) {
            // Track the allocation schedule of a fresh, unreserved cache.
            // Attention's padded reduction width must not depend on a prior
            // request's capacity or on the decode reservation below. Track
            // eager mask fallbacks too, so a later graph sees the same width.
            int &width = requestState->denseGraphWidth;
            bool geometricGrowth = false;
            for (int layer = 0; layer < block_cnt; ++layer) {
                if (!IsLinearAttentionLayer(layer)) {
                    geometricGrowth = requestState->geometricCacheGrowthReadyLayers.count(
                        layer) != 0;
                    if (width == 0 && qsaPreviousLength > 0) {
                        width = Qwen4AxisCapacity(pastKeyValues[layer].first, 1);
                    }
                    break;
                }
            }
            const int required = qsaPreviousLength + inputIds.dims[1];
            if (required > width) {
                width = geometricGrowth
                    ? Qwen4NextCacheCapacity(width, required, 128,
                                             kQwen4DenseCacheMaxGrowth)
                    : qsaPreviousLength + Qwen4RoundUpCacheCapacity(
                        inputIds.dims[1], 128);
            }
        }
        if (threadTpRank >= 0 && inputIds.dims[1] > 1 &&
            indexerBudget > 0 &&
            generationConfig.input_token_length >= indexerBudget &&
            qsaDeviceCompatibleMask) {
            // Sparse decode has a fixed selection width. Grow its prefill KV
            // geometrically as well; dense and hybrid allocation stay intact.
            for (int layer = 0; layer < block_cnt; ++layer) {
                if (!IsLinearAttentionLayer(layer)) {
                    requestState->geometricCacheGrowthReadyLayers.insert(layer);
                }
            }
        }

        const bool reserveTpDecode = threadTpRank >= 0 && allowDecodeCudaGraph &&
            GetFastllmEnv().cudaGraph &&
            Qwen4TpDecodeFitsCapacityClass(generationConfig, this->indexerBudget);
        const bool reserveHybridDecode = !threadTpState && threadTpRank < 0 &&
            !GetKVCacheInCPU() && Qwen4CudaOnlyDeviceMap(deviceMap) &&
            Qwen4HostOnlyDeviceMap(moeDeviceMap);
        // Fold the next decode row into the final prefill allocation. Rounding
        // to the existing cache quantum avoids a second allocation/copy/free
        // at aligned prompt boundaries without changing logical KV lengths.
        // TP keeps its larger reservation for stable captured addresses.
        if ((reserveTpDecode || reserveHybridDecode) && qsaDeviceCompatibleMask &&
            verificationCapture == nullptr &&
            qsaPreviousLength < generationConfig.input_token_length &&
            (int64_t)qsaPreviousLength + inputIds.dims[1] ==
                generationConfig.input_token_length) {
            const int reserveLimit = reserveHybridDecode ? 1 : kQwen4DenseCacheMaxGrowth;
            decodeReserveTokens = generationConfig.output_token_limit > 0
                ? std::min(generationConfig.output_token_limit - 1, reserveLimit)
                : reserveLimit;
            if (generationConfig.input_token_length < this->indexerBudget) {
                // Eligible short requests have a finite output limit. Bound
                // their physical reservation to the idle capacity class.
                decodeReserveTokens = std::min(decodeReserveTokens,
                    Qwen4RoundUpCacheCapacity(generationConfig.input_token_length, 128));
            }
        }

    }
    int Qwen4ExpModel::BeginForwardLayer(ForwardWorkspace &f, int &layer) {
        f.layerData.emplace();
        Qwen4PrefillTemporaries({&f.layerData->attentionNorm, &f.layerData->attentionInput,
            &f.layerData->attentionInjection, &f.layerData->attentionOutput,
            &f.layerData->mlpNorm, &f.layerData->mlpProjection, &f.layerData->mlpInput,
            &f.layerData->mlpHalfInput});
        auto &inputIds = f.inputIds;
        auto &pastKeyValues = f.pastKeyValues;
        auto &targetMultiHidden = f.targetMultiHidden;
        auto &verificationCapture = f.verificationCapture;
        auto &allowDecodeCudaGraph = f.allowDecodeCudaGraph;
        auto &hostInputTokens = f.hostInputTokens;
        auto &requestState = f.requestState;
        auto &plePrefetch = f.plePrefetch;
        auto &hiddenStates = f.hiddenStates;
        auto &nextHiddenStates = f.nextHiddenStates;
        auto &carriedAttentionNorm = f.carriedAttentionNorm;
        auto &carriedAttentionProjection = f.carriedAttentionProjection;
        auto &hasCarriedAttentionNorm = f.hasCarriedAttentionNorm;
        auto &hasCarriedAttentionProjection = f.hasCarriedAttentionProjection;
        auto &usedDecodeCudaGraph = f.usedDecodeCudaGraph;
        auto &logits = f.logits;
        auto &effectiveAttentionMask = f.effectiveAttentionMask;
        auto &qsaDeviceCompatibleMask = f.qsaDeviceCompatibleMask;
        ApplyDeviceMap(this->deviceMap, layer + 1, this->block_cnt);

#ifdef USE_CUDA
        // Start the next QSA transfer while the intervening recurrent
        // layers are running. A forward only borrows its own device arena.
        if (kvMemConfig.enabled && servingCache && !f.kvPrefetch && !verificationCapture &&
            inputIds.dims[1] >= 32 && f.qsaPreviousLength >= kvMemConfig.residentTokens &&
            qsaDeviceCompatibleMask && !qwen4MtpDecodeEquivalentTarget &&
            !FastllmCudaGraphIsCapturingFast()) {
            int next = layer;
            while (next < f.endLayer && IsLinearAttentionLayer(next)) ++next;
            if (next < f.endLayer) {
                const Data &key = pastKeyValues[next].first;
                if (key.kvMemCache && key.dataDeviceIds.size() == 1 &&
                    key.dataDeviceIds.front() == FastllmCudaGetDevice()) {
                    if (auto arena = servingCache->KvPrefillWorkspace(key))
                        f.kvPrefetch.emplace().Start(key, inputIds.dims[1], arena);
                }
            }
        }
        if (!f.pleGraphEmbedding.dims.empty() &&
            (layer == 0 || SelectDeviceFromMap(deviceMap, layer, block_cnt) !=
                           SelectDeviceFromMap(deviceMap, layer + 1, block_cnt))) {
            const auto stageDevice = SelectDeviceFromMap(deviceMap, layer + 1, block_cnt);
            int stageEnd = layer + 1;
            while (stageEnd < block_cnt &&
                SelectDeviceFromMap(deviceMap, stageEnd + 1, block_cnt) == stageDevice) ++stageEnd;
            auto devices = ((Executor *)GetExecutor())->GetDeviceIds("cuda");
            if (devices.empty()) devices.push_back(0);
            if (devices.size() == 1 && Qwen4CudaOnlyDeviceMap(deviceMap)) {
                FastllmCudaSetDevice(devices[0]);
                hiddenStates->ToDevice(CUDA, devices);
                Data unused;
                if (TryRunDecodeCudaGraphBackbone(f.graphMode, layer, true, *hiddenStates,
                        unused, unused, *effectiveAttentionMask, f.PositionsFor(*hiddenStates),
                        qsaDeviceCompatibleMask, pastKeyValues, *requestState, logits,
                        targetMultiHidden, verificationCapture, stageEnd, nextHiddenStates,
                        layer <= pleLayer && pleLayer < stageEnd ? &f.pleGraphEmbedding : nullptr)) {
                    if (stageEnd == block_cnt) {
                        usedDecodeCudaGraph = true;
                        return ForwardState::Complete;
                    }
                    std::swap(hiddenStates, nextHiddenStates);
                    carriedAttentionNorm.FreeSpace(); carriedAttentionProjection.FreeSpace();
                    hasCarriedAttentionNorm = hasCarriedAttentionProjection = false;
                    layer = stageEnd - 1;
                    return ForwardState::Skip;
                }
                f.EnsureFallbackCausalMask();
            }
        }
#endif

        if (layer == 0 && allowDecodeCudaGraph &&
            verificationCapture == nullptr &&
            TryRunThreadTpPrefixCudaGraph(*hiddenStates, pastKeyValues)) {
            return ForwardState::Skip;
        }

#if defined(USE_CUDA) && !defined(USE_ROCM)
        if (layer == 0 && this->pleLayer > 0 &&
            threadTpRank < 0 && verificationCapture == nullptr &&
            f.graphMode == ExecutionMode::Gpu &&
            !FastllmCudaGraphIsCapturingFast() &&
            f.pleGraphEmbedding.dims.empty() && !f.pleAsyncPending &&
            hiddenStates->dataDevice == DataDevice::CUDA && !hiddenStates->multiDeviceData &&
            hiddenStates->dataType == DataType::FLOAT32 &&
            hiddenStates->dims.size() == 3 && hiddenStates->dims[0] == 1 &&
            hiddenStates->dims[1] >= 32 && hiddenStates->dims[1] <= 65535 &&
            this->hcCount == 4 && this->embed_dim == 2048 && this->pleConvKernel == 4 &&
            inputIds.dims.size() == 2 && inputIds.dims[0] == 1 && inputIds.dims[1] == hiddenStates->dims[1]) {
            const int dev = hiddenStates->dataDeviceIds.empty() ? FastllmCudaGetDevice() : hiddenStates->dataDeviceIds[0];
            if (EnsurePinnedPleContext(dev)) {
                const int seq = inputIds.dims[1];
                std::vector<int> extracted;
                const std::vector<int> *tokPtr = hostInputTokens;
                if (!tokPtr || tokPtr->size() < size_t(seq)) {
                    Data idsCpu;
                    const Data *srcIds = &inputIds;
                    if (inputIds.dataDevice != DataDevice::CPU || inputIds.dataType != DataType::FLOAT32) {
                        ToDataType(inputIds, idsCpu, DataType::FLOAT32);
                        idsCpu.ToDevice(DataDevice::CPU);
                        srcIds = &idsCpu;
                    }
                    if (srcIds->cpuData) {
                        const float *vals = reinterpret_cast<const float *>(srcIds->cpuData);
                        extracted.resize(seq);
                        for (int i = 0; i < seq; ++i) extracted[i] = int(vals[i] + 0.01f);
                        tokPtr = &extracted;
                    }
                }
                if (tokPtr && tokPtr->size() >= size_t(seq)) {
                    FastllmCudaSetDevice(dev);
                    int p1 = requestState->previousToken1 < 0 ? eosToken : requestState->previousToken1;
                    int p2 = requestState->previousToken2 < 0 ? eosToken : requestState->previousToken2;
                    f.pleAsyncEmbedding.FreeSpace();
                    f.pleAsyncEmbedding.dataType = DataType::FLOAT16;
                    f.pleAsyncEmbedding.UpdateUnitSize();
                    f.pleAsyncEmbedding.Resize({1, seq, pleEmbedDim});
                    f.pleAsyncEmbedding.ToDevice(DataDevice::CUDA, std::vector<int>{dev}, false);
                    f.pleAsyncEmbedding.Allocate(false);
                    if (FastllmCudaQwen4PrefetchPinnedPleHalfAsync(
                            pinnedPleCtx, tokPtr->data(), p1, p2, f.pleAsyncEmbedding.cudaData, seq)) {
                        int np1 = p1, np2 = p2;
                        for (int i = 0; i < seq; ++i) AdvancePLEHistory((*tokPtr)[i], eosToken, np1, np2);
                        f.pleAsyncNextP1 = np1;
                        f.pleAsyncNextP2 = np2;
                        f.pleAsyncTokens.assign(tokPtr->begin(), tokPtr->begin() + seq);
                        f.pleAsyncPending = true;
                    } else {
                        f.pleAsyncEmbedding.FreeSpace();
                    }
                }
            }
        }
#endif

        if (layer == this->pleLayer) {
            Data pleOutput;
            Qwen4PrefillTemporaries({&pleOutput});
            if (verificationCapture != nullptr) {
                verificationCapture->pleInput.CopyFrom(*hiddenStates);
            }
            bool pleAddedInplace = false;
#if defined(USE_CUDA) && !defined(USE_ROCM)
            if (threadTpRank < 0 && verificationCapture == nullptr &&
                f.graphMode == ExecutionMode::Gpu &&
                !FastllmCudaGraphIsCapturingFast() &&
                hiddenStates->dataDevice == DataDevice::CUDA &&
                hiddenStates->dataType == DataType::FLOAT32 &&
                hiddenStates->dims.size() == 3 && hiddenStates->dims[0] == 1 &&
                hiddenStates->dims[1] >= 2 &&
                this->hcCount == 4 && this->embed_dim == 2048 && this->pleConvKernel == 4) {
                Data localEmbedding;
                bool consumedAsyncPle = false;
                bool stagedFp8 = false;
                Data *embPtr = f.pleGraphEmbedding.dims.empty() ? nullptr : &f.pleGraphEmbedding;
                if (!embPtr && f.pleAsyncPending) {
                    const bool asyncOk = FastllmCudaQwen4WaitPinnedPleAsync(pinnedPleCtx);
                    f.pleAsyncPending = false;
                    if (asyncOk) {
                        requestState->previousToken1 = f.pleAsyncNextP1;
                        requestState->previousToken2 = f.pleAsyncNextP2;
                        requestState->processedTokens.insert(requestState->processedTokens.end(),
                            f.pleAsyncTokens.begin(), f.pleAsyncTokens.end());
                        f.pleAsyncTokens.clear();
                        embPtr = &f.pleAsyncEmbedding;
                        consumedAsyncPle = true;
                    } else {
                        f.pleAsyncTokens.clear();
                        f.pleAsyncEmbedding.FreeSpace();
                    }
                }
                // When the host table cannot be mapped, upload just the selected FP8 rows.
                if (!embPtr && !pleDiskReader && !threadTpOwner && !threadTpState && deviceMap.size() <= 1 &&
                    !hiddenStates->multiDeviceData && hostInputTokens && inputIds.dims.size() == 2 &&
                    inputIds.dims[0] == 1 && inputIds.dims[1] >= 32 &&
                    hostInputTokens->size() == size_t(inputIds.dims[1])) {
                    const int dev = hiddenStates->dataDeviceIds.empty()
                        ? FastllmCudaGetDevice() : hiddenStates->dataDeviceIds.front();
                    Qwen4CudaDeviceGuard guard({dev});
                    if (!EnsurePinnedPleContext(dev) && StagePackedPrefillPLE(*hostInputTokens, *requestState,
                            requestState->pleRawFp8Staging, localEmbedding, dev)) {
                        stagedFp8 = true;
                        embPtr = &localEmbedding;
                    }
                }
                if (!embPtr) {
                    PreparePLEEmbedding(*hiddenStates, inputIds, *requestState, localEmbedding,
                                        hostInputTokens, &plePrefetch);
                    embPtr = &localEmbedding;
                }
                const std::string ple = languagePrefix + "layers." + std::to_string(pleLayer) + ".ple.";
                const int channels = this->hcCount * this->embed_dim;
                const int dilation = this->ngramSize;
                const int historyLength = (this->pleConvKernel - 1) * dilation;
                if ((int)requestState->convHistory.size() != historyLength * channels) {
                    requestState->convHistory.assign((size_t)historyLength * channels, 0.0f);
                }
                std::vector<int> targetDeviceIds = hiddenStates->dataDeviceIds;
                if (targetDeviceIds.empty()) targetDeviceIds = {FastllmCudaGetDevice()};
                auto sameHistoryDevice = [&](const std::shared_ptr<Data> &history) {
                    return history != nullptr && history->dataDevice == DataDevice::CUDA &&
                        history->dataDeviceIds == targetDeviceIds && history->dataType == DataType::FLOAT32 &&
                        history->dims == std::vector<int>({historyLength, channels}) && history->cudaData != nullptr;
                };
                if (requestState->pleConvHistoryTensors[requestState->pleConvHistoryIndex] != nullptr &&
                    !sameHistoryDevice(requestState->pleConvHistoryTensors[requestState->pleConvHistoryIndex])) {
                    MaterializePLEHostHistory(*requestState);
                    requestState->pleConvHistoryTensors[0].reset();
                    requestState->pleConvHistoryTensors[1].reset();
                    requestState->pleConvHistoryIndex = 0;
                }
                if (!sameHistoryDevice(requestState->pleConvHistoryTensors[requestState->pleConvHistoryIndex])) {
                    requestState->pleConvHistoryTensors[requestState->pleConvHistoryIndex] =
                        std::make_shared<Data>(DataType::FLOAT32, std::vector<int>({historyLength, channels}),
                                               requestState->convHistory);
                    requestState->pleConvHistoryTensors[requestState->pleConvHistoryIndex]->ToDevice(
                        DataDevice::CUDA, targetDeviceIds);
                }
                const int nextIndex = 1 - requestState->pleConvHistoryIndex;
                if (!sameHistoryDevice(requestState->pleConvHistoryTensors[nextIndex])) {
                    requestState->pleConvHistoryTensors[nextIndex] =
                        std::make_shared<Data>(DataType::FLOAT32, std::vector<int>({historyLength, channels}));
                    requestState->pleConvHistoryTensors[nextIndex]->ToDevice(
                        DataDevice::CUDA, targetDeviceIds, false);
                    requestState->pleConvHistoryTensors[nextIndex]->Allocate(false);
                }
                Data &convWeight = this->weight[ple + "conv1d.weight"];
                if (convWeight.dataType != DataType::FLOAT32) {
                    convWeight.ToDevice(DataDevice::CPU);
                    ToDataType(convWeight, DataType::FLOAT32);
                }
                convWeight.ToDevice(DataDevice::CUDA, targetDeviceIds);
                Data &keyW = this->weight[ple + "key_proj.weight"];
                Data &valW = this->weight[ple + "value_proj.weight"];
                Data &nkW = this->weight[ple + "norm_key.weight"];
                Data &nqW = this->weight[ple + "norm_query.weight"];
                Data &ncW = this->weight[ple + "norm_conv.weight"];
                keyW.ToDevice(DataDevice::CUDA, targetDeviceIds);
                valW.ToDevice(DataDevice::CUDA, targetDeviceIds);
                nkW.ToDevice(DataDevice::CUDA, targetDeviceIds);
                nqW.ToDevice(DataDevice::CUDA, targetDeviceIds);
                ncW.ToDevice(DataDevice::CUDA, targetDeviceIds);
                if (stagedFp8) {
                    // Keep the original FP32 projection partition and rounding of host PLE.
                    Data value, keyNormed, queryNormed;
                    ProjectPLEInputs(ple, *embPtr, *hiddenStates, keyNormed, queryNormed, value);
                    RunPLEFromProjected(keyNormed, queryNormed, value, *hiddenStates, *requestState, pleOutput);
                } else if (qwen4::TryFusedPlePrefillInplace(
                        *embPtr, *hiddenStates, keyW, valW, nkW, nqW, ncW, convWeight,
                        *requestState->pleConvHistoryTensors[requestState->pleConvHistoryIndex],
                        *requestState->pleConvHistoryTensors[nextIndex],
                        this->hcCount, this->pleConvKernel, dilation, this->rms_norm_eps)) {
                    requestState->pleConvHistoryIndex = nextIndex;
                    pleAddedInplace = true;
                } else {
                    if (embPtr->dataType != DataType::FLOAT32) {
                        ToDataType(*embPtr, DataType::FLOAT32);
                    }
                    RunPLEProjection(*embPtr, *hiddenStates, *requestState, pleOutput, nullptr);
                }
                if (consumedAsyncPle) {
                    f.pleAsyncEmbedding.FreeSpace();
                }
            } else
#endif
            if (threadTpRank >= 0) {
                RunThreadTpPLE(*hiddenStates, inputIds, *requestState, pleOutput,
                               hostInputTokens, &plePrefetch, !verificationCapture);
            } else {
                RunPLE(*hiddenStates, inputIds, *requestState, pleOutput,
                       hostInputTokens, &plePrefetch,
                       verificationCapture != nullptr
                           ? &verificationCapture->pleNormalized : nullptr,
                       f.pleGraphEmbedding.dims.empty() ? nullptr : &f.pleGraphEmbedding);
            }
            if (!pleAddedInplace) {
                AddTo(*hiddenStates, pleOutput);
            }
            DumpTensorIfRequested("layer_" + std::to_string(layer) +
                                  "_ple", *hiddenStates);
            carriedAttentionNorm.FreeSpace();
            carriedAttentionProjection.FreeSpace();
            hasCarriedAttentionNorm = false;
            hasCarriedAttentionProjection = false;
#if defined(USE_CUDA) && !defined(USE_ROCM)
            const int tpWorld = ThreadTpWorldSize();
            if ((tpWorld == 2 || (tpWorld == 4 && threadTpOwner->parallelPrefill)) &&
                f.graphMode == ExecutionMode::Gpu &&
                !f.prefill && !verificationCapture && !f.allVerificationTokens &&
                (!targetMultiHidden || threadTpOwner->fusedMtp) &&
                !qwen4MtpDecodeEquivalentTarget && !qwen4IndependentDecode &&
                !FastllmCudaGraphIsCapturingFast() && !Qwen4TensorDumpDirectory() &&
                hiddenStates && hiddenStates->dataDevice == DataDevice::CUDA &&
                hiddenStates->dataType == DataType::FLOAT32 &&
                hiddenStates->dims.size() == 3 && hiddenStates->dims[0] == 1 &&
                hiddenStates->dims[1] >= 256 && (tpWorld == 2 || hiddenStates->dims[1] % tpWorld == 0) &&
                this->hcCount == 4 && (this->embed_dim % 4) == 0) {
                const int fullRows = hiddenStates->dims[1];
                const int first = ThreadTpState::RowStart(fullRows, tpWorld, threadTpRank);
                const int localRows = ThreadTpState::RowStart(fullRows, tpWorld, threadTpRank + 1) - first;
                const int fullWidth = hiddenStates->dims[2];
                const int dev = threadTpOwner->devices[threadTpRank];
                nextHiddenStates->FreeSpace();
                nextHiddenStates->dataType = DataType::FLOAT32;
                nextHiddenStates->UpdateUnitSize();
                nextHiddenStates->dataDevice = DataDevice::CUDA;
                nextHiddenStates->dataDeviceIds = {dev};
                nextHiddenStates->Resize({1, localRows, fullWidth});
                nextHiddenStates->Allocate(false);
                const size_t localBytes = (size_t)localRows * fullWidth * sizeof(float);
                const size_t offsetBytes = size_t(first) * fullWidth * sizeof(float);
                FastllmCudaCopyFromDeviceToDevice(
                    nextHiddenStates->cudaData,
                    static_cast<uint8_t *>(hiddenStates->cudaData) + offsetBytes,
                    localBytes);
                std::swap(hiddenStates, nextHiddenStates);
                nextHiddenStates->FreeSpace();
                f.hcSeqParallel = true;
                // Already-sharded prompts retain their original local GEMM policy.
                if (tpWorld == 2 && (targetMultiHidden || fullRows % 2) &&
                    FastllmCudaRuntimeArch() == 75 && fullWidth == 8192)
                    f.hyperShard.emplace(fullRows);
            }
#endif

            // PLE's host lookup separates the TP layer-0 graph from the
            // backbone. From here the standard linear-attention,
            // MoE and graph-safe full-attention operations can share the
            // existing whole-backbone graph.
            if (allowDecodeCudaGraph &&
                (inputIds.dims[1] == 1 ||
                 verificationCapture != nullptr) &&
                GetFastllmEnv().cudaGraph) {
                Data unusedAttention;
                const Data &graphPositionIds =
                    f.PositionsFor(*hiddenStates);
                if (TryRunDecodeCudaGraphBackbone(f.graphMode,
                        layer, true, *hiddenStates,
                        unusedAttention, unusedAttention,
                        *effectiveAttentionMask, graphPositionIds,
                        qsaDeviceCompatibleMask,
                        pastKeyValues, *requestState, logits,
                        targetMultiHidden, verificationCapture)) {
                    usedDecodeCudaGraph = true;
                    return ForwardState::Complete;
                }
                f.EnsureFallbackCausalMask();
            }
        }

#ifdef USE_CUDA
        if (allowDecodeCudaGraph && GetFastllmEnv().cudaGraph && !f.prefill &&
            (inputIds.dims[1] == 1 || (verificationCapture &&
                f.decodeEquivalentGdn && inputIds.dims[1] <= this->indexerCompressRatio)) &&
            (layer == 0 || layer == this->pleLayer ||
             SelectDeviceFromMap(this->deviceMap, layer, this->block_cnt) !=
             SelectDeviceFromMap(this->deviceMap, layer + 1, this->block_cnt))) {
            const std::string stageDevice = SelectDeviceFromMap(
                this->deviceMap, layer + 1, this->block_cnt);
            int stageEnd = layer + 1;
            while (stageEnd < this->block_cnt && stageEnd != this->pleLayer &&
                   SelectDeviceFromMap(this->deviceMap, stageEnd + 1,
                                       this->block_cnt) == stageDevice) {
                ++stageEnd;
            }
            auto devices = ((Executor*)GetExecutor())->GetDeviceIds("cuda");
            if (devices.empty()) devices.push_back(0);
            if (devices.size() == 1 && Qwen4CudaOnlyDeviceMap(this->deviceMap)) {
                // ApplyDeviceMap selects the executor but does not move a
                // preceding stage's residual. Stage graphs must see local
                // inputs and a local position tensor before eligibility.
                FastllmCudaSetDevice(devices[0]);
                hiddenStates->ToDevice(DataDevice::CUDA, devices);
                Data unusedAttention;
                if (TryRunDecodeCudaGraphBackbone(f.graphMode, layer, true, *hiddenStates,
                        unusedAttention, unusedAttention, *effectiveAttentionMask,
                        f.PositionsFor(*hiddenStates), qsaDeviceCompatibleMask,
                        pastKeyValues, *requestState, logits, targetMultiHidden,
                        verificationCapture, stageEnd, nextHiddenStates)) {
                    if (stageEnd == this->block_cnt) {
                        usedDecodeCudaGraph = true;
                        return ForwardState::Complete;
                    }
                    std::swap(hiddenStates, nextHiddenStates);
                    carriedAttentionNorm.FreeSpace();
                    carriedAttentionProjection.FreeSpace();
                    hasCarriedAttentionNorm = false;
                    hasCarriedAttentionProjection = false;
                    layer = stageEnd - 1;
                    return ForwardState::Skip;
                }
                f.EnsureFallbackCausalMask();
            }
        }
#endif
        return ForwardState::Continue;
    }

    bool Qwen4ExpModel::RunForwardAttention(ForwardWorkspace &f, int layer) {
        auto &attentionNorm = f.layerData->attentionNorm;
        auto &attentionInput = f.layerData->attentionInput;
        auto &attentionInjection = f.layerData->attentionInjection;
        auto &attentionOutput = f.layerData->attentionOutput;
        auto &mlpNorm = f.layerData->mlpNorm;
        auto &mlpProjection = f.layerData->mlpProjection;
        auto &inputIds = f.inputIds;
        auto &pastKeyValues = f.pastKeyValues;
        auto &generationConfig = f.generationConfig;
        auto &verificationCapture = f.verificationCapture;
        auto &requestState = f.requestState;
        auto &hiddenStates = f.hiddenStates;
        auto &carriedAttentionProjection = f.carriedAttentionProjection;
        auto &hasCarriedAttentionNorm = f.hasCarriedAttentionNorm;
        auto &hasCarriedAttentionProjection = f.hasCarriedAttentionProjection;
        auto &effectiveAttentionMask = f.effectiveAttentionMask;
        auto &qsaDeviceCompatibleMask = f.qsaDeviceCompatibleMask;
        const std::string layerPrefix = languagePrefix + "layers." +
                                        std::to_string(layer) + ".";
        const std::string attentionHyperPrefix =
            layerPrefix + "attn_hyper_connection.";
        // A sequence-parallel AllGather must use the same element type on every
        // rank. Only the draft owner has a local DFlash session.
        const bool keepAttentionFp32 = (f.hcSeqParallel && threadTpOwner && threadTpOwner->hasDFlash) ||
            (dflash && !requestState->mtpDisabled &&
            requestState->mtpState && requestState->mtpState->dflashSession) ||
            Qwen4TensorDumpDirectory() != nullptr;
        const DataType attnMixType = (dataType == FLOAT16 || dataType == BFLOAT16) ? dataType : FLOAT32;
        Data localAttentionInput;
        if (f.hcSeqParallel) Qwen4PrefillTemporaries({&localAttentionInput});
        Data &attnMixDest = f.hcSeqParallel ? localAttentionInput : attentionInput;
        if (f.mlpBlock) {
            if (!f.TryTiledFactoredHyperRead(f.mlpBlock->output, f.mlpBlock->injection,
                    attentionHyperPrefix, attnMixDest, attentionInjection, attnMixType,
                    keepAttentionFp32)) {
                Data *projSt = f.ProjectionStorage(attentionHyperPrefix, f.carriedAttentionProjection);
                f.AdvanceHyperResidual(f.mlpBlock->output, f.mlpBlock->injection,
                    this->weight[attentionHyperPrefix + "hc_norm.weight"],
                    f.carriedAttentionNorm, projSt);
                HyperMixNormalized(f.carriedAttentionNorm, attentionHyperPrefix,
                                   attnMixDest, &attentionInjection,
                                   projSt, hiddenStates, attnMixType);
                f.carriedAttentionNorm.FreeSpace();
                if (projSt) f.carriedAttentionProjection.FreeSpace();
            }
            hasCarriedAttentionNorm = false;
            hasCarriedAttentionProjection = false;
        } else {
            bool fusedFirstRead = false;
#ifdef USE_CUDA
            if (!hasCarriedAttentionNorm && !qwen4MtpDecodeEquivalentTarget &&
                f.verificationCapture == nullptr && f.targetMultiHidden == nullptr &&
                attnMixType == FLOAT16 && hiddenStates && hiddenStates->dataDevice == CUDA &&
                hiddenStates->dataType == FLOAT32 && hiddenStates->dims.size() == 3 &&
                hiddenStates->dims[0] == 1 && hiddenStates->dataDeviceIds.size() == 1 &&
                qwen4::CanFuseHyperPrefill(*hiddenStates, this->hcCount)) {
                const int dev = hiddenStates->dataDeviceIds.front();
                const int rows = hiddenStates->dims[1];
                const int width = hiddenStates->dims[2] / this->hcCount;
                Data &normW = this->weight[attentionHyperPrefix + "hc_norm.weight"];
                Data downScratch, upScratch, injScratch;
                auto *down = qwen4::HyperPrefillWeight(this->weight[attentionHyperPrefix + "input_mix_weight_down.weight"], downScratch, dev);
                auto *up = qwen4::HyperPrefillWeight(this->weight[attentionHyperPrefix + "input_mix_weight_up.weight"], upScratch, dev);
                auto *inj = qwen4::HyperPrefillWeight(this->weight[attentionHyperPrefix + "block_inject_weight.weight"], injScratch, dev);
                if (normW.dataDevice == CUDA && normW.dataType == FLOAT32 && down && up && inj) {
                    auto prep = [&](Data &d, DataType dt, const std::vector<int> &dims) {
                        d.FreeSpace(); d.dataType = dt; d.UpdateUnitSize(); d.Resize(dims);
                        d.ToDevice(CUDA, {dev}, false); d.Allocate(false);
                    };
                    prep(attnMixDest, keepAttentionFp32 ? qwen4::HyperPrefillMixType(*down, FLOAT16) : FLOAT16, {1, rows, width});
                    prep(attentionInjection, FLOAT32, {1, rows, this->hcCount});
                    fusedFirstRead = qwen4::TryFusedHyperPrefill(*hiddenStates, nullptr, nullptr,
                        normW, *down, *up, inj, this->hcCount, this->rms_norm_eps,
                        *hiddenStates, attnMixDest, &attentionInjection);
                    if (!fusedFirstRead) attnMixDest.FreeSpace();
                }
            }
#endif
            if (!fusedFirstRead) {
                Data *normalizedAttention = &attentionNorm;
                if (hasCarriedAttentionNorm) {
                    normalizedAttention = &f.carriedAttentionNorm;
                } else {
                    GroupedRMSNorm(
                        *hiddenStates,
                        this->weight[attentionHyperPrefix + "hc_norm.weight"],
                        attentionNorm);
                }
                Data *attentionProjection =
                    hasCarriedAttentionProjection
                        ? &carriedAttentionProjection : nullptr;
                HyperMixNormalized(*normalizedAttention, attentionHyperPrefix,
                                   attnMixDest, &attentionInjection,
                                   attentionProjection, hiddenStates, attnMixType);
                normalizedAttention->FreeSpace();
                if (attentionProjection != nullptr) {
                    carriedAttentionProjection.FreeSpace();
                }
            }
            hasCarriedAttentionNorm = false;
            hasCarriedAttentionProjection = false;
        }
        if (f.hcSeqParallel) {
            AssertInFastLLM(ThreadTpAllGatherRows(localAttentionInput, attentionInput, inputIds.dims[1]),
                            "Qwen4 HC-SP attention AllGather failed.");
            localAttentionInput.FreeSpace();
        }
        f.mlpBlock.emplace();
        Qwen4PrefillTemporaries({&f.mlpBlock->injection, &f.mlpBlock->output});
        if (dflash && !requestState->mtpDisabled && requestState->mtpState && requestState->mtpState->dflashSession) {
            dflash->Capture(*requestState->mtpState->dflashSession, layer, attentionInput);
        }
        const Data *layerPositionIds = &f.positionIds;
        {
            Qwen4ReduceScatterScope spGuard(f.hcSeqParallel);
            if (this->IsLinearAttentionLayer(layer)) {
                RunLinearAttention(layer, attentionInput, pastKeyValues[layer].first,
                                   pastKeyValues[layer].second, attentionOutput,
                                   verificationCapture, inputIds.dims[1] > 1);
            } else {
                f.EnsureFallbackCausalMask();
                layerPositionIds = &f.PositionsFor(attentionInput);
#ifdef USE_CUDA
                if (!(requestState->causalServingCache && Qwen4IsPagedKV(pastKeyValues[layer].first) &&
                      pastKeyValues[layer].first.pagedKVCacheData->auxiliaryPages) &&
                    f.qsaPreviousLength == 0 && qsaDeviceCompatibleMask &&
                    (!requestState->UsesMediaPositions() || kvMemConfig.enabled) && attentionInput.dataDevice == CUDA) {
                    // Both ordinary and pipelined prefill know the complete
                    // prompt before their first chunk. Reserve before decode
                    // can cross an aligned QSA compression-group boundary.
                    const int prompt = std::max(generationConfig.input_token_length, inputIds.dims[1]);
                    // Verification appends a full block before rejected rows are
                    // rolled back, including at the last logical context boundary.
                    const int lookahead = kvMemConfig.enabled ? KvMemLookahead() : 0;
                    const int reserve = kvMemConfig.enabled ? KvMemPrefixCapacity(prompt) : prompt;
                    if (!UsesDirectKvMemIndex(*requestState))
                        GetQsaHostMirror(*requestState, layer)->ReserveForPrefill(
                            reserve + lookahead, reserve > prompt ? 1 : generationConfig.output_token_limit, indexerHeadDim);
                    if (kvMemConfig.enabled && servingCache && attentionInput.dataDeviceIds.size() == 1 &&
                        !FastllmCudaGraphIsCapturingFast())
                        ReserveKvMemPrefill(attentionInput.dataDeviceIds.front(), prompt);
                }
#endif
                RunFullAttention(layer, attentionInput,
                                 *effectiveAttentionMask,
                                 *layerPositionIds,
                                 qsaDeviceCompatibleMask,
                                 pastKeyValues[layer].first,
                                 pastKeyValues[layer].second,
                                 *requestState,
                                 attentionOutput,
                                 verificationCapture == nullptr ? nullptr :
                                     &verificationCapture->qsaRawKeys[layer],
                                 f.decodeReserveTokens, nullptr, nullptr,
                                 f.kvPrefetch ? &*f.kvPrefetch : nullptr);
                f.kvPrefetch.reset();
            }
        }
        DumpTensorIfRequested("layer_" + std::to_string(layer) +
                              "_attention", attentionOutput);
        if (f.allowDecodeCudaGraph && !IsLinearAttentionLayer(layer) && layer == kvCacheId &&
            TryRunDecodeCudaGraphBackbone(f.graphMode,
                layer, false, *hiddenStates, attentionOutput, attentionInjection,
                *effectiveAttentionMask, *layerPositionIds, qsaDeviceCompatibleMask,
                pastKeyValues, *requestState, f.logits,
                f.targetMultiHidden, verificationCapture)) {
            f.usedDecodeCudaGraph = true;
            return true;
        }
        const std::string mlpHyperPrefix =
            layerPrefix + "mlp_hyper_connection.";
        const DataType mlpPrefillType = ((dataType == FLOAT16 || dataType == BFLOAT16) &&
            f.graphMode == ExecutionMode::Gpu && !qwen4MtpDecodeEquivalentTarget)
            ? dataType : DataType::FLOAT32;
        Data localMlpInput;
        if (f.hcSeqParallel) Qwen4PrefillTemporaries({&localMlpInput});
        Data &mlpMixDest = f.hcSeqParallel ? localMlpInput : f.layerData->mlpInput;
        Data *mlpHalfDest = (!f.hcSeqParallel && dataType == FLOAT16 && f.graphMode == ExecutionMode::Gpu &&
                             !qwen4MtpDecodeEquivalentTarget) ? &f.layerData->mlpHalfInput : nullptr;
        if (f.TryTiledFactoredHyperRead(attentionOutput, attentionInjection,
                mlpHyperPrefix, mlpMixDest, f.mlpBlock->injection, mlpPrefillType,
                true, mlpHalfDest)) {
#ifdef USE_CUDA
            if (Qwen4ReusePrefillWorkspace(inputIds.dims[1]) && !verificationCapture) {
                ReleasePrefillTemporary(attentionInput);
                ReleasePrefillTemporary(attentionOutput);
                ReleasePrefillTemporary(attentionInjection);
            }
#endif
        } else {
            Data *mlpProjectionStorage =
                f.ProjectionStorage(
                    mlpHyperPrefix, mlpProjection);
            f.AdvanceHyperResidual(attentionOutput, attentionInjection,
                weight[mlpHyperPrefix + "hc_norm.weight"], mlpNorm, mlpProjectionStorage);
#ifdef USE_CUDA
            if (Qwen4ReusePrefillWorkspace(inputIds.dims[1]) && !verificationCapture) {
                ReleasePrefillTemporary(attentionInput);
                ReleasePrefillTemporary(attentionOutput);
                ReleasePrefillTemporary(attentionInjection);
            }
#endif

            HyperMixNormalized(mlpNorm, mlpHyperPrefix,
                               mlpMixDest, &f.mlpBlock->injection,
                               mlpProjectionStorage, hiddenStates, mlpPrefillType);
            mlpNorm.FreeSpace();
            mlpProjection.FreeSpace();
        }
        if (f.hcSeqParallel) {
            AssertInFastLLM(ThreadTpAllGatherRows(localMlpInput, f.layerData->mlpInput, inputIds.dims[1]),
                            "Qwen4 HC-SP MLP AllGather failed.");
            localMlpInput.FreeSpace();
        }
        return false;
    }

    void Qwen4ExpModel::EndForwardLayer(ForwardWorkspace &f, int layer) {
        auto &mlpInjection = f.mlpBlock->injection;
        auto &hiddenStates = f.hiddenStates;
        auto &nextHiddenStates = f.nextHiddenStates;
        auto &hasCarriedAttentionNorm = f.hasCarriedAttentionNorm;
        auto &hasCarriedAttentionProjection = f.hasCarriedAttentionProjection;
        auto &mlpOutput = f.mlpBlock->output;
        bool carryMlpBlock = false;
        if (layer + 1 == this->block_cnt) {
            const std::string finalHyperPrefix =
                languagePrefix + "hyper_connection_mixer.";
            const bool intermediateChunkSkip =
                !f.prefill && !f.usedDecodeCudaGraph && !f.logitsReady && !f.batchSampledToken &&
                f.allVerificationTokens == nullptr && !f.generationConfig.output_logits &&
                f.targetMultiHidden == nullptr && !Qwen4TensorDumpDirectory() &&
                (this->isIntermediateChunkedPrefill ||
                 (f.generationConfig.input_token_length > 0 &&
                  (f.qsaPreviousLength + f.inputIds.dims[1]) < f.generationConfig.input_token_length &&
                  int(f.requestState->processedTokens.size()) < f.generationConfig.input_token_length));
            if (intermediateChunkSkip) {
                f.hasFinalHyperNorm = false;
                hasCarriedAttentionNorm = false;
            }
#ifdef USE_CUDA
            else if (!f.prefill && !f.hcSeqParallel && !f.usedDecodeCudaGraph && !f.logitsReady &&
                     !f.batchSampledToken && f.allVerificationTokens == nullptr &&
                     f.targetMultiHidden == nullptr && !Qwen4TensorDumpDirectory() &&
                     hiddenStates && hiddenStates->dataDevice == DataDevice::CUDA && hiddenStates->cudaData &&
                     hiddenStates->dims.size() == 3 && hiddenStates->dims[0] == 1 && hiddenStates->dims[1] > 1 &&
                     mlpOutput.dataDevice == DataDevice::CUDA && mlpOutput.cudaData &&
                     mlpInjection.dataDevice == DataDevice::CUDA && mlpInjection.cudaData &&
                     hiddenStates->dataDeviceIds.size() == 1 &&
                     mlpOutput.dataDeviceIds == hiddenStates->dataDeviceIds &&
                     mlpInjection.dataDeviceIds == hiddenStates->dataDeviceIds) {
                // Only the last prompt position feeds the final mixer and vocabulary head.
                const size_t lastRow = size_t(hiddenStates->dims[1] - 1);
                const size_t hRowBytes = size_t(hiddenStates->dims[2]) * hiddenStates->unitSize;
                const size_t mRowBytes = size_t(mlpOutput.dims.back()) * mlpOutput.unitSize;
                const size_t iRowBytes = size_t(mlpInjection.dims.back()) * mlpInjection.unitSize;
                Data lastHid, lastMlp, lastInj, lastRes;
                lastHid.FakeFrom(*hiddenStates, lastRow * hRowBytes);
                lastHid.Resize({1, 1, hiddenStates->dims[2]});
                lastMlp.FakeFrom(mlpOutput, lastRow * mRowBytes);
                lastMlp.Resize({1, 1, mlpOutput.dims.back()});
                lastInj.FakeFrom(mlpInjection, lastRow * iRowBytes);
                lastInj.Resize({1, 1, mlpInjection.dims.back()});
                HyperCombineRMSNorm(lastHid, lastMlp, lastInj,
                    weight[finalHyperPrefix + "hc_norm.weight"], lastRes, f.finalHyperNorm, nullptr);
                f.hasFinalHyperNorm = true;
                hasCarriedAttentionNorm = false;
            }
#endif
            else {
                f.AdvanceHyperResidual(mlpOutput, mlpInjection,
                    weight[finalHyperPrefix + "hc_norm.weight"], f.finalHyperNorm);
                f.hasFinalHyperNorm = true;
                hasCarriedAttentionNorm = false;
            }
        } else if (layer + 1 != this->pleLayer &&
                   SelectDeviceFromMap(this->deviceMap, layer + 1,
                                       this->block_cnt) ==
                   SelectDeviceFromMap(this->deviceMap, layer + 2,
                                       this->block_cnt)) {
#if defined(USE_CUDA) && !defined(USE_ROCM)
            if (!qwen4MtpDecodeEquivalentTarget &&
                f.verificationCapture == nullptr && (!f.targetMultiHidden || f.hcSeqParallel) &&
                Qwen4TensorDumpDirectory() == nullptr &&
                hiddenStates && hiddenStates->dataDevice == DataDevice::CUDA &&
                hiddenStates->dataType == DataType::FLOAT32 &&
                hiddenStates->dims.size() == 3 && hiddenStates->dims[0] == 1 &&
                (f.hcSeqParallel || hiddenStates->dims[1] >= qwen4::HyperPrefillTileRows * 2
                 || qwen4::CanFuseHyperPrefill(*hiddenStates, this->hcCount))) {
                carryMlpBlock = true;
                hasCarriedAttentionNorm = false;
                hasCarriedAttentionProjection = false;
            } else
#endif
            {
                const std::string nextAttentionHyperPrefix =
                    languagePrefix + "layers." +
                    std::to_string(layer + 1) +
                    ".attn_hyper_connection.";
                Data *carriedProjectionStorage =
                    f.ProjectionStorage(
                        nextAttentionHyperPrefix,
                        f.carriedAttentionProjection);
                f.AdvanceHyperResidual(mlpOutput, mlpInjection,
                    weight[nextAttentionHyperPrefix + "hc_norm.weight"],
                    f.carriedAttentionNorm, carriedProjectionStorage);
                hasCarriedAttentionNorm = true;
                hasCarriedAttentionProjection =
                    carriedProjectionStorage != nullptr;
            }
        } else {
            // PLE changes the residual before the next attention norm.
            // At a device boundary, carry only the residual and compute
            // the norm/projection on the receiving device; carrying both
            // intermediates would transfer the large activation again.
#ifdef USE_CUDA
            // Neither the MLP input nor the old residual is needed by PLE.
            const int rows = f.inputIds.dims[1];
            const bool compact = !f.targetMultiHidden && !f.prefill && Qwen4CompactTpPrefill(rows);
            const bool recycle = !f.verificationCapture && (compact || rows >= 32768) && Qwen4ReusePrefillWorkspace(rows);
            if (compact && recycle) ReleasePrefillTemporary(f.layerData->mlpInput);
#endif
            HyperCombine(*hiddenStates, mlpOutput, mlpInjection,
                         *nextHiddenStates);
            std::swap(hiddenStates, nextHiddenStates);
#ifdef USE_CUDA
            if (recycle &&
                (nextHiddenStates == &f.hiddenBuffers[0] || nextHiddenStates == &f.hiddenBuffers[1]) &&
                !nextHiddenStates->cudaDataBorrowed)
                ReleasePrefillTemporary(*nextHiddenStates);
#endif
            hasCarriedAttentionNorm = false;
            hasCarriedAttentionProjection = false;
        }
        DumpTensorIfRequested("layer_" + std::to_string(layer) +
                              "_output", *hiddenStates);
        if (!carryMlpBlock) f.mlpBlock.reset();
        f.layerData.reset();
    }

    void Qwen4ExpModel::ProjectTargetLogits(Data &hidden, Data &logits, bool verifying) {
        Data &head = weight["lm_head.weight"];
#if defined(USE_CUDA) && !defined(USE_ROCM)
        if (verifying) {
            bool adaptive;
            DraftMinProbability(&adaptive, true);
            if (qwen4::TryVerifyHead(hidden, head, logits, adaptive)) return;
        }
#endif
        Linear(hidden, head, Data(), logits);
    }

    std::vector<int> Qwen4ExpModel::FinishForward(ForwardWorkspace &f) {
        auto &inputIds = f.inputIds;
        auto &pastKeyValues = f.pastKeyValues;
        auto &generationConfig = f.generationConfig;
        auto &lastTokens = f.lastTokens;
        auto &retLogits = f.retLogits;
        auto &targetMultiHidden = f.targetMultiHidden;
        auto &allVerificationTokens = f.allVerificationTokens;
        auto &verificationAccepted = f.verificationAccepted;
        auto &verificationCapture = f.verificationCapture;
        auto &hostInputTokens = f.hostInputTokens;
        auto &prefill = f.prefill;
        auto &requestState = f.requestState;
        auto &hiddenStates = f.hiddenStates;
        auto &finalHyperNorm = f.finalHyperNorm;
        auto &hasFinalHyperNorm = f.hasFinalHyperNorm;
        auto &usedDecodeCudaGraph = f.usedDecodeCudaGraph;
        auto &logits = f.logits;
        auto &qsaPreviousLength = f.qsaPreviousLength;
        // The graph has submitted every expert reader. Retire the mailbox and
        // plan admissions while its final dense/head work is still running,
        // before sampling synchronizes the host. The backend keeps eviction
        // and uploads ordered after all submitted readers on this stream.
        const bool asynchronousVerification = allVerificationTokens && verificationAccepted &&
            !generationConfig.IsSimpleGreedy() && logits.dataDevice == CUDA &&
            requestState->mtpState != nullptr;
        auto finishExperts = [&] {
            if (usedDecodeCudaGraph && f.hybridStep && UseFullHybridGraph())
                f.hybridStep->decodeStep.Finish();
            if (f.samplingSubmitted) f.samplingSubmitted();
        };
        if (allVerificationTokens && verificationCapture && generationConfig.IsSimpleGreedy())
            PrepareTargetCommitPlan(pastKeyValues, *verificationCapture);
        if (!asynchronousVerification) finishExperts();
        if (prefill) {
            if (hiddenStates != prefill->hidden) prefill->hidden->CopyFrom(*hiddenStates);
            // Intermediate chunks still feed the draft's shifted prompt KV.
            if (targetMultiHidden && !prefill->sampleOutput)
                targetMultiHidden->CopyFrom(*hiddenStates);
            if (!prefill->sampleOutput) return {};
        }

        // Only rank zero owns retLogits. Use the shared request flag so all
        // vocabulary shards agree on whether to skip an intermediate chunk's logits.
        if (!prefill && !usedDecodeCudaGraph && !f.logitsReady && !f.batchSampledToken &&
            allVerificationTokens == nullptr && !generationConfig.output_logits && targetMultiHidden == nullptr &&
            (this->isIntermediateChunkedPrefill ||
             (generationConfig.input_token_length > 0 &&
              (qsaPreviousLength + inputIds.dims[1]) < generationConfig.input_token_length &&
              int(requestState->processedTokens.size()) < generationConfig.input_token_length))) {
            finalHyperNorm.FreeSpace();
            return {0};
        }
        if (!usedDecodeCudaGraph && !f.logitsReady) {
            Data lastHidden;
            AssertInFastLLM(hasFinalHyperNorm,
                            "Qwen4-Exp final hyper norm was not produced.");
            if (f.hcSeqParallel) {
                // Native MTP needs every final residual row to seed its shifted
                // prompt KV. Intermediate HC layers can stay sequence-sharded.
                if (targetMultiHidden) {
                    AssertInFastLLM(ThreadTpAllGatherRows(*hiddenStates, *targetMultiHidden, inputIds.dims[1]),
                                    "Qwen4 HC-SP MTP hidden AllGather failed.");
                }
                const int ownerRank = (int)threadTpOwner->devices.size() - 1;
                if (threadTpRank == ownerRank) {
                    Data finalHidden;
                    HyperMixNormalized(
                        finalHyperNorm, languagePrefix + "hyper_connection_mixer.",
                        finalHidden, nullptr);
                    finalHyperNorm.FreeSpace();
                    Split(finalHidden, 1, finalHidden.dims[1] - 1,
                          finalHidden.dims[1], lastHidden);
                    if (lastHidden.dataType != DataType::FLOAT32) {
                        ToDataType(lastHidden, DataType::FLOAT32);
                    }
                } else {
                    finalHyperNorm.FreeSpace();
                    lastHidden.dataType = DataType::FLOAT32;
                    lastHidden.UpdateUnitSize();
                    lastHidden.dataDevice = DataDevice::CUDA;
                    lastHidden.dataDeviceIds = {threadTpOwner->devices[threadTpRank]};
                    lastHidden.Resize({1, 1, this->embed_dim});
                    lastHidden.Allocate(false);
                }
                ThreadTpBroadcastFromRank(lastHidden, ownerRank);
            } else if (!allVerificationTokens && !targetMultiHidden && !Qwen4TensorDumpDirectory() &&
                       finalHyperNorm.dataDevice == DataDevice::CUDA && finalHyperNorm.dims.size() == 3 &&
                       finalHyperNorm.dims[0] == 1 && finalHyperNorm.dims[1] > 1) {
                // The final mixer is row-local. Only the last prompt position feeds the vocabulary head.
                Data lastNorm;
                const int end = finalHyperNorm.dims[1];
                Split(finalHyperNorm, 1, end - 1, end, lastNorm);
                HyperMixNormalized(lastNorm, languagePrefix + "hyper_connection_mixer.", lastHidden, nullptr);
                finalHyperNorm.FreeSpace();
            } else {
                if (targetMultiHidden != nullptr) {
                    targetMultiHidden->CopyFrom(*hiddenStates);
                }
                // The vocabulary projection must own its input through the GEMV.
                // Only a multi-row prompt needs a separate buffer to select its last row.
                const bool selectLastRow = !allVerificationTokens && finalHyperNorm.dims[1] > 1;
                Data allRows;
                Data &finalHidden = selectLastRow ? allRows : lastHidden;
                HyperMixNormalized(
                    finalHyperNorm, languagePrefix + "hyper_connection_mixer.",
                    finalHidden, nullptr);
                finalHyperNorm.FreeSpace();
                DumpTensorIfRequested("final_hidden", finalHidden);
                if (selectLastRow) {
                    Split(finalHidden, 1, finalHidden.dims[1] - 1,
                          finalHidden.dims[1], lastHidden);
                }
            }

            ProjectTargetLogits(lastHidden, logits, allVerificationTokens != nullptr);
            ToDataType(logits, DataType::FLOAT32);
        }
        if (f.batchSampledToken) return {*f.batchSampledToken};
        if (f.verificationPrecomputed) {
            AssertInFastLLM(allVerificationTokens && !allVerificationTokens->empty(),
                            "Qwen4 batch verification produced no tokens.");
            return {allVerificationTokens->front()};
        }
#ifdef USE_CUDA
        // Greedy TP selects a local maximum on every rank. Mask each shard
        // before that reduction so all ranks still get the same accepted prefix.
        if (generationConfig.thinking && threadTpOwner && threadTpOwner->vocabSize > 0 &&
            generationConfig.IsSimpleGreedy() && !generationConfig.output_logits && !Qwen4TensorDumpDirectory()) {
            const auto range = qwen4_tp::VocabRange(threadTpOwner->vocabSize,
                                                    threadTpOwner->devices.size(), threadTpRank);
            const int width = range.second - range.first;
            std::vector<int> ids;
            f.AppendThinkingIds(ids, width, range.first);
            if (!ids.empty()) {
                Qwen4CudaDeviceGuard guard(logits.dataDeviceIds);
                f.MaskPrefix(static_cast<float *>(logits.cudaData), width, f.ThinkingRows(), ids);
            }
        }
#endif
        int tpToken;
        if (threadTpOwner != nullptr && threadTpOwner->TrySampleLogits(
                threadTpRank, logits, generationConfig,
                qsaPreviousLength + inputIds.dims[1], tpToken,
                allVerificationTokens)) {
            if (asynchronousVerification) finishExperts();
            return {tpToken};
        }
        if (!allVerificationTokens) {
            ResetLogitsOfEOS(1, &logits, pastKeyValues, generationConfig);
        } else if (generationConfig.thinking || generationConfig.output_token_least > 0) {
#ifdef USE_CUDA
            Qwen4CudaDeviceGuard guard(logits.dataDeviceIds);
            f.MaskVerificationLogits(static_cast<float *>(logits.cudaData), logits.dims.back());
#else
            ResetLogitsOfEOS(1, &logits, pastKeyValues, generationConfig);
#endif
        }
        DumpTensorIfRequested("logits", logits);

        if (generationConfig.output_logits && retLogits != nullptr &&
            !retLogits->empty() && (*retLogits)[0] != nullptr) {
            logits.ToDevice(DataDevice::CPU);
            (*retLogits)[0]->resize(logits.Count(0));
            std::memcpy((*retLogits)[0]->data(), logits.cpuData,
                        (size_t)logits.Count(0) * sizeof(float));
        }

        int token;
        if (allVerificationTokens != nullptr) {
            const int rows = inputIds.dims[1];
            AssertInFastLLM(
                rows > 1 && hostInputTokens != nullptr &&
                (int)hostInputTokens->size() == rows,
                "Qwen4-Exp MTP target verification input is incomplete.");
            if (!generationConfig.IsSimpleGreedy()) {
                AssertInFastLLM(
                    verificationAccepted != nullptr,
                    "Qwen4-Exp MTP rejection sampling has no acceptance output.");
#ifdef USE_CUDA
                AssertInFastLLM(
                    logits.dataDevice == DataDevice::CUDA &&
                    logits.dataType == DataType::FLOAT32 &&
                    logits.cudaData != nullptr && !logits.multiDeviceData &&
                    !logits.dims.empty() && logits.dims.back() > 0 &&
                    logits.Count(0) ==
                        (uint64_t)rows * logits.dims.back(),
                    "Qwen4-Exp MTP rejection sampling requires full CUDA logits.");
                const int device = logits.dataDeviceIds.empty()
                    ? FastllmCudaGetDevice() : logits.dataDeviceIds[0];
                AssertInFastLLM(
                    device >= 0,
                    "Qwen4-Exp MTP rejection sampling has no CUDA device.");
                Qwen4CudaDeviceGuard samplingDeviceGuard({device});
                AssertInFastLLM(requestState->mtpState != nullptr,
                    "Qwen4-Exp MTP verification has no proposal state.");
                MtpRuntimeState &proposal = *requestState->mtpState;
                if (dflash && proposal.dflashSession) {
                    if (verificationCapture) PrepareTargetCommitPlan(pastKeyValues, *verificationCapture);
                    finishExperts();
                    dflash->Verify(*proposal.dflashSession, logits, *hostInputTokens, generationConfig,
                                   *allVerificationTokens, *verificationAccepted);
                } else {
                    VerifyNativeMtpLogits({&f}, logits, [&] {
                        if (verificationCapture) PrepareTargetCommitPlan(pastKeyValues, *verificationCapture);
                        finishExperts();
                    });
                }
#else
                AssertInFastLLM(
                    false,
                    "Qwen4-Exp MTP rejection sampling requires CUDA.");
#endif
            } else {
                if (verificationAccepted != nullptr) {
                    verificationAccepted->clear();
                }
                bool sampledOnCuda = false;
#ifdef USE_CUDA
                if (verificationCapture != nullptr && rows <= 8 &&
                    logits.dataDevice == DataDevice::CUDA &&
                    logits.dataType == DataType::FLOAT32 &&
                    logits.cudaData != nullptr && !logits.multiDeviceData &&
                    !logits.dims.empty() &&
                    logits.Count(0) ==
                        (uint64_t)rows * logits.dims.back()) {
                    const int device = logits.dataDeviceIds.empty()
                        ? FastllmCudaGetDevice() : logits.dataDeviceIds[0];
                    Data &tokenIds = verificationCapture->greedyTokenIds;
                    Data &tokenValues = verificationCapture->greedyTokenValues;
                    if (device >= 0 &&
                        Qwen4PrepareDecodeGraphWorkspace(
                            tokenIds, DataType::INT32, {rows}, device) &&
                        Qwen4PrepareDecodeGraphWorkspace(
                            tokenValues, DataType::FLOAT32, {rows}, device) &&
                        FastllmCudaGreedySamplingWithFloatOutput(
                            reinterpret_cast<float *>(logits.cudaData),
                            reinterpret_cast<int *>(tokenIds.cudaData),
                            reinterpret_cast<float *>(tokenValues.cudaData),
                            rows, logits.dims.back())) {
                        allVerificationTokens->resize(rows);
                        FastllmCudaCopyFromDeviceToHost(
                            allVerificationTokens->data(), tokenIds.cudaData,
                            (size_t)rows * sizeof(int));
                        sampledOnCuda = true;
                    }
                }
#endif
                if (!sampledOnCuda) {
                    Data top;
                    TopK(logits, top, 1);
                    top.ToDevice(DataDevice::CPU);
                    const float *topValues =
                        reinterpret_cast<const float *>(top.cpuData);
                    allVerificationTokens->resize(rows);
                    for (int row = 0; row < rows; row++) {
                        (*allVerificationTokens)[row] =
                            (int)(topValues[(size_t)row * 2] + 1e-3f);
                    }
                }
            }
            token = allVerificationTokens->back();
        } else if (generationConfig.IsSimpleGreedy()) {
            Data top;
            TopK(logits, top, 1);
            top.ToDevice(DataDevice::CPU);
            token = (int)(reinterpret_cast<float *>(top.cpuData)[0] + 1e-3f);
        } else {
            const LastTokensUnit &unit = lastTokens.units.empty()
                ? LastTokensUnit() : lastTokens.units[0];
            token = LLMSampling(logits, 0, generationConfig, unit);
        }
        return {token};
    }

#ifdef USE_CUDA
    bool Qwen4ExpModel::MtpRuntimeState::MatchesSampledPrefix(
            const std::vector<int> &inputTokens, int drafts, int vocab) const {
        // The dense-attention boundary can shorten the active chain after sampling.
        // Row i of each saved buffer still belongs to proposal i in the prefix.
        return sampleProposal && drafts > 0 && proposalCount >= drafts &&
            proposalLogits.dims.size() == 2 && proposalLogits.dims[0] >= proposalCount &&
            proposalLogits.dims[1] == vocab &&
            proposalLogsumexp.dims.size() == 1 && proposalLogsumexp.dims[0] >= proposalCount &&
            sampledTokenIds.dims.size() == 1 && sampledTokenIds.dims[0] >= proposalCount &&
            int(proposals.size()) == drafts && int(inputTokens.size()) == drafts + 1 &&
            std::equal(proposals.begin(), proposals.end(), inputTokens.begin() + 1);
    }

    void Qwen4ExpModel::VerifyNativeMtpLogits(const std::vector<ForwardWorkspace*> &lanes, Data &logits,
                                              const std::function<void()> &submitted) {
        const int batch = int(lanes.size()), rows = lanes.front()->inputIds.dims[1], drafts = rows - 1;
        const int vocab = logits.dims.back(), device = FastllmCudaGetDevice();
        AssertInFastLLM(drafts > 0 && logits.Count(0) == size_t(batch) * rows * vocab,
                        "Qwen4 native MTP target rows are out of sync.");
        std::vector<FastllmMtpProposalView> views;
        std::vector<float> temperatures, topPs;
        std::vector<int> topKs;
        for (auto *f : lanes) {
            auto &q = *f->requestState->mtpState;
            AssertInFastLLM(f->hostInputTokens && q.MatchesSampledPrefix(*f->hostInputTokens, drafts, vocab),
                "Qwen4 native MTP verification requires the distribution and IDs of the actual draft.");
            for (Data *data : {&q.proposalLogits, &q.proposalLogsumexp, &q.sampledTokenIds})
                data->ToDevice(CUDA, std::vector<int>{device});
            views.push_back(f->ProposalView());
            temperatures.insert(temperatures.end(), rows, std::max(f->generationConfig.temperature, 1.0e-6f));
            topKs.insert(topKs.end(), rows, f->generationConfig.top_k);
            topPs.insert(topPs.end(), rows, f->generationConfig.top_p);
        }
        auto &first = *lanes.front();
        auto &slot = first.mtpVerifierSlot ? *first.mtpVerifierSlot : first.requestState->mtpState->verificationSampler;
        auto verifier = std::move(slot);
        if (!verifier) verifier.reset(FastllmCudaMtpCreateVerifier(), FastllmCudaMtpDestroyVerifier);
        AssertInFastLLM(FastllmCudaMtpVerifierEnqueue(verifier.get(), static_cast<float*>(logits.cudaData),
            views.data(), temperatures.data(), topKs.data(), topPs.data(), batch, drafts, vocab, GetFastllmEnv().cudaGraph),
            "Qwen4 native MTP sampling submission failed.");
        if (submitted) submitted();
        std::vector<int> ids(size_t(batch) * rows), accepted(batch);
        AssertInFastLLM(FastllmCudaMtpVerifierResolve(verifier.get(), ids.data(), accepted.data()),
                        "Qwen4 native MTP rejection sampling failed.");
        slot = std::move(verifier);
        for (int i = 0; i < batch; ++i) {
            AssertInFastLLM(accepted[i] >= 0 && accepted[i] <= drafts, "Invalid MTP acceptance length.");
            auto &f = *lanes[i];
            f.allVerificationTokens->assign(ids.begin() + i * rows, ids.begin() + (i + 1) * rows);
            f.verificationAccepted->assign(drafts, 0);
            std::fill_n(f.verificationAccepted->begin(), accepted[i], 1);
        }
    }
#endif

#include "qwen4_exp_batch.inc"
#include "qwen4_exp_dp.inc"

    std::vector<int> Qwen4ExpModel::ForwardTarget(
            int batch,
            const Data &inputIds,
            const Data &attentionMask,
            const Data &positionIds,
            std::vector<std::pair<Data, Data>> &pastKeyValues,
            const GenerationConfig &generationConfig,
            const LastTokensManager &lastTokens,
            std::vector<std::vector<float> *> *retLogits,
            Data *targetMultiHidden,
            std::vector<int> *allVerificationTokens,
            std::vector<unsigned char> *verificationAccepted,
            TargetVerificationCapture *verificationCapture,
            bool recordPrefixSnapshot,
            bool allowDecodeCudaGraph,
            bool decodeEquivalentGdn,
            const std::vector<int> *hostInputTokens,
            bool materializeCausalMaskOnGraphFallback,
            const Data *precomputedEmbedding, PrefillStageContext *prefill) {
        PrepareWeights();
        if (executionMode == ExecutionMode::Gpu) return ForwardGpu(batch, inputIds, attentionMask, positionIds, pastKeyValues, generationConfig, lastTokens, retLogits, targetMultiHidden, allVerificationTokens, verificationAccepted, verificationCapture, recordPrefixSnapshot, allowDecodeCudaGraph, decodeEquivalentGdn, hostInputTokens, materializeCausalMaskOnGraphFallback, precomputedEmbedding, prefill);
        return ForwardHybrid(batch, inputIds, attentionMask, positionIds, pastKeyValues, generationConfig, lastTokens, retLogits, targetMultiHidden, allVerificationTokens, verificationAccepted, verificationCapture, recordPrefixSnapshot, allowDecodeCudaGraph, decodeEquivalentGdn, hostInputTokens, materializeCausalMaskOnGraphFallback, precomputedEmbedding, prefill);
    }

    void Qwen4ExpModel::OnResponseContextCreated(ResponseContext *context) {
        if (context == nullptr) {
            return;
        }
        if (SupportsPrefillBatching() && !context->pastKeyValues.empty()) {
            std::lock_guard<std::mutex> guard(stateMutex);
            requestStates[&context->pastKeyValues.front().first].cacheOwner = &context->pastKeyValues;
            return;
        }
        // Admission can defer the first prefix lookup until after this request state
        // is created. The first (cold) forward still needs the media identity to publish.
        if (!context->multimodalInput.empty()) {
            if (context->prefixImages.empty()) context->SetMediaPrefixKeys(imageTokenId, videoTokenId);
            // Stop-token masking compares physical KV length against the expanded
            // prompt, including visual placeholders, on every verification row.
            context->generationConfig.input_token_length = context->inputTokens;
        }
        context->generationConfig.causalServingCache = true;
        if (!context->pastKeyValues.empty()) {
            std::lock_guard<std::mutex> guard(this->stateMutex);
            this->decodeCudaGraphStates.erase(
                &context->pastKeyValues[0].first);
        }
        std::shared_ptr<PrefixSnapshot> snapshot;
        if (context->cacheLen > 0) {
            std::lock_guard<std::mutex> guard(this->prefixCacheMutex);
            for (auto it = this->pendingPrefixRestores.begin();
                 it != this->pendingPrefixRestores.end(); ++it) {
                if (it->cachedLen == context->cacheLen &&
                    it->tokens == context->allTokens && it->images == context->prefixImages) {
                    snapshot = it->snapshot;
                    this->pendingPrefixRestores.erase(it);
                    break;
                }
            }
        }

        bool restored = false;
        if (snapshot != nullptr) {
            // Cache materialization allocates and copies CUDA tensors.  Use
            // the same exclusion as the generic history-cache restore so a
            // newly launched request cannot interleave those copies with an
            // already running Forward call.
            std::lock_guard<std::mutex> guard(this->forwardLocker);
            restored = RestorePrefixSnapshot(context, snapshot);
        }
        if (restored) {
            {
                std::lock_guard<std::mutex> guard(stateMutex);
                auto &state = requestStates[&context->pastKeyValues.front().first];
                state.cacheOwner = &context->pastKeyValues;
                if (kvMemConfig.enabled) state.kvMemTokens = KVReservationTokens(*context, kvMemConfig.maxTokens);
                state.prefixSessionKey = context->requestMetadata.sessionKey;
                state.prefixImages = context->prefixImages;
                if (threadTpState && !state.prefixImages.empty()) {
                    state.processedTokens = snapshot->tokens;
                    state.hasMultimodalInput = true;
                }
            }
            // The suffix starts at the restored position. Admission reserves
            // its writable GDN state separately on the first forward.
            context->preTokens = context->cacheLen;
            context->intParams["add_special_tokens"] = 0;
            if (context->currentTokens.size() == 1) {
                context->intParams["promptLen"] = context->cacheLen;
                context->intParams["index"] = 0;
            } else {
                context->intParams["promptLen"] =
                    context->cacheLen + context->currentTokens.size();
                context->intParams["index"] = -1;
            }
            return;
        }

        if (context->cacheLen > 0) {
            for (int layer = 0;
                 layer < (int)context->pastKeyValues.size(); layer++) {
                const bool linear = layer < this->block_cnt &&
                    this->IsLinearAttentionLayer(layer);
                Qwen4ResetCacheTensor(
                    context->pastKeyValues[layer].first, linear);
                Qwen4ResetCacheTensor(
                    context->pastKeyValues[layer].second, linear);
            }
            context->cacheLen = 0;
            context->currentTokens = context->allTokens;
            context->preTokens = 0;
            context->intParams.clear();
        }

        const int layerCount = std::min(
            this->block_cnt, (int)context->pastKeyValues.size());
        for (int layer = 0; layer < layerCount; layer++) {
            if (!this->IsLinearAttentionLayer(layer)) {
                continue;
            }
            context->pastKeyValues[layer].first.isLinearAttention = true;
            context->pastKeyValues[layer].second.isLinearAttention = true;
        }
        {
            std::lock_guard<std::mutex> guard(this->stateMutex);
            if (!context->pastKeyValues.empty()) {
                auto &state = this->requestStates[&context->pastKeyValues[0].first];
                state = RequestState();
                if (kvMemConfig.enabled)
                    state.kvMemTokens = KVReservationTokens(*context, kvMemConfig.maxTokens);
                state.cacheOwner = &context->pastKeyValues;
                state.prefixSessionKey = context->requestMetadata.sessionKey;
                state.hasMultimodalInput = !context->multimodalInput.empty();
                state.prefixImages = context->prefixImages;
#ifdef USE_CUDA
                // Bounded text serving slots retain fixed KV and graph storage.
                // TP owns equivalent slots in its rank workers. Prefix restores
                // and short-context attention retain their established path.
                state.reusableGraphRequest = GetFastllmEnv().cudaGraph && !autoWarmupRunning.load() &&
                    !threadTpState && threadTpRank < 0 &&
                    servingCache && !(kvMemConfig.enabled && maxBatch > 1) &&
                    Qwen4CudaOnlyDeviceMap(deviceMap) && !GetKVCacheInCPU() &&
                    !saveHistoryChat && !PrefixCacheEnabled() &&
                    !state.hasMultimodalInput && context->cacheLen == 0 &&
                    (int)context->allTokens.size() >= indexerBudget;
#endif
            }
        }
    }

    Qwen4ExpModel::ServingCache *Qwen4ExpModel::RequestAdmissionCache() const {
        if (threadTpState && !threadTpState->ranks.empty())
            return threadTpState->ranks.front()->servingCache.get();
        return servingCache.get();
    }

    bool Qwen4ExpModel::ManagesPagedKVAdmission() const {
        return !kvMemConfig.enabled && GetPagedKVCacheManager(kvCacheId, true) != nullptr;
    }

    bool Qwen4ExpModel::SupportsKVReplay() const {
        return maxBatch > 1 && executionMode == ExecutionMode::Gpu && ManagesPagedKVAdmission();
    }

    bool Qwen4ExpModel::CanReplayKV(const ResponseContext &context) const {
        if (context.multimodalInput.empty()) return basellm::CanReplayKV(context);
        // The request retains native frames or prepared embeddings until removal.
        // Prepared media must also retain the position delta for text continuation.
        auto has = [&](const char *name) {
            const auto it = context.multimodalInput.find(name);
            return it != context.multimodalInput.end() && !it->second.empty() && it->second.front();
        };
        return !context.pdPending && (has("image_frames") || has("video_frames") ||
            ((has("image_embeds") || has("video_embeds")) && has("mm_token_type_ids") &&
             has("mrope_position_ids") && has("mrope_position_delta")));
    }

    bool Qwen4ExpModel::HasKVForNextStep() const {
        std::lock_guard<std::mutex> guard(stateMutex);
        auto *cache = RequestAdmissionCache();
        return !cache || HasServingCapacity(*cache, nullptr, 1);
    }

    bool Qwen4ExpModel::HasServingCapacity(const ServingCache &cache, const ResponseContext *candidate, int horizon) const {
        if (kvMemConfig.enabled && maxBatch == 1) return true;
        const auto *pool = kvMemConfig.enabled ? nullptr : GetPagedKVCacheManager(kvCacheId, true);
        if (!kvMemConfig.enabled && !pool) return true;
        const int limit = pool ? std::min(tokensLimit, max_positions) : kvMemConfig.maxTokens;
        // Paged KV reserves physical pages including lookahead. KVMem reserves
        // logical tokens; its host budget already includes per-slot lookahead.
        int64_t reservedTokens = 0, reservedPages = 0;
        auto reserve = [&](const ResponseContext &owner) {
            const int64_t tokens = KVReservationTokens(owner, limit, horizon);
            reservedTokens += tokens;
            if (pool) reservedPages += (tokens + cache.verifyLookahead + pool->pageLen - 1) / pool->pageLen;
        };
        if (candidate) reserve(*candidate);
        for (const auto *owner : cache.requestOwners) if (owner) reserve(*owner);
        return reservedTokens <= tokensLimit && (!pool || reservedPages <= pool->maxPages);
    }

    bool Qwen4ExpModel::CanAdmitResponseContext(const ResponseContext *context) const {
        std::lock_guard<std::mutex> guard(stateMutex);
        auto *cache = RequestAdmissionCache();
        if (!cache || cache->requestOwners.empty()) return true;
        const auto &owners = cache->requestOwners;
        return std::find(owners.begin(), owners.end(), context) != owners.end() ||
            (std::find(owners.begin(), owners.end(), nullptr) != owners.end() &&
             HasServingCapacity(*cache, context, GetKVAdmissionWindow()));
    }

    bool Qwen4ExpModel::TryAdmitResponseContext(ResponseContext *context) {
        std::lock_guard<std::mutex> guard(stateMutex);
        auto *cache = RequestAdmissionCache();
        if (!cache || cache->requestOwners.empty()) return true;
        auto &owners = cache->requestOwners;
        if (std::find(owners.begin(), owners.end(), context) != owners.end()) return true;
        auto slot = std::find(owners.begin(), owners.end(), nullptr);
        if (slot == owners.end() || !HasServingCapacity(*cache, context, GetKVAdmissionWindow())) return false;
        if (!cache->kvPrefixOwners.empty()) {
            if (!context || context->pastKeyValues.empty()) return false;
            if (threadTpState) {
                if (!CanAdmitThreadTpPrefixLane(&context->pastKeyValues.front().first)) return false;
            } else if (!ClaimKvMemPrefixLane(&context->pastKeyValues.front().first, nullptr)) {
                return false;
            }
        }
        *slot = context;
        return true;
    }

    void Qwen4ExpModel::OnResponseContextFinished(ResponseContext *context) {
        if (!context || !context->isEnding) return;
        if (kvMemConfig.enabled ? (maxBatch <= 1 && !PrefixCacheEnabled()) : !SupportsKVReplay()) return;
        {
            std::lock_guard<std::mutex> guard(stateMutex);
            auto *cache = RequestAdmissionCache();
            if (!cache || std::find(cache->requestOwners.begin(), cache->requestOwners.end(),
                                    context) == cache->requestOwners.end()) return;
        }
        // The output queue may outlive its request. Release graphs, pinned KV
        // and recurrent pages before the scheduler admits the next owner.
        OnResponseContextRemoved(context);
        if (!kvMemConfig.enabled) basellm::ReleaseKVForReplay(context);
        context->pastKeyValues.clear();
        // The scheduler still visits each layer descriptor after this callback.
        context->pastKeyValues.resize(block_cnt);
    }

    void Qwen4ExpModel::ReleaseKVForReplay(ResponseContext *context) {
        OnResponseContextRemoved(context);
        basellm::ReleaseKVForReplay(context);
        for (int layer = 0; layer < block_cnt; ++layer) {
            auto &kv = context->pastKeyValues[layer];
            Qwen4ResetCacheTensor(kv.first, IsLinearAttentionLayer(layer));
            Qwen4ResetCacheTensor(kv.second, IsLinearAttentionLayer(layer));
        }
        context->cacheLen = 0;
        OnResponseContextCreated(context);
    }

    void Qwen4ExpModel::OnResponseContextRemoved(ResponseContext *context) {
        if (context == nullptr) {
            return;
        }
        const bool completed = !context->replayingKV && !context->isAbort && context->error == ResponseContextErrorNone;
        if (!context->pastKeyValues.empty())
            RemoveDecodeServingRequest(&context->pastKeyValues.front().first, completed);
        std::lock_guard<std::mutex> guard(this->stateMutex);
        if (!context->pastKeyValues.empty()) {
            RemoveThreadTpRequest(&context->pastKeyValues[0].first, completed, context->error != ResponseContextErrorNone);
            this->decodeCudaGraphStates.erase(
                &context->pastKeyValues[0].first);
#ifdef USE_CUDA
            if (completed)
                RecycleQsaHostMirrors(&context->pastKeyValues[0].first);
#endif
            this->requestStates.erase(&context->pastKeyValues[0].first);
            if (requestStates.empty()) peakVerifyBatch.store(0, std::memory_order_relaxed);
        }
        if (auto *cache = RequestAdmissionCache()) {
            if (!context->pastKeyValues.empty() && !cache->kvPrefixOwners.empty()) {
                // Graphs and rank-local state have been retired above. Drop
                // scheduler views before parking on both finish and disconnect.
                // Only runtime errors invalidate an already published prefix.
                if (!threadTpState)
                    ReleaseKvMemPrefixLane(&context->pastKeyValues.front().first,
                                           context->error != ResponseContextErrorNone);
                bool hadBacking = false;
                for (auto &kv : context->pastKeyValues) {
                    for (Data *view : {&kv.first, &kv.second}) {
                        if (!view->kvMemCache) continue;
                        Qwen4ResetCacheTensor(*view, false);
                        hadBacking = true;
                    }
                }
                if (hadBacking) {
                    if (threadTpState) {
                        for (auto &rank : threadTpState->ranks) rank->ParkIdlePrefixBackings();
                    } else {
                        ParkIdlePrefixBackings();
                    }
                }
            }
            auto &owners = cache->requestOwners;
            auto slot = std::find(owners.begin(), owners.end(), context);
            if (slot != owners.end()) *slot = nullptr;
        }
    }

    void Qwen4ExpModel::PreCaptureServingGraphs() {
#if defined(USE_CUDA) && !defined(USE_ROCM)
        if (threadTpRank >= 0) return;
        const bool stagedDecode = BatchGraph::StagedDecode(*this);
        if (!GetFastllmEnv().cudaGraph ||
            GetKVCacheInCPU() || kvMemConfig.enabled || (dataType != DataType::FLOAT16 && dataType != DataType::BFLOAT16) ||
            !Qwen4CudaOnlyDeviceMap(deviceMap)) return;

        const bool isTp = threadTpState != nullptr;
        const bool residentTp = isTp && threadTpState->hybrid.hostMoe;
        if (residentTp) {
            // Ordinary warmup runs before the KV loan. Only pre-capture
            // after every rank has a complete cache and the same MTP mode.
            if (maxBatch != 1 || threadTpState->hasDFlash || threadTpState->ranks.empty() ||
                !Qwen4MtpDraftsPerStep() || dataType != FLOAT16) return;
            for (auto &rank : threadTpState->ranks) {
                if (!rank->CanUseResidentExperts()) return;
                Qwen4CudaDeviceGuard guard({threadTpState->devices[rank->threadTpRank]});
                if (!FastllmCudaResidentExpertsReady(rank->weights, block_cnt)) return;
            }
        } else if (executionMode != ExecutionMode::Gpu && !stagedDecode) return;
        if (isTp ? (threadTpState->ranks.empty() || !threadTpState->ranks.front()->servingCache)
                 : !servingCache) return;
        const bool hasDraft = isTp ? threadTpState->hasDFlash : bool(dflash);
        const int nativeDrafts = hasDraft ? 0 : Qwen4MtpDraftsPerStep();
        const auto *nativeOwner = isTp ? threadTpState->ranks.front().get() : this;
        if (nativeDrafts && !residentTp && !nativeOwner->UsesNativeMtpServingGraphs()) return;

        constexpr int maxPrecap = 16;
        // Single-row Exchange already owns its expert slots. Leave headroom
        // for runtime scratch without applying the large GPU batch threshold.
        const size_t minFreeBytes = (stagedDecode ? 1ULL : 4ULL) << 30;
        const int limit = std::min(std::max(1, maxBatch), qwen4::BatchQsaPackCapacity());
        int maxBs = stagedDecode ? 1 : std::min(limit, maxPrecap);
        const int drafts = hasDraft ? (isTp ? threadTpState->dflashLookahead : dflash->Lookahead()) : nativeDrafts;
        const int verifyRows = drafts + 1;
        if (maxBs < 1 || verifyRows > (nativeDrafts ? 9 : 8)) return;
        const auto &cache = nativeOwner->servingCache;
        const int stride = hasDraft ? cache->graphBatchStride : 0;
        if (stride) maxBs = limit;
        std::vector<int> warmBatches;
        for (int bs = 1; bs <= maxBs; ++bs) {
            if (ServingCache::GraphBatchPrefix(bs, maxBs, stride) == bs) warmBatches.push_back(bs);
        }
        if (hasDraft) {
            const int device = isTp ? threadTpState->devices.front() : servingCache->layers.front().first->dataDeviceIds.front();
            Qwen4CudaDeviceGuard guard({device});
            (isTp ? threadTpState->ranks.front()->dflash : dflash)->ReserveDFlashProposalSlots(device, maxBs);
        }

        // Drop any stale pre-ReserveServingCache dense-KV graph before capturing paged-KV graphs.
        if (isTp) {
            for (auto &rk : threadTpState->ranks) rk->ClearServingBatchGraphs();
        } else {
            ClearServingBatchGraphs();
        }

        const auto t0 = std::chrono::steady_clock::now();
        struct ClearWarmupScope {
            std::atomic<bool> &flag;
            bool prev;
            explicit ClearWarmupScope(std::atomic<bool> &f) : flag(f), prev(f.exchange(false)) {}
            ~ClearWarmupScope() { flag.store(prev); }
        } clearWarmup(autoWarmupRunning);

        std::vector<std::vector<std::pair<Data, Data>>> caches(maxBs);
        auto setPreCapturing = [&](int rows, bool indexed = false) {
            auto setMode = [&](ServingCache &target) {
                target.preCapturingRows = rows;
                target.preCapturingIndexedQsa = indexed;
            };
            if (isTp) {
                for (auto &rank : threadTpState->ranks) setMode(*rank->servingCache);
            } else setMode(*servingCache);
        };
        auto cleanupAll = [&]() {
            setPreCapturing(0);
            if (threadTpState) {
                threadTpState->RunRanks([](int) { ForceDeviceSync(); });
            } else {
                ForceDeviceSync();
            }
            for (auto &c : caches) ClearWarmupCache(c);
        };
        struct CleanupGuard {
            std::function<void()> fn;
            ~CleanupGuard() { if (fn) fn(); }
        } guard{cleanupAll};
        setPreCapturing(verifyRows);

        const int promptLen = 16;
        const int vocab = std::max(16, Qwen4DictInt(weight.dicts, "vocab_size", 1024));
        GenerationConfig cfg;
        cfg.input_token_length = promptLen;
        cfg.causalServingCache = true;
        cfg.output_token_limit = 2048;
        cfg.do_sample = true;
        cfg.top_k = 20;
        cfg.top_p = 0.95f;
        cfg.temperature = 0.7f;

        std::vector<int> tokens(maxBs, 1);
        std::vector<int> positions(maxBs, promptLen);
        Data emptyMask;
        std::vector<float> prefillPos(promptLen);
        for (int t = 0; t < promptLen; ++t) prefillPos[t] = float(t);
        Data prefillPosData(DataType::FLOAT32, {1, promptLen}, prefillPos);

        try {
            for (int i = 0; i < maxBs; ++i) {
                caches[i].reserve(this->block_cnt);
                for (int layer = 0; layer < this->block_cnt; ++layer) {
                    const DataType cacheType = this->IsLinearAttentionLayer(layer)
                        ? DataType::FLOAT32 : this->dataType;
                    caches[i].emplace_back(Data(cacheType), Data(cacheType));
                }
                std::vector<float> ids(promptLen);
                uint32_t seed = uint32_t(i + 1) * 2654435761u;
                for (int t = 0; t < promptLen; ++t) {
                    seed = seed * 1664525u + 1013904223u;
                    ids[t] = float(1 + (seed % uint32_t(std::min(vocab - 1, 10000))));
                }
                Data inputIds(DataType::FLOAT32, {1, promptLen}, ids);
                tokens[i] = Forward(inputIds, emptyMask, prefillPosData, caches[i], cfg);
                positions[i] = promptLen;
            }

            auto drainPending = [&](int i) {
                for (int guardStep = 0; guardStep < 32 && HasPendingOutputTokens(&caches[i].front().first); ++guardStep) {
                    Data oneId(DataType::FLOAT32, {1, 1}, {float(tokens[i])});
                    Data onePos(DataType::FLOAT32, {1, 1}, {float(positions[i])});
                    std::vector<Data*> masks{&emptyMask};
                    std::vector<Data*> posPtrs{&onePos};
                    std::vector<int> seqLens{1};
                    std::vector<std::vector<std::pair<Data, Data>>*> cachePtrs{&caches[i]};
                    std::vector<GenerationConfig> cfgs{cfg};
                    auto out = ForwardRequests(oneId, masks, posPtrs, seqLens, cachePtrs, cfgs,
                                               LastTokensManager(1, 0), nullptr);
                    tokens[i] = out[0];
                    positions[i]++;
                }
            };

            auto allRanksCaptured = [&](int bs) {
                const int rows = cache->preCapturingRows;
                if (isTp) {
                    return std::all_of(threadTpState->ranks.begin(), threadTpState->ranks.end(),
                        [&](const auto &rk) { return rk->HasCapturedIndirectGraph(bs, rows); });
                }
                // Native draft graphs keep the maximum first-step shape and a
                // single-row continuation regardless of the verified prefix.
                return HasCapturedIndirectGraph(bs, rows) &&
                    (!nativeDrafts || (HasCapturedIndirectGraph(bs, verifyRows, true) &&
                        (nativeDrafts == 1 || HasCapturedIndirectGraph(bs, 1, true))));
            };
            auto hasFreeHeadroom = [&]() {
                const auto freeSizes = FastllmCudaGetFreeSizes();
                if (isTp) {
                    for (int dev : threadTpState->devices) {
                        if (dev >= 0 && dev < int(freeSizes.size()) &&
                            size_t(std::max<long long>(0, freeSizes[dev])) < minFreeBytes) return false;
                    }
                } else {
                    const int dev = FastllmCudaGetDevice();
                    if (dev >= 0 && dev < int(freeSizes.size()) &&
                        size_t(std::max<long long>(0, freeSizes[dev])) < minFreeBytes) return false;
                }
                return true;
            };

            auto captureShape = [&](int bs) {
                int realRounds = 0;
                while (realRounds < 2 || (!allRanksCaptured(bs) && realRounds < 4)) {
                    for (int i = 0; i < bs; ++i) drainPending(i);
                    std::vector<float> ids(bs);
                    std::vector<Data> posData;
                    posData.reserve(bs);
                    std::vector<Data*> masks(bs, &emptyMask);
                    std::vector<Data*> posPtrs(bs);
                    std::vector<int> seqLens(bs, 1);
                    std::vector<std::vector<std::pair<Data, Data>>*> cachePtrs(bs);
                    std::vector<GenerationConfig> cfgs(bs, cfg);
                    for (int i = 0; i < bs; ++i) {
                        ids[i] = float(tokens[i]);
                        posData.emplace_back(DataType::FLOAT32, std::vector<int>{1, 1},
                                             std::vector<float>{float(positions[i])});
                        posPtrs[i] = &posData.back();
                        cachePtrs[i] = &caches[i];
                    }
                    Data inputIds(DataType::FLOAT32, {1, bs}, ids);
                    auto out = ForwardRequests(inputIds, masks, posPtrs, seqLens, cachePtrs, cfgs,
                                               LastTokensManager(bs, 0), nullptr);
                    for (int i = 0; i < bs; ++i) {
                        tokens[i] = out[i];
                        positions[i]++;
                    }
                    ++realRounds;
                }
                return allRanksCaptured(bs);
            };
            // Smaller serial replays can use scratch pinned at the largest shape.
            if (stride) std::reverse(warmBatches.begin(), warmBatches.end());
            bool adaptive = false;
            if (drafts > 1) nativeOwner->DraftMinProbability(&adaptive, true);
            const int minRows = adaptive ? 2 : verifyRows;
            const bool canIndex = std::min(max_positions, tokensLimit) > indexerBudget;
            // Prepare the maximum width first. Both QSA layouts occupy one
            // cache entry, so shorter prefixes must only use the remaining slots.
            const size_t capacity = RequestBatchState::IndirectCapacity(maxBatch);
            size_t entries = 0;
            struct CaptureCounts {
                int captured = 0, indexed = 0, plannedIndexed = 0;
            } full, prefixes;
            for (int rows = verifyRows; rows >= minRows; --rows) {
                setPreCapturing(rows);
                auto &counts = rows == verifyRows ? full : prefixes;
                std::vector<int> indexedBatches;
                for (int bs : warmBatches) {
                    const bool bothLayouts = canIndex && RequestBatchState::ShortQsa(*nativeOwner, bs, rows);
                    if (bothLayouts) ++counts.plannedIndexed;
                    if (++entries > capacity || !hasFreeHeadroom() || !captureShape(bs)) continue;
                    ++counts.captured;
                    if (bothLayouts) indexedBatches.push_back(bs);
                }
                // Use the same real KV pages and positions, changing only the QSA layout.
                setPreCapturing(rows, true);
                for (int bs : indexedBatches) {
                    if (!hasFreeHeadroom()) break;
                    if (captureShape(bs)) ++counts.indexed;
                }
            }
            if (adaptive)
                std::printf("[Fastllm] Qwen4 pre-captured adaptive verify variants: %d/%d.\n",
                            prefixes.captured + prefixes.indexed,
                            (verifyRows - minRows) * int(warmBatches.size()) + prefixes.plannedIndexed);
            const double secs = std::chrono::duration<double>(
                std::chrono::steady_clock::now() - t0).count();
            const char *graphName = hasDraft ? "DFlash2 verify+draft" : "decode";
            if (nativeDrafts) graphName = isTp ? "MTP verify" : "MTP verify+draft";
            if (stride > 1) {
                std::printf("[Fastllm] Qwen4 target graph batch stride: %d (intermediate batches use two target calls).\n",
                            stride);
            }
            std::printf("[Fastllm] Qwen4 pre-captured %s graphs: %d/%d (bs=1..%d, rows=%d) in %.2fs.\n",
                        graphName, full.captured, int(warmBatches.size()), maxBs, verifyRows, secs);
            if (full.plannedIndexed)
                std::printf("[Fastllm] Qwen4 pre-captured indexed QSA variants: %d/%d.\n",
                            full.indexed, full.plannedIndexed);
            std::fflush(stdout);
        } catch (const std::exception &e) {
            std::fprintf(stderr, "[Fastllm] Qwen4 serving graph pre-capture skipped: %s\n", e.what());
        }
#endif
    }

    void Qwen4ExpModel::ClearWarmupCache(std::vector<std::pair<Data, Data>> &cache) {
        if (cache.empty()) return;
        RemoveThreadTpRequest(&cache[0].first);
        if (threadTpState) {
            std::lock_guard<std::mutex> guard(threadTpState->forwardMutex);
            threadTpState->ReleaseCache(nullptr, threadTpState->idleCache);
        }
        std::lock_guard<std::mutex> guard(this->stateMutex);
        this->decodeCudaGraphStates.erase(&cache[0].first);
        this->requestStates.erase(&cache[0].first);
        if (requestStates.empty()) peakVerifyBatch.store(0, std::memory_order_relaxed);
        cache.clear();
    }

    void Qwen4ExpModel::ReserveServingCache(
            std::vector<std::pair<Data, Data>> &warmupCache) {
#ifdef USE_CUDA
        if (GetKVCacheInCPU() || servingCache != nullptr || warmupCache.empty()) return;
        using Cache = std::vector<std::pair<Data, Data>>;
        std::vector<std::pair<Qwen4ExpModel *, Cache *>> targets;
        if (threadTpState) {
            auto found = threadTpState->caches.find(&warmupCache.front().first);
            if (found == threadTpState->caches.end()) return;
            auto &entry = *found->second;
            for (size_t rank = 0; rank < threadTpState->ranks.size(); ++rank) {
                targets.emplace_back(threadTpState->ranks[rank].get(),
                    rank == 0 && !entry.ownsRankZero
                        ? &warmupCache : &entry.ranks[rank]);
            }
        } else {
            targets.emplace_back(this, &warmupCache);
        }
        if (std::all_of(targets.begin(), targets.end(), [](const auto &target) {
                return target.first->servingCache != nullptr;
            })) return;

        struct Shape {
            DataType type;
            std::vector<int> dims;
            int device;
            bool transposed;
        };
        struct DeviceBudget {
            long long kv = 0, fixed = 0, additional = 0, continuedPrefill = 0;
            long long kvLayers = 0, maxLayerKv = 0, retainedKv = 0;
            long long expertSlack = 0, expertHeadroom = 0;
            std::optional<long long> expertReserve;
            long long privateGraphRow = 0, sharedGraphRow = 0;
            long long linearRecordRow = 0, linearUpdateRow = 0;
        };
        const int ratio = std::max(1, indexerCompressRatio);
        const int fullPageLen = std::max(1, GetPageLen());
        const bool pagedIndex = SupportsPagedQsaIndex(fullPageLen);
        const bool tieredKv = kvMemConfig.enabled;
        std::map<int, DeviceBudget> budgets;
        std::vector<std::vector<std::pair<Shape, Shape>>> shapes;
        for (const auto &target : targets) {
            if (target.second->size() != (size_t)block_cnt) return;
            std::vector<std::pair<const Data *, const Data *>> sources;
            for (const auto &kv : *target.second) {
                sources.emplace_back(&kv.first, &kv.second);
            }
            const auto state = target.first->requestStates.find(&target.second->front().first);
            if (state != target.first->requestStates.end() && state->second.mtpState) {
                const auto &mtp = *state->second.mtpState;
                if (!mtp.key.dims.empty()) sources.emplace_back(&mtp.key, &mtp.value);
            }
            shapes.emplace_back();
            for (int layer = 0; layer < (int)sources.size(); ++layer) {
                const bool linear = layer < block_cnt && IsLinearAttentionLayer(layer);
                for (const Data *tensor : {sources[layer].first, sources[layer].second}) {
                    if (tensor->dataDevice != DataDevice::CUDA ||
                        tensor->cudaData == nullptr || tensor->dataDeviceIds.size() != 1) return;
                    auto &budget = budgets[tensor->dataDeviceIds.front()];
                    if (linear) {
                        budget.fixed += tensor->GetBytes();
                    } else {
                        if (tensor->dims.size() != 3) return;
                        const long long row = GetDataBytes(tensor->dataType, 1,
                            (long long)tensor->dims[0] * tensor->dims[2]);
                        budget.kv += row;
                        if (tieredKv) budget.maxLayerKv = std::max(budget.maxLayerKv, 2 * row);
                    }
                }
                auto shapeOf = [](const Data &tensor) {
                    return Shape{tensor.dataType, tensor.dims, tensor.dataDeviceIds.front(),
                                 tensor.isLinearAttentionTransposed};
                };
                shapes.back().emplace_back(shapeOf(*sources[layer].first),
                                           shapeOf(*sources[layer].second));
                if (!linear) {
                    // The compressed index costs one FP32 row per compression group.
                    auto &budget = budgets[sources[layer].first->dataDeviceIds.front()];
                    ++budget.kvLayers;
                    // RetainQsaKvMemStorage keeps this allocation for one
                    // serving slot. The free-memory sample already excludes it.
                    if (tieredKv && maxBatch <= 1) {
                        if (const auto *storage = Qwen4GetKvMem(*sources[layer].first))
                            budget.retainedKv += storage->gpuBytes;
                    }
                    budget.additional += ((long long)indexerHeadDim * sizeof(float) + ratio - 1) / ratio;
                    if (pagedIndex) {
                        const int page = fullPageLen;
                        const int slots = std::max(1, maxBatch);
                        budget.additional += (2LL * slots * sizeof(float) + page - 1) / page;
                        budget.fixed += 2LL * ratio * (indexerHeadDim + 3) * sizeof(float);
                    }
                }
            }
        }
        const bool hasMtp = std::any_of(shapes.begin(), shapes.end(), [&](const auto &layers) {
            return layers.size() > (size_t)block_cnt;
        });
        // TP binds the draft weights and peer vocabulary shards on rank zero.
        // The parent may still own a configuration-only draft instance.
        const auto *servingDraft = targets.front().first->dflash.get();
        const int lookahead = servingDraft ? servingDraft->Lookahead()
            : (threadTpOwner && threadTpOwner->hasDFlash ? threadTpOwner->dflashLookahead
               : (hasMtp ? Qwen4MtpDraftsPerStep() : 0));
        const int linearSlots = std::max(1, maxBatch);
        long long totalBytesPerToken = 0, totalFixedBytes = 0;
        for (auto &[device, budget] : budgets) {
            budget.fixed = (budget.fixed + lookahead * budget.kv) * linearSlots;
            totalBytesPerToken += budget.kv;
            totalFixedBytes += budget.fixed;
#ifndef USE_ROCM
            uint64_t reserve;
            if (autoWarmupRunning.load() && GetMoeCudaCacheReserve(device, reserve)) budget.expertReserve = reserve;
#endif
        }
        if (totalBytesPerToken == 0) return;
        // max_positions limits each request. The physical pool is shared by
        // all admitted requests and must honor their aggregate token budget.
        const long long speculativeSlots = (long long)lookahead * linearSlots;
        const bool autoCapacity = GetMaxTokens() <= 0 && !tieredKv;
        const bool reservePrefixTail = autoCapacity && PrefixCacheEnabled() && fullPageLen > 1;
        const auto poolPages = [&](long long tokens) {
            // Requests do not share their writable tail pages. Bound the sum
            // of their individually rounded page counts for any split of tokens.
            const long long slots = std::min<long long>(tokens, linearSlots);
            const long long rounding = (long long)lookahead + fullPageLen - 1;
            // A pinned, partially filled prompt page needs a private copy
            // when decode appends to it. Count that copy in the solver too.
            const long long tails = reservePrefixTail && tokens > slots * fullPageLen ? slots : 0;
            return tails + std::min(slots * ((max_positions + rounding) / fullPageLen),
                                    (tokens + slots * rounding) / fullPageLen);
        };
        long long capacity = std::min((long long)max_positions * linearSlots,
            (long long)std::numeric_limits<int>::max() - speculativeSlots);
        if (GetMaxTokens() > 0) capacity = std::min<long long>(capacity, GetMaxTokens());
        if (tokensLimit > 0) capacity = std::min<long long>(capacity, tokensLimit);
        if (tieredKv) capacity = tokensLimit;
        const long long fixedStateBytes = totalFixedBytes - speculativeSlots * totalBytesPerToken;
        const long long pageLimit = kvCacheLimit > 0 && !tieredKv
            ? std::max(0LL, kvCacheLimit - fixedStateBytes) / totalBytesPerToken / fullPageLen
            : std::numeric_limits<long long>::max();
        if (pageLimit != std::numeric_limits<long long>::max())
            capacity = std::min(capacity, pageLimit * fullPageLen);
        const int chunkRows = GetChunkedPrefillSize();
        // Plan for a resident verifier before warmup growth determines
        // whether the NVFP4 cache can actually hold every expert.
        const bool cacheNvfp4 = executionMode == ExecutionMode::Hybrid && (pagedIndex || tieredKv) &&
            std::all_of(budgets.begin(), budgets.end(), [](const auto &entry) {
                return entry.second.expertReserve.has_value();
            }) &&
            std::all_of(targets.begin(), targets.end(), [](const auto &target) {
                const auto &layers = target.first->weights;
                return !layers.empty() && std::all_of(layers.begin(), layers.end(), Qwen4HasNvfp4Experts);
            });
        const bool elasticNvfp4 = cacheNvfp4 && !tieredKv;
        const bool reserveGpuGraphs = executionMode == ExecutionMode::Gpu || cacheNvfp4;
        const bool continuation = chunkRows > 0 && std::min<long long>(capacity, max_positions) > chunkRows &&
                                  !GetKVCacheInCPU();
        const bool reserveHcPrefill = continuation && !tieredKv && !cacheNvfp4 &&
            (executionMode == ExecutionMode::Gpu || executionMode == ExecutionMode::Hybrid);
        int fixedPrefixRecords = 0;
        if (continuation && (reserveGpuGraphs || reserveHcPrefill) && PrefixCacheEnabled()) {
            // The first warm chunk has no retained prefix checkpoints. Later
            // chunks coexist with recurrent snapshots and the next draft's inputs.
            // Guarantee a prompt per lane plus the incoming copy. When KV
            // grows, CommitServingPages can reclaim any spare checkpoints.
            int maxRecords = RecurrentPrefixMaxRecords(linearSlots);
            if (tieredKv) maxRecords = std::min(maxRecords, linearSlots == 1 ? kInplaceKvMemRecords : 2 * linearSlots);
            const bool elastic = autoCapacity && pagedIndex && maxRecords > linearSlots;
            if (elastic) fixedPrefixRecords = linearSlots;
            const long long records = elastic ? linearSlots : maxRecords;
            const long long limit = Qwen4PrefixSnapshotByteLimit(targets.size());
            for (auto &entry : budgets) {
                const auto &budget = entry.second;
                const long long perSnapshot = budget.fixed / linearSlots - lookahead * budget.kv;
                entry.second.continuedPrefill = std::min(limit, perSnapshot * (records + 1));
            }
            auto &root = *targets.front().first;
            if (root.dflash && !shapes.front().empty()) {
                auto &budget = budgets[shapes.front().front().first.device];
                budget.continuedPrefill += root.dflash->PrefillFeatureBytes(chunkRows, dataType);
            }
        }
        if (reserveHcPrefill) {
            // Continuations overlap live FP32 residuals with decode storage,
            // even with prefix caching off. Put this allowance in the actual
            // prefill arena before growing KV or any elastic expert cache.
            for (auto &entry : budgets)
                entry.second.continuedPrefill += HcPrefillScratchBytes(chunkRows);
        }
        // Pipeline stages on different devices do not share a whole target graph.
        const bool wholeRank = std::all_of(shapes.begin(), shapes.end(), [](const auto &layers) {
            const int device = layers.front().first.device;
            return std::all_of(layers.begin(), layers.end(), [device](const auto &layer) {
                return layer.first.device == device && layer.second.device == device;
            });
        });
        const bool reserveVerify = servingDraft && wholeRank && lookahead > 0 && lookahead < 8 && pagedIndex &&
            reserveGpuGraphs && dataType == FLOAT16 && (!tieredKv || cacheNvfp4) &&
            GetFastllmEnv().cudaGraph && HasDeviceEmbedding() && Qwen4CudaOnlyDeviceMap(deviceMap);
        const auto prefillRows = std::max(int64_t(lookahead) + 1, int64_t(chunkRows) + (hasMtp ? 1 : 0));
        // Graphs and request-local caches must die before measuring capacity.
        // Retain the warmed allocator workspaces, as paged AutoWarmup does.
        Qwen4CudaDeviceGuard deviceGuard;
        for (const auto &item : budgets) {
            FastllmCudaSetDevice(item.first);
            ForceDeviceSync();
        }
        // Keep only the pinned QSA capacity from the final warmup, not its
        // history or GPU cache/graph allocations. Otherwise the first serving
        // request allocates two pinned buffers per attention layer again.
        // Each rank transfers at most one buffer pair per layer; consuming it
        // below moves ownership into one request rather than retaining a copy.
        std::vector<std::map<int, std::shared_ptr<QsaHostMirrorTransfer>>>
            hostMirrors(targets.size());
        for (size_t rank = 0; rank < targets.size(); ++rank) {
            auto *model = targets[rank].first;
            auto state = model->requestStates.find(&targets[rank].second->front().first);
            if (state == model->requestStates.end()) continue;
            auto retain = [&](RequestState &source) {
                if (source.causalServingCache && !tieredKv && pagedIndex) return;
                for (auto &item : source.indexerHostMirrorTransfers) {
                    if (!item.second || item.second.use_count() != 1) continue;
                    // All warmup devices were synchronized above, including
                    // the streams that wrote these host mirrors.
                    item.second->MarkDeviceSynchronized();
                    item.second->Rollback(0);
                    hostMirrors[rank].emplace(item.first, std::move(item.second));
                }
            };
            retain(state->second);
            if (state->second.mtpState) retain(state->second.mtpState->attentionState);
        }
        size_t allocatedBytes = 0;
        std::vector<std::shared_ptr<ServingCache>> reservations;
        for (const auto &target : targets) {
            auto reserved = std::make_shared<ServingCache>();
            if (tieredKv) {
                auto state = target.first->requestStates.find(&target.second->front().first);
                std::shared_ptr<KvMemCache> mtp;
                if (state != target.first->requestStates.end() && state->second.mtpState)
                    mtp = state->second.mtpState->key.kvMemCache;
                allocatedBytes += target.first->RetainQsaKvMemStorage(*target.second, mtp, *reserved);
            }
            reservations.push_back(std::move(reserved));
        }
        ClearWarmupCache(warmupCache);
        const auto freeBytes = FastllmCudaGetFreeSizes();
        const auto deviceBytes = FastllmCudaGetTotalSizes();
        // Charge the retained verifier outputs separately from shared QSA and
        // peak live-request state. Cap retained graph rows on smaller devices;
        // all TP ranks must make the same graph eviction decisions.
        const long long verifyRows = (int64_t(lookahead) + 1) * linearSlots;
        int linearLayers = 0;
        for (int layer = 0; layer < block_cnt; ++layer) linearLayers += IsLinearAttentionLayer(layer);
        for (const auto &entry : budgets) {
            if (entry.first < 0 || size_t(entry.first) >= freeBytes.size() ||
                size_t(entry.first) >= deviceBytes.size()) return;
        }
        long long retainedRows = 0;
        int graphStride = 0;
        if (reserveVerify) {
            const long long allBatches = int64_t(linearSlots) * (linearSlots + 1LL) / 2;
            // Verification and ordinary decode have separate shapes. Use the
            // same set on every TP rank, including the memory-limiting rank.
            long long laneLimit = allBatches;
            for (size_t rank = 0; rank < targets.size(); ++rank) {
                const auto &model = *targets[rank].first;
                const int dev = shapes[rank].front().first.device;
                const auto head = model.weight.weight.find("lm_head.weight");
                const long long vocab = head != model.weight.weight.end() && head->second.dims.size() == 2
                    ? head->second.dims.front() : Qwen4DictInt(weight.dicts, "vocab_size", 0);
                const long long channels = (2LL * model.num_k_heads + model.num_v_heads) * model.head_k_dim;
                auto &budget = budgets.at(dev);
                budget.linearRecordRow = linearLayers * (2 * channels + 4LL * model.num_v_heads);
                budget.linearUpdateRow = 1LL * linearLayers * model.num_v_heads *
                    (model.head_k_dim + model.head_v_dim + 1) * sizeof(float);
                // The last layer and the PLE/DFlash boundaries retain their HC
                // input. Other layer reads, logits and residuals reuse peak-sized storage.
                int sharedReads = 0;
                for (int next = 1; next < block_cnt; ++next)
                    if (next != pleLayer && !servingDraft->Captures(next)) ++sharedReads;
                budget.sharedGraphRow = 12LL * embed_dim * hcCount + 6LL * vocab + 4LL * embed_dim +
                    4LL * model.num_attention_heads * (indexerBudget + ratio - 1) + 2LL * sharedReads * embed_dim;
                budget.privateGraphRow = budget.linearRecordRow + 4LL * block_cnt * hcCount +
                    (2LL * (block_cnt - sharedReads) + 8) * embed_dim;
                if (tieredKv) continue;
                const long long optionalBytes = deviceBytes.at(dev) * (1.0 - GetGpuMemRatio());
                const long long qsaRowBytes = ((std::min<long long>(capacity, max_positions) +
                    lookahead + ratio - 1) / ratio + indexerBudget / ratio) * sizeof(float);
                const long long privateBudget = std::max(0LL, optionalBytes - verifyRows * (budget.sharedGraphRow + qsaRowBytes));
                laneLimit = std::min(laneLimit, privateBudget / budget.privateGraphRow / (lookahead + 2));
            }
            graphStride = tieredKv ? 0 : 1;
            // An explicit KV token limit still shares the device with the
            // verifier. Bound graph residency independently of KV sizing.
            if (!tieredKv && allBatches > laneLimit) {
                // Minimize resident rows, favoring power-of-two batches that
                // are common in serving. Include the configured limit exactly.
                for (int step = 2; step <= linearSlots; ) {
                    if (ServingCache::GraphBatchLanes(linearSlots, step) <
                        ServingCache::GraphBatchLanes(linearSlots, graphStride)) graphStride = step;
                    if (step > linearSlots / 2) break;
                    step *= 2;
                }
            }
            // KVMem keeps request-local refill tables and two sets of verification records.
            retainedRows = tieredKv ? 2 * verifyRows :
                ServingCache::GraphBatchLanes(linearSlots, graphStride) * (lookahead + 2LL);
        }
        const bool shareDraftScratch = graphStride == 1 &&
            linearSlots <= qwen4::BatchQsaPackCapacity() &&
            (targets.size() == 1 || servingDraft->HasTp2DraftHeads());
        for (auto &item : budgets) {
            const int device = item.first;
            auto &budget = item.second;
            // Match paged AutoWarmup: measured free memory already includes
            // weights, expert caches and warmed runtime workspaces. Charge
            // fixed states and delayed token-growing caches independently.
            long long configuredReserve =
                (long long)(deviceBytes[device] * (1.0 - GetGpuMemRatio()));
            // Respect the per-device auto limit while sizing KV and retained
            // state, before assigning the remaining bytes to expert slots.
            if (cacheNvfp4) configuredReserve = std::max(configuredReserve, *budget.expertReserve);
            const long long rawAvailable = freeBytes[device] - configuredReserve;
            const long long runtimeHeadroom = CudaCacheRuntimeHeadroom(deviceBytes[device], rawAvailable);
            auto qsaWorkspace = [&](long long poolTokens) -> long long {
                const int context = static_cast<int>(std::min<long long>(poolTokens, max_positions));
                return budget.kv > 0 ? qwen4::QsaPrefillWorkspaceBound(prefillRows, context, indexerBudget, ratio, targets.size() > 1) : 0;
            };
            auto sharedQsaBytes = [&](long long tokens) -> long long {
                if (!reserveVerify) return 0;
                if (tieredKv) {
                    // KVMem stores one score array per layer and request.
                    return budget.kvLayers * (lookahead + 1LL) * (long long)sizeof(float) *
                        ((tokens + speculativeSlots + linearSlots * (ratio - 1LL)) / ratio +
                         1LL * linearSlots * (indexerBudget / ratio));
                }
                const long long context = std::min<int64_t>(tokens + speculativeSlots, int64_t(max_positions) + lookahead);
                return verifyRows * ((context + ratio - 1) / ratio + indexerBudget / ratio) * sizeof(float);
            };
            long long graphBytes = reserveVerify
                ? retainedRows * budget.privateGraphRow + verifyRows * budget.sharedGraphRow : 0;
            if (reserveVerify) {
                // Rollback state and both deferred update slots can be live
                // together. They are owned by requests, independent of graphs.
                graphBytes += budget.fixed + 2 * verifyRows * budget.linearUpdateRow;
                const bool rootRank = device == shapes.front().front().first.device;
                const long long vocab = Qwen4DictInt(weight.dicts, "vocab_size", 0);
                graphBytes += servingDraft->DraftGraphBytes(device, rootRank, vocab, linearSlots, shareDraftScratch);
                if (graphStride == 1) {
                    // Only one complete target is live. Convolution/alpha/beta
                    // records wait for previous rollback readers before reuse.
                    graphBytes -= (retainedRows - verifyRows) * budget.linearRecordRow;
                }
                // Other backends retain their own HC allowance in graph headroom.
                if (!reserveHcPrefill)
                    graphBytes += HcPrefillScratchBytes(std::clamp<long long>(chunkRows, 0, max_positions));
            }
            if (servingDraft && device == shapes.front().front().first.device && (!tieredKv || reserveVerify))
                graphBytes += servingDraft->DFlashWindowReserveBytes(linearSlots, chunkRows);
            auto servingHeadroom = [&](long long tokens) {
                const long long graph = graphBytes + sharedQsaBytes(tokens);
                const long long scratch = qsaWorkspace(tokens);
                // Elastic serving consolidates idle warmup blocks into one arena.
                // Its runtime allowance is a floor for delayed allocations. The
                // retained graph and QSA prefill scratch can coexist.
                return elasticNvfp4 ? std::max(runtimeHeadroom, graph + scratch)
                                    : std::max(runtimeHeadroom, scratch) + graph;
            };
            auto spareAfterKV = [&](long long tokens) {
                if (tieredKv) {
                    // Only hot pages are device-resident. Each request also owns
                    // a page map, while staging is shared one layer at a time.
                    const Qwen4KvPoolBudget pool(tokens, linearSlots, lookahead, kvMemConfig.residentTokens);
                    const long long context = 1LL * kvMemConfig.maxTokens + lookahead;
                    const long long stage = kvCacheDataType == FP4_E2M1 ? context :
                        std::min<long long>(context, Qwen4KvMem::stageTokens);
                    // Long prompts need the continuation workspace alongside
                    // the verifier. Match the host-backed prefill estimate in
                    // hybrid_auto, including whole (unsharded) routed experts.
                    const long long inter = Qwen4DictInt(weight.dicts, "moe_intermediate_size", 0);
                    const long long width = 8LL * hcCount * embed_dim + 12LL * num_v_heads * head_v_dim +
                        num_experts_per_tok * (embed_dim + 3 * inter);
                    const long long continuation = tokens > chunkRows && cacheNvfp4 ?
                        prefillRows * width * sizeof(float) + qsaWorkspace(tokens) : 0;
                    const long long hotBytes = pool.hotTokens * budget.kv + pool.mapBytes * budget.kvLayers;
                    return rawAvailable - budget.fixed - std::max(0LL, hotBytes - budget.retainedKv) -
                        tokens * budget.additional - stage * budget.maxLayerKv - servingHeadroom(tokens) - continuation;
                }
                const long long rows = poolPages(tokens) * fullPageLen;
                const long long indexRows = pagedIndex ? rows : tokens;
                return rawAvailable - budget.fixed - (rows - speculativeSlots) * budget.kv -
                       indexRows * budget.additional - servingHeadroom(tokens);
            };
            // Check KV and scratch at the same candidate capacity. A short
            // request may fit even when a full chunk's workspace would not.
            if (autoCapacity || (!tieredKv && poolPages(capacity) > pageLimit)) {
                long long low = 0, high = capacity;
                while (low < high) {
                    const long long tokens = low + (high - low + 1) / 2;
                    if (poolPages(tokens) <= pageLimit &&
                        (!autoCapacity || spareAfterKV(tokens) >= (tokens > chunkRows ? budget.continuedPrefill : 0)))
                        low = tokens;
                    else
                        high = tokens - 1;
                }
                capacity = low;
            }
            const long long spare = spareAfterKV(capacity);
            budget.continuedPrefill = capacity > chunkRows ? std::clamp(spare, 0LL, budget.continuedPrefill) : 0;
            if (budget.expertReserve) {
                // Keep the solver's token target and all reservations intact.
                // The remaining ranks may lower capacity, never increase it.
                budget.expertHeadroom = servingHeadroom(capacity) + budget.continuedPrefill;
                budget.expertSlack = spare - budget.continuedPrefill -
                    std::max(0LL, *budget.expertReserve - configuredReserve);
            }
            if (reserveVerify)
                std::printf("[Fastllm] Qwen4 GPU %d DFlash serving reserve: %.2f MiB, shared target QSA: %.2f MiB, retained graph rows: %lld.\n",
                    device, graphBytes / 1048576.0, sharedQsaBytes(capacity) / 1048576.0, retainedRows);
            const long long qsaScratch = qsaWorkspace(capacity);
            std::printf("[Fastllm] Qwen4-Exp startup GPU %d: free=%.2f MiB, reserved=%.2f MiB, runtimeHeadroom=%.2f MiB, fixedCache=%.2f MiB, KV=%lld bytes/token, additionalCache=%lld bytes/token, QSA prefill bound=%.2f MiB.\n",
                device, freeBytes[device] / 1048576.0, configuredReserve / 1048576.0,
                std::max(runtimeHeadroom, qsaScratch) / 1048576.0, budget.fixed / 1048576.0,
                budget.kv, budget.additional, qsaScratch / 1048576.0);
        }
        if (capacity <= 0) {
            throw std::runtime_error("Qwen4-Exp has insufficient memory for startup KV reservation.");
        }
        for (size_t rank = 0; rank < targets.size(); ++rank) {
            auto &reserved = reservations[rank];
            const int device = shapes[rank].front().first.device;
            reserved->continuedPrefillBytes = capacity > chunkRows ? budgets[device].continuedPrefill : 0;
            if (elasticNvfp4) reserved->residentPlan = ResidentPlan::Elastic;
            reserved->qsaHostMirrors = std::move(hostMirrors[rank]);
            reserved->verifyLookahead = lookahead;
            reserved->graphBatchStride = graphStride;
            reserved->layers.resize(block_cnt);
            reserved->pageMetadata.resize(shapes[rank].size());
            reserved->fixedPrefixRecords = fixedPrefixRecords;
            for (int layer = 0; layer < (int)shapes[rank].size(); ++layer) {
                const bool linear = layer < block_cnt && IsLinearAttentionLayer(layer);
                auto &source = shapes[rank][layer];
                auto &destination = layer < block_cnt ? reserved->layers[layer] : reserved->mtp;
                // Full KV belongs to each tiered request, not a full-context
                // global GPU page pool. Fixed linear states keep their pool.
                if (tieredKv && !linear) continue;
                for (int component = 0; component < 2; ++component) {
                    const Shape &shape = component == 0 ? source.first : source.second;
                    auto &manager = component == 0 ? destination.first : destination.second;
                    manager = std::make_shared<Qwen4PagePool>();
                    Data &tensor = *manager;
                    tensor.dataType = shape.type;
                    tensor.UpdateUnitSize();
                    tensor.dataDevice = DataDevice::CUDA;
                    tensor.dataDeviceIds = {shape.device};
                    tensor.directMemory = true;
                    tensor.isLinearAttention = linear;
                    tensor.isLinearAttentionTransposed = shape.transposed;
                    FastllmCudaSetDevice(shape.device);
                    const int pageLen = linear ? 1 : fullPageLen;
                    const int pages = linear ? linearSlots : static_cast<int>(poolPages(capacity));
                    std::vector<int> dimensions;
                    if (linear) {
                        dimensions = shape.dims;
                        dimensions.insert(dimensions.begin(), linearSlots);
                    } else {
                        dimensions = {pages, pageLen, shape.dims[0], shape.dims[2]};
                    }
                    manager->type = linear ? PagedCacheManager::PAGED_CACHE_MANAGER_TYPE_MLP_CACHE
                                           : PagedCacheManager::PAGED_CACHE_MANAGER_TYPE_KV_CACHE;
                    manager->pageLen = pageLen;
                    tensor.Resize(dimensions);
                    manager->AllocatePages();
                    manager->SetMaxPages(pages);
                    if (!linear && component == 0 && pagedIndex) {
                        auto &aux = manager->auxiliaryPages;
                        aux = std::make_unique<Data>(FLOAT32);
                        aux->dataDevice = CUDA;
                        aux->dataDeviceIds = {shape.device};
                        aux->directMemory = true;
                        aux->Resize({pages, pageLen / ratio, indexerHeadDim});
                        aux->Allocate();
                        allocatedBytes += aux->GetBytes();
                        auto &meta = reserved->pageMetadata[layer];
                        meta = std::make_shared<Data>(FLOAT32);
                        meta->dataDevice = CUDA;
                        meta->dataDeviceIds = {shape.device};
                        meta->directMemory = true;
                        meta->Resize({linearSlots, 2 * pages + 2 * ratio * (indexerHeadDim + 3)});
                        meta->Allocate();
                        allocatedBytes += meta->GetBytes();
                    }
                    allocatedBytes += tensor.GetBytes();
                }
            }
        }
        for (size_t rank = 0; rank < targets.size(); ++rank) {
            targets[rank].first->servingCache = std::move(reservations[rank]);
        }
        tokensLimit = (int)capacity;
        // Recurrent slot ownership and worst-case per-request growth are
        // admitted together. The GPU page grants themselves last one forward.
        auto *admission = RequestAdmissionCache();
#ifndef USE_ROCM
        const bool residentTopology = threadTpState ? !threadTpState->hybrid.hostMoe : budgets.size() == 1;
        // The two-rank peer sampler can stage host embedding rows in the
        // verifier and draft graphs without a device copy of the full table.
        const bool stagedTpMtp = threadTpState && threadTpState->peerMtp && threadTpState->devices.size() == 2;
        // Direct KVMem graphs key on the ordered request owners and validate
        // each lane's backing, refill tables and QSA index before replay.
        const bool tieredDp = tieredKv && threadTpState && threadTpState->attentionDp2;
        if (residentTopology && hasMtp && !dflash && !(threadTpState && threadTpState->hasDFlash) &&
            executionMode == ExecutionMode::Gpu && dataType == FLOAT16 && !tieredDp &&
            GetFastllmEnv().cudaGraph && (HasDeviceEmbedding() || stagedTpMtp)) {
            for (auto &target : targets) {
                target.first->servingCache->nativeMtpVerifiers.resize(linearSlots);
            }
        }
#endif
        admission->requestOwners.resize(linearSlots);
        const bool prefixLanes = tieredKv && executionMode == ExecutionMode::Gpu &&
            linearSlots > 1 && PrefixCacheEnabled() &&
            (!threadTpState || !threadTpState->attentionDp2) &&
            KvMemPoolTokens(kvMemConfig) == int64_t(linearSlots) * kvMemConfig.maxTokens;
        if (prefixLanes) {
            // TP shares one prefix lane index across ranks; each rank keeps
            // its own owner array so in-place checkpoints never copy KV host planes.
            for (auto &target : targets)
                target.first->servingCache->kvPrefixOwners.resize(linearSlots);
        }
        maxBatch = linearSlots;
        FinishQsaKvMemWarmup();
#ifndef USE_ROCM
        // The physical KV pool is now committed. Drop stale warmup graphs
        // before changing the slot counts captured by cache lookup kernels.
        if (std::any_of(budgets.begin(), budgets.end(),
                        [](const auto &item) { return item.second.expertSlack > 0; })) {
            for (const auto &target : targets) target.first->ClearServingBatchGraphs();
            for (const auto &item : budgets) {
                if (item.second.expertSlack <= 0) continue;
                const int dev = item.first;
                const auto *tables = &weights;
                if (threadTpState && threadTpState->hybrid.hybridEp) {
                    const auto &devices = threadTpState->devices;
                    auto rank = std::find(devices.begin(), devices.end(), dev) - devices.begin();
                    const auto &ep = threadTpState->hybrid.hybridEpWeights;
                    if (size_t(rank) >= ep.size()) continue;
                    tables = &ep[rank];
                }
                FastllmCudaSetDevice(dev);
                FastllmCudaGrowMoeCache(*tables, dev, item.second.expertSlack, item.second.expertHeadroom);
            }
        }
        // A fixed rank may also serve alongside a peer borrowing KV pages.
        // Publish the fixed batch route only if every rank is complete.
        if (cacheNvfp4 && num_experts_per_tok == 8 && GetFastllmEnv().cudaGraph &&
            wholeRank && dataType == FLOAT16 && (servingDraft || !Qwen4MtpDraftsPerStep()) &&
            (!servingDraft || !threadTpState || threadTpState->hybrid.hybridEp)) {
            bool complete = true;
            for (size_t rank = 0; rank < targets.size(); ++rank) {
                auto &model = *targets[rank].first;
                FastllmCudaSetDevice(shapes[rank].front().first.device);
                if (!model.CanUseResidentExperts() ||
                    !FastllmCudaPrepareFixedExperts(model.weights, block_cnt)) complete = false;
            }
            if (complete)
                for (auto &target : targets) target.first->servingCache->residentPlan = ResidentPlan::Fixed;
        }
#endif
        std::printf("[Fastllm] Qwen4-Exp startup KV capacity: %d tokens, %d fixed linear slots, page size %d, %.2f MiB CUDA storage.\n",
            tokensLimit, linearSlots, GetPageLen(), allocatedBytes / 1048576.0);
        std::fflush(stdout);
#endif
    }

    void Qwen4ExpModel::AppendAuxiliaryKVPagePools(std::vector<PagedCacheManager *> &pools) const {
        if (threadTpState) {
            for (const auto &rank : threadTpState->ranks) rank->AppendAuxiliaryKVPagePools(pools);
        } else if (servingCache) {
            if (servingCache->mtp.first) pools.push_back(servingCache->mtp.first.get());
            if (servingCache->mtp.second) pools.push_back(servingCache->mtp.second.get());
        }
    }

    PagedCacheManager *Qwen4ExpModel::GetPagedKVCacheManager(int layer, bool isKey) const {
        if (threadTpState && !threadTpState->ranks.empty()) {
            return threadTpState->ranks[0]->GetPagedKVCacheManager(layer, isKey);
        }
        if (!servingCache || layer < 0 || layer >= (int)servingCache->layers.size() || IsLinearAttentionLayer(layer)) return nullptr;
        const auto &pools = servingCache->layers[layer];
        return (isKey ? pools.first : pools.second).get();
    }

    std::vector<std::pair<int, PagedCacheManager *>> Qwen4ExpModel::GetPagedKVCacheManagers(
            int layer, bool isKey) const {
        std::vector<std::pair<int, PagedCacheManager *>> result;
        if (threadTpState) {
            for (const auto &rank : threadTpState->ranks) {
                auto local = rank->GetPagedKVCacheManagers(layer, isKey);
                result.insert(result.end(), local.begin(), local.end());
            }
        } else if (auto *pool = GetPagedKVCacheManager(layer, isKey)) {
            result.emplace_back(pool->dataDeviceIds.front(), pool);
        }
        return result;
    }

    bool Qwen4ExpModel::UsesNativeMtpServingGraphs() const {
        return servingCache && !servingCache->nativeMtpVerifiers.empty() &&
            Qwen4ResidentExperts::Mode(this) == ExecutionMode::Gpu;
    }

    void Qwen4ExpModel::OnExpertPagesShared() {
#if defined(USE_CUDA) && !defined(USE_ROCM)
        if (threadTpState) {
            if (threadTpState->hybrid.hostMoe) PreCaptureServingGraphs();
            return;
        }
        if (!CanUseResidentExperts() || maxBatch != 1) return;
        Qwen4CudaDeviceGuard guard;
        ApplyDeviceMap(deviceMap, 1, block_cnt);
        if (!FastllmCudaResidentExpertsReady(weights, block_cnt)) return;
        // Tune the partial-cache path on the original records before
        // binding canonical GPU views. Neither operation touches requests.
        FastllmCudaWarmupElasticMoe(weights, block_cnt, num_experts_per_tok, Qwen4MtpDraftsPerStep() + 1);
        FastllmCudaResidentExperts views;
        FastllmCudaGetResidentExperts(weights, block_cnt, num_experts_per_tok, views);
#endif
    }

#if defined(USE_CUDA) && !defined(USE_ROCM)
    bool Qwen4ExpModel::EnterResidentExperts(Qwen4ResidentExperts &resident) {
        ApplyDeviceMap(deviceMap, 1, block_cnt);
        // Private EP tables are already striped. Shared tables retain
        // global IDs and must match the rank that populated the cache.
        const bool shared = threadTpRank >= 0 && hybridEpWorld <= 1;
        // Avoid re-packing a full rank on every chunk while a peer has
        // loaned pages reclaimed by KV. Vote before changing any layout.
        const bool complete = threadTpRank < 0 || servingCache->residentPlan == ResidentPlan::Fixed ||
            ThreadTpAllTrue(FastllmCudaResidentExpertsReady(weights, block_cnt));
        const bool ready = complete && FastllmCudaGetResidentExperts(weights, block_cnt, num_experts_per_tok,
            resident, shared ? threadTpRank : 0, shared ? ThreadTpWorldSize() : 1);
        if (!complete || !ThreadTpAllTrue(ready)) {
            FastllmCudaRestoreHybridExperts(weights, block_cnt);
            return false;
        }
        resident.Enter(this);
        return true;
    }
#endif

    bool Qwen4ExpModel::CanUseResidentExperts() const {
#if defined(USE_CUDA) && !defined(USE_ROCM)
        return executionMode == ExecutionMode::Hybrid && servingCache && !threadTpState &&
            (threadTpRank < 0 || (threadTpOwner && threadTpOwner->hybrid.hostMoe && !threadTpOwner->attentionDp2)) &&
            attentionDpRank < 0 && deviceMap.size() == 1 &&
            Qwen4CudaOnlyDeviceMap(deviceMap) && !GetKVCacheInCPU() &&
            stagedNVFP4Layers.empty() && FastllmCudaMoeCacheRequested() &&
            (mtpMoeWeights.size() <= 2 || draftMoePlan.backend == ExecutionMode::Gpu);
#else
        return false;
#endif
    }

    bool Qwen4ExpModel::CanBatchKvMem() const {
        if (!kvMemConfig.enabled || executionMode == ExecutionMode::Gpu) return true;
        const auto *cache = RequestAdmissionCache();
        return cache && cache->residentPlan == ResidentPlan::Fixed;
    }

    void Qwen4ExpModel::AcquireServingCache(
            std::vector<std::pair<Data, Data>> &cache, RequestState &state, int appendTokens, Qwen4PagedAppendBatch *batch) {
#ifdef USE_CUDA
        if (!servingCache || GetKVCacheInCPU()) return;
        std::lock_guard<std::mutex> guard(stateMutex);
        AssertInFastLLM(cache.size() == servingCache->layers.size(), "Qwen4 cache layer count mismatch.\n");
        Qwen4CudaDeviceGuard deviceGuard;
        int slot = -1;
        auto attach = [&](int layer, ServingCache::Pools &pools, Data &key, Data &value,
                          bool linear, RequestState &owner) {
            Data *meta = layer < int(servingCache->pageMetadata.size())
                ? servingCache->pageMetadata[layer].get() : nullptr;
            float *base = meta && owner.causalServingCache && slot >= 0 ?
                static_cast<float*>(meta->cudaData) + uint64_t(slot) * meta->strides[0] : nullptr;
            for (int component = 0; component < 2; ++component) {
                auto &pool = component == 0 ? pools.first : pools.second;
                Data &tensor = component == 0 ? key : value;
                if (!pool) continue;
                if (linear && tensor.isPagedKVCache && tensor.pagedKVCacheData == pool.get()) continue;
                void *table = base ? base + component * pool->maxPages : nullptr;
                if (!linear && Qwen4IsPagedKV(tensor) && table && tensor.cudaData != table) {
                    AssertInFastLLM(tensor.pagedKVCacheData == pool.get(), "Qwen4 unexpected page pool.");
                    if (tensor.cudaData && !tensor.cudaDataBorrowed) {
                        FastllmCudaSetDevice(pool->dataDeviceIds.front());
                        FastllmCudaFree(tensor.cudaData);
                    }
                    tensor.cudaData = table;
                    tensor.cudaDataBorrowed = true;
                    Qwen4UpdatePageTable(tensor);
                }
                if (!linear && !tensor.dims.empty() && tensor.dims[1] != 0) continue;
                FastllmCudaSetDevice(pool->dataDeviceIds.front());
                if (linear) {
                    const std::vector<int> dims(pool->dims.begin() + 1, pool->dims.end());
                    Qwen4AttachLinearSlot(*pool, tensor, dims, pool->isLinearAttentionTransposed);
                } else if (tensor.dims.empty() || tensor.dims[1] == 0) {
                    Qwen4AttachPagedCache(*pool, tensor, table);
                }
            }
            if (!base || !Qwen4IsPagedKV(key)) return;
            const int rows = key.dims[1] % indexerCompressRatio;
            const int axes = owner.UsesMediaPositions() ? 3 : 1;
            float *raw = base + 2 * pools.first->maxPages;
            Qwen4BindIndexTail(owner.indexerTailKeyTensors[layer], raw, *meta,
                               rows, indexerHeadDim, indexerCompressRatio, true);
            Qwen4BindIndexTail(owner.indexerTailPositionTensors[layer], raw + indexerCompressRatio * indexerHeadDim,
                               *meta, rows, axes, indexerCompressRatio, true);
            Qwen4BindPagedIndex(key, key.dims[1], PagedIndexTokenLimit(), owner.indexerBlockKeyTensors[layer]);
        };
        for (int layer = 0; layer < block_cnt; ++layer) {
            if (!IsLinearAttentionLayer(layer)) continue;
            attach(layer, servingCache->layers[layer], cache[layer].first, cache[layer].second, true, state);
            if (slot < 0 && !cache[layer].first.pageIndex.empty()) slot = cache[layer].first.pageIndex.front();
        }
        for (int layer = 0; layer < block_cnt; ++layer) {
            if (!IsLinearAttentionLayer(layer))
                attach(layer, servingCache->layers[layer], cache[layer].first, cache[layer].second, false, state);
        }
        if (state.mtpState && servingCache->mtp.first) {
            attach(block_cnt, servingCache->mtp, state.mtpState->key, state.mtpState->value, false, state.mtpState->attentionState);
            state.mtpState->attentionState.servingCache = servingCache;
        }
        state.servingCache = servingCache;
        Qwen4PagedAppendBatch single;
        PlanServingPages(batch ? *batch : single, cache, state, appendTokens);
        if (!batch) CommitServingPages(single);
#endif
    }

    void Qwen4ExpModel::PlanServingPages(Qwen4PagedAppendBatch &pages,
            std::vector<std::pair<Data, Data>> &cache, RequestState &state, int appendTokens) const {
#ifdef USE_CUDA
        for (auto &layer : cache) {
            pages.Add(layer.first, appendTokens);
            pages.Add(layer.second, appendTokens);
        }
        if (state.mtpState && servingCache->mtp.first) {
            const int count = appendTokens + Qwen4MtpDraftsPerStep();
            pages.Add(state.mtpState->key, count);
            pages.Add(state.mtpState->value, count);
        }
#endif
    }

    void Qwen4ExpModel::CommitServingPages(Qwen4PagedAppendBatch &pages) {
#ifdef USE_CUDA
        if (!servingCache) return;
        bool ready = pages.TryReserve();
        if (!ready && pages.FitsCapacity()) {
            std::lock_guard<std::mutex> lock(prefixCacheMutex);
            do {
                auto victim = prefixSnapshots.end();
                std::pair<PrefixSnapshot::Priority, long long> best;
                for (auto it = prefixSnapshots.begin(); it != prefixSnapshots.end(); ++it) {
                    if (it->use_count() != 1) continue;
                    const auto score = std::make_pair(EvictionPriorityLocked(**it), (*it)->timestamp);
                    if (victim == prefixSnapshots.end() || score < best) {
                        best = score;
                        victim = it;
                    }
                }
                if (victim == prefixSnapshots.end()) break;
                prefixSnapshots.erase(victim);
                ready = pages.TryReserve();
            } while (!ready);
        }
        if (!ThreadTpAllTrue(ready))
            throw PagedKVExhausted("Qwen4: insufficient physical KV pages for the admitted batch.");
        pages.Commit();
#endif
    }

    void Qwen4ExpModel::HintPrefillTokens(const Data *cacheKey, const Data &allInputIds, int chunkSize) {
        if (!cacheKey || !pleDiskReader || chunkSize <= 0 || allInputIds.dims.size() != 2 ||
            allInputIds.dims[0] != 1 || allInputIds.dims[1] < 64 ||
            allInputIds.dataDevice != DataDevice::CPU || !allInputIds.cpuData ||
            allInputIds.dataType != DataType::FLOAT32) {
            return;
        }
        std::lock_guard<std::mutex> guard(this->stateMutex);
        auto &st = this->requestStates[cacheKey];
        const int total = allInputIds.dims[1];
        const float *vals = reinterpret_cast<const float *>(allInputIds.cpuData);
        st.pleHint.tokens.resize(total);
        for (int i = 0; i < total; ++i) st.pleHint.tokens[i] = int(vals[i] + 0.01f);
        st.pleHint.chunkSize = chunkSize;
        st.pleHint.cursor = 0;
        // Start the first disk read before the embedding layer.
        const int firstLen = std::min(total, chunkSize);
        int p1 = st.previousToken1 < 0 ? this->eosToken : st.previousToken1;
        int p2 = st.previousToken2 < 0 ? this->eosToken : st.previousToken2;
        std::vector<int32_t> firstRows;
        firstRows.reserve(size_t(firstLen) * this->ngramHeads);
        for (int i = 0; i < firstLen; ++i) {
            const int tok = st.pleHint.tokens[i];
            AppendPLEDiskRows(tok, p1, p2, firstRows);
        }
        st.pleHint.read = pleDiskReader->ReadAsync(firstRows);
    }

    void Qwen4ExpModel::WarmUp() {
        if (kvMemConfig.enabled) {
            ValidateKvMemModel(kvMemConfig);
            max_positions = kvMemConfig.maxTokens;
        }
        Prepare();
        const bool dp = SupportsPrefillBatching();
        if (dp) PrepareThreadTp();
        if (servingCache || (threadTpState && !threadTpState->ranks.empty() &&
            std::all_of(threadTpState->ranks.begin(), threadTpState->ranks.end(),
                [](const auto &rank) { return rank->servingCache != nullptr; }))) return;
        struct WarmupGuard {
            std::atomic<bool> &running;
            bool previous;
            explicit WarmupGuard(std::atomic<bool> &running)
                : running(running), previous(running.exchange(true)) {}
            ~WarmupGuard() { running.store(previous); }
        } warmupGuard(autoWarmupRunning);
        std::printf("Warmup Qwen4-Exp...\n");
        std::vector<std::pair<Data, Data>> cache;
#if defined(USE_CUDA) && !defined(USE_ROCM)
        std::shared_ptr<const qwen4::PrefillL2Policy> prefillL2;
#endif
        enum class WarmupPass { Load, Sample, Measure, Retain };
        auto run = [&](int length, int decodeSteps, WarmupPass pass) {
            ClearWarmupCache(cache);
            for (int layer = 0; layer < this->block_cnt; layer++) {
                const DataType cacheType = this->IsLinearAttentionLayer(layer)
                    ? DataType::FLOAT32 : this->dataType;
                cache.emplace_back(Data(cacheType), Data(cacheType));
            }
            std::vector<float> positions(length);
            for (int i = 0; i < length; ++i) positions[i] = (float)i;
            std::vector<float> ids(length, 1.0f);
            if (pass == WarmupPass::Measure) {
                // Vary token IDs so the prefill trial also exercises expert routing.
                const int vocab = std::max(1, Qwen4DictInt(weight.dicts, "vocab_size", 1));
                uint32_t seed = 1;
                for (float &id : ids) { seed = seed * 1664525u + 1013904223u; id = float(seed % vocab); }
            }
            Data inputIds(DataType::FLOAT32, {1, length}, ids);
            Data positionIds(DataType::FLOAT32, {1, length}, positions);
            Data attentionMask;
            GenerationConfig config;
            config.input_token_length = length;
            config.output_token_limit = decodeSteps + 1;
            // Throwaway tuning runs never serve another request. Pin the
            // full logical backing only once, for the final retained cache.
            if (kvMemConfig.enabled && pass != WarmupPass::Retain && !threadTpState) {
                // An accepted suffix can leave KV ahead of the token returned
                // by Forward. The draft needs its own lookahead on top of that.
                const int64_t end = int64_t(length) + decodeSteps + (decodeSteps ? KvMemLookahead() : 0);
                std::lock_guard<std::mutex> guard(stateMutex);
                requestStates[&cache.front().first].kvMemTokens = int(std::min<int64_t>(end, kvMemConfig.maxTokens));
            }
            if (pass == WarmupPass::Sample) {
                config.do_sample = true;
                config.top_k = 10;
                config.top_p = 0.8f;
            }
            const auto start = std::chrono::steady_clock::now();
            int token = Forward(inputIds, attentionMask, positionIds, cache, config);
            const double ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - start).count();
            for (int step = 0; step < decodeSteps; ++step) {
                Data nextIds(DataType::FLOAT32, {1, 1}, {(float)token});
                Data nextPositions(DataType::FLOAT32, {1, 1}, {(float)(length + step)});
                token = Forward(nextIds, attentionMask, nextPositions, cache, config);
            }
            return ms;
        };
        try {
            // As in paged AutoWarmup, load lazy weights before warming the
            // configured prefill chunk and both serving sampling paths.
            // Populate real KV shapes on the attention owner so the scheduler
            // can derive its byte budget for DP just as it does for TP.
            run(dp ? std::max(1, std::min(64, max_positions)) : 1, 0, WarmupPass::Load);
#ifdef USE_CUDA
            if (!dp && !GetKVCacheInCPU() && Qwen4CudaOnlyDeviceMap(deviceMap)) {
                WarmupNumaMoeWeights();
                int context = max_positions;
                if (GetMaxTokens() > 0) context = std::min(context, GetMaxTokens());
                if (tokensLimit > 0) context = std::min(context, tokensLimit);
                const int drafts = Qwen4MtpDraftsPerStep();
                const int dflashLookahead = (threadTpState && threadTpState->hasDFlash)
                    ? threadTpState->dflashLookahead
                    : (dflash ? dflash->Lookahead() : 0);
                const int steps = std::min(2 * (drafts + 1), std::max(0, context - 1));
                const int sampleSteps = std::min(2 * (std::max(drafts, dflashLookahead) + 1), std::max(0, context - 1));
                const int length = std::max(1, std::min(GetChunkedPrefillSize(), context - steps));
                std::printf("[Fastllm] Qwen4-Exp runtime warmup: prefill %d tokens, decode %d steps, MTP %d.\n",
                    length, steps, drafts);
                std::fflush(stdout);
                run(std::min(length, 16), sampleSteps, WarmupPass::Sample);
#ifndef USE_ROCM
                if (executionMode == ExecutionMode::Gpu && threadTpRank < 0) {
                    std::vector<int> devices;
                    if (threadTpState && !threadTpState->hybrid.hostMoe)
                        devices = threadTpState->devices;
                    else if (!threadTpState && deviceMap.size() == 1 && !cache.empty())
                        devices = cache.front().first.dataDeviceIds;
                    prefillL2 = qwen4::TunePrefillL2(devices, length, hcCount, embed_dim,
                        [&] { return run(length, 0, WarmupPass::Measure); });
                }
#endif
                run(length, steps, WarmupPass::Retain);
            }
#endif
            this->elementsInKVCachePerToken = 0;
            for (int layer = 0; layer < this->block_cnt; layer++) {
                if (!this->IsLinearAttentionLayer(layer) &&
                    cache[layer].first.dims.size() == 3) {
                    this->elementsInKVCachePerToken +=
                        cache[layer].first.dims[0] * cache[layer].first.dims[2] +
                        cache[layer].second.dims[0] * cache[layer].second.dims[2];
                }
            }
            if (!dp) ReserveServingCache(cache);
#if defined(USE_CUDA) && !defined(USE_ROCM)
            const auto &reserved = threadTpState && !threadTpState->ranks.empty()
                ? threadTpState->ranks.front()->servingCache : servingCache;
            if (reserved) reserved->prefillL2 = std::move(prefillL2);
#endif
        } catch (...) {
            ClearWarmupCache(cache);
            throw;
        }
        ClearWarmupCache(cache);
#ifdef USE_CUDA
        // Native MTP on TP shares capture scratch across shapes. Pinning even
        // one oversized prefill block there forces long prompts to allocate
        // again. Consolidate the idle warmup blocks before capture on each rank.
        const bool tp = threadTpState && !threadTpState->ranks.empty();
        const bool reservePrefillFirst = tp && threadTpState->ranks.front()->UsesNativeMtpServingGraphs();
        if (!reservePrefillFirst) PreCaptureServingGraphs();
        // Exchange routes vary between chunks. Reuse unpinned warmup storage
        // for the resulting expert shapes once decode graphs own their buffers.
        const bool gpu = executionMode == ExecutionMode::Gpu;
        const bool singleKv = kvMemConfig.enabled && maxBatch == 1 && !GetKVCacheInCPU() &&
                              (gpu || executionMode == ExecutionMode::Hybrid);
        const auto *admission = RequestAdmissionCache();
        const bool reuseIdle = gpu || (executionMode == ExecutionMode::Hybrid && !kvMemConfig.enabled) ||
                               BatchGraph::StagedDecode(*this) ||
                               (admission && admission->residentPlan != ResidentPlan::None);
        auto forEachRank = [&](auto &&prepare) {
            if (tp) {
                for (auto &rank : threadTpState->ranks) prepare(*rank);
            } else {
                prepare(*this);
            }
        };
        if (singleKv || (reuseIdle && !GetKVCacheInCPU())) {
            Qwen4CudaDeviceGuard guard;
            if (tp && threadTpState->devices.size() == 2 && !threadTpState->hybrid.hostMoe)
                FastllmWarmTP2P2PAllReduce();
            forEachRank([reuseIdle](Qwen4ExpModel &rank) {
                if (!rank.servingCache) return;
                const auto &cache = *rank.servingCache;
                // KVMem has no paged allocation on full-attention layers.
                const auto &layers = cache.layers;
                auto page = std::find_if(layers.begin(), layers.end(), [](const auto &layer) {
                    return layer.first && layer.first->dataDeviceIds.size() == 1;
                });
                if (page == layers.end()) return;
                const int device = page->first->dataDeviceIds.front();
                FastllmCudaSetDevice(device);
                FastllmCudaSyncDevice(device);
                size_t continuation = cache.continuedPrefillBytes;
                if (!reuseIdle) {
                    // The hybrid KVMem pool retains hot KV separately. Budget
                    // concurrent recurrent snapshots and the same HC scratch
                    // as the verifier, within the measured spare capacity.
                    int64_t stateBytes = 0;
                    for (const auto &layer : layers) {
                        if (layer.first && layer.second && layer.first->isLinearAttention &&
                            layer.first->dataDeviceIds == page->first->dataDeviceIds)
                            stateBytes += layer.first->GetBytes() + layer.second->GetBytes();
                    }
                    const int copies = int(cache.kvMemStorage.count(rank.block_cnt)) +
                        (rank.PrefixCacheEnabled() ? std::min(kInplaceKvMemRecords, RecurrentPrefixMaxRecords(1)) + 1 : 0);
                    const int64_t rows = std::clamp(rank.GetChunkedPrefillSize(), 0, rank.kvMemConfig.maxTokens);
                    const int64_t scratch = rank.HcPrefillScratchBytes(rows);
                    continuation = std::min(stateBytes * copies + scratch,
                        std::max<int64_t>(0, Qwen4KvAvailableBytes(device)));
                }
                rank.prefillReservation = TakeIdleCudaPrefillWorkspace(continuation);
                if (rank.prefillReservation)
                    std::printf("[Fastllm] Qwen4-Exp GPU %d: %.2f MiB of workspace for prefill allocations.\n",
                        device, rank.prefillReservation->Capacity() / 1048576.0);
            });
            if (tp) prefillReservation = threadTpState->ranks.front()->prefillReservation;
        }
        if (reservePrefillFirst) PreCaptureServingGraphs();
        if ((singleKv || (gpu && maxBatch > 1 && kvMemConfig.enabled && !GetKVCacheInCPU())) &&
            kvMemConfig.maxTokens > Qwen4KvMem::deviceIndexTokens)
            ReserveKvMemIndices();
#endif
        if (!threadTpState && threadTpRank < 0 && GetMoeCpuCacheBytes() &&
            std::any_of(weights.begin(), weights.end(), [](const auto &layer) {
                return layer.size() > 3 && layer[2] && layer[3] &&
                    layer[2]->isDiskWeight && layer[3]->isDiskWeight &&
                    layer[2]->dataType == DATA_GGUF_FORMAT && layer[3]->dataType == DATA_GGUF_FORMAT;
            })) {
            const uint64_t added = PreloadDiskMoeCache(weights);
            if (added) std::printf("[Fastllm] Qwen4 disk GGUF RAM preload: %.2f MiB within configured cache budget.\n",
                added / double(1ULL << 20));
        }
#if defined(__GLIBC__)
        if (threadTpState) malloc_trim(0);
#endif
        std::printf("finish.\n");
    }

    void Qwen4ExpModel::DumpTensorIfRequested(const std::string &name,
                                               const Data &data) const {
        const char *directory = Qwen4TensorDumpDirectory();
        if (!directory) {
            return;
        }
        const char *only = std::getenv("FASTLLM_QWEN4_DUMP_ONLY");
        if (only != nullptr && only[0] != '\0' && name != only) {
            return;
        }
        Data cpu;
        ToDataType(data, cpu, DataType::FLOAT32);
        cpu.ToDevice(DataDevice::CPU);
        std::string path = std::string(directory) + "/" + name + ".f32";
        std::ofstream stream(path, std::ios::binary | std::ios::trunc);
        if (!stream.good()) {
            return;
        }
        const int32_t rank = (int32_t)cpu.dims.size();
        stream.write(reinterpret_cast<const char *>(&rank), sizeof(rank));
        for (int dimension : cpu.dims) {
            int32_t value = dimension;
            stream.write(reinterpret_cast<const char *>(&value), sizeof(value));
        }
        stream.write(reinterpret_cast<const char *>(cpu.cpuData),
                     (std::streamsize)cpu.Count(0) * sizeof(float));
    }
}
