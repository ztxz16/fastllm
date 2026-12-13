//
// Created by huangyuyang on 8/2/24.
//

#include <cuda_profiler_api.h>
#include <cublas_v2.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdio.h>
#include <vector>
#include <chrono>
#include <condition_variable>
#include <cmath>
#include <cerrno>
#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <atomic>
#include <memory>
#include <limits>
#include <mutex>
#include <set>
#include <thread>
#include <stdexcept>

#include "fastllm-cuda.cuh"
#include "fastllm-multicuda.cuh"
#include "devices/cuda/qwen4-fusion-backend.h"
#include "devices/multicuda/ncclsubmitrendezvous.h"
#include "devices/multicuda/tp2prefill.h"
#include "devices/cuda/fastllm-cuda-fp8.h"
#ifndef USE_ROCM
#include "devices/multicuda/tp2mlppipeline.cuh"
#endif
#include "fastllm.h"
#include "utils.h"
#include "gguf.h"

#include "devices/cpu/alivethreadpool.h"
#include "devices/cpu/cpudevice.h"
#include "devices/cpu/computeutils.h"

#include <cuda_runtime.h>
#include <nccl.h>

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700 // support tensor core
#include "mma.h"
using namespace nvcuda;
#endif

#ifdef USE_ROCM
#include "fastllm-hip.h"
#endif

#define checkCudaErrors(message, val) showError(val, message, __FILE__, __LINE__)
extern void showError(cudaError_t result, char const* const message, const char* const file, int const line);

__global__ static void FastllmCudaPackMoeEpPacketKernel(
        uint8_t *packet, const uint8_t *hidden, size_t hiddenBytes,
        const uint8_t *indices, const uint8_t *scores, size_t routeBytes) {
    size_t id = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t routeOffset = (hiddenBytes + alignof(int32_t) - 1) & ~(size_t)(alignof(int32_t) - 1);
    size_t totalBytes = routeOffset + routeBytes * 2;
    if (id >= totalBytes) {
        return;
    }
    if (id < hiddenBytes) {
        packet[id] = hidden[id];
    } else if (id < routeOffset) {
        packet[id] = 0;
    } else if (id < routeOffset + routeBytes) {
        packet[id] = indices[id - routeOffset];
    } else {
        packet[id] = scores[id - routeOffset - routeBytes];
    }
}

void FastllmCudaPackMoeEpPacket(void *packet, const void *hidden, size_t hiddenBytes,
                               const int32_t *indices, const float *scores, int topk) {
    if (packet == nullptr || hidden == nullptr || indices == nullptr || scores == nullptr ||
        hiddenBytes == 0 || topk <= 0) {
        return;
    }
    size_t routeBytes = (size_t)topk * sizeof(int32_t);
    size_t routeOffset = (hiddenBytes + alignof(int32_t) - 1) & ~(size_t)(alignof(int32_t) - 1);
    size_t totalBytes = routeOffset + routeBytes * 2;
    int threads = 256;
    int blocks = (int)((totalBytes + threads - 1) / threads);
    FastllmCudaPackMoeEpPacketKernel<<<blocks, threads, 0, cudaStreamPerThread>>>(
        (uint8_t*)packet, (const uint8_t*)hidden, hiddenBytes,
        (const uint8_t*)indices, (const uint8_t*)scores, routeBytes);
    cudaError_t state = cudaGetLastError();
    checkCudaErrors("Error: CUDA error when packing MoE EP broadcast packet!", state);
}

cudaError_t FastllmCudaMemcpy2D(void* dst, size_t dpitch, const void* src,
    size_t spitch, size_t width, size_t height, cudaMemcpyKind type, 
    int dstDeviceId, int srcDeviceId) {
#if defined(USE_ROCM) && defined(USE_MI50_WORKAROUND)
    // MI50 的跨卡 2D D2D 拷贝可能出错，保留旧的 host staging 兼容路径。
    if (type == cudaMemcpyDeviceToDevice && srcDeviceId != dstDeviceId) {
        std::vector <uint8_t> hostBuffer(height * width);
        cudaSetDevice(srcDeviceId);
        cudaError_t workaroundState =
            cudaMemcpy2D(hostBuffer.data(), width, src, spitch, width, height, cudaMemcpyDeviceToHost);

        if (workaroundState == cudaSuccess) {
            cudaSetDevice(dstDeviceId);
            workaroundState = cudaMemcpy2D(dst, dpitch, hostBuffer.data(), width, width, height, cudaMemcpyHostToDevice);
        }

        cudaDeviceSynchronize();
        if (workaroundState != cudaSuccess) {
            checkCudaErrors("Error: CUDA error when memcpy2D!", workaroundState);
        }
        return workaroundState;
    }
#endif

    cudaError_t state = cudaSuccess;
    if (type == cudaMemcpyDeviceToDevice &&
        dstDeviceId == srcDeviceId) {
        cudaSetDevice(dstDeviceId);
        cudaStreamCaptureStatus captureStatus =
            cudaStreamCaptureStatusNone;
        state = cudaStreamIsCapturing(
            cudaStreamPerThread, &captureStatus);
        if (state == cudaSuccess &&
            captureStatus != cudaStreamCaptureStatusNone) {
            state = cudaMemcpy2DAsync(
                dst, dpitch, src, spitch, width, height,
                cudaMemcpyDeviceToDevice, cudaStreamPerThread);
            if (state != cudaSuccess) {
                checkCudaErrors(
                    "Error: CUDA error when async memcpy2D!", state);
            }
            return state;
        }
        if (state != cudaSuccess) {
            checkCudaErrors(
                "Error: CUDA error when checking memcpy2D capture status!",
                state);
            return state;
        }
    }
    if (type == cudaMemcpyDeviceToDevice) {
        cudaSetDevice(dstDeviceId);
        if (dstDeviceId != srcDeviceId) {
            state = cudaMemcpy2D(dst, dpitch, src, spitch,
                                 width, height, cudaMemcpyDeviceToDevice);
            if (state != cudaSuccess) {
                cudaGetLastError();
                state = cudaSuccess;
                size_t maxStagingBytes = 16 * 1024 * 1024;
                size_t chunkRows = std::max<size_t>(1, std::min(height, maxStagingBytes / std::max<size_t>(1, width)));
                std::vector<uint8_t> hostBuffer(chunkRows * width);
                for (size_t base = 0; base < height && state == cudaSuccess; base += chunkRows) {
                    size_t curRows = std::min(chunkRows, height - base);
                    cudaSetDevice(srcDeviceId);
                    for (size_t row = 0; row < curRows; row++) {
                        state = cudaMemcpy(hostBuffer.data() + row * width,
                                           (const uint8_t*)src + (base + row) * spitch,
                                           width, cudaMemcpyDeviceToHost);
                        if (state != cudaSuccess) {
                            break;
                        }
                    }
                    if (state == cudaSuccess) {
                        cudaSetDevice(dstDeviceId);
                        state = cudaMemcpy2D((uint8_t*)dst + base * dpitch, dpitch,
                                             hostBuffer.data(), width,
                                             width, curRows, cudaMemcpyHostToDevice);
                    }
                }
            }
        } else {
            state = cudaMemcpy2D(dst, dpitch, src, spitch, width, height, type);
        }
    } else {
        state = cudaMemcpy2D(dst, dpitch, src, spitch, width, height, type);
    }

#ifdef USE_ROCM
    cudaDeviceSynchronize();
#endif

    if (state != cudaSuccess) {
        checkCudaErrors("Error: CUDA error when memcpy2D!", state);
    }
    return state;
}

void FastllmCudaMemcpy2DDeviceToDeviceAuto(void * 	dst, size_t 	dpitch, const void * 	src,
    size_t 	spitch, size_t 	width, size_t 	height, int dstDeviceId, int srcDeviceId) {
    FastllmCudaMemcpy2D(dst, dpitch, src, spitch, width, height, cudaMemcpyDeviceToDevice, dstDeviceId, srcDeviceId);
}

void FastllmCudaSyncDevice(int deviceId) {
    cudaSetDevice(deviceId);
    cudaError_t state = cudaDeviceSynchronize();
    checkCudaErrors("Error: CUDA sync failed!", state);
}

std::map <int, std::string> specialDeviceIds = {
    {99999, "cpu"}
};

void SwitchDeviceAndGetInfos(int deviceId, std::string &specialId, int &mallocType) {
    specialId = "";
    if (specialDeviceIds.find(deviceId) == specialDeviceIds.end()) {
        cudaSetDevice(deviceId);
    } else {
        specialId = specialDeviceIds[deviceId];
    }
    mallocType = 1;
    if (specialId == "cpu") {
        mallocType = 0;
    }
}

/*
type: device type (0 for cpu, 1 for cuda)
*/
void *AutoMalloc(size_t size, int type) {
    if (type == 0) {
        return (void*)(new uint8_t[size]);
    } else {
        return (void*)FastllmCudaMalloc(size);
    }
}

cudaError_t AutoMemset(void *a, int value, size_t size, int type) {
    if (type == 0) {
        memset(a, value, size);
        return cudaSuccess;
    } else {
        return cudaMemset(a, value, size);
    }
}

cudaMemcpyKind GetCudaMemcpyType(int dstType, int srcType) {
    if (srcType == 0) {
        if (dstType == 0) {
            return cudaMemcpyHostToHost;
        } else {
            return cudaMemcpyHostToDevice;
        }
    } else {
        if (dstType == 0) {
            return cudaMemcpyDeviceToHost;
        } else {
            return cudaMemcpyDeviceToDevice;
        }
    }
}

std::vector <int> multiCudaCurrentDevices;
std::map <int, int> multiCudaCurrentRatios;
static std::set<int> multiCudaExplicitRatioDevices;

static bool FastllmMultiCudaLayerBalanceDisabled() {
    const char *env = std::getenv("FASTLLM_DISABLE_MULTICUDA_LAYER_BALANCE");
    if (env == nullptr || env[0] == '\0') {
        return false;
    }
    std::string value(env);
    std::transform(value.begin(), value.end(), value.begin(), [](unsigned char c) {
        return (char)std::tolower(c);
    });
    return value != "0" && value != "false" && value != "off";
}

static bool ParseIntAt(const std::string &s, size_t pos, int &value) {
    if (pos >= s.size() || !std::isdigit((unsigned char)s[pos])) {
        return false;
    }
    long long v = 0;
    while (pos < s.size() && std::isdigit((unsigned char)s[pos])) {
        v = v * 10 + (s[pos] - '0');
        if (v > 1000000000LL) {
            return false;
        }
        pos++;
    }
    value = (int)v;
    return true;
}

static int ParseLayerIdFromWeightName(const std::string &name) {
    static const char *tags[] = {
        "layers.", "layer.", "blocks.", "block.", "h."
    };
    for (const char *tag : tags) {
        size_t tagLen = strlen(tag);
        size_t pos = 0;
        while ((pos = name.find(tag, pos)) != std::string::npos) {
            int layer = -1;
            if (ParseIntAt(name, pos + tagLen, layer)) {
                return layer;
            }
            pos += tagLen;
        }
    }
    return -1;
}

static bool MultiCudaDevicesHaveExplicitRatios(const std::vector<int> &devices) {
    if (devices.empty() || multiCudaExplicitRatioDevices.empty()) {
        return false;
    }
    for (int device : devices) {
        if (multiCudaExplicitRatioDevices.find(device) == multiCudaExplicitRatioDevices.end()) {
            return false;
        }
    }
    return true;
}

static bool MultiCudaLayerBalanceCanRotate(const std::vector<int> &devices,
                                           bool explicitDeviceRatios) {
    if (devices.size() <= 1 || FastllmMultiCudaLayerBalanceDisabled()) {
        return false;
    }
    if (explicitDeviceRatios || MultiCudaDevicesHaveExplicitRatios(devices)) {
        return false;
    }
    for (int device : devices) {
        if (specialDeviceIds.find(device) != specialDeviceIds.end()) {
            return false;
        }
    }
    int firstRatio = -1;
    for (int device : devices) {
        auto it = multiCudaCurrentRatios.find(device);
        int ratio = it == multiCudaCurrentRatios.end() ? 1 : std::max(0, it->second);
        if (firstRatio < 0) {
            firstRatio = ratio;
        } else if (ratio != firstRatio) {
            return false;
        }
    }
    return true;
}

static int FindFirstRangeOwnerIndex(const DivisionScheme &scheme, const std::vector<int> &devices) {
    bool found = false;
    int bestStart = 0;
    int bestIndex = -1;
    for (int i = 0; i < (int)devices.size(); i++) {
        auto it = scheme.find(devices[i]);
        if (it == scheme.end()) {
            continue;
        }
        for (auto &range : it->second) {
            if (range.second <= range.first) {
                continue;
            }
            if (!found || range.first < bestStart ||
                (range.first == bestStart && i < bestIndex)) {
                found = true;
                bestStart = range.first;
                bestIndex = i;
            }
        }
    }
    return bestIndex;
}

void BalanceMultiCudaDivisionSchemeByLayer(const std::string &weightName,
                                           const std::vector<int> &devices,
                                           DivisionScheme &scheme,
                                           bool explicitDeviceRatios) {
    if (!MultiCudaLayerBalanceCanRotate(devices, explicitDeviceRatios)) {
        return;
    }
    int layer = ParseLayerIdFromWeightName(weightName);
    if (layer < 0) {
        return;
    }
    int shift = layer % (int)devices.size();
    if (shift == 0) {
        return;
    }

    int firstOwner = FindFirstRangeOwnerIndex(scheme, devices);
    if (firstOwner != 0) {
        return;
    }

    DivisionScheme original = scheme;
    DivisionScheme rotated;
    std::set<int> deviceSet(devices.begin(), devices.end());
    for (int device : devices) {
        rotated[device];
    }
    for (int i = 0; i < (int)devices.size(); i++) {
        int srcDevice = devices[i];
        int dstDevice = devices[(i + shift) % (int)devices.size()];
        auto it = original.find(srcDevice);
        if (it != original.end()) {
            rotated[dstDevice] = it->second;
        }
    }
    for (auto &it : original) {
        if (deviceSet.find(it.first) == deviceSet.end()) {
            rotated[it.first] = it.second;
        }
    }
    scheme.swap(rotated);
}

void BalanceMultiCudaPairedHalfDivisionSchemeSizesByLayer(const std::string &weightName,
                                                          const std::vector<int> &devices,
                                                          DivisionScheme &scheme,
                                                          int mid,
                                                          bool explicitDeviceRatios) {
    if (!MultiCudaLayerBalanceCanRotate(devices, explicitDeviceRatios) || mid <= 0) {
        return;
    }
    int layer = ParseLayerIdFromWeightName(weightName);
    if (layer < 0) {
        return;
    }
    int shift = layer % (int)devices.size();
    if (shift == 0) {
        return;
    }

    std::vector<int> sizes(devices.size(), 0);
    int total = 0;
    for (int i = 0; i < (int)devices.size(); i++) {
        auto it = scheme.find(devices[i]);
        if (it == scheme.end()) {
            continue;
        }
        for (auto &range : it->second) {
            int l = std::max(0, std::min(mid, range.first));
            int r = std::max(0, std::min(mid, range.second));
            if (l < r) {
                sizes[i] += r - l;
                total += r - l;
            }
        }
    }
    if (total != mid) {
        return;
    }

    std::vector<int> rotatedSizes(devices.size(), 0);
    for (int i = 0; i < (int)devices.size(); i++) {
        rotatedSizes[(i + shift) % (int)devices.size()] = sizes[i];
    }

    DivisionScheme rotated;
    int offset = 0;
    for (int i = 0; i < (int)devices.size(); i++) {
        int device = devices[i];
        int len = rotatedSizes[i];
        rotated[device];
        if (len > 0) {
            rotated[device].push_back({offset, offset + len});
            rotated[device].push_back({mid + offset, mid + offset + len});
        }
        offset += len;
    }
    if (offset == mid) {
        scheme.swap(rotated);
    }
}

static void BalanceDivisionSchemeByLayer(const fastllm::Data &weight,
                                         const std::vector<int> &devices,
                                         DivisionScheme &scheme,
                                         bool explicitDeviceRatios) {
    BalanceMultiCudaDivisionSchemeByLayer(weight.name, devices, scheme, explicitDeviceRatios);
}

void FastllmMultiCudaSetDevice(std::vector <int> ids) {
    multiCudaCurrentDevices = ids;
}

void FastllmMultiCudaSetDeviceRatio(std::map <int, int> &deviceRatio) {
    multiCudaCurrentRatios = deviceRatio;
    multiCudaExplicitRatioDevices.clear();
    for (auto &it : deviceRatio) {
        multiCudaExplicitRatioDevices.insert(it.first);
    }
}

void FastllmGetMulticudaDeviceAndRatio(std::vector <int> &devices, std::map <int, int> &ratios, bool noSpecial) {
    devices.clear();
    ratios.clear();
    for (int i : multiCudaCurrentDevices) {
        if (noSpecial == false || specialDeviceIds.find(i) == specialDeviceIds.end()) {
            devices.push_back(i);
            ratios[i] = multiCudaCurrentRatios.find(i) != multiCudaCurrentRatios.end() ? multiCudaCurrentRatios[i] : 1;
        }
    }
}

// 将total个计算任务切分
// 若当前有x个设备，返回一个长度为(x + 1)的vector，第i个设备执行任务[ret[i], ret[i + 1])
std::vector <int> FastllmMultiCudaGetSplitPoints(std::vector <int> &multiCudaCurrentDevices, 
                                std::map <int, int> &multiCudaCurrentRatios, int total, int unit = 1) {
    int deviceNum = multiCudaCurrentDevices.size();
    std::vector <int> ret;
    if (deviceNum <= 0) {
        return ret;
    }
    if (total <= 0) {
        ret.resize(deviceNum + 1, 0);
        return ret;
    }
    unit = std::max(1, total > 0 ? std::min(unit, total) : unit);
    int nodes = total / unit;
    int totalRatio = 0;
    if (multiCudaCurrentRatios.size() > 0) {
        for (auto &it : multiCudaCurrentRatios) {
            totalRatio += std::max(0, it.second);
        }
    }
    if (totalRatio <= 0) {
        totalRatio = deviceNum;
    }

    std::vector<int> ratios(deviceNum, 1);
    std::vector<int> units(deviceNum, 0);
    std::vector<long long> remainders(deviceNum, 0);
    int usedNodes = 0;
    for (int i = 0; i < deviceNum; i++) {
        auto ratioIt = multiCudaCurrentRatios.find(multiCudaCurrentDevices[i]);
        ratios[i] = ratioIt == multiCudaCurrentRatios.end() ? 1 : std::max(0, ratioIt->second);
        long long scaled = (long long)nodes * ratios[i];
        units[i] = (int)(scaled / totalRatio);
        remainders[i] = scaled % totalRatio;
        usedNodes += units[i];
    }
    while (usedNodes < nodes) {
        int best = 0;
        for (int i = 1; i < deviceNum; i++) {
            if (remainders[i] > remainders[best] ||
                (remainders[i] == remainders[best] && ratios[i] > ratios[best])) {
                best = i;
            }
        }
        units[best]++;
        remainders[best] = -1;
        usedNodes++;
    }

    int cur = 0;
    for (int i = 0; i < deviceNum; i++) {
        int now = units[i] * unit;
        int end = (i == deviceNum - 1 ? total : cur + now);
        ret.push_back(cur);
        if (i == deviceNum - 1) {
            ret.push_back(end);
        }
        cur = end;
    }
    return ret;
}

static int GcdInt(int a, int b) {
    a = a < 0 ? -a : a;
    b = b < 0 ? -b : b;
    while (b != 0) {
        int t = a % b;
        a = b;
        b = t;
    }
    return a == 0 ? 1 : a;
}

static int LcmInt(int a, int b) {
    a = std::max(1, a);
    b = std::max(1, b);
    return a / GcdInt(a, b) * b;
}

static bool IsGGUFTensor(const fastllm::Data &data) {
    return data.dataType == fastllm::DataType::DATA_GGUF_FORMAT && data.ggmlType >= 0;
}

static int GetGGUFBlockSize(const fastllm::Data &data) {
    return IsGGUFTensor(data) ? (int)ggml_blck_size((ggml_type)data.ggmlType) : 1;
}

static size_t GetGGUFRowBytes(const fastllm::Data &data, int columns) {
    int blockSize = GetGGUFBlockSize(data);
    fastllm::AssertInFastLLM(blockSize > 0 && columns % blockSize == 0,
                             "GGUF split requires aligned columns, got " + std::to_string(columns) +
                             " for block size " + std::to_string(blockSize) + ".\n");
    return ggml_row_size((ggml_type)data.ggmlType, columns);
}

static bool IsRowContiguousNumaGateUpSource(const fastllm::Data &data) {
    if (data.tpPackType != fastllm::TP_PACK_GATEUP || data.numasData.empty()) {
        return false;
    }
    if (IsGGUFTensor(data)) {
        return true;
    }
    return data.dataType == fastllm::DataType::FLOAT32 ||
           data.dataType == fastllm::DataType::BFLOAT16 ||
           data.dataType == fastllm::DataType::FLOAT16 ||
           data.dataType == fastllm::DataType::FP8_E4M3_BLOCK_128 ||
           data.dataType == fastllm::DataType::FP8_E4M3_PERCHANNEL;
}

static size_t GetRowContiguousNumaGateUpRowBytes(const fastllm::Data &data, int columns) {
    return IsGGUFTensor(data) ? GetGGUFRowBytes(data, columns)
                              : fastllm::GetDataBytes(data.dataType, 1, columns);
}

static int GetMultiCudaSplitUnit(const fastllm::Data &data, int splitAxis) {
    int unit = data.groupCnt <= 0 ? 128 : data.groupCnt;
    if (data.dataType == fastllm::DataType::FP8_E4M3) {
        int blockSize = splitAxis == 0 ? data.blockK : data.blockM;
        if (blockSize > 0) {
            unit = blockSize;
        }
    } else if (data.dataType == fastllm::DataType::FP8_E4M3_BLOCK_128) {
        unit = 128;
    }
    if (data.dataType == fastllm::DataType::NVFP4) {
        if (data.blockK > 0) {
            unit = LcmInt(unit, data.blockK);
        }
        if (data.blockM > 0) {
            unit = LcmInt(unit, data.blockM);
        }
    }
    if (IsGGUFTensor(data)) {
        unit = LcmInt(unit, GetGGUFBlockSize(data));
    }
    if (data.tpSplitUnit > 0) {
        unit = LcmInt(unit, data.tpSplitUnit);
    }
    return std::max(1, unit);
}

static int GetGGUFHeadSplitUnit(const fastllm::Data &data, int widthPerHead) {
    if (!IsGGUFTensor(data)) {
        return 1;
    }
    int blockSize = GetGGUFBlockSize(data);
    int gcd = GcdInt(blockSize, std::max(1, widthPerHead));
    return std::max(1, blockSize / gcd);
}

static void SetLocalQKVPackMeta(fastllm::Data *local, const fastllm::Data &weight,
                                const std::vector<std::pair<int, int> > &div) {
    if (local == nullptr || weight.tpPackType != fastllm::TP_PACK_QKV) {
        return;
    }
    int headDim = std::max(1, weight.tpHeadDim);
    int qWidth = weight.tpQHeads * headDim;
    int kvWidth = weight.tpKVHeads * headDim;
    int qRows = 0, kRows = 0, vRows = 0;
    for (auto &range : div) {
        if (range.first >= 0 && range.second <= qWidth) {
            qRows += range.second - range.first;
        } else if (range.first >= qWidth && range.second <= qWidth + kvWidth) {
            kRows += range.second - range.first;
        } else if (range.first >= qWidth + kvWidth && range.second <= qWidth + 2 * kvWidth) {
            vRows += range.second - range.first;
        }
    }
    if (qRows > 0 && kRows > 0 && kRows == vRows &&
        qRows % headDim == 0 && kRows % headDim == 0) {
        local->tpQHeads = qRows / headDim;
        local->tpKVHeads = kRows / headDim;
        local->tpHeadDim = headDim;
    }
}

static void InitMultiCudaLocalTensorMeta(const fastllm::Data &src, fastllm::Data &dst) {
    dst.name = src.name;
    dst.isModelWeight = src.isModelWeight;
    dst.directMemory = src.directMemory;
    dst.cudaRepackSource = src.cudaRepackSource;
    dst.group = src.group;
    dst.groupCnt = src.groupCnt;
    dst.blockK = src.blockK;
    dst.blockM = src.blockM;
    // NVFP4_BLOCK_16 stores its block scales inline.  Its scales vector only
    // carries the tensor-level dequant multipliers needed when preparing the
    // Marlin layout, so every tensor-parallel shard must retain that metadata.
    // Shape-dependent scale arrays for other formats are split below instead.
    if (src.dataType == fastllm::DataType::NVFP4_BLOCK_16 ||
        src.dataType == fastllm::DataType::NVFP4_BLOCK_16_E4M3) {
        dst.scales = src.scales;
    }
    dst.perChannelAxis = src.perChannelAxis;
    dst.isBasaltWeight = src.isBasaltWeight;
    dst.isGGUFData = src.isGGUFData || src.dataType == fastllm::DataType::DATA_GGUF_FORMAT;
    dst.ggmlType = src.ggmlType;
    dst.IsRepacked = src.IsRepacked;
    dst.disableGGUFRepack = src.disableGGUFRepack;
    dst.forceGGUFFp32Dequant = src.forceGGUFFp32Dequant;
    dst.tpLinearType = src.tpLinearType;
    dst.tpPackType = src.tpPackType;
    dst.tpQHeads = src.tpQHeads;
    dst.tpKVHeads = src.tpKVHeads;
    dst.tpHeadDim = src.tpHeadDim;
    dst.tpSplitUnit = src.tpSplitUnit;
}

static fastllm::Data *CreateMultiCudaLocalTensor(const fastllm::Data &src, const std::vector <int> &dims) {
    fastllm::Data *local = nullptr;
    if (dims.empty()) {
        local = new fastllm::Data(src.dataType);
    } else if (src.dataType == fastllm::DataType::DATA_GGUF_FORMAT) {
        fastllm::AssertInFastLLM(src.ggmlType >= 0,
                                 "GGUF tensor \"" + src.name + "\" is missing ggmlType when creating multicuda local tensor.\n");
        local = new fastllm::Data(src.dataType, src.ggmlType, dims);
    } else {
        local = new fastllm::Data(src.dataType, dims);
    }
    InitMultiCudaLocalTensorMeta(src, *local);
    return local;
}

static void ClearGGUFExtraCudaCaches(fastllm::Data &data) {
#ifdef USE_CUDA
    if (!IsGGUFTensor(data)) {
        return;
    }
    for (void *ptr : data.extraCudaData) {
        if (ptr != nullptr) {
            FastllmCudaFree(ptr);
        }
    }
    for (void *ptr : data.extraCudaHalfData) {
        if (ptr != nullptr) {
            FastllmCudaFree(ptr);
        }
    }
#endif
    data.extraCudaData.clear();
    data.extraCudaHalfData.clear();
}

static void ResetMultiDeviceData(fastllm::Data &data) {
    if (!data.multiDeviceData) {
        data.ClearTensorParallelLayout();
        return;
    }
    for (auto &it : data.multiDeviceDatas) {
        delete it.second;
    }
    data.multiDeviceDatas.clear();
    data.multiDeviceData = false;
    data.ClearTensorParallelLayout();
}

static void ReleaseMultiCudaSplitSource(fastllm::Data &weight) {
    if (!weight.multiDeviceData) {
        return;
    }
    // Preserve SplitMultiCudaWeight's previous behavior for temporary tensors
    // as well as model weights, while also returning the vector capacity.
    std::vector<int>().swap(weight.weightSum);
    if (!weight.isModelWeight) {
        return;
    }

    // SplitMultiCudaWeight gives every requested device an owned local tensor.
    // Keeping the original host allocation after that point doubles the packed
    // weight storage during tensor-parallel inference.  The parent Data remains
    // as logical metadata and owns the local tensors, but no longer needs its
    // source payload.
    if (weight.cpuData != nullptr) {
        if (!weight.isFake) {
#ifdef USE_MMAP
            if (weight.mapFile == nullptr) {
                delete[] weight.cpuData;
            }
#else
            delete[] weight.cpuData;
#endif
        }
        weight.cpuData = nullptr;
    }
    weight.mapFile.reset();

    // INT4_GROUP metadata is copied into the local shards below.  In
    // particular, asymmetric group-32 checkpoints otherwise retain a full
    // scales/mins/zeros triplet in the parent in addition to all shard-local
    // copies.
    if (weight.dataType == fastllm::DataType::INT4_GROUP) {
        std::vector<float>().swap(weight.scales);
        std::vector<float>().swap(weight.mins);
        std::vector<int>().swap(weight.zeros);
        std::vector<fastllm::LowBitConfig>().swap(weight.perChannelsConfigs);
    }
}

void CopyToMultiDevices(fastllm::Data &data, std::vector <int> devices, bool copyData) {
    if (data.multiDeviceData) {
        return;
    }
    data.multiDeviceData = true;
    int oriId = FastllmCudaGetDevice();

    if (copyData) {
        bool srcOnGpu = (data.dataDevice == fastllm::DataDevice::CUDA && data.cudaData != nullptr);
        int srcDevice = srcOnGpu ? GetPointerDeviceId(data.cudaData) : -1;
        if (srcOnGpu && srcDevice < 0) {
            srcDevice = data.dataDeviceIds.empty() ? FastllmCudaGetDevice() : data.dataDeviceIds[0];
        }

        if (srcOnGpu) {
            uint64_t bytes = data.GetBytes();
            for (int device : devices) {
                FastllmCudaSetDevice(device);
                auto *local = CreateMultiCudaLocalTensor(data, data.dims);
                local->dataDevice = fastllm::DataDevice::CUDA;
                local->dataDeviceIds = {device};
                if (!data.expansionDims.empty() && data.expansionSize > 0) {
                    // Cache tensors often have logical dims smaller than their backing
                    // allocation.  Preserve that layout: data.GetBytes() follows the
                    // expanded strides, so allocating only the logical shape would make
                    // the replication copy overrun the local allocation.
                    local->strides = data.strides;
                    local->expansionDims = data.expansionDims;
                    local->MallocSpace(data.expansionSize, false);
                } else {
                    local->Allocate(false);
                }
                fastllm::AssertInFastLLM(local->expansionBytes >= bytes,
                                         "MultiCuda replicated tensor allocation is smaller than its source layout.\n");

                if (device == srcDevice) {
                    FastllmCudaCopyFromDeviceToDevice(local->cudaData, data.cudaData, bytes);
                } else {
                    FastllmCudaMemcpyBetweenDevices(device, local->cudaData,
                                                     srcDevice, data.cudaData, bytes);
                }

                local->group = data.group;
                local->groupCnt = data.groupCnt;
                local->scales = data.scales;
                local->mins = data.mins;
                local->zeros = data.zeros;
                local->halfScales = data.halfScales;
                data.multiDeviceDatas[device] = local;
            }
        } else {
            data.ToDevice(fastllm::DataDevice::CPU);
            fastllm::AssertInFastLLM(
                data.dims.empty() || data.Count(0) == 0 || data.cpuData != nullptr,
                "CopyToMultiDevices cannot replicate a metadata-only tensor without a payload.\n");
            for (int device : devices) {
                int mallocType = 0;
                std::string specialId = "";
                SwitchDeviceAndGetInfos(device, specialId, mallocType);
                fastllm::DataDevice dataDevice = (mallocType == 0 ? fastllm::DataDevice::CPU :fastllm::DataDevice::CUDA);

                data.multiDeviceDatas[device] = new fastllm::Data();
                data.multiDeviceDatas[device]->CopyFrom(data);
                InitMultiCudaLocalTensorMeta(data, *data.multiDeviceDatas[device]);
                data.multiDeviceDatas[device]->ToDevice(dataDevice, std::vector <int> {device});
                data.multiDeviceDatas[device]->dataDeviceIds = {device};

                data.multiDeviceDatas[device]->group = data.group;
                data.multiDeviceDatas[device]->groupCnt = data.groupCnt;
                data.multiDeviceDatas[device]->scales = data.scales;
                data.multiDeviceDatas[device]->mins = data.mins;
                data.multiDeviceDatas[device]->zeros = data.zeros;
                data.multiDeviceDatas[device]->halfScales = data.halfScales;
            }
        }
    } else {
        for (int device : devices) {
            int mallocType = 0;
            std::string specialId = "";
            SwitchDeviceAndGetInfos(device, specialId, mallocType);
            fastllm::DataDevice dataDevice = (mallocType == 0 ? fastllm::DataDevice::CPU :fastllm::DataDevice::CUDA);
            data.multiDeviceDatas[device] = CreateMultiCudaLocalTensor(data, data.dims);
            data.multiDeviceDatas[device]->dataDevice = dataDevice;
            data.multiDeviceDatas[device]->dataDeviceIds = {device};
        }
    }
    FastllmCudaSetDevice(oriId);
}

void PrepareMultiCudaReplicatedData(fastllm::Data &data, std::vector <int> devices, bool copyData) {
    if (data.IsTensorParallelReplicated() && data.multiDeviceData) {
        return;
    }
    auto oriDevice = data.dataDevice;
    auto oriDeviceIds = data.dataDeviceIds;
    ResetMultiDeviceData(data);
    CopyToMultiDevices(data, devices, copyData);
    if (copyData && oriDevice == fastllm::DataDevice::CUDA) {
        data.ToDevice(oriDevice, oriDeviceIds, true);
    }
    data.tpLayout = fastllm::TP_LAYOUT_REPLICATED;
    data.tpAxis = -1;
    data.tpGlobalDims = data.dims;
}

void PrepareMultiCudaShardedData(fastllm::Data &data, std::vector <int> devices,
    const std::vector <int> &globalDims, int axis, DivisionScheme divisionScheme) {
    ResetMultiDeviceData(data);
    data.multiDeviceData = true;
    data.tpLayout = fastllm::TP_LAYOUT_SHARDED;
    data.tpAxis = axis;
    data.tpGlobalDims = globalDims;
    data.tpRanges = divisionScheme;
    data.dataDevice = fastllm::DataDevice::CUDA;
    data.dataDeviceIds = devices;
    data.Resize(globalDims);
    int oriId = FastllmCudaGetDevice();
    for (int device : devices) {
        int mallocType = 0;
        std::string specialId = "";
        SwitchDeviceAndGetInfos(device, specialId, mallocType);
        fastllm::DataDevice dataDevice = (mallocType == 0 ? fastllm::DataDevice::CPU : fastllm::DataDevice::CUDA);
        std::vector <int> localDims = globalDims;
        int len = 0;
        for (auto &range : divisionScheme[device]) {
            len += range.second - range.first;
        }
        localDims[axis] = len;
        data.multiDeviceDatas[device] = CreateMultiCudaLocalTensor(data, localDims);
        data.multiDeviceDatas[device]->dataDevice = dataDevice;
        data.multiDeviceDatas[device]->dataDeviceIds = {device};
    }
    data.cudaData = nullptr;
    FastllmCudaSetDevice(oriId);
}

DivisionScheme BuildMultiCudaRowSplitScheme(fastllm::Data &weight, std::vector <int> &devices, std::map <int, int> &ratios) {
    DivisionScheme divisionScheme;
    if (weight.tpPackType == fastllm::TP_PACK_QKV) {
        int kvHeads = weight.tpKVHeads;
        int qHeads = weight.tpQHeads;
        int headDim = weight.tpHeadDim;
        int group = qHeads / kvHeads;
        int qWidth = qHeads * headDim;
        int kvWidth = kvHeads * headDim;
        int headUnit = GetGGUFHeadSplitUnit(weight, group * headDim);
        fastllm::AssertInFastLLM(kvHeads > 0 && qHeads > 0 && headDim > 0 && qHeads % kvHeads == 0,
                                 "QKV tensor parallel requires valid q/kv head metadata.\n");
        fastllm::AssertInFastLLM(!IsGGUFTensor(weight) || kvHeads % headUnit == 0,
                                 "GGUF QKV tensor parallel requires kv heads aligned to head unit " +
                                 std::to_string(headUnit) + ".\n");
        if ((int)devices.size() > kvHeads) {
            fastllm::AssertInFastLLM(!IsGGUFTensor(weight),
                                     "GGUF QKV tensor parallel doesn't support splitting one KV head across devices.\n");
            fastllm::AssertInFastLLM((int)devices.size() <= qHeads,
                                     "QKV tensor parallel has more devices than query heads.\n");
            int offset = 0;
            for (int kv = 0; kv < kvHeads; kv++) {
                int leftDevices = (int)devices.size() - offset;
                int leftGroups = kvHeads - kv;
                int take = (leftDevices + leftGroups - 1) / leftGroups;
                std::vector<int> groupDevices;
                std::map<int, int> groupRatios;
                for (int j = 0; j < take; j++) {
                    int deviceId = devices[offset + j];
                    groupDevices.push_back(deviceId);
                    groupRatios[deviceId] = ratios.find(deviceId) == ratios.end() ? 1 : ratios[deviceId];
                }
                std::vector<int> qPoints = FastllmMultiCudaGetSplitPoints(groupDevices, groupRatios, group, 1);
                for (int j = 0; j < take; j++) {
                    int deviceId = groupDevices[j];
                    int qSt = kv * group + qPoints[j];
                    int qEnd = kv * group + qPoints[j + 1];
                    fastllm::AssertInFastLLM(qSt < qEnd && qEnd <= (kv + 1) * group,
                                             "QKV tensor parallel got invalid query head split.\n");
                    divisionScheme[deviceId].push_back({qSt * headDim, qEnd * headDim});
                    divisionScheme[deviceId].push_back({qWidth + kv * headDim, qWidth + (kv + 1) * headDim});
                    divisionScheme[deviceId].push_back({qWidth + kvWidth + kv * headDim,
                                                        qWidth + kvWidth + (kv + 1) * headDim});
                }
                offset += take;
            }
            return divisionScheme;
        }

        std::vector <int> points = FastllmMultiCudaGetSplitPoints(devices, ratios, kvHeads, headUnit);
        for (int i = 0; i < devices.size(); i++) {
            int deviceId = devices[i];
            int st = points[i], end = points[i + 1];
            divisionScheme[deviceId].push_back({st * group * headDim, end * group * headDim});
            divisionScheme[deviceId].push_back({qWidth + st * headDim, qWidth + end * headDim});
            divisionScheme[deviceId].push_back({qWidth + kvWidth + st * headDim, qWidth + kvWidth + end * headDim});
        }
        return divisionScheme;
    }

    if (weight.tpPackType == fastllm::TP_PACK_GATEUP) {
        int mid = weight.dims[0] / 2;
        int unit = GetMultiCudaSplitUnit(weight, 0);
        fastllm::AssertInFastLLM(!IsGGUFTensor(weight) || mid % unit == 0,
                                 "GGUF GateUp tensor parallel requires aligned split unit " +
                                 std::to_string(unit) + ".\n");
        std::vector <int> points = FastllmMultiCudaGetSplitPoints(devices, ratios, mid, unit);
        for (int i = 0; i < devices.size(); i++) {
            int deviceId = devices[i];
            int st = points[i], end = points[i + 1];
            divisionScheme[deviceId].push_back({st, end});
            divisionScheme[deviceId].push_back({mid + st, mid + end});
        }
        return divisionScheme;
    }

    int unit = GetMultiCudaSplitUnit(weight, 0);
    fastllm::AssertInFastLLM(!IsGGUFTensor(weight) || weight.dims[0] % unit == 0,
                             "GGUF row split requires aligned split unit " + std::to_string(unit) + ".\n");
    std::vector <int> points = FastllmMultiCudaGetSplitPoints(devices, ratios, weight.dims[0], unit);
    for (int i = 0; i < devices.size(); i++) {
        divisionScheme[devices[i]].push_back({points[i], points[i + 1]});
    }
    return divisionScheme;
}

DivisionScheme BuildMultiCudaColumnSplitScheme(fastllm::Data &weight, std::vector <int> &devices, std::map <int, int> &ratios) {
    DivisionScheme divisionScheme;
    fastllm::AssertInFastLLM(weight.dims.size() == 2,
                             "Column split requires 2D weight \"" + weight.name + "\".\n");
    int unit = GetMultiCudaSplitUnit(weight, 1);
    fastllm::AssertInFastLLM(!IsGGUFTensor(weight) || weight.dims[1] % unit == 0,
                             "GGUF column split requires aligned split unit " + std::to_string(unit) + ".\n");
    std::vector <int> points = FastllmMultiCudaGetSplitPoints(devices, ratios, weight.dims[1], unit);
    for (int i = 0; i < devices.size(); i++) {
        divisionScheme[devices[i]].push_back({points[i], points[i + 1]});
    }
    return divisionScheme;
}

bool SplitMultiCudaWeight(fastllm::Data &weight, fastllm::Data &bias, 
                    std::vector <int> &multiCudaCurrentDevices, DivisionScheme &divisionScheme, int splitAxis,
                    bool explicitDeviceRatios, bool directLocalMemory) {
    int deviceNum = multiCudaCurrentDevices.size();
    int rootDevice = deviceNum > 0 ? multiCudaCurrentDevices[0] : 0;
    BalanceDivisionSchemeByLayer(weight, multiCudaCurrentDevices, divisionScheme, explicitDeviceRatios);
    auto hasRequestedLocalTensors = [&]() {
        if (!weight.multiDeviceData) {
            return false;
        }
        for (int deviceId : multiCudaCurrentDevices) {
            auto weightIt = weight.multiDeviceDatas.find(deviceId);
            if (weightIt == weight.multiDeviceDatas.end() || weightIt->second == nullptr) {
                return false;
            }
            if (bias.multiDeviceData || bias.dims.size() > 0) {
                auto biasIt = bias.multiDeviceDatas.find(deviceId);
                if (biasIt == bias.multiDeviceDatas.end() || biasIt->second == nullptr) {
                    return false;
                }
            }
        }
        return true;
    };
    if (hasRequestedLocalTensors()) {
        return true;
    }
    fastllm::AssertInFastLLM(weight.dataType != fastllm::DataType::DATA_GGUF_FORMAT || weight.ggmlType >= 0,
                             "GGUF weight \"" + weight.name + "\" is missing ggmlType before multicuda split.\n");
    bool useCpuWeightSource = weight.cpuData != nullptr;
    if (!useCpuWeightSource &&
        (weight.dataDevice != fastllm::DataDevice::CUDA || weight.cudaData == nullptr ||
         weight.dataDeviceIds.size() == 0 || weight.dataDeviceIds[0] != rootDevice)) {
        weight.ToDevice(fastllm::DataDevice::CUDA, {rootDevice}, true);
        if (weight.cudaData == nullptr) {
            fastllm::ErrorInFastLLM("SplitMultiCudaWeight failed to move weight \"" + weight.name +
                                    "\" to CUDA root device " + std::to_string(rootDevice) + ".\n");
        }
    }
    void *sourceWeightData = useCpuWeightSource ? (void*)weight.cpuData : weight.cudaData;
    int sourceWeightType = useCpuWeightSource ? 0 : 1;
    if (bias.dims.size() > 0 &&
        (bias.dataDevice != fastllm::DataDevice::CUDA || bias.cudaData == nullptr ||
         bias.dataDeviceIds.size() == 0 || bias.dataDeviceIds[0] != rootDevice)) {
        bias.ToDevice(fastllm::DataDevice::CUDA, {rootDevice}, true);
        if (bias.cudaData == nullptr) {
            fastllm::ErrorInFastLLM("SplitMultiCudaWeight failed to move bias \"" + bias.name +
                                    "\" to CUDA root device " + std::to_string(rootDevice) + ".\n");
        }
    }

    for (int i = 0; i < deviceNum; i++) {
        if (specialDeviceIds.find(multiCudaCurrentDevices[i]) == specialDeviceIds.end()) {
            cudaSetDevice(multiCudaCurrentDevices[i]);
        } 
        for (int j = 0; j < deviceNum; j++) {
            if (i != j) {
                if (specialDeviceIds.find(multiCudaCurrentDevices[j]) == specialDeviceIds.end()) {
                    int canPeerAccess = 0;
                    cudaError_t peerState = cudaDeviceCanAccessPeer(&canPeerAccess,
                                                                    multiCudaCurrentDevices[i],
                                                                    multiCudaCurrentDevices[j]);
                    if (peerState == cudaSuccess && canPeerAccess) {
                        peerState = cudaDeviceEnablePeerAccess(multiCudaCurrentDevices[j], 0);
                        if (peerState == cudaErrorPeerAccessAlreadyEnabled) {
                            cudaGetLastError();
                        }
                    }
                }
            }
        }
    }
    cudaSetDevice(rootDevice);

    if (weight.multiDeviceData) {
        return true;
    }
    bool hasBias = bias.dims.size() > 0;
    weight.multiDeviceData = true;
    bias.multiDeviceData = true;
    int k = weight.dims[0], m = weight.dims[1];
    const size_t kSize = static_cast<size_t>(k);
    const size_t mSize = static_cast<size_t>(m);
    const size_t unitSize = static_cast<size_t>(weight.unitSize);
    const size_t unitSizeDiv = static_cast<size_t>(weight.unitSizeDiv);
    const auto packedByteCount = [unitSize, unitSizeDiv] (size_t rows, size_t cols) -> size_t {
        return rows * cols * unitSize / unitSizeDiv;
    };
    const size_t biasBytes = kSize * sizeof(float);
    cudaError_t state = cudaSuccess;
    float *cudaBiasData = nullptr;
    if (hasBias) {
        cudaBiasData = (float*)FastllmCudaMalloc(biasBytes);
        if (cudaBiasData == nullptr) {
            fastllm::ErrorInFastLLM("SplitMultiCudaWeight failed to allocate temporary bias for \"" +
                                    weight.name + "\".\n");
        }
        state = cudaMemcpy(cudaBiasData, (uint8_t *) bias.cudaData, biasBytes, cudaMemcpyDeviceToDevice);
    }
    if (state != cudaSuccess) {
        if (cudaBiasData != nullptr) {
            FastllmCudaFree(cudaBiasData);
        }
        ResetMultiDeviceData(weight);
        ResetMultiDeviceData(bias);
        checkCudaErrors("Error: CUDA error when split weight!", state);
        return false;
    }
        
    for (int i = 0; i < multiCudaCurrentDevices.size(); i++) {
        int deviceId = multiCudaCurrentDevices[i], mallocType = 0;
        std::string specialId = "";
        SwitchDeviceAndGetInfos(deviceId, specialId, mallocType);
        fastllm::DataDevice dataDevice = (mallocType == 0 ? fastllm::DataDevice::CPU :fastllm::DataDevice::CUDA);

        auto &div = divisionScheme[deviceId];
        int len = 0;
        for (auto &it : div) {
            len += it.second - it.first;
        }

        void *deviceWeightData;
        float *deviceBiasData;
        cudaError_t state = cudaSuccess;
        if (splitAxis == 0) {
            weight.multiDeviceDatas[deviceId] = CreateMultiCudaLocalTensor(weight, {len, m});
            if (directLocalMemory) {
                weight.multiDeviceDatas[deviceId]->directMemory = true;
            }
            weight.multiDeviceDatas[deviceId]->dataDevice = dataDevice;
            weight.multiDeviceDatas[deviceId]->dataDeviceIds = {deviceId};
            bias.multiDeviceDatas[deviceId] = CreateMultiCudaLocalTensor(bias, hasBias ? std::vector<int>{len} : std::vector<int>{});
            bias.multiDeviceDatas[deviceId]->dataDevice = dataDevice;
            bias.multiDeviceDatas[deviceId]->dataDeviceIds = {deviceId};
            SetLocalQKVPackMeta(weight.multiDeviceDatas[deviceId], weight, div);
            weight.multiDeviceDatas[deviceId]->Allocate();
            if (hasBias) {
                bias.multiDeviceDatas[deviceId]->Allocate();
            }

            deviceWeightData = mallocType == 0 ? weight.multiDeviceDatas[deviceId]->cpuData : weight.multiDeviceDatas[deviceId]->cudaData;
            deviceBiasData = hasBias ? (float*)(mallocType == 0 ? bias.multiDeviceDatas[deviceId]->cpuData : bias.multiDeviceDatas[deviceId]->cudaData) : nullptr;
            bool emptyShard = len == 0;
            if (!emptyShard && (deviceWeightData == nullptr || (hasBias && deviceBiasData == nullptr))) {
                state = cudaErrorMemoryAllocation;
            }
            int curLen = 0;
            bool sourceCrossGateUp = IsRowContiguousNumaGateUpSource(weight);
            if (state != cudaSuccess) {
                // handled by the common error path below
            } else if (emptyShard) {
                // This can happen when the number of GPUs is larger than the number of aligned TP blocks.
            } else if (weight.dataType == fastllm::NVFP4_BLOCK_16_S884) {
                // Codes are contiguous in 32-output tiles. FP16 scales are [K/16, N].
                auto *src = static_cast<const uint8_t*>(sourceWeightData);
                auto *dst = static_cast<uint8_t*>(deviceWeightData);
                const auto kind = GetCudaMemcpyType(mallocType, sourceWeightType);
                for (auto range : div) {
                    const int rows = range.second - range.first;
                    if (rows == 0) continue;
                    fastllm::AssertInFastLLM(range.first % 32 == 0 && rows % 32 == 0,
                                             "S884 row split requires complete output tiles.");
                    state = cudaMemcpy(dst + size_t(curLen) * m / 2, src + size_t(range.first) * m / 2,
                                       size_t(rows) * m / 2, kind);
                    if (state != cudaSuccess) break;
                    state = FastllmCudaMemcpy2D(dst + size_t(len) * m / 2 + curLen * sizeof(uint16_t),
                                                size_t(len) * sizeof(uint16_t),
                                                src + kSize * m / 2 + range.first * sizeof(uint16_t),
                                                kSize * sizeof(uint16_t), size_t(rows) * sizeof(uint16_t),
                                                m / 16, kind, deviceId, rootDevice);
                    if (state != cudaSuccess) break;
                    if (hasBias) {
                        state = cudaMemcpy(deviceBiasData + curLen, cudaBiasData + range.first,
                                           size_t(rows) * sizeof(float), GetCudaMemcpyType(mallocType, 1));
                        if (state != cudaSuccess) break;
                    }
                    curLen += rows;
                }
            } else if (weight.dataType == fastllm::NVFP4_BLOCK_16_S884_E4M3) {
                // Codes, uint16 pair-scales, and float globalPerTile are all contiguous in 32-output tiles!
                auto *src = static_cast<const uint8_t*>(sourceWeightData);
                auto *dst = static_cast<uint8_t*>(deviceWeightData);
                const auto kind = GetCudaMemcpyType(mallocType, sourceWeightType);
                const size_t srcScalesOff = kSize * m / 2;
                const size_t dstScalesOff = size_t(len) * m / 2;
                const size_t srcGlobalOff = srcScalesOff + kSize * (m / 16);
                const size_t dstGlobalOff = dstScalesOff + size_t(len) * (m / 16);
                for (auto range : div) {
                    const int rows = range.second - range.first;
                    if (rows == 0) continue;
                    fastllm::AssertInFastLLM(range.first % 32 == 0 && rows % 32 == 0,
                                             "S884_E4M3 row split requires complete 32-row output tiles.");
                    state = cudaMemcpy(dst + size_t(curLen) * m / 2, src + size_t(range.first) * m / 2,
                                       size_t(rows) * m / 2, kind);
                    if (state != cudaSuccess) break;
                    state = cudaMemcpy(dst + dstScalesOff + size_t(curLen) * (m / 16),
                                       src + srcScalesOff + size_t(range.first) * (m / 16),
                                       size_t(rows) * (m / 16), kind);
                    if (state != cudaSuccess) break;
                    state = cudaMemcpy(dst + dstGlobalOff + size_t(curLen / 32) * sizeof(float),
                                       src + srcGlobalOff + size_t(range.first / 32) * sizeof(float),
                                       size_t(rows / 32) * sizeof(float), kind);
                    if (state != cudaSuccess) break;
                    if (hasBias) {
                        state = cudaMemcpy(deviceBiasData + curLen, cudaBiasData + range.first,
                                           size_t(rows) * sizeof(float), GetCudaMemcpyType(mallocType, 1));
                        if (state != cudaSuccess) break;
                    }
                    curLen += rows;
                }
            } else if (sourceCrossGateUp) {
                int mid = k / 2;
                size_t rowBytes = GetRowContiguousNumaGateUpRowBytes(weight, m);
                for (auto &it : div) {
                    int copyLen = it.second - it.first;
                    size_t srcRow = it.first < mid
                        ? static_cast<size_t>(it.first) * 2
                        : static_cast<size_t>(it.first - mid) * 2 + 1;
                    state = FastllmCudaMemcpy2D(
                        (uint8_t*)deviceWeightData + (size_t)curLen * rowBytes,
                        rowBytes,
                        (uint8_t*)sourceWeightData + (size_t)srcRow * rowBytes,
                        rowBytes * 2,
                        rowBytes,
                        static_cast<size_t>(copyLen),
                        GetCudaMemcpyType(mallocType, sourceWeightType),
                        deviceId,
                        rootDevice);
                    if (state != cudaSuccess) {
                        break;
                    }
                    if (hasBias) {
                        state = cudaMemcpy(deviceBiasData + curLen, cudaBiasData + it.first,
                                           (size_t)copyLen * sizeof(float), GetCudaMemcpyType(mallocType, 1));
                        if (state != cudaSuccess) {
                            break;
                        }
                    }
                    curLen += copyLen;
                }
            } else if (IsGGUFTensor(weight)) {
                size_t rowBytes = GetGGUFRowBytes(weight, m);
                if (mallocType == 0) {
                    cudaSetDevice(rootDevice);
                }
                for (auto &it : div) {
                    int copyLen = it.second - it.first;
                    state = cudaMemcpy((uint8_t*)deviceWeightData + (size_t)curLen * rowBytes,
                                       (uint8_t*)sourceWeightData + (size_t)it.first * rowBytes,
                                       (size_t)copyLen * rowBytes,
                                       GetCudaMemcpyType(mallocType, sourceWeightType));
                    if (state != cudaSuccess) {
                        break;
                    }
                    if (hasBias) {
                        state = cudaMemcpy(deviceBiasData + curLen, cudaBiasData + it.first,
                                           (size_t)copyLen * sizeof(float), GetCudaMemcpyType(mallocType, 1));
                        if (state != cudaSuccess) {
                            break;
                        }
                    }
                    curLen += copyLen;
                }
            } else if (weight.dataType == fastllm::DataType::FP8_E4M3_BLOCK_128) {
                size_t rowBytes = fastllm::GetDataBytes(weight.dataType, 1, m);
                if (mallocType == 0) {
                    cudaSetDevice(rootDevice);
                }
                for (auto &it : div) {
                    int copyLen = it.second - it.first;
                    state = cudaMemcpy((uint8_t*)deviceWeightData + (size_t)curLen * rowBytes,
                                       (uint8_t*)sourceWeightData + (size_t)it.first * rowBytes,
                                       (size_t)copyLen * rowBytes,
                                       GetCudaMemcpyType(mallocType, sourceWeightType));
                    if (state != cudaSuccess) {
                        break;
                    }
                    if (hasBias) {
                        state = cudaMemcpy(deviceBiasData + curLen, cudaBiasData + it.first,
                                           (size_t)copyLen * sizeof(float), GetCudaMemcpyType(mallocType, 1));
                        if (state != cudaSuccess) {
                            break;
                        }
                    }
                    curLen += copyLen;
                }
            } else if (weight.dataType == fastllm::DataType::FP8_E4M3_PERCHANNEL) {
                size_t rowBytes = fastllm::GetDataBytes(weight.dataType, 1, m);
                if (mallocType == 0) {
                    cudaSetDevice(rootDevice);
                }
                for (auto &it : div) {
                    int copyLen = it.second - it.first;
                    state = cudaMemcpy((uint8_t*)deviceWeightData + (size_t)curLen * rowBytes,
                                       (uint8_t*)sourceWeightData + (size_t)it.first * rowBytes,
                                       (size_t)copyLen * rowBytes,
                                       GetCudaMemcpyType(mallocType, sourceWeightType));
                    if (state != cudaSuccess) {
                        break;
                    }
                    if (hasBias) {
                        state = cudaMemcpy(deviceBiasData + curLen, cudaBiasData + it.first,
                                           (size_t)copyLen * sizeof(float), GetCudaMemcpyType(mallocType, 1));
                        if (state != cudaSuccess) {
                            break;
                        }
                    }
                    curLen += copyLen;
                }
            } else if ((weight.dataType == fastllm::DataType::NVFP4 &&
                        weight.scales.empty() && weight.blockK > 0 && weight.blockM > 0) ||
                       weight.dataType == fastllm::DataType::NVFP4_BLOCK_16_E4M3) {
                const bool compactE4M3 = weight.dataType == fastllm::DataType::NVFP4_BLOCK_16_E4M3;
                size_t rowBytes = fastllm::GetNVFP4WeightBytes(1, m);
                size_t srcWeightBytes = fastllm::GetNVFP4WeightBytes(k, m);
                size_t dstWeightBytes = fastllm::GetNVFP4WeightBytes(len, m);
                size_t scaleCols = static_cast<size_t>((m - 1) / weight.blockM + 1);
                if (mallocType == 0) {
                    cudaSetDevice(rootDevice);
                }
                for (auto &it : div) {
                    int copyLen = it.second - it.first;
                    fastllm::AssertInFastLLM(it.first % weight.blockK == 0 && copyLen % weight.blockK == 0,
                                             "NVFP4 tensor parallel row split should align to blockK.\n");
                    state = cudaMemcpy((uint8_t*)deviceWeightData + (size_t)curLen * rowBytes,
                                       (uint8_t*)sourceWeightData + (size_t)it.first * rowBytes,
                                       (size_t)copyLen * rowBytes,
                                       GetCudaMemcpyType(mallocType, sourceWeightType));
                    if (state != cudaSuccess) {
                        break;
                    }
                    state = cudaMemcpy((uint8_t*)deviceWeightData + dstWeightBytes +
                                           static_cast<size_t>(curLen / weight.blockK) * scaleCols,
                                       (uint8_t*)sourceWeightData + srcWeightBytes +
                                           static_cast<size_t>(it.first / weight.blockK) * scaleCols,
                                       static_cast<size_t>(copyLen / weight.blockK) * scaleCols,
                                       GetCudaMemcpyType(mallocType, sourceWeightType));
                    if (state != cudaSuccess) {
                        break;
                    }
                    if (hasBias) {
                        state = cudaMemcpy(deviceBiasData + curLen, cudaBiasData + it.first,
                                           (size_t)copyLen * sizeof(float), GetCudaMemcpyType(mallocType, 1));
                        if (state != cudaSuccess) {
                            break;
                        }
                    }
                    curLen += copyLen;
                }
            } else if (weight.dataType == fastllm::DataType::NVFP4_BLOCK_16 ||
                       weight.dataType == fastllm::DataType::NVFP4_BLOCK_16_E4M3_PACKED ||
                       weight.dataType == fastllm::DataType::NVFP4_BLOCK_16_E8M0 ||
                       weight.dataType == fastllm::DataType::NVFP4_BLOCK_32_E8M0) {
                size_t rowBytes = fastllm::GetDataBytes(weight.dataType, 1, m);
                if (mallocType == 0) {
                    cudaSetDevice(rootDevice);
                }
                for (auto &it : div) {
                    int copyLen = it.second - it.first;
                    state = cudaMemcpy((uint8_t*)deviceWeightData + (size_t)curLen * rowBytes,
                                       (uint8_t*)sourceWeightData + (size_t)it.first * rowBytes,
                                       (size_t)copyLen * rowBytes,
                                       GetCudaMemcpyType(mallocType, sourceWeightType));
                    if (state != cudaSuccess) {
                        break;
                    }
                    if (hasBias) {
                        state = cudaMemcpy(deviceBiasData + curLen, cudaBiasData + it.first,
                                           (size_t)copyLen * sizeof(float), GetCudaMemcpyType(mallocType, 1));
                        if (state != cudaSuccess) {
                            break;
                        }
                    }
                    curLen += copyLen;
                }
            } else {
                for (auto &it : div) {
                    size_t dstOffsetBytes = packedByteCount(static_cast<size_t>(curLen), mSize);
                    size_t srcOffsetBytes = packedByteCount(static_cast<size_t>(it.first), mSize);
                    size_t copyBytes = packedByteCount(static_cast<size_t>(it.second - it.first), mSize);
                    state = cudaMemcpy((uint8_t*)deviceWeightData + dstOffsetBytes,
                                       (uint8_t*)sourceWeightData + srcOffsetBytes,
                                       copyBytes, GetCudaMemcpyType(mallocType, sourceWeightType));
                    if (state != cudaSuccess) {
                        break;
                    }
                    if (hasBias) {
                        state = cudaMemcpy(deviceBiasData + curLen, cudaBiasData + it.first,
                                           static_cast<size_t>(it.second - it.first) * sizeof(float),
                                           GetCudaMemcpyType(mallocType, 1));
                        if (state != cudaSuccess) {
                            break;
                        }
                    }
                    curLen += (it.second - it.first);
                }
            }
        } else {
            weight.multiDeviceDatas[deviceId] = CreateMultiCudaLocalTensor(weight, {k, len});
            if (directLocalMemory) {
                weight.multiDeviceDatas[deviceId]->directMemory = true;
            }
            weight.multiDeviceDatas[deviceId]->dataDevice = dataDevice;
            weight.multiDeviceDatas[deviceId]->dataDeviceIds = {deviceId};
            bias.multiDeviceDatas[deviceId] = CreateMultiCudaLocalTensor(bias, hasBias ? std::vector<int>{k} : std::vector<int>{});
            bias.multiDeviceDatas[deviceId]->dataDevice = dataDevice;
            bias.multiDeviceDatas[deviceId]->dataDeviceIds = {deviceId};
            weight.multiDeviceDatas[deviceId]->Allocate();
            if (hasBias) {
                bias.multiDeviceDatas[deviceId]->Allocate();
            }

            deviceWeightData = mallocType == 0 ? weight.multiDeviceDatas[deviceId]->cpuData : weight.multiDeviceDatas[deviceId]->cudaData;
            deviceBiasData = hasBias ? (float*)(mallocType == 0 ? bias.multiDeviceDatas[deviceId]->cpuData : bias.multiDeviceDatas[deviceId]->cudaData) : nullptr;
            bool emptyShard = len == 0;
            if (!emptyShard && (deviceWeightData == nullptr || (hasBias && deviceBiasData == nullptr))) {
                state = cudaErrorMemoryAllocation;
            }

            int curLen = 0;
            if (state != cudaSuccess) {
                // handled by the common error path below
            } else if (emptyShard) {
                // This can happen when the number of GPUs is larger than the number of aligned TP blocks.
            } else if (weight.dataType == fastllm::NVFP4_BLOCK_16_S884) {
                auto *src = static_cast<const uint8_t*>(sourceWeightData);
                auto *dst = static_cast<uint8_t*>(deviceWeightData);
                const auto kind = GetCudaMemcpyType(mallocType, sourceWeightType);
                for (auto range : div) {
                    const int cols = range.second - range.first;
                    if (cols == 0) continue;
                    fastllm::AssertInFastLLM(range.first % 16 == 0 && cols % 16 == 0,
                                             "S884 column split requires complete scale groups.");
                    // Each tile stores 32 outputs * 4 bits per input column.
                    state = FastllmCudaMemcpy2D(dst + size_t(curLen) * 16, size_t(len) * 16,
                                                src + size_t(range.first) * 16, mSize * 16,
                                                size_t(cols) * 16, k / 32, kind, deviceId, rootDevice);
                    if (state != cudaSuccess) break;
                    const size_t groupBytes = kSize * sizeof(uint16_t);
                    state = cudaMemcpy(dst + kSize * len / 2 + (curLen / 16) * groupBytes,
                                       src + kSize * m / 2 + (range.first / 16) * groupBytes,
                                       (cols / 16) * groupBytes, kind);
                    if (state != cudaSuccess) break;
                    curLen += cols;
                }
            } else if (weight.dataType == fastllm::NVFP4_BLOCK_16_S884_E4M3) {
                auto *src = static_cast<const uint8_t*>(sourceWeightData);
                auto *dst = static_cast<uint8_t*>(deviceWeightData);
                const auto kind = GetCudaMemcpyType(mallocType, sourceWeightType);
                const size_t srcScalesOff = kSize * mSize / 2;
                const size_t dstScalesOff = kSize * size_t(len) / 2;
                for (auto range : div) {
                    const int cols = range.second - range.first;
                    if (cols == 0) continue;
                    fastllm::AssertInFastLLM(range.first % 32 == 0 && cols % 32 == 0,
                                             "S884_E4M3 column split requires complete pair-group (32-col) slices.");
                    state = FastllmCudaMemcpy2D(dst + size_t(curLen) * 16, size_t(len) * 16,
                                                src + size_t(range.first) * 16, mSize * 16,
                                                size_t(cols) * 16, k / 32, kind, deviceId, rootDevice);
                    if (state != cudaSuccess) break;
                    state = FastllmCudaMemcpy2D(dst + dstScalesOff + size_t(curLen) * 2, size_t(len) * 2,
                                                src + srcScalesOff + size_t(range.first) * 2, mSize * 2,
                                                size_t(cols) * 2, k / 32, kind, deviceId, rootDevice);
                    if (state != cudaSuccess) break;
                    curLen += cols;
                }
                if (state == cudaSuccess) {
                    state = cudaMemcpy(dst + dstScalesOff + kSize * (size_t(len) / 16),
                                       src + srcScalesOff + kSize * (mSize / 16),
                                       size_t(k / 32) * sizeof(float), kind);
                }
            } else if (IsGGUFTensor(weight)) {
                size_t srcRowBytes = GetGGUFRowBytes(weight, m);
                size_t dstRowBytes = GetGGUFRowBytes(*weight.multiDeviceDatas[deviceId], len);
                size_t dstOffsetBytes = 0;
                if (mallocType == 0) {
                    cudaSetDevice(rootDevice);
                }
                for (auto &it : div) {
                    int copyLen = it.second - it.first;
                    size_t srcOffsetBytes = GetGGUFRowBytes(weight, it.first);
                    size_t copyBytes = GetGGUFRowBytes(weight, copyLen);
                    state = FastllmCudaMemcpy2D((uint8_t*)deviceWeightData + dstOffsetBytes,
                                                dstRowBytes,
                                                (uint8_t*)sourceWeightData + srcOffsetBytes,
                                                srcRowBytes,
                                                copyBytes,
                                                kSize, GetCudaMemcpyType(mallocType, sourceWeightType), deviceId, rootDevice);
                    if (state != cudaSuccess) {
                        break;
                    }
                    dstOffsetBytes += copyBytes;
                    curLen += copyLen;
                }
            } else if (weight.dataType == fastllm::DataType::FP8_E4M3_BLOCK_128) {
                size_t srcRowBytes = fastllm::GetDataBytes(weight.dataType, 1, m);
                size_t dstRowBytes = fastllm::GetDataBytes(weight.dataType, 1, len);
                size_t dstOffsetBytes = 0;
                for (auto &it : div) {
                    int copyLen = it.second - it.first;
                    fastllm::AssertInFastLLM(it.first % 128 == 0 && copyLen % 128 == 0,
                                             "FP8 block128 tensor parallel column split should align to 128.\n");
                    if (mallocType == 0) {
                        cudaSetDevice(rootDevice);
                    }
                    size_t blockBytes = 128 + sizeof(float);
                    size_t srcOffsetBytes = (size_t)(it.first / 128) * blockBytes;
                    size_t copyBytes = (size_t)(copyLen / 128) * blockBytes;
                    state = FastllmCudaMemcpy2D((uint8_t*)deviceWeightData + dstOffsetBytes,
                                                dstRowBytes,
                                                (uint8_t*)sourceWeightData + srcOffsetBytes,
                                                srcRowBytes,
                                                copyBytes,
                                                kSize, GetCudaMemcpyType(mallocType, sourceWeightType), deviceId, rootDevice);
                    if (state != cudaSuccess) {
                        break;
                    }
                    dstOffsetBytes += copyBytes;
                    curLen += copyLen;
                }
            } else if (weight.dataType == fastllm::DataType::FP8_E4M3_PERCHANNEL) {
                size_t srcRowBytes = fastllm::GetDataBytes(weight.dataType, 1, m);
                size_t dstRowBytes = fastllm::GetDataBytes(weight.dataType, 1, len);
                size_t dstOffsetBytes = 0;
                if (mallocType == 0) {
                    cudaSetDevice(rootDevice);
                }
                for (auto &it : div) {
                    int copyLen = it.second - it.first;
                    state = FastllmCudaMemcpy2D((uint8_t*)deviceWeightData + dstOffsetBytes,
                                                dstRowBytes,
                                                (uint8_t*)sourceWeightData + it.first,
                                                srcRowBytes,
                                                (size_t)copyLen,
                                                kSize, GetCudaMemcpyType(mallocType, sourceWeightType), deviceId, rootDevice);
                    if (state != cudaSuccess) {
                        break;
                    }
                    dstOffsetBytes += copyLen;
                    curLen += copyLen;
                }
                if (state == cudaSuccess) {
                    state = FastllmCudaMemcpy2D((uint8_t*)deviceWeightData + len,
                                                dstRowBytes,
                                                (uint8_t*)sourceWeightData + m,
                                                srcRowBytes,
                                                sizeof(float),
                                                kSize, GetCudaMemcpyType(mallocType, sourceWeightType), deviceId, rootDevice);
                }
            } else if ((weight.dataType == fastllm::DataType::NVFP4 &&
                        weight.scales.empty() && weight.blockK > 0 && weight.blockM > 0) ||
                       weight.dataType == fastllm::DataType::NVFP4_BLOCK_16_E4M3) {
                const bool compactE4M3 = weight.dataType == fastllm::DataType::NVFP4_BLOCK_16_E4M3;
                size_t srcRowBytes = fastllm::GetNVFP4WeightBytes(1, m);
                size_t dstRowBytes = fastllm::GetNVFP4WeightBytes(1, len);
                size_t srcWeightBytes = fastllm::GetNVFP4WeightBytes(k, m);
                size_t dstWeightBytes = fastllm::GetNVFP4WeightBytes(k, len);
                size_t srcScaleCols = static_cast<size_t>((m - 1) / weight.blockM + 1);
                size_t dstScaleCols = static_cast<size_t>((len - 1) / weight.blockM + 1);
                size_t scaleRows = static_cast<size_t>((k - 1) / weight.blockK + 1);
                for (auto &it : div) {
                    int copyLen = it.second - it.first;
                    fastllm::AssertInFastLLM((it.first & 1) == 0 && (copyLen & 1) == 0 &&
                                             it.first % weight.blockM == 0 && copyLen % weight.blockM == 0,
                                             "NVFP4 tensor parallel column split should align to packed bytes and blockM.\n");
                    if (mallocType == 0) {
                        cudaSetDevice(rootDevice);
                    }
                    state = FastllmCudaMemcpy2D((uint8_t*)deviceWeightData + (static_cast<size_t>(curLen) >> 1),
                                                dstRowBytes,
                                                (uint8_t*)sourceWeightData + (static_cast<size_t>(it.first) >> 1),
                                                srcRowBytes,
                                                static_cast<size_t>(copyLen) >> 1,
                                                kSize, GetCudaMemcpyType(mallocType, sourceWeightType), deviceId, rootDevice);
                    if (state != cudaSuccess) {
                        break;
                    }
                    state = FastllmCudaMemcpy2D((uint8_t*)deviceWeightData + dstWeightBytes +
                                                    static_cast<size_t>(curLen / weight.blockM),
                                                dstScaleCols,
                                                (uint8_t*)sourceWeightData + srcWeightBytes +
                                                    static_cast<size_t>(it.first / weight.blockM),
                                                srcScaleCols,
                                                static_cast<size_t>(copyLen / weight.blockM),
                                                scaleRows, GetCudaMemcpyType(mallocType, sourceWeightType), deviceId, rootDevice);
                    if (state != cudaSuccess) {
                        break;
                    }
                    curLen += copyLen;
                }
            } else if (weight.dataType == fastllm::DataType::NVFP4_BLOCK_16 ||
                       weight.dataType == fastllm::DataType::NVFP4_BLOCK_16_E4M3_PACKED ||
                       weight.dataType == fastllm::DataType::NVFP4_BLOCK_16_E8M0 ||
                       weight.dataType == fastllm::DataType::NVFP4_BLOCK_32_E8M0) {
                const size_t packedBlock = weight.dataType ==
                        fastllm::DataType::NVFP4_BLOCK_32_E8M0 ? 32 : 16;
                const size_t blockBytes = weight.dataType ==
                        fastllm::DataType::NVFP4_BLOCK_16 ?
                    8 + sizeof(float) : packedBlock / 2 + sizeof(uint8_t);
                size_t srcRowBytes = fastllm::GetDataBytes(weight.dataType, 1, m);
                size_t dstRowBytes = fastllm::GetDataBytes(weight.dataType, 1, len);
                const size_t header = weight.dataType ==
                    fastllm::DataType::NVFP4_BLOCK_16_E4M3_PACKED ? sizeof(float) : 0;
                if (header) {
                    state = FastllmCudaMemcpy2D(deviceWeightData, dstRowBytes,
                        sourceWeightData, srcRowBytes, header, kSize,
                        GetCudaMemcpyType(mallocType, sourceWeightType), deviceId, rootDevice);
                }
                for (auto &it : div) {
                    if (state != cudaSuccess) break;
                    int copyLen = it.second - it.first;
                    fastllm::AssertInFastLLM(
                        it.first % packedBlock == 0 &&
                            copyLen % packedBlock == 0,
                        "Packed NVFP4 tensor parallel column split should "
                        "align to its block size.\n");
                    if (mallocType == 0) {
                        cudaSetDevice(rootDevice);
                    }
                    size_t dstOffsetBytes =
                        header + static_cast<size_t>(curLen / packedBlock) * blockBytes;
                    size_t srcOffsetBytes =
                        header + static_cast<size_t>(it.first / packedBlock) * blockBytes;
                    size_t copyBytes =
                        static_cast<size_t>(copyLen / packedBlock) * blockBytes;
                    state = FastllmCudaMemcpy2D((uint8_t*)deviceWeightData + dstOffsetBytes,
                                                dstRowBytes,
                                                (uint8_t*)sourceWeightData + srcOffsetBytes,
                                                srcRowBytes,
                                                copyBytes,
                                                kSize, GetCudaMemcpyType(mallocType, sourceWeightType), deviceId, rootDevice);
                    if (state != cudaSuccess) {
                        break;
                    }
                    curLen += copyLen;
                }
            } else {
                const size_t dstPitchBytes = packedByteCount(1, static_cast<size_t>(len));
                for (auto &it : div) {
                    if (mallocType == 0) {
                        cudaSetDevice(rootDevice);
                    }
                    size_t copyLen = static_cast<size_t>(it.second - it.first);
                    size_t dstOffsetBytes = packedByteCount(1, static_cast<size_t>(curLen));
                    size_t copyBytes = packedByteCount(1, copyLen);
                    size_t srcOffsetBytes = packedByteCount(1, static_cast<size_t>(it.first));
                    size_t srcRowBytes = packedByteCount(1, mSize);
                    state = FastllmCudaMemcpy2D((uint8_t*)deviceWeightData + dstOffsetBytes,
                                                dstPitchBytes,
                                                (uint8_t*)sourceWeightData + srcOffsetBytes,
                                                srcRowBytes,
                                                copyBytes,
                                                kSize, GetCudaMemcpyType(mallocType, sourceWeightType), deviceId, rootDevice);
                    if (state != cudaSuccess) {
                        break;
                    }
                    curLen += (it.second - it.first);
                }
            }
            if (state == cudaSuccess && !emptyShard && hasBias) {
                if (i == 0) {
                    state = cudaMemcpy(deviceBiasData, cudaBiasData, biasBytes, GetCudaMemcpyType(mallocType, 1));
                } else {
                    state = AutoMemset(deviceBiasData, 0, biasBytes, mallocType);
                }
            }
        }

        if (cudaSuccess != state) {
            if (cudaBiasData != nullptr) {
                FastllmCudaFree(cudaBiasData);
            }
            ResetMultiDeviceData(weight);
            ResetMultiDeviceData(bias);
            checkCudaErrors("Error: CUDA error when split weight!", state);
            return false;
        }
    }
    if (cudaBiasData != nullptr) {
        FastllmCudaFree(cudaBiasData);
        cudaBiasData = nullptr;
    }

    if (weight.dataType == fastllm::DataType::FP8_E4M3) {
        for (int i = 0; i < multiCudaCurrentDevices.size(); i++) {
            int deviceId = multiCudaCurrentDevices[i], mallocType = 0;
            std::string specialId = "";
            SwitchDeviceAndGetInfos(deviceId, specialId, mallocType);
            
            auto &div = divisionScheme[deviceId];
            int len = 0;
            for (auto &it : div) {
                len += it.second - it.first;
            }

            float *cudaScales;
            float *cudaMins;
            uint8_t *cudaZeropoints;
            auto curDevice = weight.multiDeviceDatas[deviceId];
            curDevice->blockK = weight.blockK;
            curDevice->blockM = weight.blockM;
            if (len == 0) {
                curDevice->scales.clear();
                continue;
            }
            size_t ks = static_cast<size_t>((curDevice->dims[0] - 1) / curDevice->blockK + 1);
            size_t ms = static_cast<size_t>((curDevice->dims[1] - 1) / curDevice->blockM + 1);
            curDevice->scales.resize(ks * ms);
            if (splitAxis == 0) {
                size_t oriKs = static_cast<size_t>((k - 1) / weight.blockK + 1);
                size_t oriMs = static_cast<size_t>((m - 1) / weight.blockM + 1);
                fastllm::AssertInFastLLM(weight.scales.size() == oriKs * oriMs && ms == oriMs,
                                         "FP8 tensor parallel row split scale shape mismatch.\n");
                std::vector<int> sourceScaleRows(ks, -1);
                size_t localRow = 0;
                for (auto &it : div) {
                    size_t sourceRow = static_cast<size_t>(it.first);
                    size_t sourceEnd = static_cast<size_t>(it.second);
                    while (sourceRow < sourceEnd) {
                        size_t localScaleRow = localRow / static_cast<size_t>(weight.blockK);
                        size_t sourceScaleRow = sourceRow / static_cast<size_t>(weight.blockK);
                        fastllm::AssertInFastLLM(localScaleRow < ks && sourceScaleRow < oriKs,
                                                 "FP8 tensor parallel row split scale index overflow.\n");
                        if (sourceScaleRows[localScaleRow] < 0) {
                            sourceScaleRows[localScaleRow] = static_cast<int>(sourceScaleRow);
                        } else {
                            fastllm::AssertInFastLLM(sourceScaleRows[localScaleRow] == (int)sourceScaleRow,
                                                     "FP8 tensor parallel row split crosses incompatible scale blocks.\n");
                        }
                        size_t localRemain = static_cast<size_t>(weight.blockK) -
                                             localRow % static_cast<size_t>(weight.blockK);
                        size_t sourceRemain = static_cast<size_t>(weight.blockK) -
                                              sourceRow % static_cast<size_t>(weight.blockK);
                        size_t step = std::min(sourceEnd - sourceRow, std::min(localRemain, sourceRemain));
                        localRow += step;
                        sourceRow += step;
                    }
                }
                fastllm::AssertInFastLLM(localRow == static_cast<size_t>(curDevice->dims[0]),
                                         "FP8 tensor parallel row split scale length mismatch.\n");
                for (size_t row = 0; row < ks; row++) {
                    fastllm::AssertInFastLLM(sourceScaleRows[row] >= 0,
                                             "FP8 tensor parallel row split has an unmapped scale block.\n");
                    memcpy(curDevice->scales.data() + row * ms,
                           weight.scales.data() + static_cast<size_t>(sourceScaleRows[row]) * oriMs,
                           ms * sizeof(float));
                }
            } else {
                size_t oriKs = static_cast<size_t>((k - 1) / weight.blockK + 1);
                size_t oriMs = static_cast<size_t>((m - 1) / weight.blockM + 1);
                fastllm::AssertInFastLLM(weight.scales.size() == oriKs * oriMs && ks == oriKs,
                                         "FP8 tensor parallel column split scale shape mismatch.\n");
                std::vector<int> sourceScaleColumns(ms, -1);
                size_t localColumn = 0;
                for (auto &it : div) {
                    size_t sourceColumn = static_cast<size_t>(it.first);
                    size_t sourceEnd = static_cast<size_t>(it.second);
                    while (sourceColumn < sourceEnd) {
                        size_t localScaleColumn = localColumn / static_cast<size_t>(weight.blockM);
                        size_t sourceScaleColumn = sourceColumn / static_cast<size_t>(weight.blockM);
                        fastllm::AssertInFastLLM(localScaleColumn < ms && sourceScaleColumn < oriMs,
                                                 "FP8 tensor parallel column split scale index overflow.\n");
                        if (sourceScaleColumns[localScaleColumn] < 0) {
                            sourceScaleColumns[localScaleColumn] = static_cast<int>(sourceScaleColumn);
                        } else {
                            fastllm::AssertInFastLLM(sourceScaleColumns[localScaleColumn] == (int)sourceScaleColumn,
                                                     "FP8 tensor parallel column split crosses incompatible scale blocks.\n");
                        }
                        size_t localRemain = static_cast<size_t>(weight.blockM) -
                                             localColumn % static_cast<size_t>(weight.blockM);
                        size_t sourceRemain = static_cast<size_t>(weight.blockM) -
                                              sourceColumn % static_cast<size_t>(weight.blockM);
                        size_t step = std::min(sourceEnd - sourceColumn, std::min(localRemain, sourceRemain));
                        localColumn += step;
                        sourceColumn += step;
                    }
                }
                fastllm::AssertInFastLLM(localColumn == static_cast<size_t>(curDevice->dims[1]),
                                         "FP8 tensor parallel column split scale length mismatch.\n");
                for (size_t column = 0; column < ms; column++) {
                    fastllm::AssertInFastLLM(sourceScaleColumns[column] >= 0,
                                             "FP8 tensor parallel column split has an unmapped scale block.\n");
                }
                for (size_t row = 0; row < ks; row++) {
                    for (size_t column = 0; column < ms; column++) {
                        curDevice->scales[row * ms + column] =
                            weight.scales[row * oriMs + static_cast<size_t>(sourceScaleColumns[column])];
                    }
                }
            }
        }

    } else {
        // 1. mins, scales
        if (weight.mins.size() > 0) {
            int weightGroup = weight.group < 0 ? 1 : weight.group;
            size_t weightGroupSize = static_cast<size_t>(weightGroup);
            size_t kGroupCount = kSize * weightGroupSize;
            std::vector <int> zeropoints = std::vector <int> (kGroupCount, 0);
            if (weight.perChannelsConfigs.size() > 0) {
                for (size_t i = 0; i < kGroupCount; i++) {
                    zeropoints[i] = weight.perChannelsConfigs[i].zeroPoint;
                }
            } else if (weight.zeros.size() > 0) {
                for (size_t i = 0; i < kGroupCount; i++) {
                    zeropoints[i] = weight.zeros[i];
                }
            } else {
                for (size_t i = 0; i < kGroupCount; i++) {
                    zeropoints[i] = 0;
                }
            }
            for (int i = 0; i < multiCudaCurrentDevices.size(); i++) {
                int deviceId = multiCudaCurrentDevices[i], mallocType = 0;
                std::string specialId = "";
                SwitchDeviceAndGetInfos(deviceId, specialId, mallocType);
                
                auto &div = divisionScheme[deviceId];
                int len = 0;
                for (auto &it : div) {
                    len += it.second - it.first;
                }

                float *cudaScales;
                float *cudaMins;
                uint8_t *cudaZeropoints;
                auto curDevice = weight.multiDeviceDatas[deviceId];
                if (splitAxis == 0) {
                    curDevice->group = weight.group;
                    curDevice->groupCnt = weight.groupCnt;
                    size_t lenGroupCount = static_cast<size_t>(len) * weightGroupSize;
                    curDevice->scales.resize(lenGroupCount);
                    curDevice->mins.resize(lenGroupCount);
                    if (weight.dataType == fastllm::DataType::INT4_GROUP) {
                        if (!weight.zeros.empty()) {
                            fastllm::AssertInFastLLM(weight.zeros.size() == kGroupCount,
                                                     "INT4_GROUP tensor parallel row split zero-point shape mismatch.\n");
                            curDevice->zeros.resize(lenGroupCount);
                        }
                        int curLen = 0;
                        for (auto &it : div) {
                            size_t dstOffset = static_cast<size_t>(curLen) * weightGroupSize;
                            size_t srcOffset = static_cast<size_t>(it.first) * weightGroupSize;
                            size_t copyCount = static_cast<size_t>(it.second - it.first) * weightGroupSize;
                            memcpy(curDevice->scales.data() + dstOffset, weight.scales.data() + srcOffset,
                                   copyCount * sizeof(float));
                            memcpy(curDevice->mins.data() + dstOffset, weight.mins.data() + srcOffset,
                                   copyCount * sizeof(float));
                            if (!weight.zeros.empty()) {
                                memcpy(curDevice->zeros.data() + dstOffset, weight.zeros.data() + srcOffset,
                                       copyCount * sizeof(int));
                            }
                            curLen += (it.second - it.first);
                        }
                    } else {
                        curDevice->zeros.resize(lenGroupCount);
                        int curLen = 0;
                        for (auto &it : div) {
                            size_t dstOffset = static_cast<size_t>(curLen) * weightGroupSize;
                            size_t srcOffset = static_cast<size_t>(it.first) * weightGroupSize;
                            size_t copyCount = static_cast<size_t>(it.second - it.first) * weightGroupSize;
                            memcpy(curDevice->scales.data() + dstOffset, weight.scales.data() + srcOffset,
                                   copyCount * sizeof(float));
                            memcpy(curDevice->mins.data() + dstOffset, weight.mins.data() + srcOffset,
                                   copyCount * sizeof(float));
                            memcpy(curDevice->zeros.data() + dstOffset, zeropoints.data() + srcOffset,
                                   copyCount * sizeof(int));
                            curLen += (it.second - it.first);
                        }
                    }
                } else {
                    curDevice->groupCnt = weight.groupCnt;
                    if (weight.dataType == fastllm::DataType::INT4_GROUP) {
                        fastllm::AssertInFastLLM(weight.groupCnt > 0 && weight.group > 0,
                                                 "INT4_GROUP tensor parallel column split requires valid group metadata.\n");
                        fastllm::AssertInFastLLM(weight.scales.size() == kGroupCount &&
                                                 weight.mins.size() == kGroupCount,
                                                 "INT4_GROUP tensor parallel column split scale shape mismatch.\n");

                        int localGroup = len == 0 ? 0 : (len - 1) / weight.groupCnt + 1;
                        curDevice->group = localGroup;
                        curDevice->scales.resize(kSize * static_cast<size_t>(localGroup));
                        curDevice->mins.resize(kSize * static_cast<size_t>(localGroup));
                        if (!weight.zeros.empty()) {
                            fastllm::AssertInFastLLM(weight.zeros.size() == kGroupCount,
                                                     "INT4_GROUP tensor parallel column split zero-point shape mismatch.\n");
                            curDevice->zeros.resize(kSize * static_cast<size_t>(localGroup));
                        }
                        if (len == 0) {
                            continue;
                        }

                        std::vector<int> sourceGroups(static_cast<size_t>(localGroup), -1);
                        size_t localColumn = 0;
                        for (auto &it : div) {
                            fastllm::AssertInFastLLM(it.first >= 0 && it.second >= it.first && it.second <= m,
                                                     "INT4_GROUP tensor parallel column split range is invalid.\n");
                            size_t sourceColumn = static_cast<size_t>(it.first);
                            size_t sourceEnd = static_cast<size_t>(it.second);
                            while (sourceColumn < sourceEnd) {
                                size_t localScaleColumn = localColumn / static_cast<size_t>(weight.groupCnt);
                                size_t sourceScaleColumn = sourceColumn / static_cast<size_t>(weight.groupCnt);
                                fastllm::AssertInFastLLM(localScaleColumn < sourceGroups.size() &&
                                                         sourceScaleColumn < weightGroupSize,
                                                         "INT4_GROUP tensor parallel column split scale index overflow.\n");
                                if (sourceGroups[localScaleColumn] < 0) {
                                    sourceGroups[localScaleColumn] = static_cast<int>(sourceScaleColumn);
                                } else {
                                    fastllm::AssertInFastLLM(
                                        sourceGroups[localScaleColumn] == static_cast<int>(sourceScaleColumn),
                                        "INT4_GROUP tensor parallel column split crosses incompatible groups.\n");
                                }
                                size_t localRemain = static_cast<size_t>(weight.groupCnt) -
                                                     localColumn % static_cast<size_t>(weight.groupCnt);
                                size_t sourceRemain = static_cast<size_t>(weight.groupCnt) -
                                                      sourceColumn % static_cast<size_t>(weight.groupCnt);
                                size_t step = std::min(sourceEnd - sourceColumn,
                                                       std::min(localRemain, sourceRemain));
                                localColumn += step;
                                sourceColumn += step;
                            }
                        }
                        fastllm::AssertInFastLLM(localColumn == static_cast<size_t>(len),
                                                 "INT4_GROUP tensor parallel column split scale length mismatch.\n");
                        for (int group = 0; group < localGroup; group++) {
                            fastllm::AssertInFastLLM(sourceGroups[group] >= 0,
                                                     "INT4_GROUP tensor parallel column split has an unmapped group.\n");
                        }
                        for (size_t row = 0; row < kSize; row++) {
                            for (int group = 0; group < localGroup; group++) {
                                size_t dst = row * static_cast<size_t>(localGroup) + static_cast<size_t>(group);
                                size_t src = row * weightGroupSize +
                                             static_cast<size_t>(sourceGroups[group]);
                                curDevice->scales[dst] = weight.scales[src];
                                curDevice->mins[dst] = weight.mins[src];
                                if (!weight.zeros.empty()) {
                                    curDevice->zeros[dst] = weight.zeros[src];
                                }
                            }
                        }
                    } else {
                        curDevice->scales.resize(kGroupCount);
                        curDevice->mins.resize(kGroupCount);
                        curDevice->group = weight.group;
                        curDevice->zeros.resize(kGroupCount);
                        memcpy(curDevice->scales.data(), weight.scales.data(), kGroupCount * sizeof(float));
                        memcpy(curDevice->mins.data(), weight.mins.data(), kGroupCount * sizeof(float));
                        memcpy(curDevice->zeros.data(), zeropoints.data(), kGroupCount * sizeof(int));
                    }
                }
            }
        }
    }

    if (cudaSuccess != state) {
        checkCudaErrors("Error: CUDA error when split weight!", state);
        return false;
    }

    cudaSetDevice(rootDevice);
    FastllmCudaFree(weight.cudaData);
    if (cudaBiasData != nullptr) {
        FastllmCudaFree(cudaBiasData);
    }
    ClearGGUFExtraCudaCaches(weight);
    weight.cudaData = nullptr;
    // Preserve the actual (possibly layer-balanced) weight ranges for later
    // topology changes. Keep tpLayout unchanged: it describes activation
    // dispatch semantics and existing linear callers set those separately.
    weight.tpAxis = splitAxis;
    weight.tpRanges = divisionScheme;
    ReleaseMultiCudaSplitSource(weight);
    return true;
}

bool PlaceMultiCudaWeightOnDevice(fastllm::Data &weight, std::vector <int> &multiCudaCurrentDevices, int targetDevice) {
    int deviceNum = multiCudaCurrentDevices.size();
    int rootDevice = deviceNum > 0 ? multiCudaCurrentDevices[0] : 0;
    fastllm::AssertInFastLLM(weight.dataType != fastllm::DataType::DATA_GGUF_FORMAT || weight.ggmlType >= 0,
                             "GGUF weight \"" + weight.name + "\" is missing ggmlType before multicuda placement.\n");
    if (weight.multiDeviceData) {
        return true;
    }

    // The optional vLLM Marlin MoE path replaces compact MXFP4 expert
    // allocations with an equally-sized repacked buffer during warmup.  Keep
    // those source allocations out of the model-weight slab so they can be
    // returned to CUDA immediately instead of leaving an unreclaimable slab
    // hole for every expert. An existing allocation keeps its original allocator.
    if (!weight.cudaData && weight.dataType == fastllm::DataType::NVFP4 &&
        weight.name.find(".experts.") != std::string::npos) {
        weight.directMemory = true;
    }

    int oriId = FastllmCudaGetDevice();
    int mallocType = 0;
    std::string specialId = "";
    SwitchDeviceAndGetInfos(targetDevice, specialId, mallocType);
    fastllm::DataDevice dataDevice = (mallocType == 0 ? fastllm::DataDevice::CPU : fastllm::DataDevice::CUDA);
    int stagingDevice = mallocType == 0 ? rootDevice : targetDevice;
    if (weight.dataDevice != fastllm::DataDevice::CUDA || weight.cudaData == nullptr ||
        weight.dataDeviceIds.size() == 0 || weight.dataDeviceIds[0] != stagingDevice) {
        // Load GPU-owned expert weights directly onto their final device.  Going
        // through the MultiCuda root leaves unreusable holes in model-weight
        // slabs while thousands of experts are distributed across devices.
        weight.ToDevice(fastllm::DataDevice::CUDA, {stagingDevice}, true);
    }
    int sourceDevice = weight.dataDeviceIds.empty() ? stagingDevice : weight.dataDeviceIds[0];

    auto *local = CreateMultiCudaLocalTensor(weight, weight.dims);
    local->dataDevice = dataDevice;
    local->dataDeviceIds = {targetDevice};
    local->group = weight.group;
    local->groupCnt = weight.groupCnt;
    local->scales = weight.scales;
    local->mins = weight.mins;
    local->zeros = weight.zeros;
    local->halfScales = weight.halfScales;
    local->perChannelsConfigs = weight.perChannelsConfigs;

    size_t bytes = weight.GetBytes();
    cudaError_t state = cudaSuccess;
    bool transferredCudaData = mallocType != 0 && sourceDevice == targetDevice;
    if (transferredCudaData) {
        local->cudaData = weight.cudaData;
        local->cudaDataBorrowed = weight.cudaDataBorrowed;
        local->expansionSize = weight.expansionSize;
        local->expansionBytes = weight.expansionBytes;
        local->expansionDims = weight.expansionDims;
        local->extraCudaData.swap(weight.extraCudaData);
        local->extraCudaHalfData.swap(weight.extraCudaHalfData);
        weight.cudaData = nullptr;
        weight.cudaDataBorrowed = false;
    } else if (mallocType == 0) {
        local->Allocate();
        cudaSetDevice(sourceDevice);
        state = cudaMemcpy(local->cpuData, weight.cudaData, bytes, cudaMemcpyDeviceToHost);
    } else if (targetDevice == sourceDevice) {
        local->Allocate();
        cudaSetDevice(sourceDevice);
        state = cudaMemcpy(local->cudaData, weight.cudaData, bytes, cudaMemcpyDeviceToDevice);
    } else {
        local->Allocate();
        FastllmCudaMemcpyBetweenDevices(targetDevice, local->cudaData, sourceDevice, weight.cudaData, bytes);
    }
    if (state != cudaSuccess) {
        checkCudaErrors("Error: CUDA error when placing weight on multicuda device!", state);
        delete local;
        FastllmCudaSetDevice(oriId);
        return false;
    }

    weight.multiDeviceData = true;
    weight.multiDeviceDatas[targetDevice] = local;
    weight.tpLayout = fastllm::TP_LAYOUT_NONE;
    weight.tpAxis = -1;
    weight.tpGlobalDims.clear();
    weight.tpRanges.clear();

    if (!transferredCudaData) {
        cudaSetDevice(sourceDevice);
        FastllmCudaFree(weight.cudaData);
        ClearGGUFExtraCudaCaches(weight);
        weight.cudaData = nullptr;
    }
    weight.weightSum.clear();
    FastllmCudaSetDevice(oriId);
    return true;
}

bool SplitMultiCudaWeight1D(fastllm::Data &bias, std::vector <int> &multiCudaCurrentDevices, DivisionScheme divisionScheme) {
    if (bias.multiDeviceData) return true;
    if (bias.dims.size() != 1 || multiCudaCurrentDevices.empty() || bias.unitSizeDiv != 1)
        return false;
    const int root = multiCudaCurrentDevices.front();
    for (int device : multiCudaCurrentDevices) {
        for (const auto &range : divisionScheme[device]) {
            if (range.first < 0 || range.second < range.first || range.second > bias.dims[0])
                return false;
        }
    }
    const int previous = FastllmCudaGetDevice();
    bias.ToDevice(fastllm::DataDevice::CUDA, {root}, true);
    FastllmCudaSetDevice(root);
    // Snapshot the small 1D weight before switching devices. Peer copies on
    // different device streams must not race reuse of a pooled staging buffer.
    std::vector<uint8_t> source(bias.GetBytes());
    if (!source.empty())
        FastllmCudaCopyFromDeviceToHost(source.data(), bias.cudaData, source.size());
    std::map<int, std::unique_ptr<fastllm::Data>> shards;
    for (int device : multiCudaCurrentDevices) {
        int mallocType = 0;
        std::string specialId;
        SwitchDeviceAndGetInfos(device, specialId, mallocType);
        const auto &ranges = divisionScheme[device];
        int length = 0;
        for (const auto &range : ranges) length += range.second - range.first;
        auto shard = std::make_unique<fastllm::Data>(bias.dataType, std::vector<int>{length});
        shard->dataDevice = mallocType == 0 ? fastllm::DataDevice::CPU : fastllm::DataDevice::CUDA;
        shard->dataDeviceIds = {device};
        shard->name = bias.name;
        shard->isModelWeight = bias.isModelWeight;
        shard->Allocate();
        size_t offset = 0;
        for (const auto &range : ranges) {
            const size_t bytes = size_t(range.second - range.first) * bias.unitSize;
            if (!bytes) continue;
            const auto *src = source.data() + size_t(range.first) * bias.unitSize;
            if (mallocType == 0) {
                std::memcpy(shard->cpuData + offset, src, bytes);
            } else {
                auto state = cudaMemcpy(static_cast<uint8_t *>(shard->cudaData) + offset, src, bytes, cudaMemcpyHostToDevice);
                if (state != cudaSuccess) {
                    FastllmCudaSetDevice(previous);
                    checkCudaErrors("Error: CUDA error when splitting a 1D weight!", state);
                    return false;
                }
            }
            offset += bytes;
        }
        shards[device] = std::move(shard);
    }
    FastllmCudaSetDevice(previous);
    for (auto &entry : shards) bias.multiDeviceDatas[entry.first] = entry.second.release();
    bias.multiDeviceData = true;
    bias.tpLayout = fastllm::TP_LAYOUT_SHARDED;
    bias.tpAxis = 0;
    bias.tpGlobalDims = bias.dims;
    bias.tpRanges = divisionScheme;
    return true;
}

std::vector <bool> streamInits = std::vector <bool> (4, 0);
cudaStream_t streams[4];

cudaStream_t *GetFastllmStream(int id) {
    if (!streamInits[id]) {
        streamInits[id] = true;
        cudaSetDevice(id);
        cudaStreamCreate(&streams[id]);
        cudaSetDevice(0);
    }
    return &streams[id];
}

// 全局变量存储通信器
// Key: deviceId, Value: ncclComm_t
static std::map<int, ncclComm_t> g_ncclComms;
static std::map<int, int> g_ncclRanks;
static bool g_ncclInitialized = false;
static int g_ncclWorldSize = 0;
static std::atomic<uint64_t> g_ncclGeneration{0};
static std::mutex g_ncclInitMutex;
// Follows the main communicator group's lifetime. As with g_ncclComms,
// initialization/replacement must not overlap active collectives.
static std::unique_ptr<fastllm::NcclSubmitRendezvous> g_ncclSubmitRendezvous;
#ifndef USE_ROCM
// Experimental opt-in, initialized with the main communicator before warmup.
// Keep small collectives and graph capture on the established paths.
static std::unique_ptr<fastllm::TP2WHT6AllReduce> g_tp2WHT6AllReduce;
static std::map<int, std::unique_ptr<fastllm::TP2MlpPipeline>> g_tp2MlpPipelines;
#endif

struct FastllmNcclGraphPeerComms {
    int devices[2] = {-1, -1};
    ncclComm_t comms[2] = {nullptr, nullptr};
};

// P2P graph nodes cannot share g_ncclComms with TP/EP collectives: ranks that
// are not part of a point-to-point transfer would then observe a different
// operation order on the same communicator.  Keep one small two-rank domain
// per layer-boundary device pair instead.
static std::mutex g_ncclGraphPeerMutex;
static std::map<std::pair<int, int>, FastllmNcclGraphPeerComms>
    g_ncclGraphPeerComms;
static std::mutex g_cudaPeerAccessMutex;
static std::map<std::vector<int>, bool> g_cudaPeerAccessStates;

static std::vector<int> FastllmUniqueNcclDevices(const std::vector<int> &devices) {
    std::vector<int> uniqueDevices;
    uniqueDevices.reserve(devices.size());
    for (int device : devices) {
        if (device >= 0 && std::find(uniqueDevices.begin(), uniqueDevices.end(), device) == uniqueDevices.end()) {
            uniqueDevices.push_back(device);
        }
    }
    return uniqueDevices;
}

bool FastllmCudaPeerAccessInit(const std::vector<int> &devices) {
    std::vector<int> uniqueDevices = FastllmUniqueNcclDevices(devices);
    if (uniqueDevices.empty()) {
        return false;
    }
    std::sort(uniqueDevices.begin(), uniqueDevices.end());

    std::lock_guard<std::mutex> guard(g_cudaPeerAccessMutex);
    auto cached = g_cudaPeerAccessStates.find(uniqueDevices);
    if (cached != g_cudaPeerAccessStates.end()) {
        return cached->second;
    }

    int originalDevice = -1;
    cudaError_t state = cudaGetDevice(&originalDevice);
    bool ready = state == cudaSuccess;
    if (!ready) {
        cudaGetLastError();
    }
    for (int device : uniqueDevices) {
        if (!ready) {
            break;
        }
        state = cudaSetDevice(device);
        if (state != cudaSuccess) {
            cudaGetLastError();
            ready = false;
            break;
        }
        for (int peer : uniqueDevices) {
            if (peer == device) {
                continue;
            }
            int canAccess = 0;
            state = cudaDeviceCanAccessPeer(&canAccess, device, peer);
            if (state != cudaSuccess || !canAccess) {
                if (state != cudaSuccess) {
                    cudaGetLastError();
                }
                ready = false;
                break;
            }
            state = cudaDeviceEnablePeerAccess(peer, 0);
            if (state == cudaErrorPeerAccessAlreadyEnabled) {
                cudaGetLastError();
            } else if (state != cudaSuccess) {
                cudaGetLastError();
                ready = false;
                break;
            }
        }
    }
    if (originalDevice >= 0 && cudaSetDevice(originalDevice) != cudaSuccess) {
        cudaGetLastError();
        ready = false;
    }
    g_cudaPeerAccessStates[uniqueDevices] = ready;
    return ready;
}

static size_t FastllmNcclDataTypeBytes(int dataType) {
    if (dataType == fastllm::DataType::INT8) {
        return sizeof(int8_t);
    } else if (dataType == fastllm::DataType::FLOAT32) {
        return sizeof(float);
    } else if (dataType == fastllm::DataType::INT32) {
        return sizeof(int32_t);
    } else if (dataType == fastllm::DataType::FLOAT16 || dataType == fastllm::DataType::BFLOAT16) {
        return sizeof(uint16_t);
    }
    return 0;
}

static ncclComm_t FindNcclCommNoLog(int deviceId) {
    auto it = g_ncclComms.find(deviceId);
    return it == g_ncclComms.end() ? nullptr : it->second;
}

// Blocking NCCL calls (including GroupEnd/CommAbort) cannot be bounded by
// polling their return value. A watchdog bounds the whole startup attempt;
// timed-out collectives cannot safely fall back to inference in this process.
class FastllmNcclInitWatchdog {
public:
    FastllmNcclInitWatchdog() {
        long timeoutMs = 60000;
        if (const char *value = std::getenv("FASTLLM_NCCL_INIT_TIMEOUT_MS")) {
            char *end = nullptr;
            errno = 0;
            long parsed = std::strtol(value, &end, 10);
            if (errno == 0 && end != value && *end == '\0' &&
                parsed > 0 && parsed <= 3600000) {
                timeoutMs = parsed;
            } else {
                std::fprintf(stderr, "[Fastllm] Invalid FASTLLM_NCCL_INIT_TIMEOUT_MS; using 60000 ms.\n");
            }
        }
        worker = std::thread([this, timeoutMs] {
            std::unique_lock<std::mutex> lock(mutex);
            if (!cv.wait_for(lock, std::chrono::milliseconds(timeoutMs),
                             [this] { return finished; })) {
                std::fprintf(stderr,
                    "[Fastllm] NCCL initialization/self-test timed out after %ld ms; terminating to avoid invalid TP results.\n",
                    timeoutMs);
                std::fflush(stderr);
                // Do not run CUDA/NCCL cleanup or static destructors while
                // another thread may be stuck inside the driver/library.
                std::_Exit(EXIT_FAILURE);
            }
        });
    }
    ~FastllmNcclInitWatchdog() { Finish(); }
    void Finish() {
        {
            std::lock_guard<std::mutex> lock(mutex);
            finished = true;
        }
        cv.notify_one();
        if (worker.joinable()) worker.join();
    }
private:
    std::mutex mutex;
    std::condition_variable cv;
    bool finished = false;
    std::thread worker;
};

[[noreturn]] static void FastllmNcclInitFailed(
        const std::vector<ncclComm_t> &comms, const char *reason) {
    std::fprintf(stderr,
        "[Fastllm] NCCL %s. Check the loaded NCCL library, CUDA runtime/driver and GPU connectivity.\n",
        reason);
    std::fflush(stderr);
    // NCCL itself may write its detailed diagnostic to buffered stdout.
    std::fflush(stdout);
    // A failed group may still have outstanding work. Abort before releasing
    // anything it can access; the startup watchdog also bounds this cleanup.
    for (ncclComm_t comm : comms) {
        if (comm != nullptr) ncclCommAbort(comm);
    }
    // Failure must not wait for stdin, report success, or run CUDA destructors.
    // The driver reclaims startup buffers when this process exits.
    std::_Exit(EXIT_FAILURE);
}

static bool FastllmNcclSelfTest(const std::vector<int> &devices) {
    const int numGPUs = (int)devices.size();
    const int count = 1024;
    const float expect = (float)numGPUs * (numGPUs + 1) / 2.0f;
    std::vector<void*> buffers(numGPUs, nullptr);
    std::vector<float> host(count);
    auto cudaOk = [](cudaError_t result, const char *stage, int device) {
        if (result == cudaSuccess) return true;
        std::fprintf(stderr, "[Fastllm] NCCL self-test %s on device %d: %s\n",
                     stage, device, cudaGetErrorString(result));
        return false;
    };
    auto ncclOk = [](ncclResult_t result, const char *stage, int device) {
        if (result == ncclSuccess) return true;
        std::fprintf(stderr, "[Fastllm] NCCL self-test %s on device %d: %s\n",
                     stage, device, ncclGetErrorString(result));
        return false;
    };
    int originalDevice = -1;
    bool ok = cudaOk(cudaGetDevice(&originalDevice), "get device", -1);
    for (int i = 0; i < numGPUs && ok; ++i) {
        std::fill(host.begin(), host.end(), (float)(i + 1));
        ok = cudaOk(cudaSetDevice(devices[i]), "select device", devices[i]) &&
             cudaOk(cudaMalloc(&buffers[i], count * sizeof(float)), "allocate", devices[i]) &&
             cudaOk(cudaMemcpy(buffers[i], host.data(), count * sizeof(float),
                               cudaMemcpyHostToDevice), "upload", devices[i]);
    }
    if (ok && ncclOk(ncclGroupStart(), "group start", -1)) {
        // One host thread submits all ranks: grouping is required even for
        // older NCCL versions, otherwise the first rank may wait for peers.
        for (int i = 0; i < numGPUs && ok; ++i) {
            ok = cudaOk(cudaSetDevice(devices[i]), "select device", devices[i]) &&
                 ncclOk(ncclAllReduce(buffers[i], buffers[i], count, ncclFloat, ncclSum,
                                     g_ncclComms[devices[i]], cudaStreamPerThread),
                        "all-reduce launch", devices[i]);
        }
        // Always close a successfully opened group, including a partial launch.
        bool groupOk = ncclOk(ncclGroupEnd(), "group end", -1);
        ok = ok && groupOk;
    } else {
        ok = false;
    }

    // CUDA synchronization alone can wait forever on an NCCL async error.
    // Poll every outstanding rank so a failure on any peer is noticed early.
    std::vector<bool> complete(numGPUs, false);
    int remaining = numGPUs;
    while (ok && remaining > 0) {
        for (int i = 0; i < numGPUs && ok; ++i) {
            if (complete[i]) continue;
            ncclResult_t asyncError = ncclSuccess;
            ok = ncclOk(ncclCommGetAsyncError(g_ncclComms[devices[i]], &asyncError),
                        "query async error", devices[i]) &&
                 ncclOk(asyncError, "async error", devices[i]) &&
                 cudaOk(cudaSetDevice(devices[i]), "select device", devices[i]);
            if (!ok) break;
            cudaError_t status = cudaStreamQuery(cudaStreamPerThread);
            if (status == cudaSuccess) {
                complete[i] = true;
                --remaining;
            } else if (status != cudaErrorNotReady) {
                ok = cudaOk(status, "query completion", devices[i]);
            }
        }
        if (ok && remaining > 0) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    }
    for (int i = 0; i < numGPUs && ok; ++i) {
        ok = cudaOk(cudaSetDevice(devices[i]), "select device", devices[i]) &&
             cudaOk(cudaMemcpy(host.data(), buffers[i], count * sizeof(float),
                               cudaMemcpyDeviceToHost), "read result", devices[i]);
        if (!ok) break;
        for (int j = 0; j < count; ++j) {
            if (!std::isfinite(host[j]) || std::fabs(host[j] - expect) > 1e-3f) {
                std::fprintf(stderr,
                    "[Fastllm] NCCL self-test mismatch on device %d at element %d: expected %f, got %f\n",
                    devices[i], j, expect, host[j]);
                ok = false;
                break;
            }
        }
    }
    // On failure the caller aborts all communicators and terminates. Do not
    // cudaFree buffers that an incomplete collective could still be using.
    if (!ok) return false;
    for (int i = 0; i < numGPUs; ++i) {
        if (!cudaOk(cudaSetDevice(devices[i]), "select device", devices[i]) ||
            !cudaOk(cudaFree(buffers[i]), "free buffer", devices[i])) return false;
    }
    return cudaOk(cudaSetDevice(originalDevice), "restore device", originalDevice);
}

uint64_t FastllmGetNcclGeneration() {
    return g_ncclGeneration.load(std::memory_order_acquire);
}

#ifndef USE_ROCM
static void FastllmTp2DmaArReset();
#endif

bool FastllmInitNccl(const std::vector<int>& devices) {
    std::lock_guard<std::mutex> initGuard(g_ncclInitMutex);
    std::vector<int> uniqueDevices = FastllmUniqueNcclDevices(devices);
    if (uniqueDevices.size() <= 1) {
        return false;
    }

    int numGPUs = uniqueDevices.size();
    bool ready = g_ncclInitialized && g_ncclWorldSize == numGPUs &&
                 (int)g_ncclComms.size() == numGPUs;
    if (ready) {
        for (int device : uniqueDevices) {
            auto it = g_ncclComms.find(device);
            if (it == g_ncclComms.end() || it->second == nullptr) {
                ready = false;
                break;
            }
        }
    }
    if (ready) {
        FastllmCudaCustomAllReduceInit(uniqueDevices);
        return true;
    }

    FastllmNcclInitWatchdog startupWatchdog;

    // Publish a new generation before tearing down the old group. Even if a
    // future initialization error prevents custom state from being rebuilt,
    // every rank will consistently reject the stale state and use NCCL.
    g_ncclGeneration.fetch_add(1, std::memory_order_acq_rel);
    FastllmCudaCustomAllReduceReset();
#ifndef USE_ROCM
    FastllmTp2DmaArReset();
#endif
    g_ncclSubmitRendezvous.reset();
#ifndef USE_ROCM
    g_tp2WHT6AllReduce.reset();
    g_tp2MlpPipelines.clear();
#endif

    for (auto &it : g_ncclComms) {
        if (it.second != nullptr) {
            ncclCommDestroy(it.second);
        }
    }
    g_ncclComms.clear();
    g_ncclRanks.clear();
    g_ncclInitialized = false;
    g_ncclWorldSize = 0;

    std::vector<ncclComm_t> comms(numGPUs);

    for (int device : uniqueDevices) {
        cudaSetDevice(device);
        cudaFree(0);
    }

    // ncclCommInitAll 会在这一组设备之间建立通信域
    // 注意：这会阻塞，直到所有卡都就绪
    ncclResult_t initRes = ncclCommInitAll(comms.data(), numGPUs, uniqueDevices.data());
    if (initRes != ncclSuccess) {
        std::fprintf(stderr, "[Fastllm] ncclCommInitAll failed: %s\n", ncclGetErrorString(initRes));
        FastllmNcclInitFailed(comms, "communicator initialization failed");
    }

    // 将生成的 comms 存入 map，方便后续通过 deviceId 查找
    for(int i = 0; i < numGPUs; ++i) {
        g_ncclComms[uniqueDevices[i]] = comms[i];
        g_ncclRanks[uniqueDevices[i]] = i;
    }

    if (!FastllmNcclSelfTest(uniqueDevices)) {
        FastllmNcclInitFailed(comms, "self-test failed");
    }
    startupWatchdog.Finish();

    g_ncclInitialized = true;
    g_ncclWorldSize = numGPUs;
#ifndef USE_ROCM
    const char *tp4Overlap = std::getenv("FASTLLM_QWEN35_TP4_MLP_OVERLAP");
    if (numGPUs == 4 && tp4Overlap != nullptr && std::strcmp(tp4Overlap, "1") == 0) {
        for (int device : uniqueDevices) {
            g_tp2MlpPipelines.emplace(device, std::make_unique<fastllm::TP2MlpPipeline>());
        }
    }
#endif
    // Every multi-rank TP group meets around NCCL submission: even-rank
    // collectives also fall back to NCCL for large tensors, and a rank
    // entering the next GEMM/allocator while a peer is still submitting can
    // deadlock on the CUDA driver lock (upstream #722: TP=2 + MTP long
    // context prefill stalled at the 256-page boundary).
    if (numGPUs > 1) {
        g_ncclSubmitRendezvous.reset(new fastllm::NcclSubmitRendezvous(numGPUs));
    }
    // Initialize the optional graph-safe small all-reduce before any captured
    // collective.  Failure is non-fatal: FastllmNcclAllReduce keeps NCCL as
    // the established fallback.
    FastllmCudaCustomAllReduceInit(uniqueDevices);
    // 通知 CUDA 分配器：NCCL 已激活。此后真实 cudaMalloc 前会先排空在途集合通信，
    // 避免 cudaMalloc 与 NCCL 主机 proxy 争用 CUDA 驱动锁导致的跨 rank 死锁。
    FastllmCudaSetNcclActive(true);
#ifndef USE_ROCM
    auto enabled = [](const char *name) {
        const char *value = std::getenv(name);
        return value && std::strcmp(value, "1") == 0;
    };
    const bool wht6 = enabled("FASTLLM_TP2_WHT6_ALLREDUCE");
    const bool overlap = enabled("FASTLLM_TP2_MLP_OVERLAP");
    if (numGPUs == 2 && (wht6 || overlap)) {
        // Decide for the whole group before either rank can enter a collective.
        // Other architectures keep their existing paths even if flags are set.
        bool ampere = true;
        for (int device : uniqueDevices) {
            cudaDeviceProp properties{};
            cudaError_t status = cudaGetDeviceProperties(&properties, device);
            if (status != cudaSuccess) {
                cudaGetLastError();
                ampere = false;
                break;
            }
            ampere = ampere && properties.major == 8 &&
                (properties.minor == 0 || properties.minor == 6);
        }
        if (ampere && overlap) {
            for (int device : uniqueDevices) {
                g_tp2MlpPipelines.emplace(device, std::make_unique<fastllm::TP2MlpPipeline>());
            }
        }
        if (ampere && wht6) {
            auto candidate = std::make_unique<fastllm::TP2WHT6AllReduce>();
            cudaError_t status = candidate->Init(uniqueDevices[0], uniqueDevices[1]);
            if (status == cudaSuccess) {
                g_tp2WHT6AllReduce = std::move(candidate);
                printf("[Fastllm] TP2 WHT6 enabled: GPU %d/%d, 1-32 MiB, eager FP16 contributions.\n",
                       uniqueDevices[0], uniqueDevices[1]);
            } else {
                printf("[Fastllm] TP2 WHT6 initialization failed (%s); using NCCL.\n",
                       cudaGetErrorString(status));
                cudaGetLastError();
            }
        }
    }
#endif
    printf("NCCL Initialized for %d devices.\n", numGPUs);
    return true;
}

bool FastllmInitNcclGraphPeer(int srcDevice, int dstDevice) {
    if (srcDevice < 0 || dstDevice < 0) {
        return false;
    }
    if (srcDevice == dstDevice) {
        return true;
    }

    int firstDevice = std::min(srcDevice, dstDevice);
    int secondDevice = std::max(srcDevice, dstDevice);
    std::pair<int, int> key(firstDevice, secondDevice);
    std::lock_guard<std::mutex> guard(g_ncclGraphPeerMutex);
    auto existing = g_ncclGraphPeerComms.find(key);
    if (existing != g_ncclGraphPeerComms.end() &&
        existing->second.comms[0] != nullptr &&
        existing->second.comms[1] != nullptr) {
        return true;
    }

    int originalDevice = FastllmCudaGetDevice();
    int devices[2] = {firstDevice, secondDevice};
    ncclComm_t comms[2] = {nullptr, nullptr};
    for (int device : devices) {
        cudaError_t state = cudaSetDevice(device);
        if (state != cudaSuccess) {
            cudaGetLastError();
            FastllmCudaSetDevice(originalDevice);
            FastllmCudaSetThreadError();
            std::fprintf(stderr,
                         "Error: cannot select GPU %d while initializing the "
                         "CUDA graph NCCL peer communicator.\n",
                         device);
            std::fflush(stderr);
            return false;
        }
        state = cudaFree(0);
        if (state != cudaSuccess) {
            cudaGetLastError();
            FastllmCudaSetDevice(originalDevice);
            FastllmCudaSetThreadError();
            std::fprintf(stderr,
                         "Error: cannot initialize CUDA context on GPU %d for "
                         "the graph peer communicator.\n",
                         device);
            std::fflush(stderr);
            return false;
        }
    }

    ncclResult_t initState = ncclCommInitAll(comms, 2, devices);
    FastllmCudaSetDevice(originalDevice);
    if (initState != ncclSuccess) {
        for (ncclComm_t comm : comms) {
            if (comm != nullptr) {
                ncclCommDestroy(comm);
            }
        }
        FastllmCudaSetThreadError();
        std::fprintf(stderr,
                     "Error: NCCL graph peer communicator initialization "
                     "failed for GPU %d <-> GPU %d: %s\n",
                     firstDevice, secondDevice, ncclGetErrorString(initState));
        std::fflush(stderr);
        return false;
    }

    FastllmNcclGraphPeerComms peer;
    peer.devices[0] = firstDevice;
    peer.devices[1] = secondDevice;
    peer.comms[0] = comms[0];
    peer.comms[1] = comms[1];
    g_ncclGraphPeerComms[key] = peer;
    FastllmCudaSetNcclActive(true);
    return true;
}

bool FastllmNcclGraphPeerCopy(int dstDevice, void *dst,
                              int srcDevice, const void *src, size_t bytes) {
    if (bytes == 0 || dst == src) {
        return true;
    }
    if (srcDevice == dstDevice || srcDevice < 0 || dstDevice < 0 ||
        src == nullptr || dst == nullptr) {
        FastllmCudaSetThreadError();
        return false;
    }

    int firstDevice = std::min(srcDevice, dstDevice);
    int secondDevice = std::max(srcDevice, dstDevice);
    FastllmNcclGraphPeerComms peer;
    {
        std::lock_guard<std::mutex> guard(g_ncclGraphPeerMutex);
        auto it = g_ncclGraphPeerComms.find({firstDevice, secondDevice});
        if (it == g_ncclGraphPeerComms.end() ||
            it->second.comms[0] == nullptr || it->second.comms[1] == nullptr) {
            FastllmCudaSetThreadError();
            std::fprintf(stderr,
                         "Error: CUDA graph peer copy GPU %d -> GPU %d has no "
                         "preinitialized NCCL communicator.\n",
                         srcDevice, dstDevice);
            std::fflush(stderr);
            return false;
        }
        peer = it->second;
    }

    int srcRank = srcDevice == peer.devices[0] ? 0 : 1;
    int dstRank = dstDevice == peer.devices[0] ? 0 : 1;
    int originalDevice = FastllmCudaGetDevice();
    ncclResult_t groupStartState = ncclGroupStart();
    ncclResult_t sendState = ncclSuccess;
    ncclResult_t recvState = ncclSuccess;
    ncclResult_t groupEndState = ncclSuccess;
    cudaError_t srcDeviceState = cudaSuccess;
    cudaError_t dstDeviceState = cudaSuccess;
    if (groupStartState == ncclSuccess) {
        srcDeviceState = cudaSetDevice(srcDevice);
        if (srcDeviceState == cudaSuccess) {
            sendState = ncclSend(src, bytes, ncclUint8, dstRank,
                                 peer.comms[srcRank], cudaStreamPerThread);
        }
        dstDeviceState = cudaSetDevice(dstDevice);
        if (dstDeviceState == cudaSuccess) {
            recvState = ncclRecv(dst, bytes, ncclUint8, srcRank,
                                 peer.comms[dstRank], cudaStreamPerThread);
        }
        groupEndState = ncclGroupEnd();
    }
    cudaError_t restoreState = cudaSetDevice(originalDevice);

    bool ok = groupStartState == ncclSuccess &&
              sendState == ncclSuccess && recvState == ncclSuccess &&
              groupEndState == ncclSuccess &&
              srcDeviceState == cudaSuccess && dstDeviceState == cudaSuccess &&
              restoreState == cudaSuccess;
    if (!ok) {
        if (srcDeviceState != cudaSuccess || dstDeviceState != cudaSuccess ||
            restoreState != cudaSuccess) {
            cudaGetLastError();
        }
        FastllmCudaSetThreadError();
        const ncclResult_t ncclState = groupStartState != ncclSuccess ? groupStartState :
            (sendState != ncclSuccess ? sendState :
             (recvState != ncclSuccess ? recvState : groupEndState));
        std::fprintf(stderr,
                     "Error: NCCL CUDA graph peer copy failed for GPU %d -> "
                     "GPU %d (bytes=%zu, nccl=%s, cuda=%s/%s/%s).\n",
                     srcDevice, dstDevice, bytes,
                     ncclGetErrorString(ncclState),
                     cudaGetErrorString(srcDeviceState),
                     cudaGetErrorString(dstDeviceState),
                     cudaGetErrorString(restoreState));
        std::fflush(stderr);
    }
    return ok;
}

ncclComm_t GetNcclComm(int deviceId) {
    if (g_ncclComms.find(deviceId) != g_ncclComms.end()) {
        return g_ncclComms[deviceId];
    }
    printf("Error: No NCCL comm found for device %d\n", deviceId);
    return nullptr;
}

// 集合通信发射后是否立即同步：warmup/权重加载阶段返回 true 以防跨 rank 死锁，
// warmup 结束后返回 false，稳态前向异步发射以恢复通信/计算重叠(见 FastllmCudaSetNcclForceSync)。
// 流捕获期间必须返回 false：cudaStreamSynchronize 属于捕获期间被禁止的调用，会直接
// invalidate 正在进行的 CUDA graph 捕获；捕获期间集合通信只是被录制、并未真正执行，
// 不存在与真实 cudaMalloc 争用驱动锁的死锁风险，跳过同步是安全的。
static bool FastllmNcclPostSyncEnabled(cudaStream_t stream) {
    if (!FastllmCudaGetNcclForceSync()) {
        return false;
    }
    cudaStreamCaptureStatus captureStatus = cudaStreamCaptureStatusNone;
    cudaError_t captureState = cudaStreamIsCapturing(stream, &captureStatus);
    if (captureState != cudaSuccess) {
        FastllmCudaSetThreadError();
        cudaGetLastError();
        return false;
    }
    if (captureStatus != cudaStreamCaptureStatusNone) {
        return false;
    }
    return true;
}

namespace {

// Keep the direct-read path bounded to the same 8 MiB envelope used by
// vLLM's one-stage custom all-reduce.  Decode batches for wide dense models
// readily exceed the old 64K-element speculative-decoding limit (for example,
// batch 64 x hidden 5120 is 640 KiB), where falling back to NCCL dominates the
// layer time despite the tensor still being a good fit for one-stage P2P.
constexpr int FASTLLM_TP2_P2P_MIN_ELEMENTS = 4096;
constexpr size_t FASTLLM_TP2_P2P_MAX_BYTES =
    8ULL * 1024ULL * 1024ULL;
constexpr int FASTLLM_TP2_P2P_MAX_BLOCKS = 36;

struct alignas(128) FastllmTP2P2PSignal {
    // Three synchronization points (entry, reduce-scatter, all-gather) and two
    // alternating slots prevent a faster rank from overwriting a flag before
    // its peer has observed it.
    uint32_t flags[3][2][FASTLLM_TP2_P2P_MAX_BLOCKS][2];
};

struct FastllmTP2P2PState {
    struct HostPointerSlot {
        std::atomic<uint32_t> sequences[2];
        std::atomic<uintptr_t> inputPointers[2];
        std::atomic<uintptr_t> destPointers[2];
        std::atomic<bool> eligible[2];

        HostPointerSlot() {
            for (int rank = 0; rank < 2; rank++) {
                sequences[rank].store(0, std::memory_order_relaxed);
                inputPointers[rank].store(0, std::memory_order_relaxed);
                destPointers[rank].store(0, std::memory_order_relaxed);
                eligible[rank].store(true, std::memory_order_relaxed);
            }
        }
    };

    std::mutex initMutex;
    bool initialized = false;
    bool available = false;
    int devices[2] = {-1, -1};
    FastllmTP2P2PSignal *signals[2] = {nullptr, nullptr};
    void *sumInputs[2] = {nullptr, nullptr};
    int maxSumBlocks = FASTLLM_TP2_P2P_MAX_BLOCKS;
    bool twoSliceFp32 = true;
    bool sm70InPlace = true;
    std::atomic<uint32_t> sequence[2];
    HostPointerSlot hostPointerSlots[2];

    FastllmTP2P2PState() {
        sequence[0].store(0, std::memory_order_relaxed);
        sequence[1].store(0, std::memory_order_relaxed);
    }
};

FastllmTP2P2PState &FastllmGetTP2P2PState() {
    static FastllmTP2P2PState state;
    return state;
}

__device__ __forceinline__ void FastllmTP2StoreRelease(uint32_t *address,
                                                       uint32_t value) {
    // Like vLLM's one-stage custom all-reduce, this barrier only coordinates
    // kernel progress; it does not publish preceding writes.
    asm volatile("st.volatile.global.u32 [%1], %0;" ::
                 "r"(value), "l"(address));
}

__device__ __forceinline__ uint32_t FastllmTP2LoadAcquire(
        const uint32_t *address) {
    uint32_t value;
    asm volatile("ld.volatile.global.u32 %0, [%1];" :
                 "=r"(value) : "l"(address));
    return value;
}

__device__ __forceinline__ void FastllmTP2StoreReleaseSystem(
        uint32_t *address, uint32_t value) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("st.release.sys.global.u32 [%1], %0;" ::
                 "r"(value), "l"(address));
#else
    asm volatile("membar.sys; st.volatile.global.u32 [%1], %0;" ::
                 "r"(value), "l"(address));
#endif
}

__device__ __forceinline__ uint32_t FastllmTP2LoadAcquireSystem(
        const uint32_t *address) {
    uint32_t value;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" :
                 "=r"(value) : "l"(address));
#else
    asm volatile("ld.volatile.global.u32 %0, [%1]; membar.gl;" :
                 "=r"(value) : "l"(address));
#endif
    return value;
}

template <typename T>
__device__ __forceinline__ T FastllmTP2AddValue(T a, T b);

template <>
__device__ __forceinline__ half FastllmTP2AddValue(half a, half b) {
    return __hadd(a, b);
}

template <>
__device__ __forceinline__ __nv_bfloat16 FastllmTP2AddValue(
        __nv_bfloat16 a, __nv_bfloat16 b) {
    return __float2bfloat16(__bfloat162float(a) + __bfloat162float(b));
}

template <>
__device__ __forceinline__ float FastllmTP2AddValue(float a, float b) {
    return a + b;
}

template <typename T>
struct alignas(16) FastllmTP2Packed {
    T values[16 / sizeof(T)];
};

// FastLLM runs TP ranks in persistent host workers in the same process, so
// peer-access UVA pointers can be exchanged before launch.  Keeping pointer
// publication out of the GPU kernel removes one system-scope release/acquire
// per block.  The remaining two barriers deliberately match vLLM's one-stage
// custom all-reduce: they only coordinate progress and therefore use volatile
// global loads/stores rather than system fences.
template <typename T>
__global__ __launch_bounds__(512, 1) void FastllmTP2P2PReduceAddKnownPeerKernel(
        T *dst, const T *residual, const T *localInput,
        const T *peerInput, int count,
        FastllmTP2P2PSignal *selfSignal,
        FastllmTP2P2PSignal *peerSignal,
        int rank, uint32_t sequence) {
    const int peerRank = 1 - rank;
    const int slot = sequence & 1;
    if (threadIdx.x == 0) {
        FastllmTP2StoreRelease(
            &peerSignal->flags[0][slot][blockIdx.x][rank], sequence);
        while (FastllmTP2LoadAcquire(
                   &selfSignal->flags[0][slot][blockIdx.x][peerRank]) !=
               sequence) {
        }
    }
    __syncthreads();

    using Packed = FastllmTP2Packed<T>;
    constexpr int valuesPerPack = 16 / sizeof(T);
    const int packedCount = count / valuesPerPack;
    Packed *packedDst = (Packed*)dst;
    const Packed *packedResidual = (const Packed*)residual;
    const Packed *packedLocal = (const Packed*)localInput;
    const Packed *packedPeer = (const Packed*)peerInput;
    for (int index = blockIdx.x * blockDim.x + threadIdx.x;
         index < packedCount; index += gridDim.x * blockDim.x) {
        Packed localValue = packedLocal[index];
        Packed peerValue = packedPeer[index];
        Packed rank0 = rank == 0 ? localValue : peerValue;
        Packed rank1 = rank == 0 ? peerValue : localValue;
        Packed residualValue = packedResidual[index];
#pragma unroll
        for (int i = 0; i < valuesPerPack; i++) {
            rank0.values[i] = FastllmTP2AddValue(
                residualValue.values[i], rank0.values[i]);
            rank0.values[i] = FastllmTP2AddValue(
                rank0.values[i], rank1.values[i]);
        }
        packedDst[index] = rank0;
    }

    __syncthreads();
    if (threadIdx.x == 0) {
        FastllmTP2StoreRelease(
            &peerSignal->flags[1][slot][blockIdx.x][rank], sequence);
        while (FastllmTP2LoadAcquire(
                   &selfSignal->flags[1][slot][blockIdx.x][peerRank]) !=
               sequence) {
        }
    }
}

bool FastllmInitTP2P2PState(FastllmTP2P2PState &state) {
    std::lock_guard<std::mutex> guard(state.initMutex);
    if (state.initialized) {
        return state.available;
    }
    // NCCL establishes the rank-to-device mapping. If it is not ready yet,
    // leave initialization retryable rather than permanently disabling the
    // fast path during model warmup.
    if (g_ncclWorldSize != 2 || g_ncclRanks.size() != 2) {
        return false;
    }

    for (auto &it : g_ncclRanks) {
        if (it.second < 0 || it.second >= 2) {
            state.initialized = true;
            return false;
        }
        state.devices[it.second] = it.first;
    }
    if (state.devices[0] < 0 || state.devices[1] < 0) {
        state.initialized = true;
        return false;
    }

    int canAccess01 = 0, canAccess10 = 0;
    if (cudaDeviceCanAccessPeer(&canAccess01, state.devices[0], state.devices[1]) != cudaSuccess ||
        cudaDeviceCanAccessPeer(&canAccess10, state.devices[1], state.devices[0]) != cudaSuccess ||
        !canAccess01 || !canAccess10) {
        cudaGetLastError();
        state.initialized = true;
        return false;
    }

    int oldDevice = 0;
    cudaGetDevice(&oldDevice);
    bool ok = true;
    for (int rank = 0; rank < 2; rank++) {
        cudaSetDevice(state.devices[rank]);
        // Bound the rendezvous grid by the smaller GPU: every block must be
        // able to run concurrently even on devices with fewer than 36 SMs.
        int multiprocessors = 0;
        if (cudaDeviceGetAttribute(&multiprocessors, cudaDevAttrMultiProcessorCount,
                                   state.devices[rank]) != cudaSuccess || multiprocessors <= 0) {
            cudaGetLastError(); ok = false; break;
        }
        state.maxSumBlocks = std::min(state.maxSumBlocks, multiprocessors);
        cudaDeviceProp prop{};
        const bool gotProp = cudaGetDeviceProperties(&prop, state.devices[rank]) == cudaSuccess;
        state.twoSliceFp32 &= gotProp && prop.major == 12 && prop.minor == 0;
        state.sm70InPlace &= gotProp && prop.major == 7 && prop.minor == 0;
        cudaError_t peerState = cudaDeviceEnablePeerAccess(state.devices[1 - rank], 0);
        if (peerState == cudaErrorPeerAccessAlreadyEnabled) {
            cudaGetLastError();
        } else if (peerState != cudaSuccess) {
            cudaGetLastError();
            ok = false;
            break;
        }
        if (cudaMalloc((void**)&state.signals[rank],
                       sizeof(FastllmTP2P2PSignal)) != cudaSuccess ||
            cudaMalloc(&state.sumInputs[rank], FASTLLM_TP2_P2P_MAX_BYTES) != cudaSuccess ||
            cudaMemset(state.signals[rank], 0,
                       sizeof(FastllmTP2P2PSignal)) != cudaSuccess) {
            cudaGetLastError();
            ok = false;
            break;
        }
        if (cudaDeviceSynchronize() != cudaSuccess) {
            cudaGetLastError();
            ok = false;
            break;
        }
    }

    if (!ok) {
        for (int rank = 0; rank < 2; rank++) {
            if (state.devices[rank] < 0) {
                continue;
            }
            cudaSetDevice(state.devices[rank]);
            if (state.signals[rank] != nullptr) {
                cudaFree(state.signals[rank]);
                state.signals[rank] = nullptr;
            }
            if (state.sumInputs[rank]) {
                cudaFree(state.sumInputs[rank]); state.sumInputs[rank] = nullptr;
            }
        }
    }
    cudaSetDevice(oldDevice);
    state.available = ok;
    state.initialized = true;
    if (state.available) {
        printf("[Fastllm] TP2 P2P small-tensor allreduce enabled for cuda:%d,%d.\n",
               state.devices[0], state.devices[1]);
        fflush(stdout);
    }
    return state.available;
}

template <typename T>
void FastllmLaunchTP2P2PReduceAddKnownPeer(
        T *dst, const T *residual, const T *localInput,
        const T *peerInput, int count,
        FastllmTP2P2PSignal *selfSignal,
        FastllmTP2P2PSignal *peerSignal,
        int rank, uint32_t sequence, cudaStream_t stream) {
    constexpr int valuesPerPack = 16 / sizeof(T);
    int packedCount = count / valuesPerPack;
    int blocks = std::max(1, std::min(FASTLLM_TP2_P2P_MAX_BLOCKS,
                                     (packedCount + 511) / 512));
    FastllmTP2P2PReduceAddKnownPeerKernel<T><<<blocks, 512, 0, stream>>>(
        dst, residual, localInput, peerInput, count,
        selfSignal, peerSignal, rank, sequence);
}

const void *FastllmTP2P2PExchangeHostPointer(
        FastllmTP2P2PState &state, int rank, uint32_t sequence,
        const void *localInput, bool locallyEligible = true,
        bool *bothEligible = nullptr,
        void *localDest = nullptr, void **peerDestOut = nullptr) {
    const int slot = sequence & 1;
    const int peerRank = 1 - rank;
    auto &hostSlot = state.hostPointerSlots[slot];
    hostSlot.inputPointers[rank].store(
        (uintptr_t)localInput, std::memory_order_relaxed);
    hostSlot.destPointers[rank].store(
        (uintptr_t)localDest, std::memory_order_relaxed);
    hostSlot.eligible[rank].store(locallyEligible, std::memory_order_relaxed);
    hostSlot.sequences[rank].store(sequence, std::memory_order_release);

    // Both TP ranks are persistent workers.  A short spin keeps their CUDA
    // launches aligned; yield occasionally so initialization or tracing never
    // starves the peer worker on CPU-constrained hosts.
    uint32_t spins = 0;
    while (hostSlot.sequences[peerRank].load(std::memory_order_acquire) !=
           sequence) {
        if ((++spins & 1023U) == 0) {
            // Share the NCCL group's cancellation state. A rank failure must
            // also release peers waiting in the eager P2P pointer exchange.
            if (g_ncclSubmitRendezvous && !g_ncclSubmitRendezvous->Error().empty()) {
                if (bothEligible) *bothEligible = false;
                FastllmCudaSetThreadError();
                return nullptr;
            }
            std::this_thread::yield();
        }
    }
    if (bothEligible != nullptr) {
        *bothEligible = locallyEligible &&
            hostSlot.eligible[peerRank].load(std::memory_order_relaxed);
    }
    if (peerDestOut != nullptr) {
        *peerDestOut = (void*)hostSlot.destPointers[peerRank].load(
            std::memory_order_relaxed);
    }
    return (const void*)hostSlot.inputPointers[peerRank].load(
        std::memory_order_relaxed);
}

// One packed vector per thread stays in registers until both ranks finish
// reading it. In particular, dest may alias localInput: storing before the
// second barrier would race with the peer's input load. Larger sums instead
// read immutable staging buffers; the final barrier also protects those
// buffers from being reused by the next collective.
template <typename T, bool Staged = false>
__global__ __launch_bounds__(512, 1) void FastllmTP2P2PReduceKnownPeerKernel(
        T *dst, const T *localInput, const T *peerInput, int count,
        FastllmTP2P2PSignal *selfSignal, FastllmTP2P2PSignal *peerSignal,
        int rank, uint32_t sequence) {
    const int peerRank = 1 - rank;
    const int slot = sequence & 1;
    if (threadIdx.x == 0) {
        FastllmTP2StoreReleaseSystem(
            &peerSignal->flags[0][slot][blockIdx.x][rank], sequence);
        while (FastllmTP2LoadAcquireSystem(
                   &selfSignal->flags[0][slot][blockIdx.x][peerRank]) != sequence) {}
    }
    __syncthreads();
    using Packed = FastllmTP2Packed<T>;
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    const bool valid = index < count / (16 / sizeof(T));
    auto add = [&](int offset) {
        Packed sum, local = ((const Packed*)localInput)[offset];
        Packed peer = ((const Packed*)peerInput)[offset];
#pragma unroll
        for (int i = 0; i < 16 / sizeof(T); ++i) {
            sum.values[i] = rank == 0 ? FastllmTP2AddValue(local.values[i], peer.values[i])
                                     : FastllmTP2AddValue(peer.values[i], local.values[i]);
        }
        return sum;
    };
    Packed sum;
    if constexpr (Staged) {
        // Staging keeps the peer input immutable while grid-stride stores
        // overwrite the caller's in-place destination.
        for (int offset = index; offset < count / (16 / sizeof(T));
             offset += gridDim.x * blockDim.x)
            ((Packed*)dst)[offset] = add(offset);
    } else if (valid) sum = add(index);
    asm volatile("" ::: "memory");
    __syncthreads();
    if (threadIdx.x == 0) {
        FastllmTP2StoreRelease(&peerSignal->flags[1][slot][blockIdx.x][rank], sequence);
        while (FastllmTP2LoadAcquire(
                   &selfSignal->flags[1][slot][blockIdx.x][peerRank]) != sequence) {}
    }
    __syncthreads();
    if constexpr (!Staged) if (valid) ((Packed*)dst)[index] = sum;
}

__device__ __forceinline__ FastllmTP2Packed<half> FastllmTP2AddPackedHalf(
        FastllmTP2Packed<half> local, FastllmTP2Packed<half> peer, int rank) {
    const auto *a = reinterpret_cast<const half2 *>(rank == 0 ? &local : &peer);
    const auto *b = reinterpret_cast<const half2 *>(rank == 0 ? &peer : &local);
    FastllmTP2Packed<half> sum;
    auto *out = reinterpret_cast<half2 *>(&sum);
#pragma unroll
    for (int i = 0; i < 4; ++i) out[i] = __hadd2(a[i], b[i]);
    return sum;
}

// Each block reads one wave into registers before letting its peer overwrite the same range.
constexpr int FastllmTP2PacksPerThread = 4;
__global__ __launch_bounds__(512, 1) void FastllmTP2P2PReduceInPlaceKernel(
        half *dst, const half *localInput, const half *peerInput, int count,
        FastllmTP2P2PSignal *selfSignal, FastllmTP2P2PSignal *peerSignal,
        int rank, uint32_t sequence) {
    const int peerRank = 1 - rank;
    const int tid = threadIdx.x;
    if (tid == 0) {
        FastllmTP2StoreReleaseSystem(
            &peerSignal->flags[0][sequence & 1][blockIdx.x][rank], sequence);
        while (FastllmTP2LoadAcquireSystem(
                   &selfSignal->flags[0][sequence & 1][blockIdx.x][peerRank]) != sequence) {}
    }
    __syncthreads();

    using Packed = FastllmTP2Packed<half>;
    const int packedCount = count / (16 / sizeof(half));
    const int blockSpan = blockDim.x * FastllmTP2PacksPerThread;
    const int gridSpan = gridDim.x * blockSpan;
    const Packed *localP = reinterpret_cast<const Packed *>(localInput);
    const Packed *peerP = reinterpret_cast<const Packed *>(peerInput);
    Packed *dstP = reinterpret_cast<Packed *>(dst);

    uint32_t wave = 0;
    for (int base = blockIdx.x * blockSpan; base < packedCount; base += gridSpan) {
        Packed acc[FastllmTP2PacksPerThread];
#pragma unroll
        for (int u = 0; u < FastllmTP2PacksPerThread; ++u) {
            const int o = base + u * blockDim.x + tid;
            if (o < packedCount) {
                acc[u] = FastllmTP2AddPackedHalf(localP[o], peerP[o], rank);
            }
        }
        asm volatile("" ::: "memory");
        __syncthreads();
        const uint32_t tag = (sequence << 4) | ((wave + 1) & 15u);
        if (tid == 0) {
            FastllmTP2StoreRelease(&peerSignal->flags[1][wave & 1][blockIdx.x][rank], tag);
            while (FastllmTP2LoadAcquire(&selfSignal->flags[1][wave & 1][blockIdx.x][peerRank]) != tag) {}
        }
        __syncthreads();
#pragma unroll
        for (int u = 0; u < FastllmTP2PacksPerThread; ++u) {
            const int o = base + u * blockDim.x + tid;
            if (o < packedCount) dstP[o] = acc[u];
        }
        ++wave;
    }
}

__device__ __forceinline__ FastllmTP2Packed<half> FastllmTP2LoadStreamingHalf(const FastllmTP2Packed<half> *p) {
#ifdef USE_ROCM
    return *p;
#else
    FastllmTP2Packed<half> v;
    auto *u = reinterpret_cast<uint4 *>(&v);
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(u->x), "=r"(u->y), "=r"(u->z), "=r"(u->w) : "l"(p));
    return v;
#endif
}

__device__ __forceinline__ void FastllmTP2StoreStreamingHalf(FastllmTP2Packed<half> *p,
                                                             FastllmTP2Packed<half> v) {
#ifdef USE_ROCM
    *p = v;
#else
    const auto *u = reinterpret_cast<const uint4 *>(&v);
    asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
                 :: "l"(p), "r"(u->x), "r"(u->y), "r"(u->z), "r"(u->w));
#endif
}

// SM70 NV1 posted-write Reduce-Scatter + All-Gather for large FP16 collectives.
// Avoids NVLink read round-trips by pushing non-owned halves into peer staging,
// then reducing owned halves locally and pushing the bit-exact sum to both ranks.
__global__ __launch_bounds__(512, 1) void FastllmTP2P2PReducePushKernel(
        half *localDst, half *peerDst, const half *localInput,
        half *selfStage, half *peerStage, int count,
        FastllmTP2P2PSignal *selfSignal, FastllmTP2P2PSignal *peerSignal,
        int rank, uint32_t sequence) {
    const int peerRank = 1 - rank;
    const int tid = threadIdx.x;
    const int slot = sequence & 1;
    const int packedCount = count / (16 / sizeof(half));
    const int halfPacked = packedCount >> 1;
    const int sendStart = (rank == 0) ? halfPacked : 0;
    const int sendLen   = (rank == 0) ? (packedCount - halfPacked) : halfPacked;
    const int ownStart  = (rank == 0) ? 0 : halfPacked;
    const int ownLen    = (rank == 0) ? halfPacked : (packedCount - halfPacked);

    if (tid == 0) {
        FastllmTP2StoreReleaseSystem(&peerSignal->flags[0][slot][blockIdx.x][rank], sequence);
        while (FastllmTP2LoadAcquireSystem(&selfSignal->flags[0][slot][blockIdx.x][peerRank]) != sequence) {}
    }
    __syncthreads();

    using Packed = FastllmTP2Packed<half>;
    const auto *localInP = reinterpret_cast<const Packed *>(localInput);
    auto *localDstP = reinterpret_cast<Packed *>(localDst);
    auto *peerDstP = reinterpret_cast<Packed *>(peerDst);
    auto *selfStageP = reinterpret_cast<Packed *>(selfStage);
    auto *peerStageP = reinterpret_cast<Packed *>(peerStage);

    constexpr int UNROLL = 4;
    const int stride = gridDim.x * blockDim.x;
    for (int base = blockIdx.x * blockDim.x * UNROLL; base < sendLen; base += stride * UNROLL) {
#pragma unroll
        for (int u = 0; u < UNROLL; ++u) {
            const int o = base + u * blockDim.x + tid;
            if (o < sendLen) {
                FastllmTP2StoreStreamingHalf(peerStageP + o, FastllmTP2LoadStreamingHalf(localInP + sendStart + o));
            }
        }
    }
    asm volatile("" ::: "memory");
    __syncthreads();
    if (tid == 0) {
        FastllmTP2StoreReleaseSystem(&peerSignal->flags[1][slot][blockIdx.x][rank], sequence);
        while (FastllmTP2LoadAcquireSystem(&selfSignal->flags[1][slot][blockIdx.x][peerRank]) != sequence) {}
    }
    __syncthreads();

    for (int base = blockIdx.x * blockDim.x * UNROLL; base < ownLen; base += stride * UNROLL) {
#pragma unroll
        for (int u = 0; u < UNROLL; ++u) {
            const int o = base + u * blockDim.x + tid;
            if (o < ownLen) {
                const Packed a = FastllmTP2LoadStreamingHalf(localInP + ownStart + o);
                const Packed b = FastllmTP2LoadStreamingHalf(selfStageP + o);
                const Packed s = FastllmTP2AddPackedHalf(a, b, rank);
                FastllmTP2StoreStreamingHalf(localDstP + ownStart + o, s);
                FastllmTP2StoreStreamingHalf(peerDstP + ownStart + o, s);
            }
        }
    }
    asm volatile("" ::: "memory");
    __syncthreads();
    if (tid == 0) {
        FastllmTP2StoreReleaseSystem(&peerSignal->flags[2][slot][blockIdx.x][rank], sequence);
        while (FastllmTP2LoadAcquireSystem(&selfSignal->flags[2][slot][blockIdx.x][peerRank]) != sequence) {}
    }
}

template <typename T>
void FastllmLaunchTP2P2PReduce(
        void *dst, const void *data, const void *peerData, int count,
        FastllmTP2P2PState &state, int rank, uint32_t sequence) {
    const int packedCount = count / (16 / sizeof(T));
    const int blocks = std::min(state.maxSumBlocks, (packedCount + 511) / 512);
    if (packedCount > state.maxSumBlocks * 512)
        FastllmTP2P2PReduceKnownPeerKernel<T, true><<<blocks, 512, 0, cudaStreamPerThread>>>(
            (T*)dst, (const T*)data, (const T*)peerData, count,
            state.signals[rank], state.signals[1 - rank], rank, sequence);
    else
        FastllmTP2P2PReduceKnownPeerKernel<T><<<blocks, 512, 0, cudaStreamPerThread>>>(
            (T*)dst, (const T*)data, (const T*)peerData, count,
            state.signals[rank], state.signals[1 - rank], rank, sequence);
}

} // namespace

static bool FastllmSubmitTP2P2PSumSlice(void *data, void *dest, int count, size_t bytes,
        int dataType, int deviceId, FastllmTP2P2PState &state, int rank) {
    bool eligible = (uintptr_t)data % 16 == 0 && (uintptr_t)dest % 16 == 0;
    const void *input = data;
    const size_t singleWaveBytes = state.maxSumBlocks * 512ULL * 16;
    // The wave tag reserves four bits, with zero used before the first wave.
    const size_t inPlaceMaxBytes = singleWaveBytes * FastllmTP2PacksPerThread * 15;
    const bool inPlaceShape = state.sm70InPlace &&
        dataType == fastllm::DataType::FLOAT16 &&
        bytes > singleWaveBytes && bytes <= inPlaceMaxBytes;
    const uintptr_t dataAddr = reinterpret_cast<uintptr_t>(data);
    const uintptr_t destAddr = reinterpret_cast<uintptr_t>(dest);
    const bool safeInPlaceAlias = (data == dest) ||
        (dataAddr + bytes <= destAddr) || (destAddr + bytes <= dataAddr);
    if (inPlaceShape && !safeInPlaceAlias) {
        eligible = false;
    }
    const bool usePushRsAg = eligible && inPlaceShape && bytes <= FASTLLM_TP2_P2P_MAX_BYTES &&
        (bytes & 31) == 0 && state.sumInputs[0] != nullptr && state.sumInputs[1] != nullptr;
    if (eligible && bytes > singleWaveBytes && !inPlaceShape) {
        input = state.sumInputs[rank];
        eligible = cudaMemcpyAsync(state.sumInputs[rank], data, bytes,
            cudaMemcpyDeviceToDevice, cudaStreamPerThread) == cudaSuccess;
        if (!eligible) FastllmCudaSetThreadError();
    }
    const uint32_t sequence = state.sequence[rank].fetch_add(1, std::memory_order_relaxed) + 1;
    bool bothEligible = false;
    void *peerDest = nullptr;
    const void *peerData = FastllmTP2P2PExchangeHostPointer(
        state, rank, sequence, input, eligible, &bothEligible, dest, &peerDest);
    if (!bothEligible) return false;
    if (usePushRsAg && peerDest != nullptr) {
        const int pushBlocks = std::min(16, state.maxSumBlocks);
        FastllmTP2P2PReducePushKernel<<<pushBlocks, 512, 0, cudaStreamPerThread>>>(
            static_cast<half *>(dest), static_cast<half *>(peerDest),
            static_cast<const half *>(input),
            static_cast<half *>(state.sumInputs[rank]),
            static_cast<half *>(state.sumInputs[1 - rank]),
            count, state.signals[rank], state.signals[1 - rank], rank, sequence);
    } else if (inPlaceShape) {
        FastllmTP2P2PReduceInPlaceKernel<<<state.maxSumBlocks, 512, 0, cudaStreamPerThread>>>(
            static_cast<half *>(dest), static_cast<const half *>(input), static_cast<const half *>(peerData),
            count, state.signals[rank], state.signals[1 - rank], rank, sequence);
    } else if (dataType == fastllm::DataType::FLOAT16) {
        FastllmLaunchTP2P2PReduce<half>(dest, input, peerData, count, state, rank, sequence);
    } else if (dataType == fastllm::DataType::BFLOAT16) {
        FastllmLaunchTP2P2PReduce<__nv_bfloat16>(dest, input, peerData, count, state, rank, sequence);
    } else {
        FastllmLaunchTP2P2PReduce<float>(dest, input, peerData, count, state, rank, sequence);
    }
    const cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess) {
        printf("[Fastllm] TP2 P2P sum launch failed on cuda:%d (%s).\n",
               deviceId, cudaGetErrorString(error));
        FastllmCudaSetThreadError();
    }
    return true;
}

#ifndef USE_ROCM
namespace {
constexpr int FASTLLM_TP2_HOST_SLOTS = 8;
constexpr int FASTLLM_TP2_HOST_BLOCKS = 4;
constexpr size_t FASTLLM_TP2_HOST_MAX_BYTES = 1024 * 1024;

struct alignas(128) FastllmTP2HostFlag {
    uint32_t value;
    uint32_t pad[31];
};

struct alignas(4096) FastllmTP2HostBuffer {
    FastllmTP2HostFlag ready[FASTLLM_TP2_HOST_SLOTS][2][FASTLLM_TP2_HOST_BLOCKS];
    FastllmTP2HostFlag done[FASTLLM_TP2_HOST_SLOTS][2][FASTLLM_TP2_HOST_BLOCKS];
    alignas(4096) uint8_t data[FASTLLM_TP2_HOST_SLOTS][2][FASTLLM_TP2_HOST_MAX_BYTES];
};

struct FastllmTP2HostState {
    std::mutex initMutex;
    std::atomic<bool> initialized{false};
    bool available = false;
    int devices[2] = {-1, -1};
    FastllmTP2HostBuffer *hostBuf = nullptr;
    FastllmTP2HostBuffer *devBuf[2] = {nullptr, nullptr};
    uint32_t *devSeq[2] = {nullptr, nullptr};
};

FastllmTP2HostState &FastllmGetTP2HostState() {
    static FastllmTP2HostState state;
    return state;
}

__device__ __forceinline__ uint4 FastllmTP2HostLoadCv(const uint4 *ptr) {
    uint4 v;
    asm volatile("ld.global.cv.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ void FastllmTP2HostStoreWt(uint4 *ptr, uint4 v) {
    asm volatile("st.global.wt.v4.u32 [%4], {%0, %1, %2, %3};"
                 :: "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "l"(ptr)
                 : "memory");
}

template <typename T>
__device__ __forceinline__ uint4 FastllmTP2HostAddPacked(uint4 local, uint4 peer, int rank);

template <>
__device__ __forceinline__ uint4 FastllmTP2HostAddPacked<half>(uint4 local, uint4 peer, int rank) {
    const uint4 x = (rank == 0) ? local : peer;
    const uint4 y = (rank == 0) ? peer : local;
    uint4 out;
    const half2 *xh = reinterpret_cast<const half2 *>(&x);
    const half2 *yh = reinterpret_cast<const half2 *>(&y);
    half2 *oh = reinterpret_cast<half2 *>(&out);
    oh[0] = __hadd2(xh[0], yh[0]);
    oh[1] = __hadd2(xh[1], yh[1]);
    oh[2] = __hadd2(xh[2], yh[2]);
    oh[3] = __hadd2(xh[3], yh[3]);
    return out;
}

template <>
__device__ __forceinline__ uint4 FastllmTP2HostAddPacked<__nv_bfloat16>(uint4 local, uint4 peer, int rank) {
    const uint4 x = (rank == 0) ? local : peer;
    const uint4 y = (rank == 0) ? peer : local;
    uint4 out;
    const __nv_bfloat16 *xb = reinterpret_cast<const __nv_bfloat16 *>(&x);
    const __nv_bfloat16 *yb = reinterpret_cast<const __nv_bfloat16 *>(&y);
    __nv_bfloat16 *ob = reinterpret_cast<__nv_bfloat16 *>(&out);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        ob[i] = __float2bfloat16(__bfloat162float(xb[i]) + __bfloat162float(yb[i]));
    }
    return out;
}

template <>
__device__ __forceinline__ uint4 FastllmTP2HostAddPacked<float>(uint4 local, uint4 peer, int rank) {
    const uint4 x = (rank == 0) ? local : peer;
    const uint4 y = (rank == 0) ? peer : local;
    const float4 *xf = reinterpret_cast<const float4 *>(&x);
    const float4 *yf = reinterpret_cast<const float4 *>(&y);
    const float4 rf = make_float4(xf->x + yf->x, xf->y + yf->y, xf->z + yf->z, xf->w + yf->w);
    return *reinterpret_cast<const uint4 *>(&rf);
}

template <typename T>
__global__ __launch_bounds__(256) void FastllmTP2HostAllReduceKernel(
        const uint4 * __restrict__ src,
        uint4 * __restrict__ dst,
        int packedCount,
        FastllmTP2HostBuffer * __restrict__ hostBuf,
        uint32_t * __restrict__ devSeq,
        int rank) {
    constexpr int BLOCKS = FASTLLM_TP2_HOST_BLOCKS;
    constexpr int SLOTS = FASTLLM_TP2_HOST_SLOTS;
    constexpr int THREADS = 256;
    const int b = blockIdx.x;
    const int t = threadIdx.x;
    const int peer = 1 - rank;

    __shared__ uint32_t sSeq;
    if (t == 0) {
        const uint32_t seq = devSeq[b] + 1u;
        devSeq[b] = seq;
        sSeq = seq;
        if (seq > (uint32_t)SLOTS) {
            const uint32_t need = seq - (uint32_t)SLOTS;
            const int slot = (int)(seq & (SLOTS - 1));
            while ((int32_t)(FastllmTP2LoadAcquireSystem(&hostBuf->done[slot][peer][b].value) - need) < 0) {}
        }
    }
    __syncthreads();

    const uint32_t seq = sSeq;
    const int slot = (int)(seq & (SLOTS - 1));
    uint4 * __restrict__ myHost = reinterpret_cast<uint4 *>(hostBuf->data[slot][rank]);
    const uint4 * __restrict__ peerHost = reinterpret_cast<const uint4 *>(hostBuf->data[slot][peer]);

    const int perBlock = (packedCount + BLOCKS - 1) / BLOCKS;
    const int begin = b * perBlock;
    const int end = min(packedCount, begin + perBlock);

    for (int idx = begin + t; idx < end; idx += THREADS) {
        FastllmTP2HostStoreWt(myHost + idx, src[idx]);
    }
    __syncthreads();
    if (t == 0) {
        __threadfence_system();
        FastllmTP2StoreReleaseSystem(&hostBuf->ready[slot][rank][b].value, seq);
        while ((int32_t)(FastllmTP2LoadAcquireSystem(&hostBuf->ready[slot][peer][b].value) - seq) < 0) {}
    }
    __syncthreads();
    for (int idx = begin + t; idx < end; idx += THREADS) {
        const uint4 loc = src[idx];
        const uint4 p = FastllmTP2HostLoadCv(peerHost + idx);
        dst[idx] = FastllmTP2HostAddPacked<T>(loc, p, rank);
    }
    __syncthreads();
    if (t == 0) {
        FastllmTP2StoreReleaseSystem(&hostBuf->done[slot][rank][b].value, seq);
    }
}

__global__ __launch_bounds__(256) void FastllmTP2HostBroadcastKernel(
        const uint4 * __restrict__ src,
        uint4 * __restrict__ dst,
        int packedCount,
        FastllmTP2HostBuffer * __restrict__ hostBuf,
        uint32_t * __restrict__ devSeq,
        int rank,
        int rootRank) {
    constexpr int BLOCKS = FASTLLM_TP2_HOST_BLOCKS;
    constexpr int SLOTS = FASTLLM_TP2_HOST_SLOTS;
    constexpr int THREADS = 256;
    const int b = blockIdx.x;
    const int t = threadIdx.x;
    const int peer = 1 - rank;

    __shared__ uint32_t sSeq;
    if (t == 0) {
        const uint32_t seq = devSeq[b] + 1u;
        devSeq[b] = seq;
        sSeq = seq;
        if (seq > (uint32_t)SLOTS) {
            const uint32_t need = seq - (uint32_t)SLOTS;
            const int slot = (int)(seq & (SLOTS - 1));
            while ((int32_t)(FastllmTP2LoadAcquireSystem(&hostBuf->done[slot][peer][b].value) - need) < 0) {}
        }
    }
    __syncthreads();

    const uint32_t seq = sSeq;
    const int slot = (int)(seq & (SLOTS - 1));
    const int perBlock = (packedCount + BLOCKS - 1) / BLOCKS;
    const int begin = b * perBlock;
    const int end = min(packedCount, begin + perBlock);

    if (rank == rootRank) {
        uint4 * __restrict__ myHost = reinterpret_cast<uint4 *>(hostBuf->data[slot][rank]);
        const bool copyLocal = (src != dst);
        for (int idx = begin + t; idx < end; idx += THREADS) {
            const uint4 v = src[idx];
            FastllmTP2HostStoreWt(myHost + idx, v);
            if (copyLocal) dst[idx] = v;
        }
        __syncthreads();
        if (t == 0) {
            __threadfence_system();
            FastllmTP2StoreReleaseSystem(&hostBuf->ready[slot][rank][b].value, seq);
            FastllmTP2StoreReleaseSystem(&hostBuf->done[slot][rank][b].value, seq);
        }
    } else {
        const uint4 * __restrict__ peerHost = reinterpret_cast<const uint4 *>(hostBuf->data[slot][peer]);
        if (t == 0) {
            while ((int32_t)(FastllmTP2LoadAcquireSystem(&hostBuf->ready[slot][peer][b].value) - seq) < 0) {}
        }
        __syncthreads();
        for (int idx = begin + t; idx < end; idx += THREADS) {
            dst[idx] = FastllmTP2HostLoadCv(peerHost + idx);
        }
        __syncthreads();
        if (t == 0) {
            FastllmTP2StoreReleaseSystem(&hostBuf->done[slot][rank][b].value, seq);
        }
    }
}

bool FastllmInitTP2HostState(FastllmTP2HostState &state) {
    std::lock_guard<std::mutex> guard(state.initMutex);
    if (state.initialized) {
        return state.available;
    }
    if (FastllmCudaGraphIsCapturingFast()) {
        return false;
    }
    if (g_ncclWorldSize != 2 || g_ncclRanks.size() != 2) {
        return false;
    }
    for (auto &it : g_ncclRanks) {
        if (it.second < 0 || it.second >= 2) {
            state.initialized = true;
            return false;
        }
        state.devices[it.second] = it.first;
    }
    if (state.devices[0] < 0 || state.devices[1] < 0) {
        state.initialized = true;
        return false;
    }
    // Prefer direct P2P allreduce when peer access is available.
    int can01 = 0, can10 = 0;
    if (cudaDeviceCanAccessPeer(&can01, state.devices[0], state.devices[1]) != cudaSuccess ||
        cudaDeviceCanAccessPeer(&can10, state.devices[1], state.devices[0]) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    if (can01 && can10) {
        state.initialized = true;
        return false;
    }

    for (int r = 0; r < 2; ++r) {
        int canMap = 0;
        if (cudaDeviceGetAttribute(&canMap, cudaDevAttrCanMapHostMemory, state.devices[r]) != cudaSuccess ||
            !canMap) {
            cudaGetLastError();
            state.initialized = true;
            return false;
        }
    }

    int oldDevice = 0;
    cudaGetDevice(&oldDevice);
    cudaSetDevice(state.devices[0]);
    void *raw = nullptr;
    if (cudaHostAlloc(&raw, sizeof(FastllmTP2HostBuffer),
                      cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess || !raw) {
        cudaGetLastError();
        cudaSetDevice(oldDevice);
        state.initialized = true;
        return false;
    }
    std::memset(raw, 0, sizeof(FastllmTP2HostBuffer));
    state.hostBuf = static_cast<FastllmTP2HostBuffer *>(raw);

    bool ok = true;
    for (int r = 0; r < 2; ++r) {
        cudaSetDevice(state.devices[r]);
        void *dptr = nullptr;
        if (cudaHostGetDevicePointer(&dptr, state.hostBuf, 0) != cudaSuccess || !dptr) {
            ok = false;
            break;
        }
        state.devBuf[r] = static_cast<FastllmTP2HostBuffer *>(dptr);
        if (cudaMalloc(&state.devSeq[r], FASTLLM_TP2_HOST_BLOCKS * sizeof(uint32_t)) != cudaSuccess ||
            cudaMemset(state.devSeq[r], 0, FASTLLM_TP2_HOST_BLOCKS * sizeof(uint32_t)) != cudaSuccess ||
            cudaDeviceSynchronize() != cudaSuccess) {
            ok = false;
            break;
        }
    }
    if (!ok) {
        cudaGetLastError();
        for (int r = 0; r < 2; ++r) {
            if (state.devSeq[r]) {
                cudaSetDevice(state.devices[r]);
                cudaFree(state.devSeq[r]);
                state.devSeq[r] = nullptr;
            }
            state.devBuf[r] = nullptr;
        }
        cudaFreeHost(state.hostBuf);
        state.hostBuf = nullptr;
        cudaSetDevice(oldDevice);
        state.initialized = true;
        return false;
    }
    cudaSetDevice(oldDevice);
    state.available = true;
    state.initialized = true;
    printf("[Fastllm] TP2 pinned-host zero-copy allreduce enabled for cuda:%d,%d (max %zu KiB, graph-safe).\n",
           state.devices[0], state.devices[1], FASTLLM_TP2_HOST_MAX_BYTES / 1024);
    fflush(stdout);
    return true;
}

int FastllmTP2HostRank(FastllmTP2HostState &state, int deviceId, bool capturing) {
    if (!state.initialized.load(std::memory_order_acquire) &&
        (capturing || !FastllmInitTP2HostState(state))) return -1;
    // Initialize during warmup, then defer synchronous eager collectives to NCCL.
    if (!state.available || (!capturing && FastllmCudaGetNcclForceSync())) return -1;
    for (int rank = 0; rank < 2; ++rank) {
        auto it = g_ncclRanks.find(state.devices[rank]);
        if (it == g_ncclRanks.end() || it->second != rank) return -1;
    }
    if (deviceId == state.devices[0]) return 0;
    if (deviceId == state.devices[1]) return 1;
    return -1;
}
} // namespace

bool FastllmTryTP2HostAllReduce(void *data, void *dest, int count, int dataType, int deviceId) {
    if (!data || !dest || count <= 0 || g_ncclWorldSize != 2 || g_ncclRanks.size() != 2 ||
        (dataType != fastllm::DataType::FLOAT16 &&
         dataType != fastllm::DataType::BFLOAT16 &&
         dataType != fastllm::DataType::FLOAT32)) return false;
    const size_t bytes = (size_t)count *
        (dataType == fastllm::DataType::FLOAT32 ? sizeof(float) : sizeof(uint16_t));
    if (bytes == 0 || bytes > FASTLLM_TP2_HOST_MAX_BYTES || (bytes & 15) != 0 ||
        ((uintptr_t)data & 15) != 0 || ((uintptr_t)dest & 15) != 0) return false;
    cudaSetDevice(deviceId);
    const bool capturing = FastllmCudaGraphIsCapturingFast();
    // For large eager prefill AllReduce (>256 KiB, e.g. 1 MiB prefill_256), NCCL Simple is faster than
    // single-chunk mapped-host transfer; keep full 1024 KiB budget for CUDA graph capture & small decode.
    if (!capturing && bytes > (256ULL << 10)) return false;
    FastllmTP2HostState &state = FastllmGetTP2HostState();
    const int rank = FastllmTP2HostRank(state, deviceId, capturing);
    if (rank < 0) return false;
    const int packedCount = (int)(bytes >> 4);
    FastllmCudaGraphRecordCollective();
    if (dataType == fastllm::DataType::FLOAT16) {
        FastllmTP2HostAllReduceKernel<half><<<FASTLLM_TP2_HOST_BLOCKS, 256, 0, cudaStreamPerThread>>>(
            reinterpret_cast<const uint4 *>(data), reinterpret_cast<uint4 *>(dest),
            packedCount, state.devBuf[rank], state.devSeq[rank], rank);
    } else if (dataType == fastllm::DataType::BFLOAT16) {
        FastllmTP2HostAllReduceKernel<__nv_bfloat16><<<FASTLLM_TP2_HOST_BLOCKS, 256, 0, cudaStreamPerThread>>>(
            reinterpret_cast<const uint4 *>(data), reinterpret_cast<uint4 *>(dest),
            packedCount, state.devBuf[rank], state.devSeq[rank], rank);
    } else {
        FastllmTP2HostAllReduceKernel<float><<<FASTLLM_TP2_HOST_BLOCKS, 256, 0, cudaStreamPerThread>>>(
            reinterpret_cast<const uint4 *>(data), reinterpret_cast<uint4 *>(dest),
            packedCount, state.devBuf[rank], state.devSeq[rank], rank);
    }
    const cudaError_t error = cudaPeekAtLastError();
    if (error != cudaSuccess) {
        printf("[Fastllm] TP2 pinned-host allreduce launch failed on cuda:%d (%s).\n",
               deviceId, cudaGetErrorString(error));
        FastllmCudaSetThreadError();
    }
    return true;
}

bool FastllmTryTP2HostBroadcast(void *send, void *recv, int count, int dataType, int rootRank, int deviceId) {
    if (!send || !recv || count <= 0 || g_ncclWorldSize != 2 || g_ncclRanks.size() != 2 ||
        rootRank < 0 || rootRank >= 2) return false;
    const size_t elemBytes = FastllmNcclDataTypeBytes(dataType);
    if (elemBytes == 0) return false;
    const size_t bytes = (size_t)count * elemBytes;
    if (bytes == 0 || bytes > FASTLLM_TP2_HOST_MAX_BYTES || (bytes & 15) != 0 ||
        ((uintptr_t)send & 15) != 0 || ((uintptr_t)recv & 15) != 0) return false;
    cudaSetDevice(deviceId);
    const bool capturing = FastllmCudaGraphIsCapturingFast();
    FastllmTP2HostState &state = FastllmGetTP2HostState();
    const int rank = FastllmTP2HostRank(state, deviceId, capturing);
    if (rank < 0) return false;
    const int packedCount = (int)(bytes >> 4);
    FastllmCudaGraphRecordCollective();
    FastllmTP2HostBroadcastKernel<<<FASTLLM_TP2_HOST_BLOCKS, 256, 0, cudaStreamPerThread>>>(
        reinterpret_cast<const uint4 *>(send), reinterpret_cast<uint4 *>(recv),
        packedCount, state.devBuf[rank], state.devSeq[rank], rank, rootRank);
    const cudaError_t error = cudaPeekAtLastError();
    if (error != cudaSuccess) {
        printf("[Fastllm] TP2 pinned-host broadcast launch failed on cuda:%d (%s).\n",
               deviceId, cudaGetErrorString(error));
        FastllmCudaSetThreadError();
    }
    return true;
}

namespace {
constexpr int FASTLLM_TP2_DRAFT_SLOTS = 8;
constexpr int FASTLLM_TP_DRAFT_MAX_PEERS = 4;
constexpr size_t FASTLLM_TP2_DRAFT_DEFAULT_HIDDEN_BYTES = 256 * 1024;
constexpr size_t FASTLLM_TP2_DRAFT_DEFAULT_TOPK_BYTES = 8 * 1024;

struct alignas(4096) FastllmTP2DraftHeadBuffer {
    FastllmTP2HostFlag readyToPeer[FASTLLM_TP2_DRAFT_SLOTS];
    FastllmTP2HostFlag peerDone[FASTLLM_TP_DRAFT_MAX_PEERS][FASTLLM_TP2_DRAFT_SLOTS];
    FastllmTP2HostFlag rootConsumed[FASTLLM_TP2_DRAFT_SLOTS];
    // The mapped allocation continues with the hidden slots, then per-peer top-k slots.
};

struct FastllmTP2DraftHeadState {
    std::mutex initMutex;
    bool initialized = false;
    bool available = false;
    int numRanks = 0;
    int devices[FASTLLM_TP_DRAFT_MAX_PEERS + 1] = {-1, -1, -1, -1, -1};
    size_t hiddenBytes = 0, topkBytes = 0;
    FastllmTP2DraftHeadBuffer *hostBuf = nullptr;
    FastllmTP2DraftHeadBuffer *devBuf[FASTLLM_TP_DRAFT_MAX_PEERS + 1] = {nullptr, nullptr, nullptr, nullptr, nullptr};
    uint32_t *rootSendSeq = nullptr;
    uint32_t *rootRecvSeq = nullptr;
    uint32_t *peerLoadSeq[FASTLLM_TP_DRAFT_MAX_PEERS] = {nullptr, nullptr, nullptr, nullptr};
    uint32_t *peerPubSeq[FASTLLM_TP_DRAFT_MAX_PEERS] = {nullptr, nullptr, nullptr, nullptr};

    uint8_t *HiddenPayload(int rank) const {
        return reinterpret_cast<uint8_t *>(devBuf[rank] + 1);
    }
    uint8_t *TopkPayload(int rank, int peerIdx) const {
        auto *base = reinterpret_cast<uint8_t *>(devBuf[rank] + 1) +
                     FASTLLM_TP2_DRAFT_SLOTS * hiddenBytes;
        return base + size_t(peerIdx) * FASTLLM_TP2_DRAFT_SLOTS * topkBytes;
    }
};

FastllmTP2DraftHeadState &FastllmGetTP2DraftHeadState() {
    static FastllmTP2DraftHeadState state;
    return state;
}

__global__ __launch_bounds__(512) void FastllmTP2DraftHeadSendKernel(
        const uint4 * __restrict__ src, int packedCount, int numPeers,
        FastllmTP2DraftHeadBuffer * __restrict__ hostBuf,
        uint8_t * __restrict__ payload, size_t slotBytes, uint32_t * __restrict__ seqPtr) {
    constexpr int SLOTS = FASTLLM_TP2_DRAFT_SLOTS;
    const int t = threadIdx.x;
    __shared__ uint32_t sSeq;
    if (t == 0) {
        const uint32_t seq = (*seqPtr) + 1u;
        *seqPtr = seq;
        sSeq = seq;
        if (seq > (uint32_t)SLOTS) {
            const uint32_t need = seq - (uint32_t)SLOTS;
            const int slot = (int)(seq & (SLOTS - 1));
            for (int p = 0; p < numPeers; ++p) {
                while ((int32_t)(FastllmTP2LoadAcquireSystem(&hostBuf->peerDone[p][slot].value) - need) < 0) {}
            }
        }
    }
    __syncthreads();
    const uint32_t seq = sSeq;
    const int slot = (int)(seq & (SLOTS - 1));
    uint4 * __restrict__ dst = reinterpret_cast<uint4 *>(payload + slot * slotBytes);
    for (int idx = t; idx < packedCount; idx += 512) {
        FastllmTP2HostStoreWt(dst + idx, src[idx]);
    }
    __syncthreads();
    if (t == 0) {
        __threadfence_system();
        FastllmTP2StoreReleaseSystem(&hostBuf->readyToPeer[slot].value, seq);
    }
}

__global__ __launch_bounds__(512) void FastllmTP2DraftHeadPeerWaitLoadKernel(
        uint4 * __restrict__ dst, int packedCount,
        FastllmTP2DraftHeadBuffer * __restrict__ hostBuf,
        uint8_t * __restrict__ payload, size_t slotBytes, uint32_t * __restrict__ seqPtr) {
    constexpr int SLOTS = FASTLLM_TP2_DRAFT_SLOTS;
    const int t = threadIdx.x;
    __shared__ uint32_t sSeq;
    if (t == 0) {
        const uint32_t seq = (*seqPtr) + 1u;
        *seqPtr = seq;
        sSeq = seq;
        const int slot = (int)(seq & (SLOTS - 1));
        while ((int32_t)(FastllmTP2LoadAcquireSystem(&hostBuf->readyToPeer[slot].value) - seq) < 0) {}
    }
    __syncthreads();
    const int slot = (int)(sSeq & (SLOTS - 1));
    const uint4 * __restrict__ src = reinterpret_cast<const uint4 *>(payload + slot * slotBytes);
    for (int idx = t; idx < packedCount; idx += 512) {
        dst[idx] = FastllmTP2HostLoadCv(src + idx);
    }
}

__global__ __launch_bounds__(256) void FastllmTP2DraftHeadPeerPublishKernel(
        const uint4 * __restrict__ src, int packedCount, int peerIdx,
        FastllmTP2DraftHeadBuffer * __restrict__ hostBuf,
        uint8_t * __restrict__ payload, size_t slotBytes, uint32_t * __restrict__ seqPtr) {
    constexpr int SLOTS = FASTLLM_TP2_DRAFT_SLOTS;
    const int t = threadIdx.x;
    __shared__ uint32_t sSeq;
    if (t == 0) {
        const uint32_t seq = (*seqPtr) + 1u;
        *seqPtr = seq;
        sSeq = seq;
        if (seq > (uint32_t)SLOTS) {
            const uint32_t need = seq - (uint32_t)SLOTS;
            const int slot = (int)(seq & (SLOTS - 1));
            while ((int32_t)(FastllmTP2LoadAcquireSystem(&hostBuf->rootConsumed[slot].value) - need) < 0) {}
        }
    }
    __syncthreads();
    const uint32_t seq = sSeq;
    const int slot = (int)(seq & (SLOTS - 1));
    uint4 * __restrict__ dst = reinterpret_cast<uint4 *>(payload + slot * slotBytes);
    for (int idx = t; idx < packedCount; idx += 256) {
        FastllmTP2HostStoreWt(dst + idx, src[idx]);
    }
    __syncthreads();
    if (t == 0) {
        __threadfence_system();
        FastllmTP2StoreReleaseSystem(&hostBuf->peerDone[peerIdx][slot].value, seq);
    }
}

__global__ __launch_bounds__(256) void FastllmTP2DraftHeadRecvKernel(
        uint4 * __restrict__ dst, int packedCountPerPeer, int numPeers,
        FastllmTP2DraftHeadBuffer * __restrict__ hostBuf,
        uint8_t * __restrict__ payload, size_t slotBytes, uint32_t * __restrict__ seqPtr) {
    constexpr int SLOTS = FASTLLM_TP2_DRAFT_SLOTS;
    const int t = threadIdx.x;
    __shared__ uint32_t sSeq;
    if (t == 0) {
        const uint32_t seq = (*seqPtr) + 1u;
        *seqPtr = seq;
        sSeq = seq;
        const int slot = (int)(seq & (SLOTS - 1));
        for (int p = 0; p < numPeers; ++p) {
            while ((int32_t)(FastllmTP2LoadAcquireSystem(&hostBuf->peerDone[p][slot].value) - seq) < 0) {}
        }
    }
    __syncthreads();
    const uint32_t seq = sSeq;
    const int slot = (int)(seq & (SLOTS - 1));
    for (int p = 0; p < numPeers; ++p) {
        const uint4 * __restrict__ src = reinterpret_cast<const uint4 *>(
            payload + (size_t(p) * SLOTS + slot) * slotBytes);
        uint4 * __restrict__ peerDst = dst + size_t(p) * packedCountPerPeer;
        for (int idx = t; idx < packedCountPerPeer; idx += 256) {
            peerDst[idx] = FastllmTP2HostLoadCv(src + idx);
        }
    }
    __syncthreads();
    if (t == 0) {
        FastllmTP2StoreReleaseSystem(&hostBuf->rootConsumed[slot].value, seq);
    }
}
} // namespace

bool FastllmInitTPDraftHead(const std::vector<int> &devices,
                            size_t maxRows, int hiddenSize, int topK) {
    const int n = int(devices.size());
    if (n < 2 || n > FASTLLM_TP_DRAFT_MAX_PEERS + 1) return false;
    for (int i = 0; i < n; ++i) {
        if (devices[i] < 0) return false;
        for (int j = i + 1; j < n; ++j) if (devices[i] == devices[j]) return false;
    }
    size_t hiddenBytes = FASTLLM_TP2_DRAFT_DEFAULT_HIDDEN_BYTES;
    size_t topkBytes = FASTLLM_TP2_DRAFT_DEFAULT_TOPK_BYTES;
    if (maxRows != 0 || hiddenSize != 0 || topK != 0) {
        if (!maxRows || hiddenSize <= 0 || topK <= 0 ||
            hiddenSize % 8 != 0 || topK % 2 != 0) return false;
        const size_t hiddenRow = size_t(hiddenSize) * sizeof(half);
        const size_t topkRow = size_t(topK) * 2 * sizeof(int32_t);
        if (maxRows > std::numeric_limits<int>::max() / std::max(hiddenRow, topkRow)) return false;
        hiddenBytes = maxRows * hiddenRow;
        topkBytes = maxRows * topkRow;
    }
    FastllmTP2DraftHeadState &state = FastllmGetTP2DraftHeadState();
    std::lock_guard<std::mutex> guard(state.initMutex);
    if (state.initialized) {
        if (!state.available || state.numRanks != n ||
            hiddenBytes > state.hiddenBytes || topkBytes > state.topkBytes) return false;
        for (int i = 0; i < n; ++i) if (state.devices[i] != devices[i]) return false;
        return true;
    }
    for (int r = 0; r < n; ++r) {
        int canMap = 0;
        if (cudaDeviceGetAttribute(&canMap, cudaDevAttrCanMapHostMemory, devices[r]) != cudaSuccess || !canMap) {
            cudaGetLastError();
            state.initialized = true;
            return false;
        }
    }
    int oldDevice = 0;
    cudaGetDevice(&oldDevice);
    cudaSetDevice(devices[0]);
    void *raw = nullptr;
    const size_t bytes = sizeof(FastllmTP2DraftHeadBuffer) +
                         FASTLLM_TP2_DRAFT_SLOTS * (hiddenBytes + size_t(n - 1) * topkBytes);
    if (cudaHostAlloc(&raw, bytes,
                      cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess || !raw) {
        cudaGetLastError();
        cudaSetDevice(oldDevice);
        state.initialized = true;
        return false;
    }
    std::memset(raw, 0, sizeof(FastllmTP2DraftHeadBuffer));
    state.hostBuf = static_cast<FastllmTP2DraftHeadBuffer *>(raw);
    bool ok = true;
    for (int r = 0; r < n; ++r) {
        cudaSetDevice(devices[r]);
        void *dptr = nullptr;
        if (cudaHostGetDevicePointer(&dptr, state.hostBuf, 0) != cudaSuccess || !dptr) {
            ok = false; break;
        }
        state.devBuf[r] = static_cast<FastllmTP2DraftHeadBuffer *>(dptr);
    }
    if (ok) {
        cudaSetDevice(devices[0]);
        ok = (cudaMalloc(&state.rootSendSeq, sizeof(uint32_t)) == cudaSuccess &&
              cudaMalloc(&state.rootRecvSeq, sizeof(uint32_t)) == cudaSuccess &&
              cudaMemset(state.rootSendSeq, 0, sizeof(uint32_t)) == cudaSuccess &&
              cudaMemset(state.rootRecvSeq, 0, sizeof(uint32_t)) == cudaSuccess &&
              cudaDeviceSynchronize() == cudaSuccess);
    }
    for (int p = 0; p < n - 1 && ok; ++p) {
        cudaSetDevice(devices[p + 1]);
        ok = (cudaMalloc(&state.peerLoadSeq[p], sizeof(uint32_t)) == cudaSuccess &&
              cudaMalloc(&state.peerPubSeq[p], sizeof(uint32_t)) == cudaSuccess &&
              cudaMemset(state.peerLoadSeq[p], 0, sizeof(uint32_t)) == cudaSuccess &&
              cudaMemset(state.peerPubSeq[p], 0, sizeof(uint32_t)) == cudaSuccess &&
              cudaDeviceSynchronize() == cudaSuccess);
    }
    if (!ok) {
        cudaGetLastError();
        cudaSetDevice(devices[0]);
        if (state.rootSendSeq) cudaFree(state.rootSendSeq);
        if (state.rootRecvSeq) cudaFree(state.rootRecvSeq);
        for (int p = 0; p < n - 1; ++p) {
            cudaSetDevice(devices[p + 1]);
            if (state.peerLoadSeq[p]) cudaFree(state.peerLoadSeq[p]);
            if (state.peerPubSeq[p]) cudaFree(state.peerPubSeq[p]);
            state.peerLoadSeq[p] = state.peerPubSeq[p] = nullptr;
        }
        cudaFreeHost(state.hostBuf);
        state.rootSendSeq = state.rootRecvSeq = nullptr;
        state.hostBuf = nullptr;
        for (int r = 0; r < FASTLLM_TP_DRAFT_MAX_PEERS + 1; ++r) state.devBuf[r] = nullptr;
        cudaSetDevice(oldDevice);
        state.initialized = true;
        return false;
    }
    cudaSetDevice(oldDevice);
    state.hiddenBytes = hiddenBytes;
    state.topkBytes = topkBytes;
    state.numRanks = n;
    for (int r = 0; r < n; ++r) state.devices[r] = devices[r];
    state.available = true;
    state.initialized = true;
    return true;
}

bool FastllmTPDraftHeadSend(const void *hiddenFp16, size_t bytes) {
    FastllmTP2DraftHeadState &state = FastllmGetTP2DraftHeadState();
    if (!state.available || state.numRanks < 2 || !hiddenFp16 || bytes == 0 ||
        bytes > state.hiddenBytes || (bytes & 15) != 0 ||
        ((uintptr_t)hiddenFp16 & 15) != 0) return false;
    FastllmTP2DraftHeadSendKernel<<<1, 512, 0, cudaStreamPerThread>>>(
        reinterpret_cast<const uint4 *>(hiddenFp16), (int)(bytes >> 4), state.numRanks - 1,
        state.devBuf[0], state.HiddenPayload(0), state.hiddenBytes, state.rootSendSeq);
    return cudaPeekAtLastError() == cudaSuccess;
}

bool FastllmTPDraftHeadRecv(void *packedDstAllPeers, size_t bytesPerPeer) {
    FastllmTP2DraftHeadState &state = FastllmGetTP2DraftHeadState();
    if (!state.available || state.numRanks < 2 || !packedDstAllPeers || bytesPerPeer == 0 ||
        bytesPerPeer > state.topkBytes || (bytesPerPeer & 15) != 0 ||
        ((uintptr_t)packedDstAllPeers & 15) != 0) return false;
    FastllmTP2DraftHeadRecvKernel<<<1, 256, 0, cudaStreamPerThread>>>(
        reinterpret_cast<uint4 *>(packedDstAllPeers), (int)(bytesPerPeer >> 4), state.numRanks - 1,
        state.devBuf[0], state.TopkPayload(0, 0), state.topkBytes, state.rootRecvSeq);
    return cudaPeekAtLastError() == cudaSuccess;
}

bool FastllmTPDraftHeadPeerWaitLoad(int peerIdx, void *hiddenDst, size_t bytes) {
    FastllmTP2DraftHeadState &state = FastllmGetTP2DraftHeadState();
    if (!state.available || peerIdx < 0 || peerIdx >= state.numRanks - 1 || !hiddenDst || bytes == 0 ||
        bytes > state.hiddenBytes || (bytes & 15) != 0 ||
        ((uintptr_t)hiddenDst & 15) != 0) return false;
    FastllmTP2DraftHeadPeerWaitLoadKernel<<<1, 512, 0, cudaStreamPerThread>>>(
        reinterpret_cast<uint4 *>(hiddenDst), (int)(bytes >> 4),
        state.devBuf[peerIdx + 1], state.HiddenPayload(peerIdx + 1), state.hiddenBytes, state.peerLoadSeq[peerIdx]);
    return cudaPeekAtLastError() == cudaSuccess;
}

bool FastllmTPDraftHeadPeerPublish(int peerIdx, const void *packedSrc, size_t bytes) {
    FastllmTP2DraftHeadState &state = FastllmGetTP2DraftHeadState();
    if (!state.available || peerIdx < 0 || peerIdx >= state.numRanks - 1 || !packedSrc || bytes == 0 ||
        bytes > state.topkBytes || (bytes & 15) != 0 ||
        ((uintptr_t)packedSrc & 15) != 0) return false;
    FastllmTP2DraftHeadPeerPublishKernel<<<1, 256, 0, cudaStreamPerThread>>>(
        reinterpret_cast<const uint4 *>(packedSrc), (int)(bytes >> 4), peerIdx,
        state.devBuf[peerIdx + 1], state.TopkPayload(peerIdx + 1, peerIdx), state.topkBytes, state.peerPubSeq[peerIdx]);
    return cudaPeekAtLastError() == cudaSuccess;
}

bool FastllmInitTP2DraftHead(int dev0, int dev1, size_t maxRows, int hiddenSize, int topK) {
    return FastllmInitTPDraftHead({dev0, dev1}, maxRows, hiddenSize, topK);
}
bool FastllmInitTP2DraftHead(int dev0, int dev1) { return FastllmInitTPDraftHead({dev0, dev1}); }
bool FastllmTP2DraftHeadSend(const void *hiddenFp16, size_t bytes) { return FastllmTPDraftHeadSend(hiddenFp16, bytes); }
bool FastllmTP2DraftHeadRecv(void *packedDst, size_t bytes) { return FastllmTPDraftHeadRecv(packedDst, bytes); }
bool FastllmTP2DraftHeadPeerWaitLoad(void *hiddenDst, size_t bytes) { return FastllmTPDraftHeadPeerWaitLoad(0, hiddenDst, bytes); }
bool FastllmTP2DraftHeadPeerPublish(const void *packedSrc, size_t bytes) { return FastllmTPDraftHeadPeerPublish(0, packedSrc, bytes); }

#else
// Mapped-host signalling uses NVIDIA PTX. Other backends retain their normal collectives and draft head.
bool FastllmTryTP2HostAllReduce(void *, void *, int, int, int) { return false; }
bool FastllmInitTPDraftHead(const std::vector<int> &, size_t, int, int) { return false; }
bool FastllmTPDraftHeadSend(const void *, size_t) { return false; }
bool FastllmTPDraftHeadRecv(void *, size_t) { return false; }
bool FastllmTPDraftHeadPeerWaitLoad(int, void *, size_t) { return false; }
bool FastllmTPDraftHeadPeerPublish(int, const void *, size_t) { return false; }
bool FastllmInitTP2DraftHead(int, int, size_t, int, int) { return false; }
bool FastllmInitTP2DraftHead(int, int) { return false; }
bool FastllmTP2DraftHeadSend(const void *, size_t) { return false; }
bool FastllmTP2DraftHeadRecv(void *, size_t) { return false; }
bool FastllmTP2DraftHeadPeerWaitLoad(void *, size_t) { return false; }
bool FastllmTP2DraftHeadPeerPublish(const void *, size_t) { return false; }
#endif

void FastllmWarmTP2P2PAllReduce() {
    if (!FastllmCudaGetNcclForceSync()) {
        FastllmInitTP2P2PState(FastllmGetTP2P2PState());
    }
#ifndef USE_ROCM
    FastllmInitTP2HostState(FastllmGetTP2HostState());
#endif
}

bool FastllmTryTP2P2PAllReduce(void* data, void* dest, int count,
                             int dataType, int deviceId) {
    if (!data || !dest || count <= 0 || g_ncclWorldSize != 2 || g_ncclRanks.size() != 2 ||
        (dataType != fastllm::DataType::FLOAT16 &&
         dataType != fastllm::DataType::BFLOAT16 &&
         dataType != fastllm::DataType::FLOAT32) ||
        FastllmCudaGetNcclForceSync()) return false;
    const size_t bytes = (size_t)count *
        (dataType == fastllm::DataType::FLOAT32 ? sizeof(float) : sizeof(uint16_t));
    const bool twoSlices = bytes > FASTLLM_TP2_P2P_MAX_BYTES;
    if (bytes % 16 || (twoSlices && (dataType != fastllm::FLOAT32 ||
        bytes > 2 * FASTLLM_TP2_P2P_MAX_BYTES || bytes % 32))) return false;
    cudaSetDevice(deviceId);
    // Graph-enabled models also submit eager prefixes and draft work. Only
    // actual capture must avoid the host pointer/sequence protocol.
    if (FastllmCudaGraphIsCapturingFast()) return false;
    FastllmTP2P2PState &state = FastllmGetTP2P2PState();
    if (!FastllmInitTP2P2PState(state)) return false;
    // State belongs to its original device pair. A later model/communicator
    // must not reuse its peer signals with a different rank mapping.
    for (int r = 0; r < 2; ++r) {
        auto it = g_ncclRanks.find(state.devices[r]);
        if (it == g_ncclRanks.end() || it->second != r) return false;
    }
    auto rankIt = g_ncclRanks.find(deviceId);
    if (rankIt == g_ncclRanks.end()) return false;
    const int rank = rankIt->second;
    if (twoSlices && !state.twoSliceFp32) return false;
    // Reuse the small collective's immutable staging area on SM120 PCIe
    // pairs. Both halves are aligned and execute in order on the rank stream.
    const int slice = twoSlices ? count / 2 : count;
    const size_t sliceBytes = twoSlices ? bytes / 2 : bytes;
    if (!FastllmSubmitTP2P2PSumSlice(data, dest, slice, sliceBytes, dataType, deviceId, state, rank))
        return false;
    if (twoSlices) {
        auto *src = static_cast<char *>(data) + sliceBytes;
        auto *dst = static_cast<char *>(dest) + sliceBytes;
        if (!FastllmSubmitTP2P2PSumSlice(src, dst, slice, sliceBytes, dataType, deviceId, state, rank))
            FastllmNcclAllReduceNoCustom(src, dst, slice, dataType, deviceId);
    }
    return true;
}

static bool FastllmCanUseTP2P2PAllReduceAddImpl(
        int count, int dataType, int deviceId, int *rankOut) {
    size_t typeBytes = dataType == fastllm::DataType::FLOAT32
        ? sizeof(float) : sizeof(uint16_t);
    size_t bytes = (size_t)count * typeBytes;
    if (count < FASTLLM_TP2_P2P_MIN_ELEMENTS ||
        bytes > FASTLLM_TP2_P2P_MAX_BYTES || bytes % 16 != 0 ||
        (dataType != fastllm::DataType::FLOAT16 &&
         dataType != fastllm::DataType::BFLOAT16 &&
         dataType != fastllm::DataType::FLOAT32) ||
        FastllmCudaGetNcclForceSync()) {
        return false;
    }

    // CUDA Graph uses pre-registered pointer tuples and device-side counters.
    // Avoid touching the eager path's host sequence state while capturing.
    if (fastllm::GetFastllmEnv().cudaGraph) {
        return FastllmCudaCustomAllReduceCanRun(
                   count, dataType, deviceId) &&
               g_ncclWorldSize == 2 &&
               g_ncclRanks.find(deviceId) != g_ncclRanks.end();
    }

    FastllmTP2P2PState &state = FastllmGetTP2P2PState();
    if (!FastllmInitTP2P2PState(state)) {
        return false;
    }
    auto rankIt = g_ncclRanks.find(deviceId);
    if (rankIt == g_ncclRanks.end() || rankIt->second < 0 || rankIt->second >= 2) {
        static std::atomic<bool> loggedMissingRank(false);
        if (!loggedMissingRank.exchange(true)) {
            printf("[Fastllm] TP2 P2P rank lookup failed for cuda:%d.\n", deviceId);
        }
        return false;
    }
    if (rankOut != nullptr) {
        *rankOut = rankIt->second;
    }
    return true;
}

bool FastllmCanUseTP2WHT6AllReduceAdd(int count, int dataType, int deviceId) {
#ifndef USE_ROCM
    if (!g_tp2WHT6AllReduce || g_ncclWorldSize != 2 ||
        dataType != fastllm::DataType::FLOAT16 || count <= 0) return false;
    size_t bytes = (size_t)count * sizeof(half);
    if (bytes < 1024ULL * 1024 || bytes > fastllm::TP2WHT6AllReduce::Capacity) return false;
    if (g_ncclRanks.find(deviceId) == g_ncclRanks.end()) return false;
    cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
    cudaError_t status = cudaStreamIsCapturing(cudaStreamPerThread, &capture);
    if (status != cudaSuccess) {
        FastllmCudaSetThreadError();
        checkCudaErrors("Error: TP2 WHT6 capture query failed!", status);
        return false;
    }
    return capture == cudaStreamCaptureStatusNone;
#else
    return false;
#endif
}

bool FastllmTryTP2WHT6AllReduceAdd(const fastllm::Data &partial,
                                  fastllm::Data &residual, int deviceId) {
#ifndef USE_ROCM
    if (!g_tp2WHT6AllReduce || partial.dataType != residual.dataType || partial.Count(0) != residual.Count(0) ||
        !partial.cudaData || !residual.cudaData ||
        !FastllmCanUseTP2WHT6AllReduceAdd(partial.Count(0), partial.dataType, deviceId)) return false;
    int count = partial.Count(0);
    size_t bytes = (size_t)count * sizeof(half);
    auto rank = g_ncclRanks.find(deviceId);
    cudaError_t status = g_tp2WHT6AllReduce->Run(rank->second, partial.cudaData, residual.cudaData,
        count, cudaStreamPerThread, residual.cudaData);
    if (status != cudaSuccess) {
        std::fprintf(stderr, "Error: TP2 WHT6 AllReduce GPU %d: %s (%s)\n", deviceId,
                     cudaGetErrorString(status), g_tp2WHT6AllReduce->Error().c_str());
        if (g_ncclSubmitRendezvous) g_ncclSubmitRendezvous->Abort("TP2 WHT6 AllReduce failed");
        FastllmCudaSetThreadError();
        return true; // Never take NCCL fallback after entering the collective.
    }
    if (FastllmNcclPostSyncEnabled(cudaStreamPerThread)) {
        status = cudaStreamSynchronize(cudaStreamPerThread);
        checkCudaErrors("Error: TP2 WHT6 warmup synchronization failed!", status);
    } else {
        static thread_local bool reported = false;
        if (!reported) {
            reported = true;
            printf("[Fastllm] TP2 WHT6 active on GPU %d: %zu -> %zu bytes, residual uncompressed.\n",
                   deviceId, bytes, ((size_t)count + 31) / 32 * sizeof(fastllm::TP2HostWHT6Block));
        }
    }
    return true;
#else
    return false;
#endif
}

static thread_local bool g_tp4DeferArmed = false;
static thread_local void *g_tp4DeferData = nullptr;
static thread_local int g_tp4DeferCount = 0;

bool FastllmTryTP4MlpOverlap(const fastllm::Data &input,
        fastllm::Data &gateUp, const fastllm::Data &gateUpBias,
        fastllm::Data &down, const fastllm::Data &downBias,
        fastllm::Data &residual, int tokens, int deviceId,
        const std::function<void(int, int)> *normChunk) {
#ifndef USE_ROCM
    static const int chunk = [] {
        const char *value = std::getenv("FASTLLM_QWEN35_TP4_MLP_OVERLAP_CHUNK");
        const int parsed = value == nullptr ? 0 : std::atoi(value);
        return parsed > 0 ? parsed : 768;
    }();
    static const int capacity = 4096 / chunk * chunk;
    const int hidden = 5120, intermediate = 4352;
    if (g_tp2MlpPipelines.empty() || g_ncclWorldSize != 4 || !g_ncclSubmitRendezvous ||
        FastllmCudaGetNcclForceSync() || tokens < 2 * chunk || tokens > capacity ||
        !gateUpBias.dims.empty() || !downBias.dims.empty() ||
        input.dataType != fastllm::DataType::FLOAT16 ||
        residual.dataType != fastllm::DataType::FLOAT16 ||
        input.dataDevice != fastllm::DataDevice::CUDA ||
        residual.dataDevice != fastllm::DataDevice::CUDA ||
        !input.cudaData || !residual.cudaData ||
        input.Count(0) != (uint64_t)tokens * hidden ||
        residual.Count(0) != input.Count(0) ||
        gateUp.dims != std::vector<int>({2 * intermediate, hidden}) ||
        down.dims != std::vector<int>({hidden, intermediate})) {
        return false;
    }
    auto validWeight = [](const fastllm::Data &weight) {
        return weight.dataType == fastllm::DataType::FP8_E4M3 &&
            FastllmCudaHasFp8MarlinLayout(weight) && weight.cudaData &&
            weight.blockM == 128 && weight.blockK == 128;
    };
    if (!validWeight(gateUp) || !validWeight(down)) return false;
    auto rankIt = g_ncclRanks.find(deviceId);
    auto commIt = g_ncclComms.find(deviceId);
    auto pipelineIt = g_tp2MlpPipelines.find(deviceId);
    if (rankIt == g_ncclRanks.end() || commIt == g_ncclComms.end() || !commIt->second ||
        pipelineIt == g_tp2MlpPipelines.end()) return false;
    fastllm::TP2MlpReduction reduction(rankIt->second, fastllm::TP2MlpReduction::Backend::Nccl,
        commIt->second, g_ncclSubmitRendezvous.get(), nullptr, 4);
    cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(cudaStreamPerThread, &capture) != cudaSuccess ||
        capture != cudaStreamCaptureStatusNone) return false;
    auto *pipeline = pipelineIt->second.get();
    auto require = [&](cudaError_t status) {
        if (status != cudaSuccess) {
            reduction.Abort(cudaGetErrorString(status));
            FastllmCudaSetThreadError();
            throw std::runtime_error(std::string("TP4 MLP overlap: ") + cudaGetErrorString(status));
        }
    };
    if (pipeline->Capacity() == 0) {
        require(cudaStreamSynchronize(cudaStreamPerThread));
        require(pipeline->Init(capacity, hidden, intermediate, chunk));
        std::printf("[Fastllm] TP4 MLP overlap active on GPU %d: up to %d tokens, chunk %d.\n",
                    deviceId, capacity, chunk);
        std::fflush(stdout);
    }
    const bool deferred = normChunk != nullptr && g_tp4DeferData == residual.cudaData &&
        (uint64_t)g_tp4DeferCount == residual.Count(0);
    if (normChunk != nullptr && !deferred) return false;
    if (deferred) {
        g_tp4DeferData = nullptr;
        require(pipeline->StartDeferred(static_cast<half *>(residual.cudaData), tokens,
                                        reduction, cudaStreamPerThread));
    }
    if (!FastllmCudaDequantFp8MarlinForCublas(gateUp, pipeline->GateUpWeight()) ||
        !FastllmCudaDequantFp8MarlinForCublas(down, pipeline->DownWeight())) {
        require(cudaErrorInvalidValue);
    }
    require(cudaGetLastError());
    if (deferred) {
        require(pipeline->RunDeferred(static_cast<half *>(residual.cudaData),
            static_cast<const half *>(input.cudaData), tokens, getFastllmCublasHandle(),
            reduction, cudaStreamPerThread, *normChunk));
        return true;
    }
    require(pipeline->Run(static_cast<const half *>(input.cudaData),
        static_cast<half *>(residual.cudaData), tokens, getFastllmCublasHandle(),
        reduction, cudaStreamPerThread));
    return true;
#else
    (void)input; (void)gateUp; (void)gateUpBias; (void)down; (void)downBias;
    (void)residual; (void)tokens; (void)deviceId; (void)normChunk;
    return false;
#endif
}

bool FastllmTryTP2MlpOverlap(const fastllm::Data &input,
        fastllm::Data &gateUp, const fastllm::Data &gateUpBias,
        fastllm::Data &down, const fastllm::Data &downBias,
        fastllm::Data &residual, int deviceId) {
#ifndef USE_ROCM
    if (g_tp2MlpPipelines.empty() || g_ncclWorldSize != 2 || !g_ncclSubmitRendezvous ||
        FastllmCudaGetNcclForceSync() ||
        !gateUpBias.dims.empty() || !downBias.dims.empty() ||
        input.dataType != fastllm::DataType::FLOAT16 ||
        residual.dataType != fastllm::DataType::FLOAT16 ||
        input.dataDevice != fastllm::DataDevice::CUDA ||
        residual.dataDevice != fastllm::DataDevice::CUDA ||
        !input.cudaData || !residual.cudaData || input.dims.empty() ||
        input.dims.back() != 5120 || input.Count(0) != 2048 * 5120 ||
        residual.Count(0) != input.Count(0) ||
        gateUp.dims != std::vector<int>({17408, 5120}) ||
        down.dims != std::vector<int>({5120, 8704})) {
        return false;
    }
    auto validWeight = [](const fastllm::Data &weight) {
        return weight.dataType == fastllm::DataType::FP8_E4M3 &&
            FastllmCudaHasFp8MarlinLayout(weight) && weight.cudaData &&
            weight.blockM == 128 && weight.blockK == 128;
    };
    if (!validWeight(gateUp) || !validWeight(down)) return false;
    auto rankIt = g_ncclRanks.find(deviceId);
    auto commIt = g_ncclComms.find(deviceId);
    if (rankIt == g_ncclRanks.end() || commIt == g_ncclComms.end() || !commIt->second) return false;
    using Backend = fastllm::TP2MlpReduction::Backend;
    Backend backend = g_tp2WHT6AllReduce ? Backend::WHT6 : Backend::Nccl;
    fastllm::TP2MlpReduction reduction(rankIt->second, backend, commIt->second,
        g_ncclSubmitRendezvous.get(), g_tp2WHT6AllReduce.get());
    cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
    cudaError_t captureState = cudaStreamIsCapturing(cudaStreamPerThread, &capture);
    if (captureState != cudaSuccess) {
        reduction.Abort("TP2 MLP stream capture query failed");
        FastllmCudaSetThreadError();
        throw std::runtime_error("TP2 MLP stream capture query failed");
    }
    if (capture != cudaStreamCaptureStatusNone) return false;
    // Entries are created with the idle communicator, and never inserted by
    // serving threads. Each device has exactly one TP worker and pipeline.
    auto pipelineIt = g_tp2MlpPipelines.find(deviceId);
    if (pipelineIt == g_tp2MlpPipelines.end()) return false;
    auto *pipeline = pipelineIt->second.get();
    auto require = [&](cudaError_t status) {
        if (status != cudaSuccess) {
            reduction.Abort(cudaGetErrorString(status));
            FastllmCudaSetThreadError();
            throw std::runtime_error(std::string("TP2 MLP overlap: ") + cudaGetErrorString(status));
        }
    };
    if (!pipeline->Matches(2048, 5120, 8704)) {
        // Drain earlier compute-stream collectives before the first raw CUDA
        // allocation. The steady-state path only uses the preallocated storage.
        require(cudaStreamSynchronize(cudaStreamPerThread));
        require(pipeline->Init(2048, 5120, 8704));
        std::printf("[Fastllm] TP2 MLP overlap active on GPU %d: 2048 tokens -> 4 x 512, cuBLAS + %s.\n",
                    deviceId, reduction.Name());
        std::fflush(stdout);
    }
    if (!FastllmCudaDequantFp8MarlinForCublas(gateUp, pipeline->GateUpWeight()) ||
        !FastllmCudaDequantFp8MarlinForCublas(down, pipeline->DownWeight())) {
        require(cudaErrorInvalidValue);
    }
    require(cudaGetLastError());
    require(pipeline->Run(static_cast<const half *>(input.cudaData),
        static_cast<half *>(residual.cudaData), getFastllmCublasHandle(),
        reduction, cudaStreamPerThread));
    return true;
#else
    return false;
#endif
}

bool FastllmCanUseTP2P2PAllReduceAdd(int count, int dataType, int deviceId) {
    return FastllmCanUseTP2P2PAllReduceAddImpl(
        count, dataType, deviceId, nullptr);
}

bool FastllmTryTP2P2PAllReduceAdd(void* data, void* dest, int count,
                                  int dataType, int deviceId) {
    if (data == nullptr || dest == nullptr) {
        return false;
    }

    if (fastllm::GetFastllmEnv().cudaGraph) {
        return FastllmCudaCustomAllReduceAdd(
            data, dest, count, dataType, deviceId);
    }

    int rank = -1;
    if (!FastllmCanUseTP2P2PAllReduceAddImpl(
            count, dataType, deviceId, &rank)) {
        return false;
    }
    FastllmTP2P2PState &state = FastllmGetTP2P2PState();
    uint32_t sequence = state.sequence[rank].fetch_add(
        1, std::memory_order_relaxed) + 1;
    cudaSetDevice(deviceId);
    cudaStream_t stream = cudaStreamPerThread;
    const void *peerData = FastllmTP2P2PExchangeHostPointer(state, rank, sequence, data);
    if (!peerData) return true; // Cancellation is already recorded as a thread error.
    if (dataType == fastllm::DataType::FLOAT16) {
        FastllmLaunchTP2P2PReduceAddKnownPeer(
            (half*)dest, (const half*)dest, (const half*)data,
            (const half*)peerData, count, state.signals[rank], state.signals[1 - rank],
            rank, sequence, stream);
    } else if (dataType == fastllm::DataType::BFLOAT16) {
        FastllmLaunchTP2P2PReduceAddKnownPeer(
            (__nv_bfloat16*)dest, (const __nv_bfloat16*)dest,
            (const __nv_bfloat16*)data, (const __nv_bfloat16*)peerData,
            count, state.signals[rank], state.signals[1 - rank], rank, sequence, stream);
    } else {
        FastllmLaunchTP2P2PReduceAddKnownPeer(
            (float*)dest, (const float*)dest, (const float*)data,
            (const float*)peerData, count, state.signals[rank], state.signals[1 - rank],
            rank, sequence, stream);
    }
    cudaError_t result = cudaGetLastError();
    if (result != cudaSuccess) {
        printf("[Fastllm] TP2 P2P allreduce-add launch failed on cuda:%d (%s).\n",
               deviceId, cudaGetErrorString(result));
        FastllmCudaSetThreadError();
    }
    return true;
}

int FastllmNcclDeviceRank(int deviceId) {
    const auto it = g_ncclRanks.find(deviceId);
    return it == g_ncclRanks.end() ? -1 : it->second;
}

static int FastllmNcclRootRank(int root) {
    const int rank = FastllmNcclDeviceRank(root);
    if (rank >= 0) return rank;
    return (root >= 0 && root < g_ncclWorldSize) ? root : -1;
}

static bool FastllmNcclResolveDataType(int dataType, ncclDataType_t &ncclType, const char *opName) {
    if (dataType == fastllm::DataType::INT8) {
        ncclType = ncclInt8;
        return true;
    }
    if (dataType == fastllm::DataType::FLOAT16) {
        ncclType = ncclHalf;
        return true;
    }
    if (dataType == fastllm::DataType::BFLOAT16) {
        ncclType = ncclBfloat16;
        return true;
    }
    if (dataType == fastllm::DataType::FLOAT32) {
        ncclType = ncclFloat;
        return true;
    }
    if (dataType == fastllm::DataType::INT32) {
        ncclType = ncclInt32;
        return true;
    }
    printf("Error: Unknown dataType %d for NCCL %s\n", dataType, opName);
    FastllmCudaSetThreadError();
    return false;
}

// Broadcasts from the root's send buffer into a per-rank receive buffer.  The
// root may use distinct send/receive pointers, which lets hybrid EP broadcast
// directly from the single-CUDA layer input into persistent MultiCuda scratch.
void FastllmNcclBroadcastFrom(void* send, void* recv, int count, int dataType, int root, int deviceId) {
    if (send == nullptr || recv == nullptr || count <= 0) {
        return;
    }

    ncclComm_t comm = FindNcclCommNoLog(deviceId);
    if (comm == nullptr) {
        std::vector<int> devices;
        std::map<int, int> ratios;
        FastllmGetMulticudaDeviceAndRatio(devices, ratios, true);
        if (FastllmUniqueNcclDevices(devices).size() <= 1 || !FastllmInitNccl(devices)) {
            if (send != recv) {
                size_t bytes = (size_t)count * FastllmNcclDataTypeBytes(dataType);
                if (bytes > 0) {
                    FastllmCudaCopyFromDeviceToDevice(recv, send, bytes);
                }
            }
            return;
        }
        comm = FindNcclCommNoLog(deviceId);
    }
    if (comm == nullptr) {
        printf("Error: FastllmNcclBroadcast failed, comm is null for device %d\n", deviceId);
        FastllmCudaSetThreadError();
        return;
    }

    ncclDataType_t ncclType = ncclFloat;
    if (!FastllmNcclResolveDataType(dataType, ncclType, "Broadcast")) {
        return;
    }

    cudaStream_t stream = cudaStreamPerThread;
    int rootRank = FastllmNcclRootRank(root);
    if (rootRank < 0 || rootRank >= g_ncclWorldSize) {
        printf("Error: invalid root %d for NCCL Broadcast on device %d\n", root, deviceId);
        FastllmCudaSetThreadError();
        return;
    }
#ifndef USE_ROCM
    if (g_ncclWorldSize == 2 && rootRank == 0 && dataType == fastllm::FLOAT32 &&
        count <= 65536 && count % 8192 == 0 && FastllmCudaGraphIsCapturingFast() &&
        FastllmCudaCustomBroadcastFp32(send, recv, count, deviceId)) {
        return;
    }
    if (FastllmTryTP2HostBroadcast(send, recv, count, dataType, rootRank, deviceId)) {
        return;
    }
#endif

    // Eager ranks must finish preparing and submitting the same collective
    // before one enters a new cuBLAS kernel/module. Otherwise lazy CUDA driver
    // initialization can block the rank whose broadcast is still missing.
    // The loading/warmup path keeps its existing GPU sync; graph capture must
    // not participate in a host rendezvous.
    auto *rendezvous = FastllmCudaGetNcclForceSync() ? nullptr : g_ncclSubmitRendezvous.get();
    int rank = -1;
    if (rendezvous != nullptr) {
        cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
        cudaError_t state = cudaStreamIsCapturing(stream, &capture);
        if (state != cudaSuccess) {
            rendezvous->Abort("Broadcast stream capture query failed");
            cudaGetLastError();
            FastllmCudaSetThreadError();
            return;
        }
        if (capture != cudaStreamCaptureStatusNone) rendezvous = nullptr;
        else {
            auto it = g_ncclRanks.find(deviceId);
            if (it != g_ncclRanks.end()) rank = it->second;
        }
    }
    auto waitForRanks = [&](fastllm::NcclSubmitRendezvous::Phase phase) {
        if (rendezvous == nullptr || rendezvous->Wait(rank, phase, count, dataType)) return true;
        printf("Error: Broadcast submission on device %d: %s\n",
               deviceId, rendezvous->Error().c_str());
        FastllmCudaSetThreadError();
        return false;
    };
    if (!waitForRanks(fastllm::NcclSubmitRendezvous::Before)) return;
    FastllmCudaGraphRecordCollective();
    ncclResult_t res = ncclBroadcast(send, recv, count, ncclType, rootRank, comm, stream);
    
    if (res != ncclSuccess) {
        if (rendezvous != nullptr) rendezvous->Abort("ncclBroadcast submission failed");
        printf("Error: ncclBroadcast failed on device %d: %s\n", deviceId, ncclGetErrorString(res));
        FastllmCudaSetThreadError();
        return;
    }
    if (!waitForRanks(fastllm::NcclSubmitRendezvous::After)) return;
    // 发射后立即同步：保证返回时集合通信已完成，不残留在途通信。无 P2P 的多卡(经 PCIe/SHM)下，
    // 若集合通信在途时另一线程触发真实 cudaMalloc(持 CUDA 驱动锁并隐式同步)，会与 NCCL 主机 proxy
    // 争用驱动锁形成跨 rank 死锁。同步发射可彻底消除该竞态。
    if (FastllmNcclPostSyncEnabled(stream)) {
        cudaError_t syncState = cudaStreamSynchronize(stream);
        checkCudaErrors("Error: CUDA error when synchronizing NCCL broadcast!", syncState);
    }
}

void FastllmNcclBroadcast(void* data, int count, int dataType, int root, int deviceId) {
    FastllmNcclBroadcastFrom(data, data, count, dataType, root, deviceId);
}

// 功能：将所有卡上的 data 数据进行 Sum 求和，结果保存在 dest 中 (支持 in-place，即 data == dest)
#ifndef USE_ROCM
namespace {

template <typename T>
__global__ void FastllmTp2DmaAddKernel(T * dst,
                                       const T * srcA,
                                       const T * srcB,
                                       size_t count) {
    constexpr int kElemsPerVec = 16 / sizeof(T);
    const size_t vecCount = count / kElemsPerVec;
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    auto *dst4 = reinterpret_cast<uint4 *>(dst);
    const auto *a4 = reinterpret_cast<const uint4 *>(srcA);
    const auto *b4 = reinterpret_cast<const uint4 *>(srcB);
    for (size_t i = idx; i < vecCount; i += stride) {
        const uint4 va = a4[i];
        const uint4 vb = b4[i];
        uint4 vo;
        if constexpr (std::is_same_v<T, half>) {
            auto add2 = [](unsigned x, unsigned y) -> unsigned {
                __half2 hx = *reinterpret_cast<const __half2 *>(&x);
                __half2 hy = *reinterpret_cast<const __half2 *>(&y);
                __half2 hr = __hadd2(hx, hy);
                return *reinterpret_cast<const unsigned *>(&hr);
            };
            vo.x = add2(va.x, vb.x);
            vo.y = add2(va.y, vb.y);
            vo.z = add2(va.z, vb.z);
            vo.w = add2(va.w, vb.w);
        } else if constexpr (std::is_same_v<T, float>) {
            vo = make_uint4(__float_as_uint(__uint_as_float(va.x) + __uint_as_float(vb.x)),
                            __float_as_uint(__uint_as_float(va.y) + __uint_as_float(vb.y)),
                            __float_as_uint(__uint_as_float(va.z) + __uint_as_float(vb.z)),
                            __float_as_uint(__uint_as_float(va.w) + __uint_as_float(vb.w)));
        } else {
            auto add2 = [](unsigned x, unsigned y) -> unsigned {
                __nv_bfloat162 hx = *reinterpret_cast<const __nv_bfloat162 *>(&x);
                __nv_bfloat162 hy = *reinterpret_cast<const __nv_bfloat162 *>(&y);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                __nv_bfloat162 hr = __hadd2(hx, hy);
#else
                float2 fx = __bfloat1622float2(hx);
                float2 fy = __bfloat1622float2(hy);
                __nv_bfloat162 hr = __floats2bfloat162_rn(fx.x + fy.x, fx.y + fy.y);
#endif
                return *reinterpret_cast<const unsigned *>(&hr);
            };
            vo.x = add2(va.x, vb.x);
            vo.y = add2(va.y, vb.y);
            vo.z = add2(va.z, vb.z);
            vo.w = add2(va.w, vb.w);
        }
        dst4[i] = vo;
    }
}

template<int Ranks>
struct TpSpinBarrier {
    std::atomic<uint64_t> epoch{0};
    std::atomic<int> arrived{0};

    void Reset() {
        arrived.store(0, std::memory_order_relaxed);
        epoch.store(0, std::memory_order_relaxed);
    }

    void Wait() {
        const uint64_t e = epoch.load(std::memory_order_relaxed);
        if (arrived.fetch_add(1, std::memory_order_acq_rel) == Ranks - 1) {
            arrived.store(0, std::memory_order_relaxed);
            epoch.store(e + 1, std::memory_order_release);
        } else {
            int spins = 0;
            while (epoch.load(std::memory_order_acquire) == e) {
                if (++spins > 512) {
                    std::this_thread::yield();
                    spins = 0;
                }
            }
        }
    }
};

struct FastllmTp2DmaArState {
    static constexpr int kSlots = 8;
    static constexpr size_t kStageBytes = 16ULL * 1024ULL * 1024ULL;
    static constexpr size_t kMaxStripeElems = (2ULL * kStageBytes) / 2ULL;

    std::mutex initMutex;
    std::atomic<bool> ready{false};
    uint64_t ncclGen = 0;
    int devices[2] = {-1, -1};
    cudaStream_t copyStream[2] = {nullptr, nullptr};
    void *stageBuf[2] = {nullptr, nullptr};
    cudaEvent_t evReady[2][kSlots] = {};
    cudaEvent_t evCopy[2][kSlots] = {};
    cudaEvent_t evAdd[2][kSlots] = {};
    cudaEvent_t evDone[2][kSlots] = {};

    TpSpinBarrier<2> barrier;
    void *reqData[2] = {nullptr, nullptr};
    void *reqDest[2] = {nullptr, nullptr};
    int reqCount[2] = {0, 0};
    int reqType[2] = {-1, -1};
    bool reqOk[2] = {false, false};
    uint32_t seq[2] = {0, 0};
};

FastllmTp2DmaArState &GetTp2DmaArState() {
    static FastllmTp2DmaArState state;
    return state;
}

size_t Tp2DmaArMinBytes() {
    constexpr size_t minBytes = 4ULL << 20;
    return minBytes;
}

} // namespace

static void FastllmTp2DmaArReset() {
    auto &st = GetTp2DmaArState();
    std::lock_guard<std::mutex> lock(st.initMutex);
    st.ready.store(false, std::memory_order_release);
    int origDev = 0;
    cudaGetDevice(&origDev);
    for (int r = 0; r < 2; ++r) {
        if (st.devices[r] >= 0) {
            cudaSetDevice(st.devices[r]);
            if (st.copyStream[r]) {
                cudaStreamSynchronize(st.copyStream[r]);
                cudaStreamDestroy(st.copyStream[r]);
                st.copyStream[r] = nullptr;
            }
            for (int s = 0; s < FastllmTp2DmaArState::kSlots; ++s) {
                if (st.evReady[r][s]) { cudaEventDestroy(st.evReady[r][s]); st.evReady[r][s] = nullptr; }
                if (st.evCopy[r][s]) { cudaEventDestroy(st.evCopy[r][s]); st.evCopy[r][s] = nullptr; }
                if (st.evAdd[r][s]) { cudaEventDestroy(st.evAdd[r][s]); st.evAdd[r][s] = nullptr; }
                if (st.evDone[r][s]) { cudaEventDestroy(st.evDone[r][s]); st.evDone[r][s] = nullptr; }
            }
            if (st.stageBuf[r]) {
                cudaFree(st.stageBuf[r]);
                st.stageBuf[r] = nullptr;
            }
            st.devices[r] = -1;
        }
        st.seq[r] = 0;
    }
    st.ncclGen = 0;
    st.barrier.Reset();
    cudaSetDevice(origDev);
}

void fastllm::qwen4::PrepareLargePeerReduction(const std::vector<int> &devices) {
    if (devices.size() != 2) return;
    auto &st = GetTp2DmaArState();
    std::lock_guard<std::mutex> lock(st.initMutex);
    const uint64_t gen = FastllmGetNcclGeneration();
    if (st.ready.load(std::memory_order_acquire) &&
        st.ncclGen == gen &&
        st.devices[0] == devices[0] && st.devices[1] == devices[1]) {
        return;
    }
    int origDev = 0;
    cudaGetDevice(&origDev);
    for (int device : devices) {
        int major = 0, minor = 0;
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) != cudaSuccess ||
            cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device) != cudaSuccess ||
            major != 12 || minor != 0) return;
    }
    int can01 = 0, can10 = 0;
    if (cudaDeviceCanAccessPeer(&can01, devices[0], devices[1]) != cudaSuccess ||
        cudaDeviceCanAccessPeer(&can10, devices[1], devices[0]) != cudaSuccess ||
        !can01 || !can10) {
        cudaGetLastError();
        cudaSetDevice(origDev);
        return;
    }
    bool ok = true;
    for (int r = 0; r < 2 && ok; ++r) {
        const int dev = devices[r], peer = devices[1 - r];
        if (cudaSetDevice(dev) != cudaSuccess) { ok = false; break; }
        cudaError_t p2pErr = cudaDeviceEnablePeerAccess(peer, 0);
        if (p2pErr != cudaSuccess && p2pErr != cudaErrorPeerAccessAlreadyEnabled) {
            cudaGetLastError();
            ok = false;
            break;
        }
        cudaGetLastError();
        if (cudaStreamCreateWithFlags(&st.copyStream[r], cudaStreamNonBlocking) != cudaSuccess) { ok = false; break; }
        if (cudaMalloc(&st.stageBuf[r], FastllmTp2DmaArState::kStageBytes) != cudaSuccess) { ok = false; break; }
        for (int s = 0; s < FastllmTp2DmaArState::kSlots && ok; ++s) {
            if (cudaEventCreateWithFlags(&st.evReady[r][s], cudaEventDisableTiming) != cudaSuccess ||
                cudaEventCreateWithFlags(&st.evCopy[r][s], cudaEventDisableTiming) != cudaSuccess ||
                cudaEventCreateWithFlags(&st.evAdd[r][s], cudaEventDisableTiming) != cudaSuccess ||
                cudaEventCreateWithFlags(&st.evDone[r][s], cudaEventDisableTiming) != cudaSuccess) {
                ok = false;
            }
        }
        st.devices[r] = dev;
        st.seq[r] = 0;
    }
    cudaSetDevice(origDev);
    if (!ok) {
        cudaGetLastError();
        for (int r = 0; r < 2; ++r) {
            if (st.devices[r] >= 0) {
                cudaSetDevice(st.devices[r]);
                if (st.copyStream[r]) { cudaStreamDestroy(st.copyStream[r]); st.copyStream[r] = nullptr; }
                for (int s = 0; s < FastllmTp2DmaArState::kSlots; ++s) {
                    if (st.evReady[r][s]) { cudaEventDestroy(st.evReady[r][s]); st.evReady[r][s] = nullptr; }
                    if (st.evCopy[r][s]) { cudaEventDestroy(st.evCopy[r][s]); st.evCopy[r][s] = nullptr; }
                    if (st.evAdd[r][s]) { cudaEventDestroy(st.evAdd[r][s]); st.evAdd[r][s] = nullptr; }
                    if (st.evDone[r][s]) { cudaEventDestroy(st.evDone[r][s]); st.evDone[r][s] = nullptr; }
                }
                if (st.stageBuf[r]) { cudaFree(st.stageBuf[r]); st.stageBuf[r] = nullptr; }
                st.devices[r] = -1;
            }
        }
        cudaSetDevice(origDev);
        return;
    }
    st.ncclGen = gen;
    st.barrier.Reset();
    st.ready.store(true, std::memory_order_release);
    std::fprintf(stderr,
        "[FastLLM] TP=2 DMA P2P AllReduce ready (GPU %d <-> GPU %d, stage=16 MiB, min=%zu MiB).\n",
        devices[0], devices[1], Tp2DmaArMinBytes() / (1024 * 1024));
}

bool fastllm::qwen4::TryLargePeerReduction(void *data, void *dest, int count,
                                      int dataType, int deviceId) {
    if (g_ncclWorldSize != 2) return false;
    if (dataType != fastllm::DataType::FLOAT16 && dataType != fastllm::DataType::BFLOAT16) return false;
    const size_t totalElems = (size_t)count;
    const size_t totalBytes = totalElems * 2;
    if (totalBytes < Tp2DmaArMinBytes() || (totalElems & 15) != 0) return false;

    auto &st = GetTp2DmaArState();
    if (!st.ready.load(std::memory_order_acquire) ||
        st.ncclGen != FastllmGetNcclGeneration()) {
        return false;
    }
    const int rank = (deviceId == st.devices[0]) ? 0 : (deviceId == st.devices[1] ? 1 : -1);
    if (rank < 0) return false;

    const cudaStream_t computeStream = cudaStreamPerThread;
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(computeStream, &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone) {
        cudaGetLastError();
        return false;
    }

    const bool alignedOk = ((reinterpret_cast<uintptr_t>(data) & 15) == 0) &&
                           ((reinterpret_cast<uintptr_t>(dest) & 15) == 0);
    st.reqData[rank] = data;
    st.reqDest[rank] = dest;
    st.reqCount[rank] = count;
    st.reqType[rank] = dataType;
    st.reqOk[rank] = alignedOk;
    const int slot0 = (int)(st.seq[rank] & (FastllmTp2DmaArState::kSlots - 1));
    if (alignedOk) {
        cudaEventRecord(st.evReady[rank][slot0], computeStream);
    }

    st.barrier.Wait();
    const bool allOk = st.reqOk[0] && st.reqOk[1] &&
                       st.reqCount[0] == st.reqCount[1] &&
                       st.reqType[0] == st.reqType[1];
    if (!allOk) {
        st.barrier.Wait();
        return false;
    }

    const int dev0 = st.devices[0], dev1 = st.devices[1];
    const char *data0 = static_cast<const char *>(st.reqData[0]);
    const char *data1 = static_cast<const char *>(st.reqData[1]);
    char *dest0 = static_cast<char *>(st.reqDest[0]);
    char *dest1 = static_cast<char *>(st.reqDest[1]);

    size_t stripeIdx = 0;
    for (size_t off = 0; off < totalElems; off += FastllmTp2DmaArState::kMaxStripeElems, ++stripeIdx) {
        const size_t stripeElems = std::min(FastllmTp2DmaArState::kMaxStripeElems, totalElems - off);
        const size_t lowerElems = (stripeElems / 2) & ~size_t(7);
        const size_t upperElems = stripeElems - lowerElems;
        const size_t offBytes = off * 2;
        const size_t lowerBytes = lowerElems * 2;
        const size_t upperBytes = upperElems * 2;
        const int s = (int)((st.seq[rank] + stripeIdx) & (FastllmTp2DmaArState::kSlots - 1));

        if (stripeIdx > 0) {
            cudaEventRecord(st.evReady[rank][s], computeStream);
        }
        if (rank == 0) {
            cudaStreamWaitEvent(st.copyStream[0], st.evReady[0][s], 0);
            cudaMemcpyPeerAsync(st.stageBuf[1], dev1, data0 + offBytes + lowerBytes, dev0,
                                upperBytes, st.copyStream[0]);
            cudaEventRecord(st.evCopy[0][s], st.copyStream[0]);
        } else {
            cudaStreamWaitEvent(st.copyStream[1], st.evReady[1][s], 0);
            cudaMemcpyPeerAsync(st.stageBuf[0], dev0, data1 + offBytes, dev1,
                                lowerBytes, st.copyStream[1]);
            cudaEventRecord(st.evCopy[1][s], st.copyStream[1]);
        }

        st.barrier.Wait();

        if (rank == 0) {
            cudaStreamWaitEvent(computeStream, st.evCopy[1][s], 0);
            const int blocks = (int)std::min<size_t>(512, ((lowerElems / 8) + 255) / 256);
            if (dataType == fastllm::DataType::FLOAT16) {
                FastllmTp2DmaAddKernel<half><<<blocks, 256, 0, computeStream>>>(
                    reinterpret_cast<half *>(dest0 + offBytes),
                    reinterpret_cast<const half *>(data0 + offBytes),
                    reinterpret_cast<const half *>(st.stageBuf[0]), lowerElems);
            } else {
                FastllmTp2DmaAddKernel<__nv_bfloat16><<<blocks, 256, 0, computeStream>>>(
                    reinterpret_cast<__nv_bfloat16 *>(dest0 + offBytes),
                    reinterpret_cast<const __nv_bfloat16 *>(data0 + offBytes),
                    reinterpret_cast<const __nv_bfloat16 *>(st.stageBuf[0]), lowerElems);
            }
            cudaEventRecord(st.evAdd[0][s], computeStream);
            cudaStreamWaitEvent(st.copyStream[0], st.evAdd[0][s], 0);
            cudaStreamWaitEvent(st.copyStream[0], st.evCopy[1][s], 0);
            cudaMemcpyPeerAsync(dest1 + offBytes, dev1, dest0 + offBytes, dev0,
                                lowerBytes, st.copyStream[0]);
            cudaEventRecord(st.evDone[0][s], st.copyStream[0]);
        } else {
            cudaStreamWaitEvent(computeStream, st.evCopy[0][s], 0);
            const int blocks = (int)std::min<size_t>(512, ((upperElems / 8) + 255) / 256);
            if (dataType == fastllm::DataType::FLOAT16) {
                FastllmTp2DmaAddKernel<half><<<blocks, 256, 0, computeStream>>>(
                    reinterpret_cast<half *>(dest1 + offBytes + lowerBytes),
                    reinterpret_cast<const half *>(data1 + offBytes + lowerBytes),
                    reinterpret_cast<const half *>(st.stageBuf[1]), upperElems);
            } else {
                FastllmTp2DmaAddKernel<__nv_bfloat16><<<blocks, 256, 0, computeStream>>>(
                    reinterpret_cast<__nv_bfloat16 *>(dest1 + offBytes + lowerBytes),
                    reinterpret_cast<const __nv_bfloat16 *>(data1 + offBytes + lowerBytes),
                    reinterpret_cast<const __nv_bfloat16 *>(st.stageBuf[1]), upperElems);
            }
            cudaEventRecord(st.evAdd[1][s], computeStream);
            cudaStreamWaitEvent(st.copyStream[1], st.evAdd[1][s], 0);
            cudaStreamWaitEvent(st.copyStream[1], st.evCopy[0][s], 0);
            cudaMemcpyPeerAsync(dest0 + offBytes + lowerBytes, dev0,
                                dest1 + offBytes + lowerBytes, dev1,
                                upperBytes, st.copyStream[1]);
            cudaEventRecord(st.evDone[1][s], st.copyStream[1]);
        }

        st.barrier.Wait();

        cudaStreamWaitEvent(computeStream, st.evDone[0][s], 0);
        cudaStreamWaitEvent(computeStream, st.evDone[1][s], 0);
    }
    st.seq[rank] += (uint32_t)stripeIdx;

    if (FastllmNcclPostSyncEnabled(computeStream)) {
        cudaError_t syncState = cudaStreamSynchronize(computeStream);
        checkCudaErrors("Error: CUDA error when synchronizing TP=2 DMA allreduce!", syncState);
    }
    return true;
}

namespace {
template<int Ranks>
struct DirectP2PState {
    static constexpr int kSlots = 16;
    int Slot(int rank) const { return int(seq[rank] % kSlots); }
    std::mutex initMutex;
    std::atomic<uint64_t> generation{UINT64_MAX};
    bool ready = false;
    int devices[Ranks];
    cudaEvent_t evReady[Ranks][kSlots] = {};
    cudaEvent_t evMid[Ranks][kSlots] = {};
    cudaEvent_t evDone[Ranks][kSlots] = {};
    TpSpinBarrier<Ranks> barrier;
    DirectP2PState() { std::fill_n(devices, Ranks, -1); }
    const void *reqSrc[Ranks] = {};
    void *reqDst[Ranks] = {};
    size_t reqOff[Ranks] = {};
    size_t reqBytes[Ranks] = {};
    int reqCount[Ranks] = {};
    int reqType[Ranks] = {};
    bool reqOk[Ranks] = {};
    uint32_t seq[Ranks] = {};
};

template<int Ranks>
DirectP2PState<Ranks> &GetDirectP2PState() {
    static DirectP2PState<Ranks> st;
    return st;
}

template<int Ranks>
void ClearDirectEvents(DirectP2PState<Ranks> &st) {
    for (int r = 0; r < Ranks; ++r) {
        if (st.devices[r] < 0) continue;
        cudaSetDevice(st.devices[r]);
        for (auto *events : {st.evReady[r], st.evMid[r], st.evDone[r]}) {
            for (int slot = 0; slot < st.kSlots; ++slot) {
                if (events[slot]) cudaEventDestroy(events[slot]);
                events[slot] = nullptr;
            }
        }
    }
}

template<int Ranks>
bool EnsureDirectP2P(DirectP2PState<Ranks> &st, int deviceId, int &rankOut) {
    if (g_ncclWorldSize != Ranks || g_ncclRanks.size() != Ranks ||
        FastllmCudaGetNcclForceSync() || FastllmCudaGraphIsCapturingFast()) {
        return false;
    }
    if (cudaSetDevice(deviceId) != cudaSuccess) return false;
    cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(cudaStreamPerThread, &capture) != cudaSuccess ||
        capture != cudaStreamCaptureStatusNone) return false;
    const uint64_t gen = FastllmGetNcclGeneration();
    if (st.generation.load(std::memory_order_acquire) != gen) {
        std::lock_guard<std::mutex> lock(st.initMutex);
        if (st.generation.load(std::memory_order_relaxed) != gen) {
            int devs[Ranks];
            std::fill_n(devs, Ranks, -1);
            for (const auto &kv : g_ncclRanks) {
                if (kv.second >= 0 && kv.second < Ranks) devs[kv.second] = kv.first;
            }
            if (std::find(devs, devs + Ranks, -1) != devs + Ranks) {
                st.ready = false;
                st.generation.store(gen, std::memory_order_release);
                return false;
            }
            int origDev = 0;
            if (cudaGetDevice(&origDev) != cudaSuccess) return false;
            ClearDirectEvents(st);
            bool ok = true;
            for (int r = 0; r < Ranks && ok; ++r) {
                for (int p = 0; p < Ranks && ok; ++p) {
                    if (r == p) continue;
                    int can = 0;
                    ok = cudaDeviceCanAccessPeer(&can, devs[r], devs[p]) == cudaSuccess && can;
                }
            }
            if (ok) {
                for (int r = 0; r < Ranks && ok; ++r) {
                    if (cudaSetDevice(devs[r]) != cudaSuccess) { ok = false; break; }
                    for (int p = 0; p < Ranks && ok; ++p) {
                        if (r == p) continue;
                        const cudaError_t pe = cudaDeviceEnablePeerAccess(devs[p], 0);
                        if (pe != cudaSuccess) cudaGetLastError();
                        ok = pe == cudaSuccess || pe == cudaErrorPeerAccessAlreadyEnabled;
                    }
                    for (int s = 0; s < DirectP2PState<Ranks>::kSlots && ok; ++s) {
                        if (!st.evReady[r][s] &&
                            cudaEventCreateWithFlags(&st.evReady[r][s], cudaEventDisableTiming) != cudaSuccess) ok = false;
                        // Only the two-rank in-place all-reduce needs a middle barrier.
                        if constexpr (Ranks == 2) {
                            if (cudaEventCreateWithFlags(&st.evMid[r][s], cudaEventDisableTiming) != cudaSuccess) ok = false;
                        }
                        if (!st.evDone[r][s] &&
                            cudaEventCreateWithFlags(&st.evDone[r][s], cudaEventDisableTiming) != cudaSuccess) ok = false;
                    }
                    st.seq[r] = 0;
                }
            }
            std::copy_n(devs, Ranks, st.devices);
            if (!ok) {
                ClearDirectEvents(st);
                cudaGetLastError();
            }
            cudaSetDevice(origDev);
            st.barrier.Reset();
            st.ready = ok;
            st.generation.store(gen, std::memory_order_release);
        }
    }
    if (!st.ready) return false;
    rankOut = int(std::find(st.devices, st.devices + Ranks, deviceId) - st.devices);
    return rankOut < Ranks;
}

void CheckDirectSubmission(cudaError_t result) {
    if (result != cudaSuccess) FastllmCudaSetThreadError();
}

template<int Ranks>
bool BeginDirectTransfer(DirectP2PState<Ranks> &st, int rank, int slot, bool ready,
                         int count = 0, int type = -1) {
    st.reqCount[rank] = count;
    st.reqType[rank] = type;
    st.reqOk[rank] = ready && cudaEventRecord(st.evReady[rank][slot], cudaStreamPerThread) == cudaSuccess;
    st.barrier.Wait();
    bool readyAll = true;
    for (int p = 0; p < Ranks; ++p) {
        readyAll &= st.reqOk[p] && st.reqCount[p] == count && st.reqType[p] == type;
    }
    if (!readyAll) {
        st.barrier.Wait();
        return false;
    }
    for (int p = 0; p < Ranks; ++p) {
        if (p != rank) CheckDirectSubmission(cudaStreamWaitEvent(cudaStreamPerThread, st.evReady[p][slot], 0));
    }
    return true;
}

template<int Ranks>
void FinishDirectStage(DirectP2PState<Ranks> &st, int rank, int slot,
                       cudaEvent_t (&events)[Ranks][DirectP2PState<Ranks>::kSlots]) {
    CheckDirectSubmission(cudaEventRecord(events[rank][slot], cudaStreamPerThread));
    st.barrier.Wait();
    for (int p = 0; p < Ranks; ++p) {
        if (p != rank) CheckDirectSubmission(cudaStreamWaitEvent(cudaStreamPerThread, events[p][slot], 0));
    }
}

void LaunchTp2DirectAdd(void *dst, const void *a, const void *b, size_t elems, int dataType, cudaStream_t stream) {
    const int threads = 256;
    auto launch = [&](auto *out) {
        using T = std::remove_pointer_t<decltype(out)>;
        const size_t vectors = elems / (16 / sizeof(T));
        const int blocks = static_cast<int>(std::min<size_t>(512, (vectors + threads - 1) / threads));
        FastllmTp2DmaAddKernel<T><<<blocks, threads, 0, stream>>>(
            out, static_cast<const T *>(a), static_cast<const T *>(b), elems);
    };
    if (dataType == fastllm::FLOAT16) launch(static_cast<half *>(dst));
    else if (dataType == fastllm::BFLOAT16) launch(static_cast<__nv_bfloat16 *>(dst));
    else launch(static_cast<float *>(dst));
    CheckDirectSubmission(cudaGetLastError());
}

// Each thread transfers one aligned vector per rank. Sum in float, then
// round once so a four-rank reduction has a fixed, balanced addition order.
template<typename T>
struct alignas(16) Tp4Vector {
    T values[16 / sizeof(T)];
};

template<typename T>
__global__ void FastllmTp4DirectReduceSumKernel(
        Tp4Vector<T> *__restrict__ dst, const Tp4Vector<T> *__restrict__ src0,
        const Tp4Vector<T> *__restrict__ src1, const Tp4Vector<T> *__restrict__ src2,
        const Tp4Vector<T> *__restrict__ src3, size_t count) {
    const size_t stride = size_t(gridDim.x) * blockDim.x;
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count; i += stride) {
        const auto a = src0[i], b = src1[i], c = src2[i], d = src3[i];
        Tp4Vector<T> out;
        #pragma unroll
        for (int j = 0; j < 16 / sizeof(T); ++j) {
            const float ab = float(a.values[j]) + float(b.values[j]);
            const float cd = float(c.values[j]) + float(d.values[j]);
            out.values[j] = T(ab + cd);
        }
        dst[i] = out;
    }
}

__global__ void FastllmTp4DirectPush4Kernel(
        uint4 * __restrict__ d0, uint4 * __restrict__ d1,
        uint4 * __restrict__ d2, uint4 * __restrict__ d3,
        const uint4 * __restrict__ src, size_t vecCount) {
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < vecCount; i += stride) {
        const uint4 v = src[i];
        d0[i] = v;
        d1[i] = v;
        d2[i] = v;
        d3[i] = v;
    }
}

template<int Ranks, typename Src>
bool TryDirectReduceScatter(Src *src, void *dst, int totalCount, int dataType, int deviceId,
                            const fastllm::TpPrefillCombine &combine) {
    if (dataType != fastllm::FLOAT16 && dataType != fastllm::BFLOAT16 && dataType != fastllm::FLOAT32)
        return false;
    if (totalCount <= 0 || totalCount % (8 * Ranks) != 0) return false;
    auto &st = GetDirectP2PState<Ranks>();
    int rank = -1;
    if (!EnsureDirectP2P(st, deviceId, rank)) return false;
    const cudaStream_t stream = cudaStreamPerThread;
    const size_t sliceCount = size_t(totalCount) / Ranks;
    const size_t sliceBytes = sliceCount * (dataType == fastllm::FLOAT32 ? 4 : 2);
    const bool aligned = src && dst && ((uintptr_t(src) | uintptr_t(dst)) & 15u) == 0;
    const int slot = st.Slot(rank);
    st.reqSrc[rank] = src;
    if constexpr (Ranks == 2) {
        if (combine && aligned) combine(1 - rank, nullptr, static_cast<char *>(src) + (1 - rank) * sliceBytes);
    }
    if (!BeginDirectTransfer(st, rank, slot, aligned, totalCount, dataType)) return false;
    auto slice = [&](int r) { return static_cast<const char *>(st.reqSrc[r]) + rank * sliceBytes; };
    if constexpr (Ranks == 2) {
        if (combine) combine(rank, slice(1 - rank), dst);
        else LaunchTp2DirectAdd(dst, slice(rank), slice(1 - rank), sliceCount, dataType, stream);
    } else {
        const size_t vectors = sliceBytes / 16;
        const int blocks = int(std::min<size_t>(80, (vectors + 255) / 256));
        auto launch = [&](auto *out) {
            using V = Tp4Vector<std::remove_pointer_t<decltype(out)>>;
            auto input = [&](int r) { return reinterpret_cast<const V *>(slice(r)); };
            FastllmTp4DirectReduceSumKernel<<<blocks, 256, 0, stream>>>(
                reinterpret_cast<V *>(out), input(0), input(1), input(2), input(3), vectors);
        };
        if (dataType == fastllm::FLOAT16) launch(static_cast<half *>(dst));
        else if (dataType == fastllm::BFLOAT16) launch(static_cast<__nv_bfloat16 *>(dst));
        else launch(static_cast<float *>(dst));
        CheckDirectSubmission(cudaGetLastError());
    }
    FinishDirectStage(st, rank, slot, st.evDone);
    ++st.seq[rank];
    return true;
}

template<int Ranks>
bool TryDirectAllGather(const void *localSrc, void *fullDst, int localCount, int dataType, int deviceId) {
    if (localCount <= 0) return false;
    const size_t elemBytes = (dataType == fastllm::DataType::FLOAT32 || dataType == fastllm::DataType::INT32) ? 4u
                           : (dataType == fastllm::DataType::FLOAT16 || dataType == fastllm::DataType::BFLOAT16) ? 2u : 0u;
    if (elemBytes == 0) return false;
    auto &st = GetDirectP2PState<Ranks>();
    int rank = -1;
    if (!EnsureDirectP2P(st, deviceId, rank)) return false;
    const cudaStream_t stream = cudaStreamPerThread;
    const size_t localBytes = (size_t)localCount * elemBytes;
    const int slot = st.Slot(rank);
    st.reqSrc[rank] = localSrc;
    st.reqDst[rank] = fullDst;
    bool ready = localSrc && fullDst;
    if constexpr (Ranks == 4) {
        ready &= ((uintptr_t(localSrc) | uintptr_t(fullDst) | localBytes) & 15u) == 0;
    }
    if (!BeginDirectTransfer(st, rank, slot, ready, localCount, dataType)) return false;
    if constexpr (Ranks == 2) {
        const int peer = 1 - rank;
        char *local = static_cast<char *>(fullDst) + rank * localBytes;
        char *remote = static_cast<char *>(fullDst) + peer * localBytes;
        if (local != localSrc) {
            CheckDirectSubmission(cudaMemcpyAsync(local, localSrc, localBytes, cudaMemcpyDeviceToDevice, stream));
        }
        CheckDirectSubmission(cudaMemcpyPeerAsync(remote, deviceId, st.reqSrc[peer], st.devices[peer], localBytes, stream));
    } else {
        auto output = [&](int r) {
            return reinterpret_cast<uint4 *>(static_cast<char *>(st.reqDst[r]) + rank * localBytes);
        };
        const size_t vectors = localBytes / 16;
        const int blocks = int(std::min<size_t>(80, (vectors + 255) / 256));
        FastllmTp4DirectPush4Kernel<<<blocks, 256, 0, stream>>>(
            output(0), output(1), output(2), output(3), static_cast<const uint4 *>(localSrc), vectors);
        CheckDirectSubmission(cudaGetLastError());
    }
    FinishDirectStage(st, rank, slot, st.evDone);
    ++st.seq[rank];
    return true;
}
} // namespace

bool FastllmTryTP2DirectP2PExchangeSlices(void *fullBuf, size_t rank0OffsetBytes, size_t rank0Bytes,
                                          size_t rank1OffsetBytes, size_t rank1Bytes, int deviceId) {
    auto &st = GetDirectP2PState<2>();
    int rank = -1;
    if (!EnsureDirectP2P(st, deviceId, rank)) return false;
    const cudaStream_t stream = cudaStreamPerThread;
    const int slot = st.Slot(rank);
    st.reqDst[rank] = fullBuf;
    st.reqOff[rank] = (rank == 0) ? rank0OffsetBytes : rank1OffsetBytes;
    st.reqBytes[rank] = (rank == 0) ? rank0Bytes : rank1Bytes;
    if (!BeginDirectTransfer(st, rank, slot, fullBuf != nullptr)) return false;
    const int peer = 1 - rank;
    const int myDev = st.devices[rank], peerDev = st.devices[peer];
    if (st.reqBytes[peer] > 0) {
        CheckDirectSubmission(cudaMemcpyPeerAsync(static_cast<char *>(st.reqDst[rank]) + st.reqOff[peer], myDev,
                            static_cast<const char *>(st.reqDst[peer]) + st.reqOff[peer], peerDev,
                            st.reqBytes[peer], stream));
    }
    FinishDirectStage(st, rank, slot, st.evDone);
    st.seq[rank]++;
    return true;
}

bool FastllmTryTP2DirectP2PReduceScatter(const void *src, void *dst, int totalCount,
                                         int dataType, int deviceId) {
    return FastllmTryTP2DirectP2PCombineReduceScatter(const_cast<void *>(src), dst, totalCount, dataType, deviceId, {});
}

bool FastllmTryTP2DirectP2PCombineReduceScatter(void *src, void *dst, int totalCount,
                                         int dataType, int deviceId, const fastllm::TpPrefillCombine &combine) {
    return TryDirectReduceScatter<2>(src, dst, totalCount, dataType, deviceId, combine);
}

bool FastllmTryTP2DirectP2PAllGather(const void *localSrc, void *fullDst, int localCount,
                                     int dataType, int deviceId) {
    return TryDirectAllGather<2>(localSrc, fullDst, localCount, dataType, deviceId);
}

bool FastllmTryTP2DirectP2PAllReduce(void *data, int count, int dataType, int deviceId) {
    if (dataType != fastllm::DataType::FLOAT16 &&
        dataType != fastllm::DataType::BFLOAT16 &&
        dataType != fastllm::DataType::FLOAT32) return false;
    const size_t elemBytes = (dataType == fastllm::DataType::FLOAT32) ? 4u : 2u;
    const size_t totalBytes = (size_t)count * elemBytes;
    if (count <= 0 || totalBytes < (1ULL << 20) || (count & 15) != 0) return false;
    auto &st = GetDirectP2PState<2>();
    int rank = -1;
    if (!EnsureDirectP2P(st, deviceId, rank)) return false;
    const cudaStream_t stream = cudaStreamPerThread;
    const size_t halfCount = (size_t)count / 2;
    const size_t halfBytes = halfCount * elemBytes;
    const bool aligned = ((reinterpret_cast<uintptr_t>(data) & 15u) == 0u) && ((halfBytes & 15u) == 0u);
    const int slot = st.Slot(rank);
    st.reqDst[rank] = data;
    if (!BeginDirectTransfer(st, rank, slot, aligned && data != nullptr, count, dataType)) return false;
    const int peer = 1 - rank;
    const int myDev = st.devices[rank], peerDev = st.devices[peer];
    const size_t myOff = (rank == 0) ? 0u : halfBytes;
    const size_t peerOff = (rank == 0) ? halfBytes : 0u;
    // Stage 1: Disjoint in-place ReduceScatter (rank 0 updates [0..N/2), rank 1 updates [N/2..N)).
    LaunchTp2DirectAdd(static_cast<char *>(st.reqDst[rank]) + myOff,
                       static_cast<const char *>(st.reqDst[rank]) + myOff,
                       static_cast<const char *>(st.reqDst[peer]) + myOff,
                       halfCount, dataType, stream);
    // Stage 2: Disjoint in-place AllGather via DMA peer copy.
    FinishDirectStage(st, rank, slot, st.evMid);
    CheckDirectSubmission(cudaMemcpyPeerAsync(static_cast<char *>(st.reqDst[rank]) + peerOff, myDev,
                        static_cast<const char *>(st.reqDst[peer]) + peerOff, peerDev,
                        halfBytes, stream));
    FinishDirectStage(st, rank, slot, st.evDone);
    st.seq[rank]++;
    return true;
}

bool FastllmTryTP4DirectP2PReduceScatter(const void *src, void *dst, int totalCount,
                                         int dataType, int deviceId) {
    return TryDirectReduceScatter<4>(src, dst, totalCount, dataType, deviceId, {});
}

bool FastllmTryTP4DirectP2PAllGather(const void *localSrc, void *fullDst, int localCount,
                                     int dataType, int deviceId) {
    return TryDirectAllGather<4>(localSrc, fullDst, localCount, dataType, deviceId);
}
#endif

static void FastllmNcclAllReduceImpl(void* data, void* dest, int count,
                                    int dataType, int deviceId,
                                    bool allowCustomAllReduce, int hostSpinMicroseconds = 0,
                                    cudaStream_t stream = cudaStreamPerThread) {
    if (data == nullptr || dest == nullptr || count <= 0) {
        return;
    }

    if (allowCustomAllReduce &&
        FastllmCudaCustomAllReduce(data, dest, count, dataType, deviceId)) {
        return;
    }

    // 1. 获取当前设备的通信器
    ncclComm_t comm = FindNcclCommNoLog(deviceId);
    if (comm == nullptr) {
        std::vector<int> devices;
        std::map<int, int> ratios;
        FastllmGetMulticudaDeviceAndRatio(devices, ratios, true);
        if (FastllmUniqueNcclDevices(devices).size() <= 1 || !FastllmInitNccl(devices)) {
            if (data != dest) {
                size_t bytes = (size_t)count * FastllmNcclDataTypeBytes(dataType);
                if (bytes > 0) {
                    FastllmCudaCopyFromDeviceToDevice(dest, data, bytes);
                }
            }
            return;
        }
        comm = FindNcclCommNoLog(deviceId);
    }
    if (comm == nullptr) {
        printf("Error: FastllmNcclAllReduce failed, comm is null for device %d\n", deviceId);
        FastllmCudaSetThreadError();
        return;
    }


    // 2. 映射数据类型 (Fastllm DataType -> NCCL type)
    ncclDataType_t ncclType = ncclFloat; 
    if (dataType == fastllm::DataType::FLOAT16) {
        ncclType = ncclHalf;
    } else if (dataType == fastllm::DataType::BFLOAT16) {
        ncclType = ncclBfloat16;
    } else if (dataType == fastllm::DataType::FLOAT32) {
        ncclType = ncclFloat;
    } else {
        // 如果有其他类型，需在此补充
        printf("Error: Unknown dataType %d for NCCL\n", dataType);
        if (g_ncclSubmitRendezvous) {
            g_ncclSubmitRendezvous->Abort("unsupported AllReduce data type");
        }
        FastllmCudaSetThreadError();
        return;
    }

    // 3. 执行 AllReduce
    // op: ncclSum (求和)
    auto *rendezvous = g_ncclSubmitRendezvous.get();
    int rank = -1;
    if (rendezvous != nullptr) {
        cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
        cudaError_t state = cudaStreamIsCapturing(stream, &capture);
        if (state != cudaSuccess) {
            rendezvous->Abort("AllReduce stream capture query failed");
            printf("Error: AllReduce capture query on device %d: %s\n",
                   deviceId, cudaGetErrorString(state));
            cudaGetLastError();
            FastllmCudaSetThreadError();
            return;
        }
        if (capture != cudaStreamCaptureStatusNone) {
            rendezvous = nullptr;
        } else {
            auto it = g_ncclRanks.find(deviceId);
            if (it != g_ncclRanks.end()) {
                rank = it->second;
            }
        }
    }
    auto waitForRanks = [&](fastllm::NcclSubmitRendezvous::Phase phase) {
        if (rendezvous == nullptr || rendezvous->Wait(rank, phase, count, dataType,
                std::chrono::microseconds(hostSpinMicroseconds))) {
            return true;
        }
        printf("Error: AllReduce submission on device %d: %s\n",
               deviceId, rendezvous->Error().c_str());
        FastllmCudaSetThreadError();
        return false;
    };
    // A rank entering the next GEMM while peers are still in NCCL submission
    // can deadlock on CUDA driver locks (observed with odd TP on RTX 5090).
    // Meet before submission AND after every rank's ncclAllReduce returns.
    // Do not wait for GPU completion or add host barriers to CUDA Graphs.
    if (!waitForRanks(fastllm::NcclSubmitRendezvous::Before)) {
        return;
    }
    // 注意：ncclAllReduce 发射是异步的
    FastllmCudaGraphRecordCollective();
    ncclResult_t res = ncclAllReduce(data, dest, count, ncclType, ncclSum, comm, stream);
    
    if (res != ncclSuccess) {
        if (rendezvous != nullptr) {
            rendezvous->Abort("ncclAllReduce submission failed");
        }
        printf("Error: ncclAllReduce failed on device %d: %s\n", deviceId, ncclGetErrorString(res));
        FastllmCudaSetThreadError();
        return;
    }
    if (!waitForRanks(fastllm::NcclSubmitRendezvous::After)) {
        return;
    }
    // 发射后立即同步：保证返回时集合通信已完成，不残留在途通信。无 P2P 的多卡(经 PCIe/SHM)下，
    // 若集合通信在途时另一线程触发真实 cudaMalloc(持 CUDA 驱动锁并隐式同步)，会与 NCCL 主机 proxy
    // 争用驱动锁形成跨 rank 死锁。同步发射可彻底消除该竞态。
    if (FastllmNcclPostSyncEnabled(stream)) {
        cudaError_t syncState = cudaStreamSynchronize(stream);
        checkCudaErrors("Error: CUDA error when synchronizing NCCL allreduce!", syncState);
    }
}

void FastllmTP4ArmDeferredReduce(bool armed) { g_tp4DeferArmed = armed; }

bool FastllmTP4HasDeferredReduce() { return g_tp4DeferData != nullptr; }

void FastllmTP4FlushDeferredReduce(int deviceId) {
    if (g_tp4DeferData == nullptr) return;
    void *data = g_tp4DeferData;
    g_tp4DeferData = nullptr;
    FastllmNcclAllReduceImpl(data, data, g_tp4DeferCount,
                             (int)fastllm::DataType::FLOAT16, deviceId, true);
}

void FastllmNcclAbort(const char *reason) {
    if (g_ncclSubmitRendezvous) g_ncclSubmitRendezvous->Abort(reason);
}

void FastllmNcclAllReduce(void* data, void* dest, int count, int dataType, int deviceId) {
    if (g_tp4DeferArmed && data == dest && dataType == (int)fastllm::DataType::FLOAT16) {
        FastllmTP4FlushDeferredReduce(deviceId);
        g_tp4DeferData = data;
        g_tp4DeferCount = count;
        return;
    }
    FastllmNcclAllReduceImpl(data, dest, count, dataType, deviceId, true);
}

void FastllmNcclAllReduceNoCustom(void* data, void* dest, int count,
                                  int dataType, int deviceId) {
    FastllmNcclAllReduceImpl(data, dest, count, dataType, deviceId, false);
}

void FastllmNcclAllReduceInPlaceOnStream(void *data, int count, int dataType, int deviceId, void *stream) {
    FastllmNcclAllReduceImpl(data, data, count, dataType, deviceId, false, 0, static_cast<cudaStream_t>(stream));
}

void FastllmNcclAllReduceNoCustomWithSpin(void* data, void* dest, int count,
                                       int dataType, int deviceId, int hostSpinMicroseconds) {
    FastllmNcclAllReduceImpl(data, dest, count, dataType, deviceId, false, hostSpinMicroseconds);
}

// Match AllReduce/Broadcast's host submission boundaries. A fast rank must
// not enter a synchronizing CUDA/cuBLAS initialization while another rank
// still has not submitted this collective. No GPU completion wait is added.
template <class Submit>
static bool FastllmNcclSubmitGatherScatter(const char *operation, int count,
                                          int dataType, int deviceId, Submit submit) {
    const cudaStream_t stream = cudaStreamPerThread;
    auto *rendezvous = FastllmCudaGetNcclForceSync() ? nullptr : g_ncclSubmitRendezvous.get();
    int rank = -1;
    if (rendezvous != nullptr) {
        cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
        const cudaError_t state = cudaStreamIsCapturing(stream, &capture);
        if (state != cudaSuccess) {
            rendezvous->Abort("Gather/Scatter stream capture query failed");
            cudaGetLastError();
            FastllmCudaSetThreadError();
            return false;
        }
        // Captured collectives are only recorded, not submitted. Keep both
        // boundaries out of capture, including captures done rank by rank.
        if (capture != cudaStreamCaptureStatusNone) rendezvous = nullptr;
        else {
            auto it = g_ncclRanks.find(deviceId);
            if (it != g_ncclRanks.end()) rank = it->second;
        }
    }
    auto waitForRanks = [&](fastllm::NcclSubmitRendezvous::Phase phase) {
        if (rendezvous == nullptr || rendezvous->Wait(rank, phase, count, dataType)) return true;
        printf("Error: %s submission on device %d: %s\n",
               operation, deviceId, rendezvous->Error().c_str());
        FastllmCudaSetThreadError();
        return false;
    };
    if (!waitForRanks(fastllm::NcclSubmitRendezvous::Before)) return false;
    FastllmCudaGraphRecordCollective();
    const ncclResult_t result = submit(stream);
    if (result != ncclSuccess) {
        if (rendezvous != nullptr) rendezvous->Abort("Gather/Scatter NCCL submission failed");
        printf("Error: nccl%s failed on device %d: %s\n",
               operation, deviceId, ncclGetErrorString(result));
        FastllmCudaSetThreadError();
        return false;
    }
    if (!waitForRanks(fastllm::NcclSubmitRendezvous::After)) return false;
    if (FastllmNcclPostSyncEnabled(stream)) {
        const cudaError_t state = cudaStreamSynchronize(stream);
        checkCudaErrors("Error: CUDA error when synchronizing NCCL gather/scatter!", state);
        return state == cudaSuccess;
    }
    return true;
}

bool FastllmNcclAllGather(const void* data, void* dest, int count,
                         int dataType, int deviceId) {
    ncclComm_t comm = FindNcclCommNoLog(deviceId);
    ncclDataType_t type = ncclFloat;
    if (data == nullptr || dest == nullptr || count <= 0 || comm == nullptr ||
        !FastllmNcclResolveDataType(dataType, type, "AllGather")) {
        if (g_ncclSubmitRendezvous) g_ncclSubmitRendezvous->Abort("invalid AllGather arguments");
        FastllmCudaSetThreadError();
        return false;
    }
    return FastllmNcclSubmitGatherScatter("AllGather", count, dataType, deviceId,
        [&](cudaStream_t stream) { return ncclAllGather(data, dest, count, type, comm, stream); });
}

bool FastllmNcclAllGatherVInplace(void *data, const std::vector<int> &counts,
                                int dataType, int deviceId) {
    ncclComm_t comm = FindNcclCommNoLog(deviceId);
    ncclDataType_t type = ncclFloat;
    auto owner = g_ncclRanks.find(deviceId);
    size_t total = 0;
    bool valid = data && comm && owner != g_ncclRanks.end() &&
        counts.size() == (size_t)g_ncclWorldSize;
    for (int count : counts) {
        valid = valid && count >= 0;
        if (count > 0) total += count;
    }
    if (!valid || total == 0 || total > (size_t)std::numeric_limits<int>::max() ||
        !FastllmNcclResolveDataType(dataType, type, "AllGatherV")) {
        if (g_ncclSubmitRendezvous) g_ncclSubmitRendezvous->Abort("invalid AllGatherV arguments");
        FastllmCudaSetThreadError();
        return false;
    }
    const int rank = owner->second;
    const size_t unit = FastllmNcclDataTypeBytes(dataType);
    size_t localOffset = 0;
    for (int peer = 0; peer < rank; ++peer) localOffset += counts[peer];
    const void *source = (const uint8_t *)data + localOffset * unit;
    return FastllmNcclSubmitGatherScatter("AllGatherV", (int)total, dataType, deviceId,
        [&](cudaStream_t stream) {
            ncclResult_t result = ncclGroupStart();
            if (result != ncclSuccess) return result;
            size_t offset = 0;
            for (int peer = 0; peer < (int)counts.size(); ++peer) {
                if (peer != rank) {
                    if (counts[rank]) {
                        auto status = ncclSend(source, counts[rank], type, peer, comm, stream);
                        if (status != ncclSuccess) result = status;
                    }
                    if (counts[peer]) {
                        auto status = ncclRecv((uint8_t *)data + offset * unit,
                            counts[peer], type, peer, comm, stream);
                        if (status != ncclSuccess) result = status;
                    }
                }
                offset += counts[peer];
            }
            auto status = ncclGroupEnd();
            return result == ncclSuccess ? status : result;
        });
}

bool FastllmNcclReduceScatter(const void* data, void* dest, int count,
                             int dataType, int deviceId) {
    ncclComm_t comm = FindNcclCommNoLog(deviceId);
    ncclDataType_t type = ncclFloat;
    if (data == nullptr || dest == nullptr || count <= 0 || comm == nullptr ||
        !FastllmNcclResolveDataType(dataType, type, "ReduceScatter")) {
        if (g_ncclSubmitRendezvous) g_ncclSubmitRendezvous->Abort("invalid ReduceScatter arguments");
        FastllmCudaSetThreadError();
        return false;
    }
    return FastllmNcclSubmitGatherScatter("ReduceScatter", count, dataType, deviceId,
        [&](cudaStream_t stream) { return ncclReduceScatter(data, dest, count, type, ncclSum, comm, stream); });
}

// Sums all ranks but materializes the result only on root.  This is preferable
// to AllReduce for hybrid single-CUDA + EP execution, whose next operator
// consumes only the layer-owning GPU's output.
void FastllmNcclReduce(void* data, void* dest, int count, int dataType, int root, int deviceId) {
    if (data == nullptr || dest == nullptr || count <= 0) {
        return;
    }

    ncclComm_t comm = FindNcclCommNoLog(deviceId);
    if (comm == nullptr) {
        std::vector<int> devices;
        std::map<int, int> ratios;
        FastllmGetMulticudaDeviceAndRatio(devices, ratios, true);
        if (FastllmUniqueNcclDevices(devices).size() <= 1 || !FastllmInitNccl(devices)) {
            if (data != dest) {
                size_t bytes = (size_t)count * FastllmNcclDataTypeBytes(dataType);
                if (bytes > 0) {
                    FastllmCudaCopyFromDeviceToDevice(dest, data, bytes);
                }
            }
            return;
        }
        comm = FindNcclCommNoLog(deviceId);
    }
    if (comm == nullptr) {
        printf("Error: FastllmNcclReduce failed, comm is null for device %d\n", deviceId);
        FastllmCudaSetThreadError();
        return;
    }

    ncclDataType_t ncclType = ncclFloat;
    if (!FastllmNcclResolveDataType(dataType, ncclType, "Reduce")) {
        return;
    }
    int rootRank = FastllmNcclRootRank(root);
    if (rootRank < 0 || rootRank >= g_ncclWorldSize) {
        printf("Error: invalid root %d for NCCL Reduce on device %d\n", root, deviceId);
        FastllmCudaSetThreadError();
        return;
    }

    cudaStream_t stream = cudaStreamPerThread;
    FastllmCudaGraphRecordCollective();
    ncclResult_t res = ncclReduce(data, dest, count, ncclType, ncclSum, rootRank, comm, stream);
    if (res != ncclSuccess) {
        printf("Error: ncclReduce failed on device %d: %s\n", deviceId, ncclGetErrorString(res));
        FastllmCudaSetThreadError();
        return;
    }
    if (FastllmNcclPostSyncEnabled(stream)) {
        cudaError_t syncState = cudaStreamSynchronize(stream);
        checkCudaErrors("Error: CUDA error when synchronizing NCCL reduce!", syncState);
    }
}

// PP owns two independent NCCL groups. Keep this implementation separate from
// the historical process-global communicator above: FastllmInitNccl(stage1)
// would otherwise destroy stage0's communicator and make the two worker pools
// race on one rank map.
struct FastllmNcclGroup {
    std::vector<int> devices;
    std::map<int, ncclComm_t> comms;
    std::map<int, int> ranks;
};

FastllmNcclGroup *FastllmCreateNcclGroup(const std::vector<int> &devices) {
    std::vector<int> unique;
    for (int device : devices) {
        if (std::find(unique.begin(), unique.end(), device) == unique.end()) {
            unique.push_back(device);
        }
    }
    if (unique.size() <= 1) return nullptr;
    auto *group = new FastllmNcclGroup();
    group->devices = unique;
    std::vector<ncclComm_t> comms(unique.size(), nullptr);
    for (int device : unique) {
        if (cudaSetDevice(device) != cudaSuccess) {
            cudaGetLastError();
            delete group;
            return nullptr;
        }
        for (int peer : unique) {
            if (peer == device) continue;
            int canAccess = 0;
            if (cudaDeviceCanAccessPeer(&canAccess, device, peer) != cudaSuccess || !canAccess) {
                cudaGetLastError();
                delete group;
                return nullptr;
            }
            cudaError_t peerState = cudaDeviceEnablePeerAccess(peer, 0);
            if (peerState == cudaErrorPeerAccessAlreadyEnabled) {
                cudaGetLastError();
            } else if (peerState != cudaSuccess) {
                cudaGetLastError();
                delete group;
                return nullptr;
            }
        }
    }
    const ncclResult_t init = ncclCommInitAll(comms.data(), (int)unique.size(), unique.data());
    if (init != ncclSuccess) {
        for (ncclComm_t comm : comms) if (comm) ncclCommDestroy(comm);
        delete group;
        return nullptr;
    }
    for (size_t i = 0; i < unique.size(); ++i) {
        group->comms[unique[i]] = comms[i];
        group->ranks[unique[i]] = (int)i;
    }
    return group;
}

void FastllmDestroyNcclGroup(FastllmNcclGroup *group) {
    if (group == nullptr) return;
    for (const auto &item : group->comms) {
        cudaSetDevice(item.first);
        ncclCommDestroy(item.second);
    }
    delete group;
}

static ncclComm_t FastllmNcclGroupComm(
        FastllmNcclGroup *group, int deviceId, int &rank) {
    if (group == nullptr) return nullptr;
    const auto comm = group->comms.find(deviceId);
    const auto rankIt = group->ranks.find(deviceId);
    if (comm == group->comms.end() || rankIt == group->ranks.end()) return nullptr;
    rank = rankIt->second;
    return comm->second;
}

bool FastllmNcclGroupAllReduce(FastllmNcclGroup *group, void *data, void *dest,
                               int count, int dataType, int deviceId) {
    int rank = -1;
    ncclComm_t comm = FastllmNcclGroupComm(group, deviceId, rank);
    ncclDataType_t type = ncclFloat;
    if (comm == nullptr || data == nullptr || dest == nullptr || count <= 0 ||
        !FastllmNcclResolveDataType(dataType, type, "PP AllReduce")) return false;
    const ncclResult_t begin = ncclGroupStart();
    if (begin != ncclSuccess) return false;
    const ncclResult_t result = ncclAllReduce(
        data, dest, count, type, ncclSum, comm, cudaStreamPerThread);
    const ncclResult_t end = ncclGroupEnd();
    return result == ncclSuccess && end == ncclSuccess;
}

bool FastllmNcclGroupBroadcast(FastllmNcclGroup *group, void *data, void *recv,
                               int count, int dataType, int root, int deviceId) {
    int rank = -1, rootRank = -1;
    ncclComm_t comm = FastllmNcclGroupComm(group, deviceId, rank);
    if (group != nullptr) {
        auto rootIt = group->ranks.find(root);
        if (rootIt != group->ranks.end()) rootRank = rootIt->second;
    }
    ncclDataType_t type = ncclFloat;
    if (comm == nullptr || data == nullptr || recv == nullptr || count <= 0 ||
        rootRank < 0 || !FastllmNcclResolveDataType(dataType, type, "PP Broadcast")) return false;
    const ncclResult_t begin = ncclGroupStart();
    if (begin != ncclSuccess) return false;
    const ncclResult_t result = ncclBroadcast(
        data, recv, count, type, rootRank, comm, cudaStreamPerThread);
    const ncclResult_t end = ncclGroupEnd();
    return result == ncclSuccess && end == ncclSuccess;
}

bool FastllmNcclGroupAllGather(FastllmNcclGroup *group, const void *data, void *dest,
                               int count, int dataType, int deviceId) {
    int rank = -1;
    ncclComm_t comm = FastllmNcclGroupComm(group, deviceId, rank);
    ncclDataType_t type = ncclFloat;
    if (comm == nullptr || data == nullptr || dest == nullptr || count <= 0 ||
        !FastllmNcclResolveDataType(dataType, type, "PP AllGather")) return false;
    const ncclResult_t begin = ncclGroupStart();
    if (begin != ncclSuccess) return false;
    const ncclResult_t result = ncclAllGather(
        data, dest, count, type, comm, cudaStreamPerThread);
    const ncclResult_t end = ncclGroupEnd();
    return result == ncclSuccess && end == ncclSuccess;
}

// Scalar messages use peer reads when eligible; larger or unsupported messages
// retain NCCL unsigned MAX semantics.
bool FastllmNcclAllReduceMaxUint64(void *data, int count, int deviceId) {
    if (count == 1 && FastllmCudaCustomScalarMaxUint64(data, deviceId)) return true;
    ncclComm_t comm = FindNcclCommNoLog(deviceId);
    if (!comm || !data || count <= 0) return false;
    FastllmCudaGraphRecordCollective();
    ncclResult_t result = ncclAllReduce(data, data, count, ncclUint64, ncclMax,
                                      comm, cudaStreamPerThread);
    if (result != ncclSuccess) { FastllmCudaSetThreadError(); return false; }
    if (FastllmNcclPostSyncEnabled(cudaStreamPerThread) &&
        cudaStreamSynchronize(cudaStreamPerThread) != cudaSuccess) {
        FastllmCudaSetThreadError(); return false;
    }
    return true;
}
