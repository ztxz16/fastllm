// 独立存储功能验证。真实模型生成另由 fastllm_tp_generate 执行。
#include "weight_offload.h"

#include <cublas_v2.h>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace {
constexpr int Rows = 196608, Columns = 8192, Passes = 4;
constexpr size_t Bytes = size_t(Rows) * Columns * sizeof(uint16_t);
static_assert(Bytes == (3ULL << 30));

void Check(cudaError_t rc) {
    if (rc != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(rc));
}

void Check(cublasStatus_t rc) {
    if (rc != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("cuBLAS status " + std::to_string(int(rc)));
}

using Device = std::unique_ptr<void, decltype(&cudaFree)>;
using Pinned = std::unique_ptr<void, decltype(&cudaFreeHost)>;

Device Allocate(size_t bytes) {
    void *p = nullptr;
    Check(cudaMalloc(&p, bytes));
    return Device(p, cudaFree);
}

/**
 * 用正式权重存储验证八层中第 3、7 层的连续大张量。两轮内不在层间做主机同步。
 * 输入 FP16 行主序 W[196608,8192] 和全 1 向量 x[8192]，输出 FP32 y=αW*x，两轮 α 分别为 1 和 0.5。
 * 调度每次矩阵计算和异步读回后，再允许复制流覆盖槽。全部提交后才逐字节比对。
 * @param config 正式入口解析出的分组预取配置，层组大小 4，每组末层卸载。
 * @return 无。存储、计算、同步或读回失败抛出异常，外层返回非零退出码。
 */
void Run(const std::string &config) {
    Check(cudaSetDevice(0));
    cudaStream_t stream;
    Check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    std::unique_ptr<std::remove_pointer_t<cudaStream_t>, decltype(&cudaStreamDestroy)>
        streamOwner(stream, cudaStreamDestroy);
    cublasHandle_t blas;
    Check(cublasCreate(&blas));
    std::unique_ptr<std::remove_pointer_t<cublasHandle_t>, decltype(&cublasDestroy)>
        blasOwner(blas, cublasDestroy);
    Check(cublasSetStream(blas, stream));

    std::vector<std::string> names;
    std::vector<fastllm::OffloadParameter> params;
    for (int layer = 0; layer < 8; ++layer) {
        names.push_back("model.layers." + std::to_string(layer) + ".mlp.gateup_proj.weight");
        params.push_back({names.back(), Bytes, "f16/196608/8192"});
    }
    std::vector<uint16_t> input(Columns, 0x3c00);
    auto x = Allocate(input.size() * sizeof(uint16_t));
    auto y = Allocate(size_t(Rows) * Passes * sizeof(float));
    Check(cudaMemcpy(x.get(), input.data(), input.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));

    std::vector<Pinned> snapshots;
    snapshots.reserve(Passes);
    fastllm::WeightOffload store(config, params, names, 0, stream);
    for (int layer = 0; layer < 8; ++layer) {
        auto *base = static_cast<uint16_t *>(store.Host(names[layer]));
        bool selected = layer == 3 || layer == 7;
        if (selected != (base != nullptr))
            throw std::runtime_error("unexpected CPU placement");
        if (!selected)
            continue;
        // 两层分别取 ±1 和 ±2，逐行交替符号，可识别沿用旧内容和行错位。
        for (int r = 0; r < Rows; ++r) {
            uint16_t bits = (layer == 3 ? 0x3c00 : 0x4000) | ((r & 1) ? 0x8000 : 0);
            std::fill_n(base + size_t(r) * Columns, Columns, bits);
        }
    }
    for (int i = 0; i < Passes; ++i) {
        void *p = nullptr;
        Check(cudaHostAlloc(&p, Bytes, cudaHostAllocDefault));
        snapshots.emplace_back(p, cudaFreeHost);
    }

    const float beta = 0;
    store.Start();
    for (int i = 0; i < Passes; ++i) {
        const int layer = (i & 1) ? 7 : 3;
        const float alpha = i < 2 ? 1.0f : 0.5f;
        store.Begin(layer);
        auto *w = store.Acquire(names[layer]);
        if (!w)
            throw std::runtime_error("missing GPU view");
        Check(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, Rows, 1, Columns,
                           &alpha, w, CUDA_R_16F, Columns, x.get(), CUDA_R_16F, Columns, &beta,
                           static_cast<float *>(y.get()) + size_t(i) * Rows, CUDA_R_32F, Rows,
                           CUBLAS_COMPUTE_32F_PEDANTIC, CUBLAS_GEMM_DEFAULT));
        Check(cudaMemcpyAsync(snapshots[i].get(), w, Bytes, cudaMemcpyDeviceToHost, stream));
        store.Finish(layer);
    }
    Check(cudaStreamSynchronize(stream));

    std::vector<float> output(size_t(Rows) * Passes);
    Check(cudaMemcpy(output.data(), y.get(), output.size() * sizeof(float), cudaMemcpyDeviceToHost));
    std::ofstream file("output.f32", std::ios::binary);
    file.write(reinterpret_cast<const char *>(output.data()), output.size() * sizeof(float));
    file.close();
    if (!file)
        throw std::runtime_error("cannot save output");
    for (int i = 0; i < Passes; ++i) {
        if (std::memcmp(snapshots[i].get(), store.Host(names[(i & 1) ? 7 : 3]), Bytes))
            throw std::runtime_error("slot content mismatch at use " + std::to_string(i));
    }
    std::cout << "{\"verified_bytes\":" << Passes * Bytes << ",\"pool_bytes\":" << store.PoolBytes() << "}\n";
}
} // namespace

int main() {
    try {
        const char *config = std::getenv("FASTLLM_WORKER_WEIGHT_OFFLOAD");
        if (!config)
            throw std::runtime_error("missing offload configuration");
        Run(config);
        return 0;
    } catch (const std::exception &error) {
        std::cerr << "slot check: " << error.what() << '\n';
        return 1;
    }
}
