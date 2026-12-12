#include "cuda_gguf_data_test.cuh"
#include "devices/cuda/qwen4-fusion-backend.h"

int main() {
    int count = 0;
    auto status = cudaGetDeviceCount(&count);
    if (status == cudaErrorNoDevice || status == cudaErrorInsufficientDriver) return 77;
    try {
        Cuda(status);
        if (!count) return 77;
        cudaDeviceProp device;
        Cuda(cudaGetDeviceProperties(&device, 0));
        if (device.major != 7 || device.minor != 0) return 77;
        Cuda(cudaSetDevice(0));

        constexpr int rows = 8, columns = 2048, width = 16;
        std::vector<float> inputValues(rows * columns, 0.f);
        for (int r = 0; r < rows; ++r) inputValues[r * columns] = 1.f;
        Data input(FLOAT16, {rows, columns}, inputValues);
        input.ToDevice(CUDA, std::vector<int>{0});
        Data q, k, v;
        Data *outputs[] = {&q, &k, &v};

        // Each generation destroys the previous weights. The CUDA pool can
        // give later weights the same addresses despite different contents.
        for (int generation = 1; generation <= 3; ++generation) {
            Data wq(FLOAT16, {width, columns}), wk(FLOAT16, {width, columns}), wv(FLOAT16, {width, columns});
            Data *weights[] = {&wq, &wk, &wv};
            for (int i = 0; i < 3; ++i) {
                weights[i]->isModelWeight = true;
                Allocate(*weights[i]);
                Upload(*weights[i], std::vector<half>(width * columns, __float2half(generation + i)));
            }
            Check(qwen4::TryProjectQsa(input, weights, outputs, true), "QSA projection dispatch");
            Cuda(cudaDeviceSynchronize());
            for (int i = 0; i < 3; ++i) {
                for (half value : Download(*outputs[i], rows * width)) {
                    Check(__half2float(value) == generation + i, "projection reused stale packed weights");
                }
            }
        }
        return 0;
    } catch (const std::exception &error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
