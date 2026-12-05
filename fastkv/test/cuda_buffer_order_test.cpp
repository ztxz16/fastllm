#include "fastkv/fastkv.h"
#include <cuda_runtime_api.h>
#include <algorithm>
#include <iostream>
#include <thread>

using fastkv::Buffer;
static void Check(cudaError_t error) {
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
static void Delay(void *) {
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
}

int main() {
    try {
        int count = 0;
        const auto error = cudaGetDeviceCount(&count);
        if (error == cudaErrorNoDevice || error == cudaErrorInsufficientDriver ||
            (error == cudaSuccess && !count)) return 77;
        Check(error);
        constexpr size_t bytes = 4096;
        auto source = Buffer::Allocate(bytes, 0);
        auto target = Buffer::Allocate(bytes, 0);
        cudaStream_t producer;
        Check(cudaStreamCreateWithFlags(&producer, cudaStreamDefault));
        uint8_t *host = nullptr;
        Check(cudaMallocHost(reinterpret_cast<void **>(&host), bytes));

        // A previously submitted kernel on a blocking stream must finish before
        // an ordinary Buffer operation on the same allocation.
        auto delayedWrite = [&](const Buffer &buffer) {
            Check(cudaMemsetAsync(buffer.MutableData(), 0, bytes, producer));
            Check(cudaStreamSynchronize(producer));
            Check(cudaLaunchHostFunc(producer, Delay, nullptr));
            Check(cudaMemsetAsync(buffer.MutableData(), 0x4f, bytes, producer));
        };
        auto expect = [&](uint8_t value, const char *operation) {
            if (!std::all_of(host, host + bytes, [value](uint8_t b) { return b == value; }))
                throw std::runtime_error(operation);
        };

        delayedWrite(source);
        source.Read(host, 0, bytes);
        expect(0x4f, "Read overtook producer");
        delayedWrite(source);
        target.CopyFrom(source, 0, 0, bytes);
        target.Read(host, 0, bytes);
        expect(0x4f, "CopyFrom overtook producer");
        delayedWrite(target);
        std::fill_n(host, bytes, 0x27);
        target.Write(host, 0, bytes);
        Check(cudaStreamSynchronize(producer));
        target.Read(host, 0, bytes);
        expect(0x27, "Write overtook producer");

        Check(cudaFreeHost(host));
        Check(cudaStreamDestroy(producer));
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
