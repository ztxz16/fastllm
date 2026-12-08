#pragma once

// A JIT-compiled image can run on a newer device while retaining an older virtual SM.
template<auto Kernel, int MinimumSm>
static bool Qwen4HasKernelImage() {
#ifdef USE_ROCM
    return false;
#else
    static thread_local int lastDevice = -1;
    static thread_local bool supported = false;
    int device = -1;
    if (cudaGetDevice(&device) != cudaSuccess) return false;
    if (device != lastDevice) {
        cudaFuncAttributes attr{};
        const auto status = cudaFuncGetAttributes(&attr, Kernel);
        supported = status == cudaSuccess && attr.ptxVersion >= MinimumSm;
        if (status != cudaSuccess) cudaGetLastError();
        lastDevice = device;
    }
    return supported;
#endif
}
