#ifdef USE_CUDA
#include "devices/cuda/fastllm-cuda-nvfp4-fused.h"
#include "devices/cuda/fastllm-cuda-native-prefill.h"
#include "devices/cpu/cpudevice.h"
#include "devices/cuda/cudadevice.h"
#include "fastllm-cuda.cuh"
namespace fastllm {
bool CudaNvfp4LinearSwigluBlock(Data &input, Data &weight, const Data &bias, Data &middle, Data &output) {
    // The fused gate writes the whole reshaped destination. Its storage must
    // exist before the layout and alias checks, including on the first layer.
    if (weight.cudaNativeNvfp4Layout && bias.dims.empty() && output.dataDevice == DataDevice::CUDA &&
        output.dataType == FLOAT16 && !output.multiDeviceData && !output.dims.empty()) {
        output.Allocate(false);
    }
    if (FastllmCudaNativeNvfp4FusedCanRun(input, weight, bias, output, true) &&
        FastllmCudaNativeNvfp4Fused(input, weight, output, true)) return true;
    if (FastllmCudaNvfp4FusedCanRun(input, weight, bias, output, true)) {
        FastllmCudaNvfp4Fused(input, weight, output, true);
        return true;
    }
    DoCudaLinearReshape(input, weight, middle);
    DoCudaLinear(input, weight, bias, middle);
    DoCudaSwigluReshape(middle, output);
    DoCudaSwiglu(middle, output);
    return false;
}
bool CudaNvfp4LinearAddBlock(Data &input, Data &weight, const Data &bias, Data &middle, Data &output) {
    if (FastllmCudaNativeNvfp4FusedCanRun(input, weight, bias, output, false) &&
        FastllmCudaNativeNvfp4Fused(input, weight, output, false)) return true;
    if (FastllmCudaNvfp4FusedCanRun(input, weight, bias, output, false)) {
        FastllmCudaNvfp4Fused(input, weight, output, false);
        return true;
    }
    DoCudaLinearReshape(input, weight, middle);
    DoCudaLinear(input, weight, bias, middle);
    FastllmCudaAddTo(output, middle, 1.f);
    return false;
}
} // namespace fastllm
#endif
