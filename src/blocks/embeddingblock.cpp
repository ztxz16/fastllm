#include "baseblock.h"
#include "fastllm.h"

namespace fastllm {
    void EmbeddingBlock (
        Data *input,
        Data *weight,
        Data *output,
        DataType outputType
    ) {
        // 不开 cuda_embedding 时强制把权重保留在 CPU 上，避免 ToDataType / EmbeddingDirect
        bool keepOnCpu = !GetCudaEmbedding() || GetLowMemMode();
        // Packed embedding kernels materialize only selected rows. Converting
        // the vocabulary would also invalidate an already captured decoder.
        const bool packed = weight->dataType == FRACTIONAL_Q4 ||
                            weight->dataType == NVFP4_BLOCK_16_E4M3_PACKED;
        if (keepOnCpu) {
            if (weight->dataDevice != DataDevice::CPU) {
                weight->ToDevice(DataDevice::CPU);
            }
            if (!packed && weight->dataType != outputType) {
                ToDataTypeForceCPU(*weight, outputType);
            }
        } else {
            if (!packed && weight->dataType != outputType) {
                if (weight->dataDevice != DataDevice::CPU) {
                    weight->ToDevice(DataDevice::CPU);
                }
                ToDataTypeForceCPU(*weight, outputType);
            }
            if (weight->dataDevice == DataDevice::CPU) {
                weight->directMemory = true;
            }
        }
        EmbeddingDirect(*input, *weight, *output);
        if (packed && output->dataType != outputType) {
            ToDataType(*output, outputType);
        }
    }
}
