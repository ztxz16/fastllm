#pragma once

namespace fastllm {
// Policy for the routed NVFP4 expert prefill. Activation and communication
// dtypes used elsewhere in the model keep their independent settings.
enum class Nvfp4PrefillMode { Disabled, Ordered, Fast, W4A8 };
}
