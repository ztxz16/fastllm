#pragma once

#include "gguf.h"
#include "basalt-i8.h"

namespace fastllm {
    struct BasaltModel {
        json11::Json params;
        std::vector<ReadGGUFTask> weights;
        std::map<std::string, float> expertScales;
        std::map<std::string, BasaltI8Projection> denseI8;
    };

    bool IsBasaltFile(const std::string &path);
    BasaltModel ReadBasaltModel(const std::string &path, bool readWeights);
}
