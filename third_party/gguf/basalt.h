#pragma once

#include "gguf.h"

namespace fastllm {
    struct BasaltModel {
        json11::Json params;
        std::vector<ReadGGUFTask> weights;
        std::map<std::string, float> expertScales;
    };

    bool IsBasaltFile(const std::string &path);
    BasaltModel ReadBasaltModel(const std::string &path, bool readWeights);
}
