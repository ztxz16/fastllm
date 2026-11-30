#pragma once
#include "shared.h"
namespace serving {
class ModelInput {
    struct Impl;
    std::unique_ptr<Impl> impl;

  public:
    ModelInput(const std::string &path, size_t cacheBytes);
    ~ModelInput();
    std::string render(Json variables) const;
    std::vector<int> encode(const std::string &, const std::string &session = {}) const;
    std::string decode(int id) const;
};
} // namespace serving
