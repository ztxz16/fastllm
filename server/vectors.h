#pragma once
#include "shared.h"
namespace serving {
class VectorEncoder {
    struct Impl;
    std::unique_ptr<Impl> impl;

  public:
    explicit VectorEncoder(const std::string &path);
    ~VectorEncoder();
    std::vector<int> encode(const std::string &a, const std::string *b, int maxLength) const;
};
} // namespace serving
