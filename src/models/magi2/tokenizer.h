#pragma once
#include <string>
#include <vector>
#include <unordered_map>
namespace fastllm::magi2 {
class QwenTokenizer {
  public:
    explicit QwenTokenizer(const std::string &directory);
    std::vector<int> encode(const std::string &text) const;

  private:
    std::unordered_map<std::string, int> vocab_, ranks_;
    std::vector<std::pair<std::string, int>> special_;
    std::string bytes_[256];
    void plain(const std::string &text, std::vector<int> &out) const;
};
} // namespace fastllm::magi2
