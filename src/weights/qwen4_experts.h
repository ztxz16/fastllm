#pragma once

#include <climits>
#include <cstdint>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace fastllm::qwen4 {
// The source stacks are contiguous on the expert axis. Give the regular
// safetensors loader a disjoint range per expert, so it can convert, place
// and release each one without materializing a second full layer.
// TP has its own streaming reader. MTP tensors retain their own precision.
template<class Item>
void SplitBf16Stacks(std::map<std::string, Item> &items, std::set<std::string> &moeLinears,
                     int layers, int experts, int hidden, int intermediate) {
    if (layers <= 0 || experts <= 0 || hidden <= 0 || intermediate <= 0 || intermediate > INT_MAX / 2)
        return;
    const uint64_t elements = uint64_t(hidden) * intermediate;
    if (elements > UINT64_MAX / 4 / experts)
        throw std::invalid_argument("Qwen4 BF16 expert tensor is too large");
    for (int layer = 0; layer < layers; ++layer) {
        const auto prefix = "model.language_model.layers." + std::to_string(layer) + ".mlp.experts.";
        auto gate = items.find(prefix + "gate_up_proj"), down = items.find(prefix + "down_proj");
        if (gate == items.end() || down == items.end() ||
            gate->second.dtype != "BF16" || down->second.dtype != "BF16" ||
            gate->second.source || down->second.source) continue;
        auto split = [&](const Item &src, int rows, int cols, const char *suffix) {
            const uint64_t stride = uint64_t(rows) * cols * 2;
            if (src.intShape != std::vector<int>{experts, rows, cols} || src.bytes != stride * experts ||
                src.data_offsets.size() != 2 || src.data_offsets[0] > src.data_offsets[1] ||
                src.data_offsets[1] - src.data_offsets[0] != src.bytes)
                throw std::invalid_argument("Invalid Qwen4 BF16 expert stack: " + src.tensorName);
            for (int i = 0; i < experts; ++i) {
                const auto name = prefix + std::to_string(i) + suffix;
                auto entry = items.try_emplace(name);
                if (!entry.second)
                    throw std::invalid_argument("Conflicting Qwen4 expert: " + name);
                auto &dst = entry.first->second;
                dst.tensorName = name;
                dst.dtype = src.dtype;
                dst.fileName = src.fileName;
                dst.intShape = {rows, cols};
                dst.shape = {uint64_t(rows), uint64_t(cols)};
                dst.bytes = stride;
                dst.len = stride / 2;
                const uint64_t start = src.data_offsets[0] + i * stride;
                dst.data_offsets = {start, start + stride};
                moeLinears.insert(name);
            }
        };
        split(gate->second, 2 * intermediate, hidden, ".gateup_proj.weight");
        split(down->second, hidden, intermediate, ".down_proj.weight");
        items.erase(gate);
        items.erase(down);
    }
}
} // namespace fastllm::qwen4
