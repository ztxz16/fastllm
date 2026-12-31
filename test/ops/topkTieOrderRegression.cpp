#include "fastllm.h"

#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace fastllm;

namespace {

struct TopKEntry {
    int index;
    float value;
};

// 稳定序：分数降序，同分时 index 升序（与 topk==1 路径和 GPU 实现一致）
void CheckStableOrder(const std::vector<float> &logits, int topk) {
    Data input(FLOAT32, {1, (int) logits.size()}, logits);
    Data output;
    TopK(input, output, topk);

    std::vector<TopKEntry> entries;
    float *outputData = (float *) output.cpuData;
    for (int i = 0; i < topk; i++) {
        entries.push_back({(int) outputData[i * 2], outputData[i * 2 + 1]});
    }

    for (int i = 0; i < topk; i++) {
        if (i > 0) {
            if (entries[i].value > entries[i - 1].value + 1e-6f) {
                throw std::runtime_error("topk=" + std::to_string(topk) + ": not sorted descending");
            }
            if (entries[i].value == entries[i - 1].value && entries[i].index < entries[i - 1].index) {
                throw std::runtime_error("topk=" + std::to_string(topk) + ": tie order should prefer smaller index");
            }
        }
    }
}

void CheckTopK(const std::vector<float> &logits, int topk, const std::vector<int> &expectedIndices) {
    Data input(FLOAT32, {1, (int) logits.size()}, logits);
    Data output;
    TopK(input, output, topk);
    float *outputData = (float *) output.cpuData;
    for (size_t i = 0; i < expectedIndices.size(); i++) {
        if ((int) outputData[i * 2] != expectedIndices[i]) {
            throw std::runtime_error("topk=" + std::to_string(topk) + " slot " + std::to_string(i) +
                                     ": expected token " + std::to_string(expectedIndices[i]) + " got " +
                                     std::to_string((int) outputData[i * 2]));
        }
    }
}

} // namespace

int main() {
    try {
        int checks = 0;
        // 全部相同的 logits：topk=1/2/3 的第一名都应是 token 0
        std::vector<float> ties = {1, 1, 1, 1};
        CheckTopK(ties, 1, {0});
        CheckTopK(ties, 2, {0, 1});
        CheckTopK(ties, 3, {0, 1, 2});
        checks++;

        // 部分相同：并列最高分时首选小 index，最后一档同样小 index 优先
        CheckTopK({3, 1, 1, 2}, 3, {0, 3, 1});
        checks++;

        // 混合并列：{1,1,2,1,5,5}，topk=4 -> (5,4),(5,5),(2,2),(1,0)
        CheckTopK({1, 1, 2, 1, 5, 5}, 4, {4, 5, 2, 0});
        checks++;

        // 无并列时保持分数降序
        CheckTopK({0.1f, 0.9f, 0.3f, 0.7f}, 3, {1, 3, 2});
        checks++;

        // 多行 batch 也保持稳定序
        {
            std::vector<float> batch = {1, 1, 1, 1,   1, 1, 1, 1};
            Data input(FLOAT32, {2, 4}, batch);
            Data output;
            TopK(input, output, 2);
            float *outputData = (float *) output.cpuData;
            for (int row = 0; row < 2; row++) {
                if ((int) outputData[row * 4] != 0 || (int) outputData[row * 4 + 2] != 1) {
                    throw std::runtime_error("batch row " + std::to_string(row) + " tie order mismatch");
                }
            }
            checks++;
        }

        // 随机数据 + 多个 topk 值下校验稳定序
        std::vector<float> random(97);
        for (size_t i = 0; i < random.size(); i++) {
            random[i] = std::sin((float) (i * 37)) * 3.0f;
            random[i] = (random[i] > 0.99f) ? 1.0f : random[i]; // 制造少量并列
        }
        for (int topk = 1; topk <= 8; topk++) {
            CheckStableOrder(random, topk);
        }
        checks++;

        std::cout << "PASS " << checks << " TopK tie order checks" << std::endl;
        return 0;
    } catch (const std::exception &e) {
        std::cerr << "FAIL: " << e.what() << std::endl;
        return 1;
    }
}
