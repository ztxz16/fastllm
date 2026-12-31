#include "fastllm.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace fastllm;

namespace {

std::vector<float> Read(Data &data) {
    Data copy;
    copy.CopyFrom(data);
    ToDataType(copy, DataType::FLOAT32);
    copy.ToDevice(DataDevice::CPU);
    return std::vector<float>((float *) copy.cpuData, (float *) copy.cpuData + copy.Count(0));
}

std::vector<float> MakeInput(const std::vector<int> &dims) {
    int count = 1;
    for (int d : dims) {
        count *= d;
    }
    std::vector<float> data(count);
    for (int i = 0; i < count; i++) {
        data[i] = std::sin((i + 1) * 0.37f) + std::cos((i + 3) * 0.19f) * 0.5f;
    }
    return data;
}

void CheckWithin(const std::vector<float> &actual, const std::vector<float> &expected,
                 float atol, const std::string &label) {
    if (actual.size() != expected.size()) {
        throw std::runtime_error(label + ": output size mismatch");
    }
    for (size_t i = 0; i < actual.size(); i++) {
        if (std::fabs(actual[i] - expected[i]) > atol) {
            throw std::runtime_error(label + ": index " + std::to_string(i) + " value " +
                                     std::to_string(actual[i]) + " expected " + std::to_string(expected[i]));
        }
    }
}

// 对 FLOAT16/BFLOAT16 输入跑 CPU LayerNorm，结果应与 FLOAT32 参考一致（量化误差内）
void RunCase(const std::vector<int> &inputDims, int axis, DataType dtype,
             float atol, const std::string &label, int &checks) {
    int hidden = inputDims[axis < 0 ? inputDims.size() + axis : axis];
    std::vector<float> gammaData(hidden), betaData(hidden);
    for (int i = 0; i < hidden; i++) {
        gammaData[i] = 0.8f + (float) i / hidden;
        betaData[i] = -0.3f + 0.4f * (float) i / hidden;
    }

    Data inputF32(FLOAT32, inputDims, MakeInput(inputDims));
    Data gamma(FLOAT32, {hidden}, gammaData);
    Data beta(FLOAT32, {hidden}, betaData);

    Data reference;
    LayerNorm(inputF32, gamma, beta, axis, reference);
    if (reference.dataType != FLOAT32) {
        throw std::runtime_error(label + ": float32 reference dtype mismatch");
    }
    std::vector<float> expected = Read(reference);

    Data input = inputF32;
    ToDataType(input, dtype);
    Data output;
    LayerNorm(input, gamma, beta, axis, output);
    if (output.dataType != dtype) {
        throw std::runtime_error(label + ": output dtype mismatch");
    }
    CheckWithin(Read(output), expected, atol, label);
    checks++;
}

} // namespace

int main() {
    try {
        int checks = 0;
        // axis=-1 走 inner==1 路径，3D axis=-2 走 inner>1 路径
        RunCase({3, 64}, -1, FLOAT16, 0.01f, "layernorm fp16 inner==1", checks);
        RunCase({3, 64}, -1, BFLOAT16, 0.05f, "layernorm bf16 inner==1", checks);
        RunCase({2, 32, 3}, -2, FLOAT16, 0.01f, "layernorm fp16 inner>1", checks);
        RunCase({2, 32, 3}, -2, BFLOAT16, 0.05f, "layernorm bf16 inner>1", checks);
        std::cout << "PASS " << checks << " LayerNorm dtype checks" << std::endl;
        return 0;
    } catch (const std::exception &e) {
        std::cerr << "FAIL: " << e.what() << std::endl;
        return 1;
    }
}
