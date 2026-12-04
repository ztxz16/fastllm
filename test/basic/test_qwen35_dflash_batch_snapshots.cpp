#include "devices/cuda/fastllm-cuda.cuh"
#include "devices/cuda/fastllm-dflash-graph.h"
#include "utils/utils.h"

#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>

using namespace fastllm;

namespace {
void Require(bool ok, const char *message) {
    if (!ok) throw std::runtime_error(message);
}

void Fill(Data &result, DataType type, const std::vector<int> &shape,
          const std::vector<float> &values, int device) {
    result.dataType = type;
    result.Resize(shape);
    result.Allocate();
    Require(result.Count(0) == values.size(), "tensor size mismatch");
    for (size_t i = 0; i < values.size(); ++i) {
        if (type == FLOAT32) reinterpret_cast<float *>(result.cpuData)[i] = values[i];
        else reinterpret_cast<uint16_t *>(result.cpuData)[i] = type == BFLOAT16 ?
            Float32ToBFloat16RNEBits(values[i]) : float_to_half(values[i]);
    }
    result.ToDevice(DataDevice::CUDA, std::vector<int>{device});
}

Data Tensor(DataType type, const std::vector<int> &shape,
            const std::vector<float> &values, int device) {
    Data result;
    Fill(result, type, shape, values, device);
    return result;
}

std::vector<float> Read(const Data &data) {
    std::vector<uint16_t> raw(data.Count(0));
    FastllmCudaCopyFromDeviceToHost(raw.data(), data.cudaData, raw.size() * 2);
    std::vector<float> values(raw.size());
    for (size_t i = 0; i < raw.size(); ++i) values[i] = data.dataType == BFLOAT16 ?
        BFloat16BitsToFloat32(raw[i]) : half_to_float(raw[i]);
    return values;
}

void Near(const std::vector<float> &actual, const std::vector<float> &expected) {
    Require(actual.size() == expected.size(), "comparison size mismatch");
    for (size_t i = 0; i < actual.size(); ++i) {
        if (!std::isfinite(actual[i]) || !std::isfinite(expected[i]) ||
            std::abs(actual[i] - expected[i]) > 0.002f + 0.002f * std::abs(expected[i])) {
            std::cerr << "index=" << i << " actual=" << actual[i]
                      << " expected=" << expected[i] << '\n';
            throw std::runtime_error("snapshot/reference mismatch");
        }
    }
}

void Run(int device, int batch, int length, int kHeads = 2,
         int vHeads = 4, int vDim = 128, DataType type = FLOAT16) {
    FastllmCudaSetDevice(device);
    // Two K heads/four V heads exercise grouped heads and rank-local layouts.
    constexpr int kDim = 128;
    const int channels = 2 * kHeads * kDim + vHeads * vDim;
    const int stateSize = vHeads * kDim * vDim;
    const int outSize = vHeads * vDim;
    const int slots = length - 1;
    const float scale = 1.0f / std::sqrt(float(kDim));
    Data norm = Tensor(FLOAT32, {kDim}, std::vector<float>(kDim, 0.9f), device);
    std::vector<float> aValues(vHeads), dtValues(vHeads);
    const float aPattern[] = {-0.7f, -0.5f, -0.4f, -0.6f};
    const float dtPattern[] = {0.1f, -0.2f, 0.3f, -0.1f};
    for (int h = 0; h < vHeads; ++h) {
        aValues[h] = aPattern[h % 4]; dtValues[h] = dtPattern[h % 4];
    }
    Data aLog = Tensor(FLOAT32, {vHeads}, aValues, device);
    Data dtBias = Tensor(FLOAT32, {vHeads}, dtValues, device);
    std::vector<float> conv(batch * length * channels), ba(batch * length * vHeads * 2);
    for (size_t i = 0; i < conv.size(); ++i)
        conv[i] = 0.13f * std::sin(float(i + 11 * length) * 0.019f);
    for (int b = 0; b < batch; ++b) for (int t = 0; t < length; ++t)
        for (int h = 0; h < vHeads; ++h) {
            int offset = (b * length + t) * vHeads * 2;
            ba[offset + h] = -6.0f + 0.013f * b + 0.07f * t - 0.02f * h;
            ba[offset + vHeads + h] = -0.3f + 0.03f * t + 0.02f * h;
        }
    Data convSequence = Tensor(type, {batch, length, channels}, conv, device);
    Data baSequence = Tensor(type, {batch, length, vHeads * 2}, ba, device);
    std::vector<Data> states(batch), snapshots(batch * slots), initialStates(batch);
    std::vector<Data> convKeys(batch), initialKeys(batch), convSnapshots(batch * slots);
    std::vector<Data*> keyPtrs(batch), initialKeyPtrs(batch), initialStatePtrs(batch);
    std::vector<Data*> convSnapshotPtrs(batch * slots);
    // Include an unused Z tail, as in the combined QKVZ projection.
    const int inputWidth = channels + 256;
    std::vector<float> inputValues(batch * length * inputWidth);
    for (size_t i = 0; i < inputValues.size(); ++i)
        inputValues[i] = 0.2f * std::sin(i * 0.031f);
    Data input = Tensor(type, {batch, length, inputWidth}, inputValues, device);
    Data convWeight = Tensor(FLOAT32, {channels, 4}, std::vector<float>(channels * 4, 0.25f), device);
    Data convBias = Tensor(FLOAT32, {channels}, std::vector<float>(channels, 0.02f), device);
    for (int b = 0; b < batch; ++b) {
        Fill(convKeys[b], type, {1, channels, 4},
             std::vector<float>(channels * 4, 0.01f * (b + 1)), device);
        initialKeys[b].CopyFrom(convKeys[b]);
        keyPtrs[b] = &convKeys[b]; initialKeyPtrs[b] = &initialKeys[b];
    }
    for (int i = 0; i < batch * slots; ++i) convSnapshotPtrs[i] = &convSnapshots[i];
    Require(FastllmCudaShiftAppendConv1DPerChannelSiluMultiTokenFloat16BatchPointers(
                keyPtrs, input, convWeight, convBias, convSequence,
                convSnapshotPtrs, slots, 0), "reference convolution rejected");
    conv = Read(convSequence);
    if (type == BFLOAT16) {
        std::vector<float> expected(conv.size());
        for (int b = 0; b < batch; ++b) for (int row = 0; row < length; ++row)
            for (int c = 0; c < channels; ++c) {
                float sum = 0.02f;
                for (int tap = 0; tap < 4; ++tap) {
                    int r = row + tap - 3;
                    float x = r < 0 ? 0.01f * (b + 1) : inputValues[(b * length + r) * inputWidth + c];
                    sum += 0.25f * RoundFloat32ToBFloat16RNE(x);
                }
                const float y = RoundFloat32ToBFloat16RNE(sum);
                expected[(b * length + row) * channels + c] = RoundFloat32ToBFloat16RNE(y / (1 + std::exp(-y)));
            }
        Near(conv, expected);
    }
    std::vector<std::vector<float>> finalConvKeys(batch);
    for (int b = 0; b < batch; ++b) {
        finalConvKeys[b] = Read(convKeys[b]);
        convKeys[b].CopyFrom(initialKeys[b]);
    }
    Data convWithoutSnapshots;
    Require(FastllmCudaShiftAppendConv1DPerChannelSiluMultiTokenFloat16BatchPointers(
                keyPtrs, input, convWeight, convBias, convWithoutSnapshots,
                {}, 0, 0), "no-snapshot convolution rejected");
    Require(Read(convWithoutSnapshots) == conv, "no-snapshot convolution output not exact");
    for (int b = 0; b < batch; ++b)
        Require(Read(convKeys[b]) == finalConvKeys[b], "no-snapshot convolution cache not exact");
    std::vector<Data *> statePtrs(batch), snapshotPtrs(batch * slots);
    std::vector<std::vector<std::vector<float>>> expectedStates(batch), expectedOutputs(batch);
    auto step = [&](int b, int t, Data &state) {
        const int row = b * length + t;
        if (type == BFLOAT16) {
            // Independent scalar reference. Persist only the rounded state after each token.
            const float *src = conv.data() + row * channels;
            auto values = Read(state);
            std::vector<float> output(outSize), q(kDim), k(kDim);
            for (int h = 0; h < vHeads; ++h) {
                const int kh = h / (vHeads / kHeads);
                const float *qr = src + kh * kDim, *kr = qr + kHeads * kDim;
                float qq = 0, kk = 0;
                for (int x = 0; x < kDim; ++x) { qq += qr[x]*qr[x]; kk += kr[x]*kr[x]; }
                for (int x = 0; x < kDim; ++x) {
                    q[x] = 0.9f * qr[x] / std::sqrt(qq / kDim + 1e-6f);
                    k[x] = 0.9f * kr[x] / std::sqrt(kk / kDim + 1e-6f);
                }
                const float beta = 1 / (1 + std::exp(-RoundFloat32ToBFloat16RNE(ba[row*2*vHeads+h])));
                const float alpha = RoundFloat32ToBFloat16RNE(ba[row*2*vHeads+vHeads+h]) + dtValues[h];
                const float decay = std::exp(-std::exp(aValues[h]) * std::log1p(std::exp(alpha)));
                for (int v = 0; v < vDim; ++v) {
                    float *sv = values.data() + (h * vDim + v) * kDim;
                    float pred = 0, sum = 0;
                    for (int x = 0; x < kDim; ++x) pred += (sv[x] * decay) * k[x];
                    float delta = (src[2*kHeads*kDim + h*vDim + v] - pred) * beta;
                    for (int x = 0; x < kDim; ++x) {
                        sv[x] = std::fma(sv[x], decay, k[x]*delta);
                        sum += sv[x] * (q[x] * scale);
                    }
                    output[h*vDim + v] = RoundFloat32ToBFloat16RNE(sum);
                }
            }
            std::vector<uint16_t> bits(values.size());
            std::transform(values.begin(), values.end(), bits.begin(), Float32ToBFloat16RNEBits);
            FastllmCudaCopyFromHostToDevice(state.cudaData, bits.data(), bits.size() * sizeof(uint16_t));
            return output;
        }
        Data c = Tensor(type, {1, 1, channels},
                        {conv.begin() + row * channels, conv.begin() + (row + 1) * channels}, device);
        Data a = Tensor(type, {1, 1, vHeads * 2},
                        {ba.begin() + row * vHeads * 2, ba.begin() + (row + 1) * vHeads * 2}, device);
        Data output;
        Require(FastllmRecurrentGatedDeltaRuleFromConvBaTransposedFloat16(
                    c, a, norm, aLog, dtBias, state, output,
                    kHeads, vHeads, kDim, vDim, 1e-6f, scale), "single-token reference rejected");
        return Read(output);
    };
    for (int b = 0; b < batch; ++b) {
        std::vector<float> initial(stateSize);
        for (int i = 0; i < stateSize; ++i)
            initial[i] = 0.025f * std::cos((i + b * 997) * 0.017f);
        Fill(states[b], type, {1, vHeads, kDim, vDim}, initial, device);
        states[b].isLinearAttentionTransposed = true;
        statePtrs[b] = &states[b];
        initialStates[b].CopyFrom(states[b]);
        initialStatePtrs[b] = &initialStates[b];
        Data reference = Tensor(type, {1, vHeads, kDim, vDim}, initial, device);
        reference.isLinearAttentionTransposed = true;
        for (int t = 0; t < length; ++t) {
            expectedOutputs[b].push_back(step(b, t, reference));
            expectedStates[b].push_back(Read(reference));
        }
    }
    for (int i = 0; i < batch * slots; ++i) snapshotPtrs[i] = &snapshots[i];
    Data output;
    Require(FastllmRecurrentGatedDeltaRuleSequenceFromConvBaTransposedFloat16BatchSnapshots(
                convSequence, baSequence, norm, aLog, dtBias, statePtrs, output,
                snapshotPtrs, slots, kHeads, vHeads, kDim, vDim, 1e-6f, scale),
            "batched snapshot kernel rejected");
    auto actual = Read(output);
    for (int b = 0; b < batch; ++b) {
        Near(Read(states[b]), expectedStates[b].back());
        for (int t = 0; t < length; ++t) {
            const int offset = (b * length + t) * outSize;
            Near({actual.begin() + offset, actual.begin() + offset + outSize}, expectedOutputs[b][t]);
            if (t < slots) {
                Require(snapshots[b * slots + t].isLinearAttentionTransposed, "lost snapshot layout");
                Near(Read(snapshots[b * slots + t]), expectedStates[b][t]);
            }
        }
    }
    // Cross-process fingerprints let the same executable compare the prepared
    // path with FASTLLM_CUDA_GDN_SEQUENCE_PREPARE=0, including every output and
    // prefix state. The independent single-token and compact-restore checks
    // below still validate the recurrence and mixed acceptance lengths.
    uint64_t digest = 14695981039346656037ULL;
    auto hashValues = [&](const std::vector<float> &values) {
        for (float value : values) {
            digest ^= float_to_half(value);
            digest *= 1099511628211ULL;
        }
    };
    hashValues(actual);
    for (int b = 0; b < batch; ++b) {
        hashValues(Read(states[b]));
        for (int t = 0; t < slots; ++t) hashValues(Read(snapshots[b * slots + t]));
    }
    std::vector<std::vector<float>> finalSnapshotStates(batch);
    for (int b = 0; b < batch; ++b) {
        finalSnapshotStates[b] = Read(states[b]);
        states[b].CopyFrom(initialStates[b]);
    }
    Data withoutSnapshots;
    Require(FastllmRecurrentGatedDeltaRuleSequenceFromConvBaTransposedFloat16BatchSnapshots(
                convSequence, baSequence, norm, aLog, dtBias, statePtrs, withoutSnapshots,
                {}, 0, kHeads, vHeads, kDim, vDim, 1e-6f, scale),
            "no-snapshot sequence rejected");
    Require(Read(withoutSnapshots) == actual, "no-snapshot output not exact");
    for (int b = 0; b < batch; ++b)
        Require(Read(states[b]) == finalSnapshotStates[b], "no-snapshot final state not exact");
    // Keep source states immutable while writing distinct final-state buffers.
    // Two consecutive sequences exchange storage exactly as eager verification
    // does, and compare against the existing in-place recurrence each time.
    std::vector<Data> liveStates(batch), scratchStates(batch), referenceStates(batch);
    std::vector<Data*> livePtrs(batch), scratchPtrs(batch), referencePtrs(batch);
    for (int b = 0; b < batch; ++b) {
        liveStates[b].CopyFrom(initialStates[b]);
        scratchStates[b].CopyFrom(initialStates[b]);
        referenceStates[b].CopyFrom(initialStates[b]);
        livePtrs[b] = &liveStates[b];
        scratchPtrs[b] = &scratchStates[b];
        referencePtrs[b] = &referenceStates[b];
    }
    for (int round = 0; round < 2; ++round) {
        std::vector<std::vector<float>> original(batch);
        for (int b = 0; b < batch; ++b) original[b] = Read(liveStates[b]);
        Data separateOutput, referenceOutput;
        Require(FastllmRecurrentGatedDeltaRuleSequenceFromConvBaTransposedFloat16BatchSnapshots(
                    convSequence, baSequence, norm, aLog, dtBias, referencePtrs, referenceOutput,
                    {}, 0, kHeads, vHeads, kDim, vDim, 1e-6f, scale), "reference sequence rejected");
        Data table(INT8);
        void **inputs = nullptr, **outputs = nullptr;
        if (round == 1 && batch > 1) {
            // The graph keeps the address of the table while the live and
            // verified allocations change roles on the second verification.
            std::vector<void *> pointers;
            for (auto *value : livePtrs) pointers.push_back(value->cudaData);
            for (auto *value : scratchPtrs) pointers.push_back(value->cudaData);
            table.Resize({int(pointers.size() * sizeof(void *))});
            table.ToDevice(DataDevice::CUDA, std::vector<int>{device});
            table.Allocate(false);
            FastllmCudaCopyFromHostToDevice(table.cudaData, pointers.data(), table.GetBytes());
            inputs = static_cast<void **>(table.cudaData);
            outputs = inputs + batch;
        }
        FastllmGdnSequenceOutputGate gate{input, norm, 16};
        Require(FastllmCudaGdnVerifyBatchWithGate(
                    convSequence, baSequence, norm, aLog, dtBias, livePtrs, separateOutput,
                    {}, 0, kHeads, vHeads, kDim, vDim, 1e-6f, scale, scratchPtrs, inputs, outputs, &gate),
                "separate state sequence rejected");
        if (gate.applied) {
            Require(FastllmCudaRMSNormSiluMulFloat16CombinedGate(referenceOutput, norm, input,
                        gate.offset, vHeads, referenceOutput, 1e-6f), "reference gate rejected");
        }
        Require(Read(separateOutput) == Read(referenceOutput), "separate output not exact");
        for (int b = 0; b < batch; ++b) {
            Require(Read(liveStates[b]) == original[b], "separate sequence modified input state");
            Require(Read(scratchStates[b]) == Read(referenceStates[b]), "separate state not exact");
            std::swap(liveStates[b].cudaData, scratchStates[b].cudaData);
            std::swap(liveStates[b].expansionSize, scratchStates[b].expansionSize);
            std::swap(liveStates[b].expansionBytes, scratchStates[b].expansionBytes);
            std::swap(liveStates[b].expansionDims, scratchStates[b].expansionDims);
            Require(Read(scratchStates[b]) == original[b], "exchange lost rollback state");
        }
        Require(!FastllmRecurrentGatedDeltaRuleSequenceFromConvBaTransposedFloat16BatchSnapshotsWithOutput(
                    convSequence, baSequence, norm, aLog, dtBias, livePtrs, separateOutput,
                    {}, 0, kHeads, vHeads, kDim, vDim, 1e-6f, scale, livePtrs),
                "aliased separate states accepted");
        auto invalid = scratchPtrs;
        invalid.back() = nullptr;
        Require(!FastllmRecurrentGatedDeltaRuleSequenceFromConvBaTransposedFloat16BatchSnapshotsWithOutput(
                    convSequence, baSequence, norm, aLog, dtBias, livePtrs, separateOutput,
                    {}, 0, kHeads, vHeads, kDim, vDim, 1e-6f, scale, invalid),
                "null separate state accepted");
        for (int b = 0; b < batch; ++b)
            Require(Read(liveStates[b]) == Read(referenceStates[b]), "rejected call modified state");
    }
    hashValues(Read(withoutSnapshots));
    for (int b = 0; b < batch; ++b) hashValues(Read(states[b]));
    std::cout << "gdn_digest " << device << ':' << batch << ':' << length
              << ':' << kHeads << ':' << vHeads << ':' << vDim << '=' << digest << '\n';
    std::vector<Data> finalKeys(batch), finalStates(batch);
    for (int b = 0; b < batch; ++b) {
        finalKeys[b].CopyFrom(convKeys[b]); finalStates[b].CopyFrom(states[b]);
    }
    // Bit-exact against the original sequence snapshots, including a complete
    // prefix (must remain untouched) and prefix zero (pure rollback).
    FastllmDFlashRestoreBindings bindings;
    for (int rotation = 0; rotation <= length; ++rotation) {
        std::vector<int> accepted(batch);
        for (int b = 0; b < batch; ++b) {
            convKeys[b].CopyFrom(finalKeys[b]); states[b].CopyFrom(finalStates[b]);
            for (auto *state : {keyPtrs[b], statePtrs[b], initialKeyPtrs[b], initialStatePtrs[b]}) {
                state->isKVCache = true;
                state->cacheUid = b + 1;
            }
            accepted[b] = (b + rotation) % (length + 1);
        }
        FastllmDFlashRestoreGroup group{};
        Require(FastllmCudaQueueDFlashRestore(
                    input, convSequence, baSequence, norm, aLog, dtBias,
                    keyPtrs, statePtrs, initialKeyPtrs, initialStatePtrs, accepted,
                    kHeads, vHeads, kDim, vDim, 1e-6f, &bindings, &group), "compact recovery rejected");
        FastllmCudaFlushDFlashRestore(group);
        FastllmCudaSyncCurrentThreadStream();
        for (int b = 0; b < batch; ++b) {
            int n = accepted[b];
            const Data &expectedKey = n == 0 ? initialKeys[b] :
                (n == length ? finalKeys[b] : convSnapshots[b * slots + n - 1]);
            const Data &expectedState = n == 0 ? initialStates[b] :
                (n == length ? finalStates[b] : snapshots[b * slots + n - 1]);
            Require(Read(convKeys[b]) == Read(expectedKey), "compact convolution not exact");
            Require(Read(states[b]) == Read(expectedState), "compact recurrent state not exact");
            if (n > 0 && n < length) {
                Near(step(b, n, states[b]), expectedOutputs[b][n]);
                Near(Read(states[b]), expectedStates[b][n]);
            }
        }
    }
    Require(bindings.next != 0, "owned state bindings were not validated");
    auto checkBindings = [&](const std::vector<Data *> &sources) {
        return FastllmCudaQueueDFlashRestore(input, convSequence, baSequence, norm, aLog, dtBias,
            keyPtrs, statePtrs, initialKeyPtrs, sources, std::vector<int>(batch, length),
            kHeads, vHeads, kDim, vDim, 1e-6f, &bindings, nullptr);
    };
    Require(checkBindings(initialStatePtrs), "reusing validated bindings failed");
    const auto validated = bindings.next;
    Require(checkBindings(initialStatePtrs) && bindings.next == validated, "unchanged bindings revalidated");
    Require(!checkBindings(statePtrs), "alias accepted with cached bindings");
    ++initialStates[0].cacheUid;
    Require(checkBindings(initialStatePtrs) && bindings.next != validated, "changed request reused old bindings");
    initialStates[0].dataDeviceIds = {device + 1};
    Require(!checkBindings(initialStatePtrs), "stale device metadata accepted with cached bindings");
    initialStates[0].dataDeviceIds = {device};
    // Reject malformed input before changing either cache.
    std::vector<int> badLengths(batch, length + 1);
    Require(!FastllmCudaDFlashRestoreLinearPrefixes(
                input, convSequence, baSequence, norm, aLog, dtBias,
                keyPtrs, statePtrs, initialKeyPtrs, initialStatePtrs, badLengths,
                kHeads, vHeads, kDim, vDim, 1e-6f), "invalid length accepted");
    // Different requests accept different prefixes. Cover every prefix length
    // and continue decoding, detecting lane swaps or restoring the wrong slot.
    for (int rotation = 0; rotation < slots; ++rotation) {
        std::vector<void *> destinations(batch);
        std::vector<const void *> sources(batch);
        std::vector<size_t> bytes(batch, stateSize * sizeof(uint16_t));
        for (int b = 0; b < batch; ++b) {
            const int prefix = 1 + (b + rotation) % slots;
            destinations[b] = states[b].cudaData;
            sources[b] = snapshots[b * slots + prefix - 1].cudaData;
        }
        Require(FastllmCudaBatchCopyFromDeviceToDeviceAsyncCurrentThread(
                    destinations.data(), sources.data(), bytes.data(), batch), "batched restore failed");
        FastllmCudaSyncCurrentThreadStream();
        for (int b = 0; b < batch; ++b) {
            const int prefix = 1 + (b + rotation) % slots;
            Near(Read(states[b]), expectedStates[b][prefix - 1]);
            Near(step(b, prefix, states[b]), expectedOutputs[b][prefix]);
            Near(Read(states[b]), expectedStates[b][prefix]);
            Near(Read(snapshots[b * slots + prefix - 1]), expectedStates[b][prefix - 1]);
        }
    }
}
} // namespace

int main() {
    try {
        const int devices = FastllmCudaGetDeviceCount();
        if (!devices) return 77;
        int cases = 0;
        for (int b : {1, 2, 10}) {
            Run(0, b, 8, 2, 4, 32, BFLOAT16);
            ++cases;
        }
        for (int device = 0; device < devices; ++device) {
            // Include shrinking batches after the largest one.
            for (int batch : {2, 4, 8, 10, 16, 24, 32, 3, 1}) for (int length = 2; length <= 8; ++length) {
                std::cout << "case " << device << ":" << batch << ":" << length << std::endl;
                Run(device, batch, length);
                ++cases;
            }
            std::cout << "device " << device << " PASS\n";
        }
        // Current TP2 heads, all verification lengths, small batches and V-tail
        // fallback. Return to smaller shapes after growth to exercise scratch reuse.
        for (int device = 0; device < devices; ++device) {
            // Single-request GSQ geometry: exercise exact compact recovery
            // for every accepted prefix, including full acceptance and zero.
            for (int length = 2; length <= 8; ++length) {
                Run(device, 1, length, 16, 48, 128);
                ++cases;
            }
            for (int batch : {4, 8, 16, 3}) for (int length = 2; length <= 8; ++length) {
                Run(device, batch, length, 8, 24, 128);
                ++cases;
            }
            // Single-request direct pointers also cover partial V tiles.
            for (int vDim : {96, 192}) for (int batch : {1, 4}) {
                Run(device, batch, 4, 2, 4, vDim);
                ++cases;
            }
        }
        std::cout << "DFlash batch snapshots: PASS (" << cases << " cases)\n";
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
