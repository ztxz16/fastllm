// Test the Nano adapter, including request-major q storage and truncation,
// without needing a checkpoint. The target and proposal deliberately disagree.
#include "mtp_sampling.cuh"
#include <cmath>
#include <cstdio>

using namespace fastllm::mistral5;

static void verifyLaw() {
    constexpr int batch = 4, width = 2, depth = 3, rows = width + 1;
    constexpr int reps = 2048;
    const Sampling params[batch] = {{1.f, 0, 1.f}, {1.f, 2, .59f}, {.5f, 3, 1.f}, {0.f, 0, 1.f}};
    Storage gpu;
    Sampler sampler;
    sampler.init(gpu, depth, batch);
    std::vector<float> q(batch * Vocab, -1000.f), p(batch * rows * Vocab, -1000.f);
    for (int b = 0; b < batch; ++b) {
        int first = b * 17;
        float t = params[b].temperature > 0 ? params[b].temperature : 1.f;
        auto put = [&](float *row, float a, float b, float c) {
            row[first] = t * std::log(a);
            row[first+1] = t * std::log(b);
            row[first+2] = t * std::log(c);
        };
        put(q.data() + b * Vocab, .60f, .30f, .10f);
        auto target = p.data() + b * rows * Vocab;
        // In lane 1 the nucleus keeps only token zero after top-k filtering.
        if (b == 1) put(target, .50f, .30f, .20f);
        else put(target, .15f, .45f, .40f);
        // The second proposal is always rejected on token 0 or 1.
        target[Vocab + first + 2] = 0.f;
        target[2 * Vocab + first + 3] = 0.f;
    }
    auto *draft = gpu.make<float>(q.size());
    auto *target = gpu.make<float>(p.size());
    check(cudaMemcpy(draft, q.data(), q.size() * sizeof(float), cudaMemcpyHostToDevice));
    check(cudaMemcpy(target, p.data(), p.size() * sizeof(float), cudaMemcpyHostToDevice));
    cudaStream_t s;
    check(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    int hist[batch][3]{}, kept[batch]{}, bonus[batch]{}, corrections[batch]{};
    int *tokens = gpu.make<int>(batch);
    for (int i = 0; i < reps; ++i) {
        for (int step = 0; step < width; ++step) {
            sampler.propose(draft, tokens, nullptr, params, step, depth, batch, s);
            check(cudaMemcpy2DAsync(sampler.ids + step, depth * sizeof(int), tokens, sizeof(int),
                                    sizeof(int), batch, cudaMemcpyDeviceToDevice, s));
        }
        int out[batch * rows], accepted[batch];
        sampler.verify(target, out, accepted, params, batch, width, depth, s);
        for (int b = 0; b < batch; ++b) {
            int first = b * 17, token = out[b * rows] - first;
            require(token >= 0 && token < 3, "cross-lane sample or out-of-support token");
            ++hist[b][token];
            if (accepted[b] == 0) {
                if (b == 0 || b == 2) {
                    require(token != 0, "rejected token sampled from p instead of the residual");
                    corrections[b] += token == 1;
                }
                continue;
            }
            ++kept[b];
            require(out[b * rows + 1] == first + 2, "incorrect second target");
            if (accepted[b] == width) {
                ++bonus[b];
                require(out[b * rows + width] == first + 3, "incorrect bonus");
            }
        }
    }
    check(cudaStreamDestroy(s));
    for (int b = 0; b < batch; ++b) {
        std::printf("lane %d samples %d %d %d accepted %d bonus %d\n",
                    b, hist[b][0], hist[b][1], hist[b][2], kept[b], bonus[b]);
        require(bonus[b] > 0 && bonus[b] < kept[b], "missing rejection or bonus");
        if (b == 1 || b == 3) {
            require(hist[b][b == 1 ? 0 : 1] == reps, "incorrect top-k/top-p or greedy mask");
        } else {
            require(std::abs(kept[b] / double(reps) - .55) < .06, "incorrect acceptance probability");
            require(std::abs(corrections[b] / double(reps - kept[b]) - 1./3) < .08, "incorrect residual");
            for (int k = 0; k < 3; ++k) {
                const double expected[] = {.15, .45, .40};
                require(std::abs(hist[b][k] / double(reps) - expected[k]) < .055, "biased target sample");
            }
        }
    }
}

int main() {
    int count = 0;
    try {
        auto status = cudaGetDeviceCount(&count);
        if (status == cudaErrorNoDevice || status == cudaErrorInsufficientDriver) return 77;
        check(status);
        if (!count) return 77;
        cudaDeviceProp prop{};
        check(cudaGetDeviceProperties(&prop, 0));
        if (prop.major * 10 + prop.minor < 75) return 77;
        verifyLaw();
        std::puts("PASS Nano GPU rejection sampling");
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
