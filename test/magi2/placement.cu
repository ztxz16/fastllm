// Optional real-checkpoint parity checks. No model is required for CTest.
#include "device.cuh"
#include <iostream>
#include <cstdlib>
using namespace fastllm::magi2;

namespace {
__global__ void fill(B *dst, int n) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n)
        dst[i] = B(float(int((i * 461274257u >> 16) % 2001) - 1000) / 1000.f);
}
__global__ void mismatch(const B *a, const B *b, const float *x, const float *y, int n, int *out) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n && float(a[i]) != float(b[i]))
        atomicAdd(out, 1);
    if (i < n / 128 && x[i] != y[i])
        atomicAdd(out + 1, 1);
}
vector<float> run(Checkpoint &ck, const Options &o, const B *x, int n) {
    ExpertPipeline p(ck, o, n);
    Buf<B> out(n * 8192);
    p.run(2, x, out.p);
    return download(out);
}
void longAttention(Checkpoint &ck, const Options &o, int n) {
    ExpertPipeline p(ck, o, n);
    Buf<B> x(size_t(n) * 10240), y(size_t(n) * 8192), ref(y.n);
    Buf<float> lse(n * 64), base(n * 64);
    fill<<<grid(x.n), 256>>>(x.p, x.n);
    Buf<int> count(2);
    for (auto plan : {VideoBlocks{}, VideoBlocks{n / 128 - 1, 24, 40, 960, 0}}) {
        attention(x.p, x.p + 8192, x.p + 9216, ref.p, base.p, n, 64, 8, 10240, plan);
        p.attend(x.p, y.p, lse.p, plan);
        count.clear();
        mismatch<<<grid(y.n), 256>>>(y.p, ref.p, lse.p, base.p, y.n, count.p);
        auto diff = count.host();
        require(diff[0] == 0 && diff[1] == 0, "GQA values or log-sum-exp differ");
        std::cout << (plan.active() ? "sparse" : "full") << " GQA and LSE match for " << n << " rows\n";
    }
}
} // namespace
int main(int argc, char **argv) try {
    require(argc == 4 || (argc == 5 && string(argv[4]) == "--stream-weights"),
            "usage: check-placement MODEL EXPERT_GPUS CPU_HEADS [--stream-weights]");
    Options test;
    test.steps = 1;
    test.streamWeights = argc == 5;
    test.expertGpus = std::stoi(argv[2]);
    test.cpuHeads = std::stoi(argv[3]);
    test.cpuThreads = 16;
    DeviceSession session(0);
    Checkpoint ck;
    ck.index(fs::path(argv[1]) / "base");
    validateNV(ck);
    constexpr int rows = 257;
    Buf<B> x(rows * 8192);
    fill<<<grid(x.n), 256>>>(x.p, x.n);
    Options baseline;
    baseline.steps = 1;
    auto ref = run(ck, baseline, x.p, rows);
    auto out = run(ck, test, x.p, rows);
    double norm = 0, err = 0;
    for (size_t i = 0; i < out.size(); i++) {
        float delta = out[i] - ref[i];
        norm += double(ref[i]) * ref[i];
        err += double(delta) * delta;
    }
    auto ratio = std::sqrt(err / norm);
    std::cout << "routed layer relative L2 error " << ratio << std::endl;
    require(norm > 0 && std::isfinite(ratio) && (test.cpuHeads ? ratio < 0.01 : err == 0),
            "expert placement mismatch");
    if (test.expertGpus > 1) {
        longAttention(ck, test, 16385);
        if (test.expertGpus == 4 && !test.cpuHeads && !test.streamWeights) {
            if (testTensorParallel(ck, test))
                std::cout << "TP4 dense and sparse blocks match single-GPU residual streams\n";
            else
                std::cout << "TP4 unavailable, tested expert parallel fallback\n";
        }
        if (!test.streamWeights) {
            // The first attention runs before the MoE split has been calibrated.
            test.cpuHeads = 0;
            test.autoHeads = true;
            longAttention(ck, test, 12289);
        }
    }
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << std::endl;
    return 1;
}
