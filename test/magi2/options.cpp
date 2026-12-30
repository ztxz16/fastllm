// Host-side tests need neither CUDA devices nor model files.
#include "arguments.h"
#include "placement.h"
#include "stream_plan.h"
#include "tensor_plan.h"
#include <iostream>
using namespace fastllm::magi2;
namespace {
Options parse(vector<string> args) {
    vector<char *> argv;
    for (auto &arg : args)
        argv.push_back(arg.data());
    Options o;
    cli::parse(int(argv.size()), argv.data(), o,
               [](const string &flag, const string &) { throw std::runtime_error("unknown option " + flag); });
    return o;
}
void reject(vector<string> args) {
    try {
        parse(std::move(args));
    } catch (const std::runtime_error &) {
        return;
    }
    throw std::runtime_error("invalid argument was accepted");
}
} // namespace
int main() try {
    auto o = parse({"test", "--model", "example", "--device", "1", "--expert-gpus", "2", "--cpu-heads", "auto",
                    "--cpu-threads", "8", "--stream-weights"});
    require(o.path == "example" && o.device == 1 && o.expertGpus == 2 && o.autoHeads && o.cpuThreads == 8 &&
                o.streamWeights,
            "common options");
    auto manual = parse({"test", "--cpu-heads", "4"});
    require(!manual.autoHeads && manual.cpuHeads == 4 && !manual.streamWeights, "manual split");
    require(o.videoKeep == 100 && parse({"test", "--video-keep", "20"}).videoKeep == 20, "video KV budget");
    reject({"test", "--video-keep", "0"});
    reject({"test", "--video-keep", "101"});
    reject({"test", "--video-keep", "0.5"});
    require(!o.sageAttention && parse({"test", "--sage-attention", "--video-keep", "20"}).sageAttention &&
                parse({"test", "--video-keep", "20", "--sage-attention"}).sageAttention,
            "Sage is opt-in and independent of argument order");
    reject({"test", "--sage-attention"});
    reject({"test", "--video-keep", "100", "--sage-attention"});
    reject({"test", "--device", "0oops"});
    reject({"test", "--cpu-heads", "1.5"});
    reject({"test", "--expert-gpus"});
    reject({"test", "--unknown", "42"});
    require(parse({"test", "--ssd-cache", "44"}).ssdCacheGiB == 44 &&
                parse({"test", "--ssd-cache", "0"}).ssdCacheGiB == 0 &&
                parse({"test", "--ssd-cache", "auto"}).ssdCacheGiB == -1,
            "SSD cache options");
    reject({"test", "--ssd-cache", "-1"});
    reject({"test", "--ssd-cache", "2.5"});
    using namespace fastllm::magi2::stream;
    require(cacheBudget(64 * GiB, -1, 16) == 48 * GiB && cacheBudget(64 * GiB, 32, 3) == 32 * GiB &&
                cacheBudget(64 * GiB, 0, 3) == 0 && cacheBudget(55 * GiB, 48, 2) == 39 * GiB &&
                cacheBudget(8 * GiB, 8, 3) == 0 && cacheBudget(64 * GiB, 48, 1) == 0,
            "host capacity");
    for (int cached = 0; cached <= 36; ++cached) {
        size_t banks = 0;
        for (int l = 0; l < 36; ++l)
            banks += !resident(l, cached, 36);
        size_t size = perBank(48 * GiB, banks, 6912 * MiB);
        require(banks == size_t(36 - cached) && size * banks <= 48 * GiB && size <= 6912 * MiB,
                "resident banks must not consume RAM budget");
    }
    require(perBank(48 * GiB, 30, 6912 * MiB) == 1638 * MiB && perBank(48 * GiB, 60, 3456 * MiB) == 819 * MiB &&
                perBank(48 * GiB, 0, 3456 * MiB) == 0,
            "request-wide cache budget");
    // Exhaust all predictions and changes of route for a small bank with a
    // cached prefix. No prediction may lose a required byte or read it twice.
    for (int p = 0; p < 32; ++p)
        for (int a = 0; a < 32; ++a)
            for (size_t start = 0; start <= 15; ++start) {
                unsigned char predicted[5], missing[5];
                for (int i = 0; i < 5; ++i) {
                    predicted[i] = (p >> i) & 1;
                    missing[i] = ((a >> i) & 1) && !predicted[i];
                }
                int reads[15]{};
                auto issue = [&](size_t begin, size_t end) {
                    require(begin >= start && end <= 15 && begin < end, "invalid read run");
                    for (size_t i = begin; i < end; ++i)
                        ++reads[i];
                };
                runs(predicted, 3, start, 15, issue);
                runs(missing, 3, start, 15, issue);
                for (size_t i = 0; i < 15; ++i)
                    require(reads[i] == (i >= start && (((a | p) >> (i / 3)) & 1)), "route repair coverage");
            }
    ReadDepth depth;
    for (int i = 0; i < 9; ++i)
        depth.observe(depth.width(8) == 4 ? 1 : 2);
    require(depth.width(8) == 4, "adapt to slower deep queue");
    SparsePolicy policy;
    require(!policy.choose(90, 100, 0, 1) && policy.choose(80, 100, 0, 1) && !policy.choose(80, 100, 1.2, 1) &&
                !policy.choose(80, 100, 0, 1) && policy.choose(80, 100, 0, 1),
            "fallback after expensive repairs");
    unsigned char heat = 0;
    for (int i = 0; i < 10; ++i)
        require(predict(heat, true), "active expert");
    require(predict(heat, false) && !predict(heat, false), "retain hot experts for one miss only");
    HeadCost shortClip{12, 5.6, 8.5, .8}, longer{57, 14.8, 8.6, 2.7}, fewCores{78, 5.6, 8.5, .54};
    require(shortClip.choose(1, 3) == 5 && longer.choose(1, 3) == 3, "sequence-dependent split");
    require(fewCores.choose(1, 3) == 0 && HeadCost{0, 1, 1, 1}.choose(1, 3) == 0, "conservative GPU fallback");
    require(HeadCost{12, 5.6, 16, .8}.choose(1, 3) > shortClip.choose(1, 3), "slow PCIe increases CPU share");
    for (int gpus : {2, 4, 8, 16})
        require((16 - shortClip.choose(gpus, 2)) % gpus == 0, "balanced multi-GPU partition");

    for (int parts : {2, 4, 8}) {
        vector<int> coverage(tp::qkv);
        for (int rank = 0; rank < parts; ++rank) {
            int next = 0;
            tp::qkvPanels(rank, parts, [&](int src, int dst, int count) {
                require(dst == next && src >= 0 && src + count <= tp::qkv && src % 128 == 0 && count % 128 == 0,
                        "QKV partition must preserve complete heads");
                for (int i = src; i < src + count; ++i)
                    ++coverage[i];
                next += count;
            });
            require(next * parts == tp::qkv, "QKV shard width");
        }
        require(std::all_of(coverage.begin(), coverage.end(), [](int n) { return n == 1; }), "QKV coverage");
    }
    for (int video : {16384, 16385, 18000, 226800}) {
        int total = video + 695, end = 0;
        for (int rank = 0; rank < tp::ranks; ++rank) {
            require(tp::boundary(rank, video) == end && end % tp::alignment == 0, "TP mHC chunk boundary");
            int rows = tp::rows(rank, video, total);
            require(rows >= tp::alignment, "empty tensor rank");
            end += rows;
            if (rank < tp::ranks - 1)
                require(end < video, "TP audio/text must stay on final rank");
        }
        require(end == total, "TP row coverage");
        require(tp::workspace(0, video, total) > tp::workspace(1, video, total), "adapter memory reservation");
    }

    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
