#pragma once
#include "magi.h"
#include <sstream>
#include <type_traits>

namespace fastllm::magi2::cli {
constexpr const char *engineHelp =
    "--device 0 --expert-gpus 1 --cpu-heads 0..16|auto --cpu-threads N --stream-weights --ssd-cache GiB|auto "
    "--video-keep 1..100 --sage-attention";

template <class T> T number(const string &s) {
    std::istringstream in(s);
    T value{};
    require(!(std::is_unsigned_v<T> && s.find('-') != string::npos) && bool(in >> value) && in.eof(),
            "invalid number " + s);
    return value;
}

// Both programs accept the same model and placement options. The caller
// handles only its own options. Return false when help was requested.
template <class F> bool parse(int argc, char **argv, Options &o, F extra) {
    for (int i = 1; i < argc; i++) {
        string k = argv[i];
        if (k == "--help" || k == "-h")
            return false;
        if (k == "--stream-weights") {
            o.streamWeights = true;
            continue;
        }
        if (k == "--sage-attention") {
            o.sageAttention = true;
            continue;
        }
        require(++i < argc, "missing value for " + k);
        string v = argv[i];
        if (k == "--model")
            o.path = v;
        else if (k == "--device")
            o.device = number<int>(v);
        else if (k == "--expert-gpus")
            o.expertGpus = number<int>(v);
        else if (k == "--video-keep")
            o.videoKeep = number<int>(v);
        else if (k == "--cpu-heads") {
            o.autoHeads = v == "auto";
            o.cpuHeads = o.autoHeads ? 0 : number<int>(v);
        } else if (k == "--cpu-threads")
            o.cpuThreads = number<int>(v);
        else if (k == "--ssd-cache") {
            o.ssdCacheGiB = v == "auto" ? -1 : number<int>(v);
            require(v == "auto" || o.ssdCacheGiB >= 0, "--ssd-cache expects auto or nonnegative GiB");
        } else
            extra(k, v);
    }
    o.validateAttention();
    return true;
}
} // namespace fastllm::magi2::cli
