#pragma once
#include <filesystem>
#include <memory>
#include <string>
#include <vector>
#include <map>
#include <functional>
#include <stdexcept>
#include <cstdio>
#include <cstdint>
namespace fastllm::magi2 {
namespace fs = std::filesystem;
using std::string;
using std::vector;
inline void require(bool ok, const string &s) {
    if (!ok)
        throw std::runtime_error(s);
}
struct Tensor {
    std::shared_ptr<void> file;
    const char *data = nullptr;
    vector<int> shape;
    string type;
    size_t bytes = 0;
    std::shared_ptr<void> resident;
    fs::path path;
    void releasePages() const;
    void check(string dtype, size_t num) const;
};
struct Checkpoint {
    std::map<string, Tensor> table;
    void load(const fs::path &path);
    void index(const fs::path &folder);
    const Tensor &at(const string &name) const;
    bool has(const string &name) const { return table.count(name) > 0; }
};
struct Options {
    string path, prompt, image, output = "clip.mp4";
    int width = 896, height = 512, steps = 16, device = 0;
    int expertGpus = 1, cpuHeads = 0, cpuThreads = 0;
    int videoKeep = 100; // Percentage of full video KV blocks, before local safeguards.
    bool sageAttention = false;
    bool streamWeights = false, autoHeads = false;
    int ssdCacheGiB = -1; // automatic, otherwise cap the host tier of the disk reader
    double seconds = 5, fps = 12.5;
    uint64_t seed = 42;
    std::function<void(const string &, int)> progress;
    void validateAttention() const {
        require(videoKeep >= 1 && videoKeep <= 100, "--video-keep expects 1..100 percent");
        require(!sageAttention || videoKeep < 100, "--sage-attention requires --video-keep 1..99");
    }
};
struct Layout {
    int width, height, frames, audio, text, tail;
    double fps;
    Layout(const Options &, int tokens);
    int video() const { return frames * height * width; }
    int total() const { return video() + audio + text; }
    int outputFrames() const { return 1 + 4 * (frames - 1) + tail; }
    vector<float> angles() const;
};
struct Latents {
    vector<float> video, audio;
};
// A request owns a device session on each GPU thread. Destroy it after
// the last device allocation on that thread, including on cancellation.
struct DeviceSession {
    explicit DeviceSession(int device);
    DeviceSession(const DeviceSession &) = delete;
    DeviceSession &operator=(const DeviceSession &) = delete;
    ~DeviceSession();

  private:
    int id;
};
void validatePlacement(const Options &);
void generate(const Options &);
Checkpoint loadVae(const fs::path &, bool);
vector<unsigned char> readImage(const Options &);
vector<float> encodeImage(const fs::path &, const Layout &, const vector<unsigned char> &);
vector<float> encode(const fs::path &, const string &);
Latents denoise(const fs::path &, const Layout &, const vector<float> &, const Options &);
vector<unsigned char> decodeVideo(const fs::path &, const Layout &, const vector<float> &);
vector<float> decodeAudio(const fs::path &, const Layout &, const vector<float> &);
void writeVideo(const Options &, const Layout &, const vector<unsigned char> &, const vector<float> &);
#ifdef MAGI_SELF_TESTS
void selftest();
void testAttention();
bool testTensorParallel(Checkpoint &, Options);
#endif
} // namespace fastllm::magi2
