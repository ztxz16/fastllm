#include "magi.h"
#include <openssl/sha.h>
#include "json11.hpp"
#include <fstream>
#include <cmath>
#include <cstring>
#include <sys/mman.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/stat.h>
#include <set>
namespace fastllm::magi2 {
using json11::Json;
static size_t unit(const string &t) {
    if (t == "BF16" || t == "F16")
        return 2;
    if (t == "F32" || t == "I32")
        return 4;
    if (t == "I64" || t == "F64")
        return 8;
    if (t == "U8" || t == "F8_E4M3" || t == "BOOL")
        return 1;
    throw std::runtime_error("unsupported dtype " + t);
}
// Only discard whole pages from this mapping. Never evict shared file cache.
void Tensor::releasePages() const {
    static const size_t page = sysconf(_SC_PAGESIZE);
    auto start = (uintptr_t(data) + page - 1) / page * page;
    auto end = uintptr_t(data + bytes) / page * page;
    if (end > start)
        madvise(reinterpret_cast<void *>(start), end - start, MADV_DONTNEED);
}
void Tensor::check(string dt, size_t n) const {
    require(type == dt && bytes / unit(type) == n, "unexpected tensor " + type +
                                                       " bytes=" + std::to_string(bytes) + ", expected " + dt +
                                                       " x " + std::to_string(n));
}
static Json parse(const string &s) {
    string err;
    auto j = Json::parse(s, err);
    require(err.empty() && j.is_object(), "invalid JSON " + err);
    return j;
}
static size_t integer(const Json &x, size_t limit) {
    double n = x.number_value();
    require(x.is_number() && n >= 0 && n <= limit && n == std::floor(n), "invalid tensor metadata");
    return size_t(n);
}
static std::pair<std::shared_ptr<void>, size_t> mapFile(const fs::path &path) {
    int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
    require(fd >= 0, "cannot open " + path.string());
    struct stat st{};
    if (fstat(fd, &st) || st.st_size < 10) {
        close(fd);
        throw std::runtime_error("empty tensor file " + path.string());
    }
    size_t n = st.st_size;
    auto p = static_cast<const char *>(mmap(nullptr, n, PROT_READ, MAP_PRIVATE, fd, 0));
    close(fd);
    require(p != MAP_FAILED, "mmap failed " + path.string());
    std::shared_ptr<void> owner((void *)p, [n](void *a) { munmap(a, n); });
    return {owner, n};
}
// The two official files are uncompressed zip archives. Use only float
// payload ranges for their exact SHA-256. No pickle execution at runtime.
Checkpoint loadVae(const fs::path &root, bool image) {
    auto path = root / (image ? "vae/Wan2.2_VAE.pth" : "ear_vae/pretrained_weight/ear_vae_44k.pyt");
    auto [owner, n] = mapFile(path);
    auto p = static_cast<const char *>(owner.get());
    require(n == (image ? 2818839170ULL : 591453838ULL), "incompatible VAE size");
    const string digest = image ? "20eb789667fa5e60e7516bf509512f6cb61f01b0aa0695eadaea930c13892b36"
                                : "0362dc7e96566869747dbe079b0a6d71c090b0a3a5d5077779e7be17c096d9d5";
    unsigned char sha[32];
    SHA256(reinterpret_cast<const unsigned char *>(p), n, sha);
    string hex;
    for (unsigned char b : sha)
        for (int shift : {4, 0})
            hex += "0123456789abcdef"[(b >> shift) & 15];
    require(hex == digest, "unexpected VAE SHA-256 for " + path.string());
    struct Entry {
        const char *name;
        size_t offset;
        vector<int> dims;
    };
    static const vector<Entry> ear =
                                   {
#include "ear_plan.inc"
                                   },
                               wan = {
#include "wan_plan.inc"
                               };
    Checkpoint ck;
    for (const auto &e : (image ? wan : ear)) {
        size_t len = 4;
        for (int d : e.dims)
            len *= d;
        require(e.offset + len <= n, "invalid VAE offset");
        ck.table.emplace(e.name, Tensor{owner, p + e.offset, e.dims, "F32", len, {}, path});
    }
    if (!image)
        ck.load(root / "base/audio_latent_stats.safetensors");
    return ck;
}
void Checkpoint::load(const fs::path &path) {
    auto [owner, n] = mapFile(path);
    auto p = static_cast<const char *>(owner.get());
    uint64_t h;
    memcpy(&h, p, 8);
    require(h > 0 && h <= n - 8 && h <= 100000000, "bad header " + path.string());
    auto j = parse(string(p + 8, h));
    size_t left = n - h - 8;
    for (auto &[name, obj] : j.object_items()) {
        if (name == "__metadata__")
            continue;
        const auto &o = obj["data_offsets"];
        require(o.array_items().size() == 2 && obj["shape"].is_array(), "invalid metadata " + name);
        size_t a = integer(o[0], left), b = integer(o[1], left);
        Tensor t;
        t.file = owner;
        t.path = path;
        t.data = p + 8 + h + a;
        t.type = obj["dtype"].string_value();
        size_t bytes = unit(t.type);
        for (auto &dim : obj["shape"].array_items()) {
            size_t d = integer(dim, 2147483647);
            require(d > 0 && d <= left / bytes, "bad dimension " + name);
            t.shape.push_back(d);
            bytes *= d;
        }
        require(b >= a && bytes == b - a, "payload size mismatch " + name);
        t.bytes = bytes;
        require(table.emplace(name, std::move(t)).second, "duplicate tensor " + name);
    }
}
void Checkpoint::index(const fs::path &dir) {
    std::ifstream f(dir / "model.safetensors.index.json");
    require(bool(f), "missing index " + dir.string());
    auto j = parse(string(std::istreambuf_iterator<char>(f), {}));
    auto &m = j["weight_map"].object_items();
    std::set<string> files;
    for (auto &[k, v] : m) {
        const auto &s = v.string_value();
        require(fs::path(s).filename() == s && fs::path(s).extension() == ".safetensors", "invalid shard name");
        files.insert(s);
    }
    require(!files.empty(), "empty checkpoint");
    for (auto &s : files)
        load(dir / s);
    for (auto &[k, v] : m)
        at(k);
}
const Tensor &Checkpoint::at(const string &name) const {
    auto it = table.find(name);
    require(it != table.end(), "missing tensor " + name);
    return it->second;
}
Layout::Layout(const Options &o, int tokens) {
    require(o.width >= 16 && o.height >= 16 && o.width <= 1920 && o.height <= 1920 && o.width % 16 == 0 &&
                o.height % 16 == 0,
            "size must be 16..1920 in multiples of 16");
    require(o.seconds > 0 && o.seconds <= 30 && (o.fps == 12.5 || o.fps == 25) && tokens > 0 && tokens <= 8192,
            "invalid duration, fps or text length");
    fps = o.fps;
    width = o.width / 16;
    height = o.height / 16;
    text = tokens;
    tail = fps == 25;
    frames = 1 + std::max(0, int(std::ceil((o.seconds * fps - 1 - tail) / 4 - 1e-9)));
    audio = std::ceil(outputFrames() / fps * 44100 / 1024);
}
vector<float> Layout::angles() const {
    // Positions are laid out [modality/text order, time, height, width].
    // 12 Fourier bands per axis rotate 96 of the 128 head channels.
    vector<float> out(total() * 96);
    double sec = std::max((outputFrames() - tail) / fps, audio / 43.066);
    for (int i = 0; i < total(); ++i) {
        double xyz[4] = {};
        if (i < video()) {
            int f = i / (width * height);
            xyz[1] = f ? (1 / fps + (sec - 1 / fps) * (f - .5) / (frames - 1)) * 5 : 0;
            xyz[2] = (i / width) % height - (height - 1) * .5;
            xyz[3] = i % width - (width - 1) * .5;
        } else if (i < video() + audio) {
            xyz[0] = 1;
            xyz[1] = (i - video() + .5) * sec / audio * 5;
        } else
            xyz[0] = 2 + i - video() - audio;
        for (int j = 0; j < 48; ++j) {
            float angle = xyz[j / 12] * std::pow(10000., -(j % 12) / 12.);
            out[i * 96 + j] = std::sin(angle);
            out[i * 96 + 48 + j] = std::cos(angle);
        }
    }
    return out;
}
} // namespace fastllm::magi2
