#include "magi.h"
#include "disk_reader.h"
#include <iostream>
#include <cmath>
#include <algorithm>

namespace {
void testAdaptiveBudget() {
    using namespace fastllm::magi2;
    // Exercise the larger sort, an unaligned frame and a full 11-page halo.
    constexpr int count = 257, page = VideoBlocks::size, stride = 9 * 128;
    vector<B> input(size_t(count) * page * stride, B(0.f));
    for (int i = 0; i < count * page; ++i) {
        // Head 0 has a uniform distribution. Head 1 strongly favors page 254.
        input[i * stride + 128] = B(1.f);
        if (i / page == 254)
            input[i * stride + 1024] = B(128.f);
    }
    Buf<B> qkv(input);
    for (VideoBlocks b : {VideoBlocks{count, 11, 120, 3600, 0}, VideoBlocks{count, 32, 120, 3600, 2}}) {
        int pages = b.keep + 2;
        VideoSelector selector(b, pages);
        selector.pool(qkv.p, qkv.p + 1024, stride);
        require(selector.select(0) == count, "short selection must fit in one tile");
        auto indices = selector.indices.host();
        auto meta = selector.samples.host();
        for (int row = 0; row < count * 8; ++row) {
            auto start = indices.data() + row * pages;
            bool seen[count] = {};
            for (int i = 0; i < b.keep; ++i) {
                int k = start[i];
                require(k >= 0 && k < count && !seen[k], "invalid or duplicate video page");
                seen[k] = true;
            }
            require(start[b.keep] == count && start[b.keep + 1] == count + 1, "dense suffix pages");
            for (int k = 0; k < count; ++k) {
                int distance = std::abs(k - row % count) * page;
                if (k < b.clean || std::min(distance, std::abs(distance - b.frame)) <= page + b.width)
                    require(seen[k], "missing mandatory video page");
            }
        }
        if (b.keep == 11)
            require(meta[80].begin == 11 * page && meta[80].bias == 0.f, "halo-only budget");
        else
            require(meta[80].begin == 13 * page && meta[count + 80].begin == 14 * page &&
                        indices[(count + 80) * pages + 13] == 254,
                    "adapt sampling to each head");
    }
}

// Generate page means directly so even the largest supported video can be
// tested without allocating gigabytes of per-token inputs.
void testLongSelection() {
    using namespace fastllm::magi2;
    for (int n : {2049, 5287, 21150}) {
        VideoBlocks plan{n, (n + 4) / 5, 80, 3600, 29};
        const int pages = plan.keep + 2;
        vector<B> host(size_t(9) * n * 128, B(0.f));
        for (int q = 0; q < n; ++q)
            host[(n + q) * 128] = B(1.f);
        host[(8 * n + n / 2) * 128] = B(128.f);
        VideoSelector selector(plan, pages);
        GPU(cudaMemcpy(selector.means.p, host.data(), host.size() * sizeof(B), cudaMemcpyHostToDevice));
        // A short tile between full tiles must not affect the next sort.
        for (int first : {0, n - 3, plan.tile()}) {
            const int rows = selector.select(first);
            require(rows == std::min(plan.tile(), n - first), "query tile size");
            auto selected = selector.indices.host();
            auto meta = selector.samples.host();
            for (int i = 0; i < rows * 8; ++i) {
                if (i % rows >= 7 && i % rows != rows - 1)
                    continue;
                int q = first + i % rows;
                vector<int> expected, other;
                for (int k = 0; k < n; ++k) {
                    int d = std::abs(k - q) * 128;
                    bool force = k < 29 || std::min(d, std::abs(d - 3600)) <= 208;
                    if (force)
                        expected.push_back(k);
                    else if (i / rows != 1 || k != n / 2)
                        other.push_back(k);
                }
                if (i / rows == 1)
                    expected.push_back(n / 2);
                int top = int(expected.size()), rest = plan.keep - top;
                require(meta[i].begin == top * 128u &&
                            std::abs(meta[i].bias - std::sqrt(128.) * std::log(double(n - top) / rest)) < 1e-5,
                        "long page sample correction");
                for (int j = 0; j < rest; ++j)
                    expected.push_back(other[(2 * j + 1) * (n - top) / (2 * rest)]);
                expected.push_back(n);
                expected.push_back(n + 1);
                require(std::equal(expected.begin(), expected.end(), selected.begin() + i * pages),
                        "long page global ranks, protected neighborhood or suffix");
            }
        }
    }
}

// A partially filled final tile exercises all three base offsets (Q, O,
// LSE). Only the dense suffix has nonzero V. With uniform logits, the
// sampling correction must recover exactly the original token count.
void testLongAttention() {
    using namespace fastllm::magi2;
    constexpr int count = 2049, tail = 141, n = count * 128 + tail, stride = 1280;
    VideoBlocks plan{count, 21, 80, 3600, 0};
    Buf<B> input(size_t(n) * stride), out(size_t(n) * 1024);
    Buf<float> lse(n * 8);
    input.clear();
    vector<B> ones(tail * 128, B(1.f));
    GPU(cudaMemcpy2D(input.p + count * 128 * stride + 1152, stride * sizeof(B), ones.data(), 128 * sizeof(B),
                     128 * sizeof(B), tail, cudaMemcpyHostToDevice));
    for (bool sage : {false, true}) {
        if (sage && !supportsSageAttention())
            break;
        plan.sage = sage;
        out.clear();
        lse.clear();
        attention(input.p, input.p + 1024, input.p + 1152, out.p, lse.p, n, 8, 1, stride, plan);
        for (float z : lse.host())
            require(std::abs(z - std::log2(float(n))) < .0005f, "long sparse normalizer");
        for (int i : {0, plan.tile() * 128 - 1, plan.tile() * 128, count * 128 - 1, n - 1}) {
            B values[1024];
            GPU(cudaMemcpy(values, out.p + i * 1024, sizeof(values), cudaMemcpyDeviceToHost));
            for (auto v : values)
                require(std::abs(float(v) * n / tail - 1.f) < .01f, "long sparse dense suffix mass");
        }
    }
}

void testVideoBlocks() {
    using namespace fastllm::magi2;
    Options o;
    o.width = 1280;
    o.height = 720;
    o.seconds = 10;
    o.fps = 25;
    Layout l(o, 264);
    require(!videoBlocks(l, o).active(), "dense attention must remain the default");
    o.videoKeep = 20;
    auto plan = videoBlocks(l, o);
    require(plan.count == 1771 && plan.keep == 355 && plan.frame == 3600, "720p page budget");
    o.image = "frame.png";
    require(videoBlocks(l, o).clean == 29, "protect the partial final image page");
    o.seconds = 30;
    auto longPlan = videoBlocks(Layout(o, 264), o);
    require(longPlan.active() && longPlan.count == 5287 && longPlan.keep == 1058 && longPlan.clean == 29,
            "30s at 720p must stay sparse");
    o.seconds = .04;
    require(!videoBlocks(Layout(o, 264), o).active(), "protected first frame must use full attention");

    // Two GQA groups, alternating Q signs, monotonic K scores, and a suffix
    // longer than a page. Compute a separate host reference over selected rows.
    constexpr int heads = 16, stride = 2560, page = VideoBlocks::size, count = 32, n = count * page + 141;
    VideoBlocks b{count, 24, 40, 960, 8};
    vector<B> host(n * stride, B(0.f));
    for (int i = 0; i < n; ++i) {
        B *row = host.data() + i * stride;
        for (int h = 0; h < heads; ++h)
            row[h * 128] = B(h % 2 ? -1.f : 1.f);
        for (int g = 0; g < 2; ++g) {
            row[2048 + g * 128] = B(float(i / page - 16) * (g ? -1.f : 1.f));
            std::fill_n(row + 2304 + g * 128, 128, B(float(i / page + 1 + 32 * g)));
        }
    }
    Buf<B> qkv(host), out(n * heads * 128);
    Buf<float> lse(n * heads);
    attention(qkv.p, qkv.p + 2048, qkv.p + 2304, out.p, lse.p, n, heads, 2, stride, b);
    auto values = out.host();
    auto logs = lse.host();
    for (int i = 0; i < n; i += page) {
        for (int h = 0; h < heads; ++h) {
            int g = h / 8;
            bool ascending = (h % 2) != g;
            double weight[count]{};
            int kept = 0;
            for (int k = 0; k < count; ++k) {
                weight[k] = i >= count * page || k < b.clean;
                for (int shift : {-b.frame, 0, b.frame}) {
                    int left = i + shift - b.width - 1, right = i + shift + page + b.width;
                    if (k * page <= right && (k + 1) * page > left)
                        weight[k] = 1;
                }
                kept += int(weight[k]);
            }
            vector<int> rest;
            for (int j = 0; j < count; ++j) {
                int k = ascending ? j : count - 1 - j;
                if (weight[k])
                    continue;
                rest.push_back(k);
            }
            if (!rest.empty()) {
                // Exhaustively minimize the residual second moment per sample.
                int budget = b.keep - kept, exact = 0;
                double best = INFINITY;
                for (int t = 0; t < budget; ++t) {
                    double cost = 0;
                    for (int r = t; r < int(rest.size()); ++r)
                        cost += std::exp((ascending ? -2 : 2) * (rest[r] - 16) / std::sqrt(128.));
                    cost /= budget - t;
                    if (cost < best) {
                        best = cost;
                        exact = t;
                    }
                }
                for (int j = 0; j < exact; ++j)
                    weight[rest[j]] = 1;
                int samples = budget - exact;
                for (int j = 0; j < samples; ++j) {
                    int rank = exact + (2 * j + 1) * (int(rest.size()) - exact) / (2 * samples);
                    weight[rest[rank]] = double(rest.size() - exact) / samples;
                }
            }
            double sum = 0, val = 0;
            for (int k = 0; k * page < n; ++k) {
                double x = (ascending ? -1 : 1) * (k - 16) / std::sqrt(128.);
                double mass = std::min(page, n - k * page) * std::exp(x) * (k < count ? weight[k] : 1.);
                sum += mass;
                val += mass * (k + 1 + 32 * g);
            }
            for (int r = i; r < std::min(n, i + page); ++r) {
                int pos = r * heads + h;
                require(std::abs(logs[pos] - std::log2(sum)) < 1e-4, "sparse attention LSE");
                require(std::abs(float(values[pos * 128]) - val / sum) < .006 * val / sum, "sparse attention V");
            }
        }
    }
}

void testSageAttention() {
    using namespace fastllm::magi2;
    if (!supportsSageAttention())
        return;
    constexpr int count = 32, heads = 16, stride = 2560, prefix = count * 128;
    // Two GQA groups, a nonzero key mean, zero Q rows, a zero V channel,
    // and both possible final 64-key subtiles. The suffix must stay BF16.
    unsigned rng = 123;
    auto next = [&]() {
        rng = 1664525u * rng + 1013904223u;
        return float(rng >> 16) / 32768.f - 1.f;
    };
    for (int tail : {17, 64, 65, 128}) {
        int n = prefix + tail;
        vector<B> x(n * stride);
        for (int r = 0; r < n; ++r) {
            for (int j = 0; j < stride; ++j) {
                float f = next();
                if (j < 2048)
                    f = r % 64 ? f + .25f : 0;
                else if (j < 2304)
                    f += j < 2176 ? 1.f : -1.f;
                else if (j % 128 == 0)
                    f = 0;
                x[r * stride + j] = B(f);
            }
        }
        Buf<B> qkv(x), out(size_t(n) * heads * 128);
        Buf<float> lse(n * heads);
        VideoBlocks plan{count, 20, 40, 960, 8};
        auto run = [&](bool sage) {
            plan.sage = sage;
            attention(qkv.p, qkv.p + 2048, qkv.p + 2304, out.p, lse.p, n, heads, 2, stride, plan);
        };
        run(false);
        auto ref = out.host();
        auto logs = lse.host();
        run(true);
        auto got = out.host();
        auto qlogs = lse.host();
        double error = 0, norm = 0, shift = 0;
        for (size_t i = 0; i < got.size(); ++i) {
            double v = float(ref[i]), diff = float(got[i]) - v;
            norm += v * v;
            error += diff * diff;
            if (i >= prefix * heads * 128)
                require(!diff, "Sage changed dense suffix");
        }
        for (size_t i = 0; i < logs.size(); ++i) {
            double d = qlogs[i] - logs[i];
            shift += d * d;
            if (i >= prefix * heads)
                require(!d, "Sage changed suffix LSE");
        }
        require(std::sqrt(error / norm) < .06 && std::sqrt(shift / logs.size()) < .03,
                "sparse Sage attention output or sink correction");
    }
}

void testStreaming() {
    using namespace fastllm::magi2;
    // Start mid-sector, cross several DMA buffers and end exactly at EOF.
    constexpr size_t prefix = 137, stride = stream::MiB / 2, experts = 26;
    vector<U> input(prefix + stride * experts);
    for (size_t i = 0; i < input.size(); ++i)
        input[i] = U(i * 73 + i / stride);
    auto closeFile = [](FILE *f) { fclose(f); };
    std::unique_ptr<FILE, decltype(closeFile)> file(tmpfile(), closeFile);
    require(file && fwrite(input.data(), 1, input.size(), file.get()) == input.size() && fflush(file.get()) == 0,
            "create test expert shard");
    Tensor t;
    t.file = {input.data(), [](void *) {}};
    t.path = "/proc/self/fd/" + std::to_string(fileno(file.get()));
    t.data = reinterpret_cast<const char *>(input.data()) + prefix;
    t.bytes = input.size() - prefix;
    Buf<U> dst(t.bytes);
    auto disk = std::make_unique<stream::DiskReader>(0, 2);
    disk->capacity = 3 * stride;
    auto upload = [&](const ExpertUse *missing = nullptr) {
        auto batch = disk->begin(0, false, missing);
        disk->copy(batch, t, 0, t.bytes, dst.p, 0, stride);
        disk->flush(batch, nullptr);
        GPU(cudaDeviceSynchronize());
    };
    auto verify = [&] {
        auto result = dst.host();
        require(std::equal(result.begin(), result.end(), input.begin() + prefix), "expert byte mismatch");
    };
    GPU(cudaDeviceSynchronize());
    upload();
    verify();
    require(disk->diskBytes == t.bytes && !disk->ramBytes, "cold expert reads");
    // Exercise the buffered fallback and deliberately predict only half the experts.
    disk->files.at(t.path).fallback = true;
    dst.clear();
    GPU(cudaDeviceSynchronize());
    ExpertUse predicted{}, exact{}, missing{};
    for (size_t i = 0; i < experts; ++i)
        predicted[i] = i % 2;
    auto &bank = disk->banks[0];
    require(bank.observe(predicted, experts, true) == experts / 2 && bank.sparse, "sparse prediction");
    upload();
    exact.fill(1);
    require(bank.missing(exact, missing, experts) == experts / 2, "repair count");
    upload(&missing);
    verify();
    size_t cached = bank.ready ? disk->capacity : 0;
    require(disk->diskBytes + cached == 2 * t.bytes && disk->ramBytes == cached, "cache and repair accounting");
    // A pressure event must discard the old prefix and prevent further growth.
    disk->reservePrefix(bank, 0);
    require(!bank.bytes && !bank.ready && disk->stopGrowing, "RAM pressure");
    disk->reservePrefix(bank, 64 * stream::GiB);
    require(!bank.bytes, "unexpected cache regrowth");
    bank.observe(exact, experts, true);
    require(!bank.sparse, "dense fallback");
    dst.clear();
    GPU(cudaDeviceSynchronize());
    upload();
    verify();
    require(disk->diskBytes + cached == 3 * t.bytes && disk->ramBytes == cached, "evicted prefix reread");
}
} // namespace

int main(int argc, char **argv) try {
    using namespace fastllm::magi2;
    Options o;
    o.fps = 25;
    o.seconds = 10;
    o.width = 1280;
    o.height = 720;
    Layout l(o, 64);
    require(l.frames == 63 && l.outputFrames() == 250 && l.video() == 226800 && l.audio == 431, "geometry");
    DeviceSession session(0);
    selftest();
    testAttention();
    testVideoBlocks();
    testAdaptiveBudget();
    testLongSelection();
    testLongAttention();
    testSageAttention();
    testStreaming();
    std::cout << "NVFP4, router, QK, GQA and streamed expert transfers passed" << std::endl;
    if (argc > 1) {
        o.width = 128;
        o.height = 96;
        o.seconds = 1.25;
        Layout test(o, 10);
        auto ref = encodeImage(argv[1], test, vector<unsigned char>(128 * 96 * 3, 128));
        double norm = 0;
        for (float a : ref)
            norm += double(a) * a;
        require(ref.size() == 8 * 6 * 48 && std::isfinite(norm) && norm > 0, "image encoding");
        std::cout << "first frame latent RMS " << std::sqrt(norm / ref.size()) << std::endl;
        auto v = decodeVideo(argv[1], test, vector<float>(test.video() * 48));
        require(v.size() == size_t(test.outputFrames()) * 128 * 96 * 3, "rgb size");
        auto mm = std::minmax_element(v.begin(), v.end());
        std::cout << "frames " << test.outputFrames() << " range " << int(*mm.first) << ".." << int(*mm.second)
                  << std::endl;
        require(*mm.first != *mm.second, "constant RGB");
        auto pcm = decodeAudio(argv[1], test, vector<float>(test.audio * 64));
        double energy = 0;
        for (float f : pcm)
            energy += double(f) * f;
        require(energy > 0 && std::isfinite(energy), "bad audio");
        std::cout << "audio samples " << pcm.size() / 2 << " RMS " << std::sqrt(energy / pcm.size()) << std::endl;
        if (argc > 2) {
            o.output = argv[2];
            writeVideo(o, test, v, pcm);
        }
        auto x = encode(fs::path(argv[1]) / "text_encoder", "A red bird flies over a lake.");
        double s = 0;
        for (auto v : x)
            s += double(v) * v;
        std::cout << "text rows " << x.size() / 5120 << " RMS " << std::sqrt(s / x.size()) << std::endl;
        require(s > 0 && std::isfinite(s), "bad encoder output");
    }
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << std::endl;
    return 1;
}
