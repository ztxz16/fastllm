#include "magi.h"
#include <chrono>

namespace fastllm::magi2 {
void generate(const Options &o) {
    require(!o.path.empty() && !o.prompt.empty(), "--model and --prompt are required");
    require(o.steps >= 1 && o.steps <= 100, "steps must be 1..100");
    require(!fs::exists(o.output) && fs::path(o.output).extension() == ".mp4", "specify a new .mp4 file");
    Layout check(o, 1);
    validatePlacement(o);
    DeviceSession session(o.device);
    using Clock = std::chrono::steady_clock;
    auto start = Clock::now(), prev = start;
    auto report = [&](const char *label) {
        auto t = Clock::now();
        fprintf(stderr, "%s %.3f s, elapsed %.3f s\n", label, std::chrono::duration<double>(t - prev).count(),
                std::chrono::duration<double>(t - start).count());
        prev = t;
    };
    fs::path root = o.path;
    if (o.progress)
        o.progress("text", 0);
    auto text = encode(root / "text_encoder", o.prompt);
    report("text");
    Layout l(o, text.size() / 5120);
    fprintf(stderr, "%dx%d, %d frames @ %.1f fps, tokens video %d audio %d text %d\n", o.width, o.height,
            l.outputFrames(), l.fps, l.video(), l.audio, l.text);
    auto z = denoise(root, l, text, o);
    report("denoise");
    if (o.progress)
        o.progress("video", o.steps);
    auto video = decodeVideo(root, l, z.video);
    report("video");
    if (o.progress)
        o.progress("audio", o.steps);
    auto audio = decodeAudio(root, l, z.audio);
    report("audio");
    if (o.progress)
        o.progress("mux", o.steps);
    writeVideo(o, l, video, audio);
    report("mux");
}
} // namespace fastllm::magi2
