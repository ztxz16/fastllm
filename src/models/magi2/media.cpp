#include "scratch.h"
#include <cerrno>
#include <unistd.h>
#include <sys/wait.h>
#include <spawn.h>

namespace fastllm::magi2 {
namespace {
void mux(vector<string> args) {
    vector<char *> argv;
    for (auto &s : args)
        argv.push_back(s.data());
    argv.push_back(nullptr);
    pid_t child;
    require(posix_spawnp(&child, "ffmpeg", nullptr, nullptr, argv.data(), environ) == 0,
            "ffmpeg required on PATH");
    int status = 0;
    pid_t r;
    do {
        r = waitpid(child, &status, 0);
    } while (r < 0 && errno == EINTR);
    require(r == child && WIFEXITED(status) && WEXITSTATUS(status) == 0, "ffmpeg failed");
}
} // namespace
vector<unsigned char> readImage(const Options &o) {
    require(fs::is_regular_file(o.image), "a local image file is required");
    Scratch temp;
    auto rgb = temp.dir / "frame.rgb";
    string dims = std::to_string(o.width) + ":" + std::to_string(o.height);
    mux({"ffmpeg",
         "-nostdin",
         "-loglevel",
         "error",
         "-protocol_whitelist",
         "file",
         "-f",
         "image2",
         "-pattern_type",
         "none",
         "-i",
         fs::absolute(o.image).string(),
         "-frames:v",
         "1",
         "-vf",
         "scale=" + dims + ":force_original_aspect_ratio=increase:flags=lanczos,crop=" + dims,
         "-pix_fmt",
         "rgb24",
         "-f",
         "rawvideo",
         rgb.string()});
    vector<unsigned char> buf(size_t(o.width) * o.height * 3);
    std::ifstream f(rgb, std::ios::binary);
    f.read(reinterpret_cast<char *>(buf.data()), buf.size());
    require(bool(f), "error reading first frame");
    return buf;
}
void writeVideo(const Options &o, const Layout &l, const vector<unsigned char> &rgb, const vector<float> &pcm) {
    require(rgb.size() == size_t(l.outputFrames()) * o.width * o.height * 3 &&
                pcm.size() == size_t(l.audio) * 2048,
            "media size");
    fs::path dest = fs::absolute(o.output);
    require(dest.extension() == ".mp4" && !fs::exists(dest), "output must be a new .mp4 file");
    Scratch temp(dest.parent_path());
    auto frames = temp.save("rgb", rgb);
    auto audio = temp.save("pcm", pcm);
    auto clip = temp.dir / "output.mp4";
    mux({"ffmpeg",
         "-nostdin",
         "-hide_banner",
         "-loglevel",
         "error",
         "-n",
         "-f",
         "rawvideo",
         "-pixel_format",
         "rgb24",
         "-video_size",
         std::to_string(o.width) + "x" + std::to_string(o.height),
         "-framerate",
         o.fps == 25 ? "25" : "25/2",
         "-i",
         frames.string(),
         "-f",
         "f32le",
         "-ar",
         "44100",
         "-ac",
         "2",
         "-i",
         audio.string(),
         "-t",
         std::to_string(l.outputFrames() / o.fps),
         "-c:v",
         "libx264",
         "-threads",
         "4",
         "-crf",
         "16",
         "-pix_fmt",
         "yuv420p",
         "-c:a",
         "aac",
         "-b:a",
         "192k",
         "-movflags",
         "+faststart",
         clip.string()});
    fs::create_hard_link(clip, dest);
}
} // namespace fastllm::magi2
