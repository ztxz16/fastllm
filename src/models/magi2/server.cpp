#include "arguments.h"
#include "scratch.h"
#include "httplib.h"
#include "json11.hpp"
#include <algorithm>
#include <ctime>
#include <cmath>
#include <condition_variable>
#include <deque>
#include <fstream>
#include <iostream>
#include <mutex>
#include <regex>
#include <thread>

namespace {
using namespace fastllm::magi2;
using json11::Json;
using Obj = Json::object;
using Lock = std::unique_lock<std::mutex>;
constexpr const char *model = "MAGI-2-NVFP4";

void reply(httplib::Response &r, const Json &j, int status = 200) {
    r.status = status;
    r.set_content(j.dump(), "application/json");
}
void error(httplib::Response &r, const string &message, int status = 400) {
    reply(r, Obj{{"error", Obj{{"message", message}}}}, status);
}
struct Job {
    std::unique_ptr<Scratch> upload;
    Options o;
    string id, status = "queued", stage = "queued", message;
    int current = 0;
    bool cancel = false;
    time_t created = std::time(nullptr), completed = 0;
    Json info() const {
        Layout l(o, 1);
        return Obj{
            {"id", id},
            {"status", status},
            {"object", "video"},
            {"model", model},
            {"mode", o.image.empty() ? "text_to_video" : "image_to_video"},
            {"stage", stage},
            {"current", current},
            {"total", o.steps},
            {"prompt", o.prompt},
            {"created_at", double(created)},
            {"completed_at", completed ? Json(double(completed)) : Json()},
            {"progress", status == "completed" ? 100 : current * 95 / o.steps},
            {"size", std::to_string(o.width) + "x" + std::to_string(o.height)},
            {"seconds", std::to_string(l.outputFrames() / o.fps)},
            {"frames", l.outputFrames()},
            {"fps", o.fps},
            {"seed", double(o.seed)},
            {"num_inference_steps", o.steps},
            {"error", message.empty() ? Json() : Json(Obj{{"message", message}, {"code", "generation_failed"}})}};
    }
};
Options parse(const httplib::Request &r, const Options &defaults, Job &job) {
    string err;
    Json j;
    if (r.is_multipart_form_data()) {
        Obj fields;
        for (auto &[name, part] : r.files) {
            if (name == "first_frame" || name == "input_reference") {
                require(!job.upload, "only one first frame is supported");
                const bool png = part.content.compare(0, 8, "\x89PNG\r\n\x1a\n") == 0;
                require(png || part.content.compare(0, 3, "\xff\xd8\xff") == 0,
                        "first frame must be PNG or JPEG");
                job.upload = std::make_unique<Scratch>();
                job.o.image = job.upload->save(png ? "image.png" : "image.jpg", part.content).string();
            } else {
                require(!fields.count(name) && part.content.size() <= 16384, "duplicate or oversized field");
                if (name == "seed" || name == "num_inference_steps" || name == "fps") {
                    auto num = Json::parse(part.content, err);
                    require(err.empty() && num.is_number(), "invalid numeric field " + name);
                    fields[name] = num;
                } else
                    fields[name] = part.content;
            }
        }
        j = fields;
    } else {
        require(r.body.size() <= 65536, "JSON body too large");
        j = Json::parse(r.body, err);
    }
    require(err.empty() && j.is_object(), "JSON object required");
    auto o = defaults;
    o.image = job.o.image;
    o.prompt = j["prompt"].string_value();
    require(!o.prompt.empty() && o.prompt.size() <= 16384, "prompt required (max 16384 bytes)");
    require(j["model"].is_null() || j["model"].string_value() == model, "unknown model");
    for (const auto &[name, value] : j.object_items()) {
        require(name == "model" || name == "prompt" || name == "size" || name == "fps" || name == "seconds" ||
                    name == "seed" || name == "num_inference_steps",
                "unsupported field " + name);
    }
    if (!j["size"].is_null()) {
        std::smatch m;
        string s = j["size"].string_value();
        require(std::regex_match(s, m, std::regex("([0-9]{2,4})x([0-9]{2,4})")), "size must be WIDTHxHEIGHT");
        o.width = std::stoi(m[1]);
        o.height = std::stoi(m[2]);
    }
    if (!j["seconds"].is_null()) {
        o.seconds = j["seconds"].is_number() ? j["seconds"].number_value()
                                             : cli::number<double>(j["seconds"].string_value());
    }
    if (!j["fps"].is_null())
        o.fps = j["fps"].number_value();
    auto integer = [&](string name, double fallback, double lo, double hi) {
        const auto &v = j[name];
        if (v.is_null())
            return double(fallback);
        double n = v.number_value();
        require(v.is_number() && n == std::floor(n) && n >= lo && n <= hi, "invalid " + name);
        return n;
    };
    o.steps = int(integer("num_inference_steps", o.steps, 1, 100));
    o.seed = uint64_t(integer("seed", double(o.seed), 0, 9007199254740991.));
    Layout l(o, 1);
    // Opt-in sparse servers also accept 720p at 25 fps for 30 seconds.
    const int budget = o.videoKeep < 100 ? 80 * 45 * 188 : 240000;
    require(l.video() <= budget, "clip exceeds the server token budget");
    return o;
}
struct Queue {
    std::mutex mutex;
    std::condition_variable cv;
    std::map<string, std::shared_ptr<Job>> jobs;
    std::deque<std::shared_ptr<Job>> pending;
    bool stop = false;
    std::thread worker;
    Queue() : worker([this] { run(); }) {}
    ~Queue() {
        {
            Lock lock(mutex);
            stop = true;
        }
        cv.notify_one();
        worker.join();
    }
    void run() {
        Lock lock(mutex);
        while (true) {
            cv.wait(lock, [&] { return stop || !pending.empty(); });
            if (stop)
                return;
            auto j = pending.front();
            pending.pop_front();
            j->status = "in_progress";
            auto opt = j->o;
            opt.progress = [&](const string &stage, int current) {
                Lock l(mutex);
                require(!j->cancel && !stop, "cancelled");
                j->stage = stage;
                j->current = current;
            };
            lock.unlock();
            string failure;
            try {
                generate(opt);
            } catch (const std::exception &e) {
                failure = e.what();
            }
            lock.lock();
            j->upload.reset();
            j->completed = std::time(nullptr);
            j->message = j->cancel ? "" : failure;
            j->stage = j->status = j->cancel ? "cancelled" : failure.empty() ? "completed" : "failed";
        }
    }
};
} // namespace
int main(int argc, char **argv) try {
    string host = "127.0.0.1", output = "outputs", key;
    int port = 8080;
    Options o;
    auto option = [&](const string &flag, const string &v) {
        if (flag == "--output-dir")
            output = v;
        else if (flag == "--port")
            port = cli::number<int>(v);
        else if (flag == "--host")
            host = v;
        else if (flag == "--api-key")
            key = v;
        else if (flag == "--api-key-file") {
            std::ifstream in(v);
            in >> key;
            require(!key.empty(), "empty API key");
        } else
            throw std::runtime_error("unknown option " + flag);
    };
    if (!cli::parse(argc, argv, o, option)) {
        std::cout
            << "magi2_server --model DIR [--output-dir outputs --host 127.0.0.1 --port 8080 --api-key-file FILE "
            << cli::engineHelp << "]\n";
        return 0;
    }
    require(!o.path.empty() && port > 0 && port < 65536, "--model and valid port required");
    require(host == "127.0.0.1" || host == "::1" || !key.empty(), "set --api-key-file for external access");
    validatePlacement(o);
    Checkpoint{}.index(fs::path(o.path) / "base");
    fs::create_directories(output);
    Queue q;
    httplib::Server server;
    server.new_task_queue = []() { return new httplib::ThreadPool(6); };
    server.set_payload_max_length(16 << 20);
    server.set_pre_routing_handler([&](const auto &r, auto &s) {
        if (r.path == "/health" || key.empty() || r.get_header_value("Authorization") == "Bearer " + key)
            return httplib::Server::HandlerResponse::Unhandled;
        error(s, "Unauthorized", 401);
        return httplib::Server::HandlerResponse::Handled;
    });
    server.Get("/health", [](const auto &, auto &s) { reply(s, Obj{{"status", "ok"}}); });
    server.Get("/v1/plugin", [](const auto &, auto &s) {
        s.set_content(R"({"schema":1,"engine":"fastllm","capabilities":["video.generate","video.animate"]})",
                      "application/json");
    });
    server.Get("/v1/models", [](const auto &, auto &s) {
        reply(s, Obj{{"object", "list"},
                     {"data", Json::array{Obj{{"id", model}, {"object", "model"}, {"owned_by", "local"}}}}});
    });
    size_t sequence = 0;
    server.Post("/v1/videos", [&](const auto &r, auto &s) {
        try {
            auto j = std::make_shared<Job>();
            j->o = parse(r, o, *j);
            Lock lock(q.mutex);
            if (q.pending.size() >= 4)
                return error(s, "queue full", 429);
            if (q.jobs.size() >= 1024) {
                // Evict one completed record, never the file or a live job.
                auto oldest = q.jobs.end();
                for (auto i = q.jobs.begin(); i != q.jobs.end(); ++i)
                    if (i->second->completed &&
                        (oldest == q.jobs.end() || i->second->completed < oldest->second->completed))
                        oldest = i;
                if (oldest == q.jobs.end())
                    return error(s, "history full", 429);
                q.jobs.erase(oldest);
            }
            do {
                j->id = "video_" + std::to_string(j->created) + "_" + std::to_string(++sequence);
                j->o.output = (fs::path(output) / (j->id + ".mp4")).string();
            } while (fs::exists(j->o.output));
            q.jobs.emplace(j->id, j);
            q.pending.push_back(j);
            q.cv.notify_one();
            reply(s, j->info(), 202);
        } catch (const std::exception &e) {
            error(s, e.what());
        }
    });
    server.Get("/v1/videos", [&](const auto &, auto &s) {
        Lock lock(q.mutex);
        Json::array result;
        for (auto &[id, j] : q.jobs)
            result.push_back(j->info());
        reply(s, Obj{{"object", "list"}, {"data", result}});
    });
    string job = R"(/v1/videos/(video_[0-9]+_[0-9]+))";
    server.Get(job, [&](const auto &r, auto &s) {
        Lock lock(q.mutex);
        auto it = q.jobs.find(r.matches[1].str());
        if (it == q.jobs.end())
            return error(s, "unknown video", 404);
        reply(s, it->second->info());
    });
    server.Post(job + "/cancel", [&](const auto &r, auto &s) {
        Lock lock(q.mutex);
        auto it = q.jobs.find(r.matches[1].str());
        if (it == q.jobs.end())
            return error(s, "unknown video", 404);
        auto &j = *it->second;
        if (j.completed || j.stage == "mux")
            return error(s, "job can no longer be cancelled", 409);
        j.cancel = true;
        if (j.status == "queued") {
            q.pending.erase(std::remove(q.pending.begin(), q.pending.end(), it->second), q.pending.end());
            j.stage = j.status = "cancelled";
            j.upload.reset();
            j.completed = std::time(nullptr);
        }
        reply(s, j.info());
    });
    server.Get(job + "/content", [&](const auto &r, auto &s) {
        Lock lock(q.mutex);
        auto it = q.jobs.find(r.matches[1].str());
        if (it == q.jobs.end())
            return error(s, "unknown video", 404);
        if (it->second->status != "completed")
            return error(s, "video unavailable", 409);
        auto file = std::make_shared<std::ifstream>(it->second->o.output, std::ios::binary | std::ios::ate);
        if (!*file)
            return error(s, "missing video", 404);
        s.set_content_provider(size_t(file->tellg()), "video/mp4",
                               [file](size_t offset, size_t length, httplib::DataSink &sink) {
                                   char buf[65536];
                                   file->seekg(offset);
                                   while (length) {
                                       auto n = std::min(length, sizeof(buf));
                                       if (!file->read(buf, n) || !sink.write(buf, n))
                                           return false;
                                       length -= n;
                                   }
                                   return true;
                               });
    });
    require(server.listen(host, port), "listen failed");
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << "\n";
    return 1;
}
