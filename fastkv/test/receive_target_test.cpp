#include "fastkv/fastkv.h"
#include <algorithm>
#include <chrono>
#include <iostream>
#include <thread>
using namespace fastkv;
using namespace std::chrono_literals;
static void Check(bool ok, const char *why) { if (!ok) throw std::runtime_error(why); }
static void CheckGpuSendWindow(Options opts, int gpu, bool preallocated) {
    constexpr size_t window = 1 << 20;
    Options senderOptions = opts;
    senderOptions.maxInflightBytes = window;
    std::atomic<int> allocations{0};
    senderOptions.allocateBuffer = [&](size_t bytes, int device) {
        if (device == gpu) {
            Check(bytes == window, "unexpected GPU send window size");
            ++allocations;
        }
        return Buffer::Allocate(bytes, device);
    };
    BufferPool snapshots(32 * window);
    if (preallocated) snapshots.Preallocate({gpu});
    std::vector<Buffer> sources;
    // Keep all eight snapshots live so the source pool cannot recycle one backing.
    for (uint8_t seed = 1; seed <= 8; ++seed) {
        const size_t size = window + size_t(seed) * 150001;
        auto src = snapshots.Acquire(size, gpu);
        std::vector<uint8_t> data(size);
        for (size_t i = 0; i < size; ++i) data[i] = uint8_t(i * 17 + seed);
        src.Write(data.data(), 0, size);
        sources.push_back(std::move(src));
    }
    Service sender(senderOptions), receiver(opts);
    sender.Start("127.0.0.1:0", [&](const Message &m) {
        const auto seed = m.metadata.at(0);
        const auto &src = sources.at(seed - 1);
        return Message{{seed}, {src.Slice(0, 0), src, src.Slice(3, 97)}};
    });
    auto dst = Buffer::Allocate(4 * window, gpu);
    for (uint8_t seed = 1; seed <= 8; ++seed) {
        const size_t size = window + size_t(seed) * 150001;
        std::vector<uint8_t> sourceBytes(size);
        sources[seed - 1].Read(sourceBytes.data(), 0, size);
        for (size_t i = 0; i < size; ++i)
            Check(sourceBytes[i] == uint8_t(i * 17 + seed), "source range overwritten before RDMA");
        Message req{{seed}, {}};
        std::future<Message> future;
        Check(receiver.TrySubmit(sender.Address(), req, future, {}, {},
            [&](const Bytes &, const std::vector<size_t> &sizes) {
                Check(sizes == std::vector<size_t>({0, size, 97}), "GPU window changed the wire layout");
                return std::vector<std::vector<Buffer>>{{}, {dst.Slice(size, 13), dst.Slice(0, size - 13)},
                                                       {dst.Slice(size + 13, 97)}};
            }), "GPU window request rejected");
        auto reply = future.get();
        Check(reply.metadata == Bytes{seed} && reply.buffers.size() == 3, "missing GPU window reply");
        std::vector<uint8_t> data(size + 97);
        size_t at = 0;
        for (const auto &part : reply.buffers) {
            part.Read(data.data() + at, 0, part.Size());
            at += part.Size();
        }
        for (size_t i = 0; i < data.size(); ++i) {
            const size_t source = i < size ? i : i - size + 3;
            if (data[i] != uint8_t(source * 17 + seed))
                throw std::runtime_error("GPU transfer mismatch seed=" + std::to_string(seed) +
                    " byte=" + std::to_string(i) + " observed=" + std::to_string(data[i]) +
                    " expected=" + std::to_string(uint8_t(source * 17 + seed)));
        }
    }
    Check(allocations == (preallocated ? 0 : 1), "unexpected send-window count for GPU snapshots");
    std::cout << (preallocated ? "Preallocated GPU RDMA slices" : "GPU RDMA send window")
              << " across eight variable snapshots PASS\n";
}
int main(int argc, char **argv) {
    try {
        Options o;
        if (argc > 1) { Check(std::string(argv[1]) == "--rdma", "usage: receive_target_test [--rdma [GPU [rail]]]"); o.transport = Transport::Rdma; }
        const int gpu = argc > 2 ? std::stoi(argv[2]) : -1;
        if (argc > 3) o.rdmaDevices = {argv[3]};
        if (gpu >= 0) {
            CheckGpuSendWindow(o, gpu, false);
            CheckGpuSendWindow(o, gpu, true);
        }
        auto input = Buffer::Allocate(123457, gpu);
        std::vector<unsigned char> bytes(input.Size()), actual(bytes.size());
        for (size_t i = 0; i < bytes.size(); ++i) bytes[i] = (i * 71 + i / 97) % 251;
        input.Write(bytes.data(), 0, bytes.size());
        Service server(o), client(o);
        server.Start("127.0.0.1:0", [input](const Message &request) {
            if (request.metadata == Bytes{0}) return Message{{19}, {input.Slice(0,0), input.Slice(0,0)}};
            return Message{{19}, {input, input.Slice(11, 4099)}};
        });
        auto host = Buffer::Allocate(input.Size() + 16384);
        auto device = Buffer::Allocate(4099, gpu);
        Budget pages(1); auto lease = pages.Reserve(1);
        std::weak_ptr<void> weak = lease;
        std::vector<std::vector<Buffer>> spans{{host.Slice(8192, 7), host.Slice(0, 4093), host.Slice(12288, input.Size()-4100)}, {device}};
        // The host spans intentionally reorder disjoint physical ranges.
        for (auto &group : spans) for (auto &b : group) b = b.WithLease(lease);
        ReceiveTarget target = [spans](const Bytes &metadata, const std::vector<size_t> &sizes) {
            Check(metadata == Bytes{19} && sizes == std::vector<size_t>{123457,4099}, "wire descriptor"); return spans;
        };
        Message request; std::future<Message> future;
        std::promise<void> finishEntered, release;
        auto enteredFuture = finishEntered.get_future();
        auto releaseFuture = release.get_future();
        Check(client.TrySubmit(server.Address(), request, future, {}, {}, target, {}, [&] {
            unsigned char got[7]{};
            host.Read(got, 8192, sizeof(got));
            Check(std::equal(got, got + sizeof(got), bytes.begin()), "finish ran before transport writes");
            finishEntered.set_value();
            releaseFuture.wait();
        }), "submit with private response staging");
        bool ran = enteredFuture.wait_for(5s) == std::future_status::ready;
        bool waiting = future.wait_for(0s) != std::future_status::ready;
        release.set_value();
        Check(ran && waiting, "response was published before private staging finished");
        auto reply = future.get();
        Check(reply.buffers.size() == 4, "target result must preserve spans");
        size_t at = 0;
        for (int i = 0; i < 3; ++i) { reply.buffers[i].Read(actual.data()+at,0,reply.buffers[i].Size()); at += reply.buffers[i].Size(); }
        Check(actual == bytes, "scatter receive bytes differ");
        actual.resize(4099); reply.buffers[3].Read(actual.data(),0,4099);
        Check(std::equal(actual.begin(),actual.end(),bytes.begin()+11), "mixed target bytes differ");
        Message privateRequest;
        std::future<Message> metadata;
        Budget transferCredit(1);
        ReceiveTarget privateTarget = [&](const Bytes &m, const std::vector<size_t> &sizes) {
            auto destinations = target(m, sizes);
            auto credit = transferCredit.Reserve(1);
            for (auto &group : destinations)
                for (auto &span : group) span = span.WithLease(credit);
            return destinations;
        };
        Check(client.TrySubmit(server.Address(), privateRequest, metadata, {}, {}, privateTarget, {},
            [&] { Check(transferCredit.Used() == 1, "leases released before staging"); },
            TargetReply::MetadataOnly), "metadata-only submit");
        auto completed = metadata.get();
        Check(completed.metadata == Bytes{19} && completed.buffers.empty() && transferCredit.Used() == 0,
              "metadata-only completion retained transfer spans");
        lease.reset(); spans.clear(); target = {};
        // Reject bad target lengths before any write, then reuse the service.
        Message bad; std::future<Message> failed;
        Check(client.TrySubmit(server.Address(),bad,failed,{}, {},[host](const Bytes &, const std::vector<size_t> &) {
            return std::vector<std::vector<Buffer>>{{host.Slice(0,1)}, {host.Slice(2,1)}};
        }), "bad submit");
        bool rejected = false; try { (void)failed.get(); } catch (const std::exception &) { rejected = true; }
        Check(rejected, "invalid target was accepted");
        Message finishRequest; std::future<Message> failedFinish;
        Check(client.TrySubmit(server.Address(), finishRequest, failedFinish, {}, {}, target, {}, [] {
            throw std::runtime_error("private stage failed");
        }), "submit failing finish");
        rejected = false;
        try { (void)failedFinish.get(); }
        catch (const std::runtime_error &e) { rejected = std::string(e.what()) == "private stage failed"; }
        Check(rejected, "private stage failure was not delivered to its request");
        Check(client.Call(server.Address(),{}).buffers.size() == 2, "default receive regressed");
        // Per-request maps must survive asynchronous submission independently
        // of the service default and other in-flight requests.
        std::atomic<int> placements{0};
        std::vector<std::future<Message>> placed(8);
        for (int i = 0; i < 8; ++i) {
            Message request;
            Check(client.TrySubmit(server.Address(), request, placed[i], {}, {}, {},
                [&, destination = i % 2 ? gpu : -1](const Bytes &metadata, const std::vector<size_t> &sizes) {
                    Check(metadata == Bytes{19} && sizes.size() == 2, "per-call placement metadata");
                    ++placements; return std::vector<int>(sizes.size(), destination);
                }), "per-call placement submit");
        }
        for (int i = 0; i < 8; ++i) {
            auto value = placed[i].get();
            Check(value.buffers[0].Device() == (i % 2 ? gpu : -1), "per-call placement device");
            std::vector<unsigned char> got(bytes.size()); value.buffers[0].Read(got.data(), 0, got.size());
            Check(got == bytes, "per-call placement bytes");
        }
        Check(placements == 8, "per-call placement lost or reused");
        reply = {};
        Message empty{{0}, {}}; std::future<Message> emptyResult;
        Check(client.TrySubmit(server.Address(),empty,emptyResult,{}, {},[](const Bytes &,const std::vector<size_t> &sizes) {
            Check(sizes == std::vector<size_t>{0,0}, "empty wire buffers");
            return std::vector<std::vector<Buffer>>(2);
        }), "empty target submit");
        Check(emptyResult.get().buffers.empty(), "empty targets must contain no spans");
        // Cancellation after target reservation must drain before the caller
        // can reuse the pages, even if it drops its future/receiver capture.
        std::promise<Message> delayed;
        std::atomic<bool> entered{false};
        Service slow(o);
        slow.StartAsync("127.0.0.1:0", [&](Message) { entered = true; return delayed.get_future(); });
        Budget cancelledPages(1); auto reserved = cancelledPages.Reserve(1);
        auto signal = std::make_shared<Cancellation>();
        Message cancelRequest; std::future<Message> cancelled;
        Check(client.TrySubmit(slow.Address(),cancelRequest,cancelled,signal,{},
            [reserved,host](const Bytes &,const std::vector<size_t> &) {
                return std::vector<std::vector<Buffer>>{{host.WithLease(reserved)}};
            }), "cancel submit");
        reserved.reset();
        for (int i = 0; !entered && i < 3000; ++i) std::this_thread::sleep_for(1ms);
        Check(entered && cancelledPages.Used() == 1, "reservation not retained while waiting");
        signal->Cancel();
        Check(cancelled.wait_for(3s) == std::future_status::ready, "target cancellation stalled");
        rejected = false; try { (void)cancelled.get(); } catch (const std::exception &) { rejected = true; }
        Check(rejected, "cancelled target succeeded");
        delayed.set_value({}); slow.Stop();
        for (int i = 0; cancelledPages.Used() && i < 3000; ++i) std::this_thread::sleep_for(1ms);
        Check(cancelledPages.Used() == 0, "cancelled reservation leaked");
        client.Stop(); server.Stop();
        Check(weak.expired() && pages.Used() == 0, "target lease leaked");
        std::cout << "FastKV receive targets: fragmented/mixed placement, validation, leases and fallback PASS\n";
    } catch (const std::exception &e) { std::cerr << e.what() << '\n'; return 1; }
}
