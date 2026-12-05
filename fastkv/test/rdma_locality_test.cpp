#include "fastkv/fastkv.h"
#include <atomic>
#include <chrono>
#include <cstring>
#include <iostream>
#include <thread>
#include <vector>

using namespace fastkv;

static void Check(bool ok, const char *why) {
    if (!ok) throw std::runtime_error(why);
}

static Buffer MakePattern(size_t bytes, int device, uint8_t seed) {
    auto b = Buffer::Allocate(bytes, device);
    std::vector<uint8_t> host(std::min(bytes, size_t(4 << 20)));
    for (size_t off = 0; off < bytes;) {
        const size_t n = std::min(host.size(), bytes - off);
        for (size_t i = 0; i < n; ++i)
            host[i] = uint8_t(((off + i) * 131 + seed) & 0xff);
        b.Write(host.data(), off, n);
        off += n;
    }
    return b;
}

static void VerifyPattern(const Buffer &b, uint8_t seed) {
    std::vector<uint8_t> host(std::min(b.Size(), size_t(4 << 20)));
    for (size_t off = 0; off < b.Size();) {
        const size_t n = std::min(host.size(), b.Size() - off);
        b.Read(host.data(), off, n);
        for (size_t i = 0; i < n; ++i) {
            const uint8_t exp = uint8_t(((off + i) * 131 + seed) & 0xff);
            if (host[i] != exp)
                throw std::runtime_error("byte mismatch at offset " + std::to_string(off + i));
        }
        off += n;
    }
}

static void TestBudgetDecoupling(Transport transport) {
    Options o;
    o.transport = transport;
    o.maxInflightBytes = 2 << 20;
    o.maxPayloadBytes = 8 << 20;
    o.workers = 2;
    Service server(o), client(o);
    auto src = MakePattern(5 << 20, -1, 41);
    server.Start("127.0.0.1:0", [src](const Message &) { return Message{{7}, {src}}; });
    auto dst = Buffer::Allocate(5 << 20, -1);
    Message req{{1}, {}};
    std::future<Message> fut;
    Check(client.TrySubmit(server.Address(), req, fut, {}, {},
        [dst](const Bytes &, const std::vector<size_t> &sizes) {
            Check(sizes.size() == 1 && sizes[0] == (5u << 20), "unexpected size");
            return std::vector<std::vector<Buffer>>{{dst.Slice(0, 2 << 20), dst.Slice(2 << 20, 3 << 20)}};
        }), "budget decoupled submit failed");
    auto reply = fut.get();
    Check(reply.buffers.size() == 2, "expected 2 spans");
    VerifyPattern(dst, 41);
    client.Stop();
    server.Stop();
    std::cout << "Budget decoupling (maxPayloadBytes > maxInflightBytes) PASS\n";
}

static void TestCrossRailAndFallback(const std::vector<std::string> &devs, int srcGpu, int dstGpu,
                                     bool crossRail, bool asymmetric) {
    Options so, co;
    so.transport = co.transport = Transport::Rdma;
    so.rdmaDevices = devs;
    co.rdmaDevices = asymmetric && devs.size() >= 4
        ? std::vector<std::string>{devs[0], devs[2]}
        : devs;
    so.rdmaCrossRail = co.rdmaCrossRail = crossRail;
    so.workers = co.workers = 4;
    so.maxPayloadBytes = co.maxPayloadBytes = 128 << 20;
    so.maxInflightBytes = co.maxInflightBytes = 256 << 20;

    Service server(so), client(co);
    const size_t bytes = 16 << 20;
    auto src = MakePattern(bytes, srcGpu, crossRail ? 19 : 73);
    server.Start("127.0.0.1:0", [src](const Message &m) { return Message{m.metadata, {src}}; });

    auto dst = Buffer::Allocate(bytes, dstGpu);
    Message req{{1}, {}};
    std::future<Message> fut;
    Check(client.TrySubmit(server.Address(), req, fut, {}, {},
        [dst, bytes](const Bytes &, const std::vector<size_t> &sizes) {
            Check(sizes.size() == 1 && sizes[0] == bytes, "unexpected payload size");
            return std::vector<std::vector<Buffer>>{{dst.Slice(bytes / 2, bytes / 2), dst.Slice(0, bytes / 2)}};
        }), "cross-rail submit failed");
    auto reply = fut.get();
    Check(reply.buffers.size() == 2, "expected 2 scattered spans");
    // Reconstruct in wire order: first half was written at dst[bytes/2..], second half at dst[0..bytes/2]
    std::vector<uint8_t> flat(bytes);
    dst.Read(flat.data(), bytes / 2, bytes / 2);
    dst.Read(flat.data() + bytes / 2, 0, bytes / 2);
    const uint8_t seed = crossRail ? 19 : 73;
    for (size_t i = 0; i < bytes; ++i) {
        const uint8_t exp = uint8_t((i * 131 + seed) & 0xff);
        if (flat[i] != exp)
            throw std::runtime_error("cross-rail data mismatch at " + std::to_string(i));
    }
    client.Stop();
    server.Stop();
    std::cout << "RDMA GPU" << srcGpu << "->GPU" << dstGpu
              << " crossRail=" << crossRail << " asymmetric=" << asymmetric << " PASS\n";
}

static void RunMultiNicBench(const std::vector<std::string> &devs, bool crossRail, bool serializePerDevice) {
    Options o;
    o.transport = Transport::Rdma;
    o.rdmaDevices = devs;
    o.rdmaCrossRail = crossRail;
    o.rdmaSerializePerDevice = serializePerDevice;
    o.workers = 8;
    o.maxActiveRequests = 16;
    o.maxPayloadBytes = 512 << 20;
    o.maxInflightBytes = 4ULL << 30;
    // Zero device staging budget on sender forces direct zero-copy GPU MR registration (matching paged KV).
    Options so = o;
    for (int g = 0; g < 8; ++g) so.deviceBufferBytes[g] = 0;

    Service server(so), client(o);
    const size_t bytes = 512 << 20;
    std::vector<Buffer> srcs;
    const int srcGpus[4] = {0, 2, 4, 6};
    for (int k = 0; k < 4; ++k)
        srcs.push_back(MakePattern(bytes, srcGpus[k], uint8_t(10 + k)));
    server.Start("127.0.0.1:0", [&](const Message &m) {
        int idx = m.metadata.at(0);
        return Message{m.metadata, {srcs.at(idx)}};
    });

    // Cross-NUMA src->dst pairs: G0->G4, G2->G6, G4->G0, G6->G2
    const int dstGpus[4] = {4, 6, 0, 2};
    std::vector<Buffer> dsts;
    for (int k = 0; k < 4; ++k) dsts.push_back(Buffer::Allocate(bytes, dstGpus[k]));

    // Warm up 4 simultaneous connections & cached MRs
    {
        std::vector<std::future<Message>> wf(4);
        for (int k = 0; k < 4; ++k) {
            Message req{{uint8_t(k)}, {}};
            Check(client.TrySubmit(server.Address(), req, wf[k], {}, {},
                [&, k](const Bytes &, const std::vector<size_t> &) {
                    return std::vector<std::vector<Buffer>>{{dsts[k]}};
                }), "warmup submit");
        }
        for (int k = 0; k < 4; ++k) (void)wf[k].get();
    }

    // 1. Disjoint 4-NIC cross-NUMA burst (2 iterations for steady timing)
    double totalBytes = 0, totalSec = 0;
    for (int iter = 0; iter < 2; ++iter) {
        auto t0 = std::chrono::steady_clock::now();
        std::vector<std::future<Message>> futs(4);
        for (int k = 0; k < 4; ++k) {
            Message req{{uint8_t(k)}, {}};
            Check(client.TrySubmit(server.Address(), req, futs[k], {}, {},
                [&, k](const Bytes &, const std::vector<size_t> &) {
                    return std::vector<std::vector<Buffer>>{{dsts[k]}};
                }), "parallel 4-nic submit");
        }
        for (int k = 0; k < 4; ++k) (void)futs[k].get();
        totalSec += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        totalBytes += 4.0 * bytes;
    }
    for (int k = 0; k < 4; ++k) VerifyPattern(dsts[k], uint8_t(10 + k));
    const double gbps4 = totalBytes / (totalSec * 1e9);

    auto runBurst = [&](bool singleGpu) -> std::pair<double, double> {
        std::vector<Buffer> bDsts;
        for (int k = 0; k < 4; ++k) bDsts.push_back(Buffer::Allocate(bytes, singleGpu ? 0 : (k % 2)));
        {
            std::vector<std::future<Message>> wf(4);
            for (int k = 0; k < 4; ++k) {
                Message req{{uint8_t(2 + (k % 2))}, {}};
                Check(client.TrySubmit(server.Address(), req, wf[k], {}, {},
                    [&, k](const Bytes &, const std::vector<size_t> &) {
                        return std::vector<std::vector<Buffer>>{{bDsts[k]}};
                    }), "burst warmup");
            }
            for (int k = 0; k < 4; ++k) (void)wf[k].get();
        }
        double wallSec = 0, ttftSumMs = 0;
        for (int iter = 0; iter < 2; ++iter) {
            auto t0 = std::chrono::steady_clock::now();
            std::vector<std::future<Message>> sfuts(4);
            std::vector<std::thread> waiters;
            std::atomic<int64_t> ttftUs{0};
            for (int k = 0; k < 4; ++k) {
                Message req{{uint8_t(2 + (k % 2))}, {}};
                Check(client.TrySubmit(server.Address(), req, sfuts[k], {}, {},
                    [&, k](const Bytes &, const std::vector<size_t> &) {
                        return std::vector<std::vector<Buffer>>{{bDsts[k]}};
                    }), "burst submit");
            }
            for (int k = 0; k < 4; ++k) {
                waiters.emplace_back([&, k, t0]() {
                    (void)sfuts[k].get();
                    ttftUs.fetch_add(std::chrono::duration_cast<std::chrono::microseconds>(
                        std::chrono::steady_clock::now() - t0).count());
                });
            }
            for (auto &w : waiters) w.join();
            wallSec += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            ttftSumMs += (ttftUs.load() / 4.0) / 1000.0;
        }
        for (int k = 0; k < 4; ++k) VerifyPattern(bDsts[k], uint8_t(10 + 2 + (k % 2)));
        return {(2.0 * 4.0 * bytes) / (wallSec * 1e9), ttftSumMs / 2.0};
    };

    auto [g01Gbps, g01Ttft] = runBurst(false);
    auto [g0Gbps, g0Ttft] = runBurst(true);

    std::cout << "[crossRail=" << crossRail << " serPerDev=" << serializePerDevice << "] "
              << "4-NIC=" << gbps4 << " GB/s | "
              << "4x->G0/G1=" << g01Gbps << " GB/s (TTFT " << g01Ttft << " ms) | "
              << "4x->G0=" << g0Gbps << " GB/s (TTFT " << g0Ttft << " ms) PASS\n";
    client.Stop();
    server.Stop();
}

static void TestMultiNicAndSameNicScheduling(const std::vector<std::string> &devs) {
    RunMultiNicBench(devs, false, false);
    RunMultiNicBench(devs, true, false);
    RunMultiNicBench(devs, true, true);
}

int main(int argc, char **argv) {
    try {
        TestBudgetDecoupling(Transport::Tcp);
        if (argc > 1 && std::string(argv[1]) == "--rdma-multi") {
            std::vector<std::string> devs;
            for (int i = 2; i < argc; ++i) devs.emplace_back(argv[i]);
            Check(devs.size() >= 4, "need 4 RDMA devices");
            TestBudgetDecoupling(Transport::Rdma);
            TestCrossRailAndFallback(devs, 0, 4, true, false);
            TestCrossRailAndFallback(devs, 0, 4, false, false);
            TestCrossRailAndFallback(devs, 0, 4, true, true);
            TestCrossRailAndFallback(devs, 4, 0, true, false);
            TestMultiNicAndSameNicScheduling(devs);
        }
        return 0;
    } catch (const std::exception &e) {
        std::cerr << "FAIL: " << e.what() << "\n";
        return 1;
    }
}
