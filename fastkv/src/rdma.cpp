#include "internal.h"
#include <algorithm>
#include <array>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <set>
#include <utility>
#ifdef FASTKV_CUDA
#include <cuda_runtime_api.h>
#endif
#ifdef FASTKV_RDMA
#include <infiniband/verbs.h>
#endif

namespace fastkv {
#ifndef FASTKV_RDMA
bool RdmaAvailable() {
    return false;
}
std::unique_ptr<RdmaConnection> ConnectRdma(const Socket &, const Options &, Deadline, bool, RdmaWire) {
    throw std::runtime_error("FastKV was built without libibverbs transport");
}
#else
namespace {
constexpr uint32_t Done = 0x52444d41;
constexpr uint32_t MeshMagic = 0x4d455348;
std::atomic<uint64_t> identities{1};

struct Device {
    std::string name;
    ibv_context *context = nullptr;
    ibv_pd *pd = nullptr;
    uint8_t probeBytes[64]{};
    ibv_mr *probeMr = nullptr;
    const uint64_t id = identities.fetch_add(1);
    const std::string registrationKey = "verbs:" + std::to_string(id);
    const std::string sourceKey = registrationKey + ":source";
    ~Device() {
        if (probeMr)
            ibv_dereg_mr(probeMr);
        if (pd)
            ibv_dealloc_pd(pd);
        if (context)
            ibv_close_device(context);
    }
};
std::mutex deviceMutex;
std::map<std::string, std::weak_ptr<Device>> deviceCache;
std::shared_ptr<Device> OpenDevice(ibv_device *device) {
    const std::string name = ibv_get_device_name(device);
    std::lock_guard<std::mutex> lock(deviceMutex);
    auto &cached = deviceCache[name];
    if (auto existing = cached.lock())
        return existing;
    auto result = std::make_shared<Device>();
    result->name = name;
    result->context = ibv_open_device(device);
    Require(result->context, "FastKV: open RDMA device failed");
    result->pd = ibv_alloc_pd(result->context);
    Require(result->pd, "FastKV: allocate protection domain failed");
    result->probeMr = ibv_reg_mr(result->pd, result->probeBytes, sizeof(result->probeBytes),
                                 IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE);
    Require(result->probeMr, "FastKV: register RDMA probe buffer failed");
    cached = result;
    return result;
}

struct ReachKey {
    std::string localDevice;
    std::array<uint8_t, 16> peerGid{};
    bool operator<(const ReachKey &o) const {
        if (localDevice != o.localDevice)
            return localDevice < o.localDevice;
        return peerGid < o.peerGid;
    }
};
std::mutex reachMutex;
std::map<ReachKey, bool> reachCache;
int LookupReachable(const std::string &localDevice, const ibv_gid &peerGid) {
    ReachKey key;
    key.localDevice = localDevice;
    std::memcpy(key.peerGid.data(), peerGid.raw, 16);
    std::lock_guard<std::mutex> lock(reachMutex);
    auto it = reachCache.find(key);
    return it == reachCache.end() ? -1 : (it->second ? 1 : 0);
}
void StoreReachable(const std::string &localDevice, const ibv_gid &peerGid, bool ok) {
    ReachKey key;
    key.localDevice = localDevice;
    std::memcpy(key.peerGid.data(), peerGid.raw, 16);
    std::lock_guard<std::mutex> lock(reachMutex);
    reachCache[key] = ok;
}

struct Registration {
    std::shared_ptr<Device> device;
    ibv_mr *mr = nullptr;
    ~Registration() {
        if (mr)
            ibv_dereg_mr(mr);
    }
};

struct PeerDevice {
    uint32_t lid = 0, mtu = 0;
    ibv_gid gid{};
    uint64_t probeAddr = 0;
    uint32_t probeRkey = 0;
};

std::string PciPath(const std::string &path) {
    char *resolved = realpath(path.c_str(), nullptr);
    if (!resolved)
        return {};
    std::string result(resolved);
    free(resolved);
    return result;
}
size_t CommonPath(const std::string &a, const std::string &b) {
    size_t last = 0;
    for (size_t i = 0; i < std::min(a.size(), b.size()) && a[i] == b[i]; ++i)
        if (a[i] == '/')
            last = i;
    return last;
}

struct DeviceRail {
    std::string pciPath;
    std::shared_ptr<Device> device;
    int port = 1, gidIndex = 0;
    uint16_t localLid = 0;
    uint32_t localMtu = 0;
    ibv_gid localGid{};

    bool HasAttachment(const Buffer &buffer) const {
        return buffer.HasAttachment(device->registrationKey);
    }
    std::shared_ptr<Registration> Register(const Buffer &buffer, bool optionalSource = false) const {
        const auto &key = optionalSource ? device->sourceKey : device->registrationKey;
        auto value = buffer.Attachment(key, [d = device, optionalSource](void *p, size_t n) {
            auto reg = std::make_shared<Registration>();
            reg->device = d;
            // GPU peer memory needs a writable local pin even for a source-only
            // MR. The send side never advertises remote access to this backing.
            const int flags = IBV_ACCESS_LOCAL_WRITE |
                              (optionalSource ? 0 : (IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ));
            reg->mr = ibv_reg_mr(d->pd, p, std::max(size_t(1), n), flags);
            // Cache an optional failure as well. All slices on this physical
            // slab can then use send windows without retrying MR creation.
            Require(optionalSource || reg->mr,
                    "FastKV: ibv_reg_mr failed (check memlock and GPU peer-memory support)");
            return reg;
        });
        auto registration = std::static_pointer_cast<Registration>(value);
        return registration->mr ? registration : nullptr;
    }
};

struct QpLink {
    size_t localRail = 0, remoteRail = 0;
    const DeviceRail *rail = nullptr;
    ibv_cq *cq = nullptr;
    ibv_qp *qp = nullptr;
    uint32_t qpn = 0, psn = 0;
    size_t outstanding = 0;
    uint64_t nextId = 1;
    bool usable = false;

    void Close() noexcept {
        if (qp) {
            ibv_qp_attr attr{};
            attr.qp_state = IBV_QPS_ERR;
            ibv_modify_qp(qp, &attr, IBV_QP_STATE);
            ibv_destroy_qp(qp);
            qp = nullptr;
        }
        if (cq) {
            ibv_destroy_cq(cq);
            cq = nullptr;
        }
        outstanding = 0;
        usable = false;
    }
    ~QpLink() { Close(); }

    void Create(const DeviceRail &r, size_t localIdx, size_t remoteIdx) {
        rail = &r;
        localRail = localIdx;
        remoteRail = remoteIdx;
        cq = ibv_create_cq(r.device->context, 128, nullptr, nullptr, 0);
        Require(cq, "FastKV: create CQ failed");
        ibv_qp_init_attr init{};
        init.send_cq = cq;
        init.recv_cq = cq;
        init.qp_type = IBV_QPT_RC;
        init.cap.max_send_wr = 64;
        init.cap.max_recv_wr = 1;
        init.cap.max_send_sge = 1;
        init.cap.max_recv_sge = 1;
        qp = ibv_create_qp(r.device->pd, &init);
        Require(qp, "FastKV: create RC QP failed");
        ibv_qp_attr attr{};
        attr.qp_state = IBV_QPS_INIT;
        attr.port_num = r.port;
        attr.pkey_index = 0;
        attr.qp_access_flags = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ;
        Require(!ibv_modify_qp(qp, &attr,
                               IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS),
                "FastKV: QP INIT failed");
        qpn = qp->qp_num;
        psn = uint32_t((r.device->id * 2654435761ULL) ^ ((localIdx + 1) * 1315423911ULL) ^
                       ((remoteIdx + 1) * 2654435769ULL) ^
                       std::chrono::steady_clock::now().time_since_epoch().count()) &
              0xffffff;
    }

    void Connect(const PeerDevice &peer, uint32_t peerQpn, uint32_t peerPsn) {
        Require(peer.mtu >= IBV_MTU_256 && peer.mtu <= IBV_MTU_4096 && peerQpn,
                "FastKV: invalid RDMA peer metadata");
        ibv_qp_attr attr{};
        attr.qp_state = IBV_QPS_RTR;
        attr.path_mtu = ibv_mtu(std::min(rail->localMtu, peer.mtu));
        attr.dest_qp_num = peerQpn;
        attr.rq_psn = peerPsn;
        attr.max_dest_rd_atomic = 1;
        attr.min_rnr_timer = 12;
        attr.ah_attr.dlid = peer.lid;
        attr.ah_attr.port_num = rail->port;
        attr.ah_attr.is_global = 1;
        attr.ah_attr.grh.dgid = peer.gid;
        attr.ah_attr.grh.sgid_index = rail->gidIndex;
        attr.ah_attr.grh.hop_limit = 64;
        Require(!ibv_modify_qp(qp, &attr,
                               IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN |
                                   IBV_QP_RQ_PSN | IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER),
                "FastKV: QP RTR failed");
        attr = {};
        attr.qp_state = IBV_QPS_RTS;
        attr.timeout = 14;
        attr.retry_cnt = 7;
        attr.rnr_retry = 7;
        attr.sq_psn = psn;
        attr.max_rd_atomic = 1;
        Require(!ibv_modify_qp(qp, &attr,
                               IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT | IBV_QP_RNR_RETRY |
                                   IBV_QP_SQ_PSN | IBV_QP_MAX_QP_RD_ATOMIC),
                "FastKV: QP RTS failed");
    }

    void Poll(const Socket &socket, Deadline deadline, bool drain) {
        while (outstanding) {
            socket.CheckRunning(deadline);
            ibv_wc completions[32];
            int count = ibv_poll_cq(cq, 32, completions);
            Require(count >= 0, "FastKV: ibv_poll_cq failed");
            for (int i = 0; i < count; ++i) {
                if (completions[i].status != IBV_WC_SUCCESS)
                    throw std::runtime_error(std::string("FastKV RDMA completion: ") +
                                             ibv_wc_status_str(completions[i].status));
                Require(outstanding > 0, "FastKV: unexpected RDMA completion");
                --outstanding;
            }
            if (count && !drain)
                return;
            Require(std::chrono::steady_clock::now() < deadline, "FastKV: RDMA deadline exceeded");
            if (!count)
                std::this_thread::sleep_for(std::chrono::microseconds(20));
        }
    }
};

std::unique_ptr<DeviceRail> CreateDeviceRail(const std::string &name, const Options &o) {
    auto rail = std::make_unique<DeviceRail>();
    rail->port = o.rdmaPort;
    int count = 0;
    ibv_device **list = ibv_get_device_list(&count);
    Require(list, "FastKV: enumerate RDMA devices failed");
    std::unique_ptr<ibv_device *, decltype(&ibv_free_device_list)> guard(list, ibv_free_device_list);
    std::string selected;
    for (int i = 0; i < count; ++i)
        if (name.empty() || name == ibv_get_device_name(list[i])) {
            rail->device = OpenDevice(list[i]);
            selected = ibv_get_device_name(list[i]);
            break;
        }
    Require(bool(rail->device), "FastKV: RDMA device unavailable");
    rail->pciPath = PciPath("/sys/class/infiniband/" + selected + "/device");
    ibv_port_attr port{};
    Require(!ibv_query_port(rail->device->context, o.rdmaPort, &port) && port.state == IBV_PORT_ACTIVE,
            "FastKV: RDMA port is not active");
    rail->gidIndex = o.gidIndex;
    if (rail->gidIndex < 0) {
        rail->gidIndex = 0;
        if (port.link_layer == IBV_LINK_LAYER_ETHERNET) {
            rail->gidIndex = -1;
            for (int i = 0; i < port.gid_tbl_len; ++i) {
                ibv_gid gid{};
                if (ibv_query_gid(rail->device->context, o.rdmaPort, i, &gid))
                    continue;
                std::ifstream f("/sys/class/infiniband/" + selected + "/ports/" +
                                std::to_string(o.rdmaPort) + "/gid_attrs/types/" + std::to_string(i));
                std::string type;
                std::getline(f, type);
                if (type == "RoCE v2" && gid.raw[10] == 0xff && gid.raw[11] == 0xff) {
                    rail->gidIndex = i;
                    break;
                }
            }
            Require(rail->gidIndex >= 0, "FastKV: no IPv4 RoCE-v2 GID; configure gidIndex explicitly");
        }
    }
    Require(!ibv_query_gid(rail->device->context, o.rdmaPort, rail->gidIndex, &rail->localGid),
            "FastKV: query GID failed");
    rail->localLid = port.lid;
    rail->localMtu = port.active_mtu;
    return rail;
}

class Connection final : public RdmaConnection {
  public:
    std::vector<std::unique_ptr<DeviceRail>> localRails;
    size_t remoteRailCount = 0;
    // Row-major N * M links: links[i * remoteRailCount + j] connects local i -> remote j.
    std::vector<std::unique_ptr<QpLink>> links;
    RdmaWire wire = RdmaWire::Mesh;
    bool peerCanReachAllLocal = false;
    uint32_t anyPeerCanReachLocalMask = 0;
    std::vector<Buffer> held;
    using Registrations = std::vector<std::shared_ptr<Registration>>;
    struct SendWindow {
        Buffer buffer;
        Registrations regs;
        size_t used = 0;
    };
    // A failed send keeps its local DMA sources alive through QP teardown.
    std::map<int, SendWindow> sendWindows;
    mutable std::mutex deviceRailsMutex;
    mutable std::map<int, std::vector<size_t>> deviceRails;

    QpLink *Link(size_t i, size_t j) const {
        if (i >= localRails.size() || j >= remoteRailCount)
            return nullptr;
        return links[i * remoteRailCount + j].get();
    }

    const std::vector<size_t> &LocalRails(const Buffer &buffer) const {
        const int device = buffer.Kind() == MemoryKind::Cuda ? buffer.Device() : -1;
        std::lock_guard<std::mutex> lock(deviceRailsMutex);
        auto found = deviceRails.find(device);
        if (found != deviceRails.end())
            return found->second;
        std::vector<size_t> selected;
        std::string path;
#ifdef FASTKV_CUDA
        char address[32]{};
        if (device >= 0 && cudaDeviceGetPCIBusId(address, sizeof(address), device) == cudaSuccess) {
            for (char &c : address)
                if (c >= 'A' && c <= 'F')
                    c += 'a' - 'A';
            path = PciPath(std::string("/sys/bus/pci/devices/") + address);
        }
#endif
        size_t best = 0;
        for (size_t i = 0; i < localRails.size(); ++i) {
            size_t locality = path.empty() ? 0 : CommonPath(path, localRails[i]->pciPath);
            if (locality > best) {
                selected.clear();
                best = locality;
            }
            if (locality == best)
                selected.push_back(i);
        }
        // Host transfers stripe over all rails. Unknown GPU topology does too.
        return deviceRails.emplace(device, std::move(selected)).first->second;
    }

    ~Connection() override {
        // Destroy every QP before releasing any receive allocation. On error,
        // posted writes must not outlive the MR or touch a recycled slot.
        for (auto &link : links)
            if (link)
                link->Close();
        held.clear();
    }

    void Complete() override {
        for (auto &link : links)
            if (link)
                Require(!link->outstanding, "FastKV: incomplete RDMA operation");
        held.clear();
    }

    bool Registered(const Buffer &buffer, uint32_t localMask) const {
        for (size_t i = 0; i < localRails.size(); ++i)
            if ((localMask & (uint32_t(1) << i)) && !localRails[i]->HasAttachment(buffer))
                return false;
        return true;
    }

    Registrations RegisterMask(const Buffer &source, uint32_t localMask, bool optionalSource = false) const {
        Registrations regs(localRails.size());
        for (size_t i = 0; i < localRails.size(); ++i) {
            if (!(localMask & (uint32_t(1) << i)))
                continue;
            regs[i] = localRails[i]->Register(source, optionalSource);
            if (!regs[i])
                return {};
        }
        return regs;
    }

    void Drain(const Socket &socket, Deadline deadline) {
        for (auto &link : links)
            if (link && link->outstanding)
                link->Poll(socket, deadline, true);
        for (auto &item : sendWindows)
            item.second.used = 0;
    }

    SendWindow &Window(int device, uint32_t localMask, BufferPool &pool, const Socket &socket,
                       Deadline deadline) {
        auto found = sendWindows.find(device);
        if (found == sendWindows.end()) {
            const size_t bytes = std::min(size_t(16) << 20, pool.Limit(device));
            Buffer buffer;
            for (;;) {
                socket.CheckRunning(deadline);
                try {
                    buffer = pool.Acquire(bytes, device);
                    break;
                } catch (const CapacityBusy &) {
                    // A small pool can be shared by several devices/connections.
                    // Drain and release our own leases before waiting on another.
                    if (!sendWindows.empty()) {
                        Drain(socket, deadline);
                        sendWindows.clear();
                    } else {
                        pool.WaitForRelease();
                    }
                }
            }
            Registrations regs(localRails.size());
            found = sendWindows.emplace(device, SendWindow{std::move(buffer), std::move(regs), 0}).first;
        }
        auto &win = found->second;
        for (size_t i = 0; i < localRails.size(); ++i) {
            if ((localMask & (uint32_t(1) << i)) && !win.regs[i])
                win.regs[i] = localRails[i]->Register(win.buffer);
        }
        return win;
    }

    struct Remote {
        uint64_t address = 0, size = 0;
        uint32_t preferredMask = 0;
        std::vector<uint32_t> keys;
    };

    std::vector<std::pair<size_t, size_t>> SelectLinks(const std::vector<size_t> &srcRails,
                                                       const Remote &rem) const {
        std::vector<std::pair<size_t, size_t>> chosen;
        // Tier 1a: matching index (k, k) that is local on both ends (covers GPU->same-switch GPU,
        // Host->GPU without spreading across other NICs, GPU->Host, and Host->Host full striping).
        for (size_t i : srcRails) {
            if (i < remoteRailCount && (rem.preferredMask & (uint32_t(1) << i)) && rem.keys[i]) {
                auto *link = Link(i, i);
                if (link && link->usable)
                    chosen.emplace_back(i, i);
            }
        }
        if (!chosen.empty())
            return chosen;
        // Tier 1b: cross-rail both-local (PIX/PXB on sender AND PIX/PXB on receiver).
        for (size_t i : srcRails) {
            for (size_t j = 0; j < remoteRailCount; ++j) {
                if (!(rem.preferredMask & (uint32_t(1) << j)) || !rem.keys[j])
                    continue;
                auto *link = Link(i, j);
                if (link && link->usable)
                    chosen.emplace_back(i, j);
            }
        }
        if (!chosen.empty())
            return chosen;
        // Tier 2: rail-isolated fallback preserving receiver PCIe locality.
        for (size_t j = 0; j < remoteRailCount; ++j) {
            if (!(rem.preferredMask & (uint32_t(1) << j)) || !rem.keys[j])
                continue;
            if (j < localRails.size()) {
                auto *diag = Link(j, j);
                if (diag && diag->usable) {
                    chosen.emplace_back(j, j);
                    continue;
                }
            }
            for (size_t i = 0; i < localRails.size(); ++i) {
                auto *link = Link(i, j);
                if (link && link->usable) {
                    chosen.emplace_back(i, j);
                    break;
                }
            }
        }
        if (!chosen.empty())
            return chosen;
        // Tier 3: sender-local fallback.
        for (size_t i : srcRails) {
            for (size_t j = 0; j < remoteRailCount; ++j) {
                if (!rem.keys[j])
                    continue;
                auto *link = Link(i, j);
                if (link && link->usable)
                    chosen.emplace_back(i, j);
            }
        }
        if (!chosen.empty())
            return chosen;
        // Tier 4: any usable link with a valid remote key.
        for (size_t i = 0; i < localRails.size(); ++i) {
            for (size_t j = 0; j < remoteRailCount; ++j) {
                if (!rem.keys[j])
                    continue;
                auto *link = Link(i, j);
                if (link && link->usable)
                    chosen.emplace_back(i, j);
            }
        }
        Require(!chosen.empty(), "FastKV: no usable RDMA link for destination");
        return chosen;
    }

    void Send(const Socket &socket, const std::vector<Buffer> &payloads,
              const std::vector<size_t> &spanSizes, BufferPool &windows, Deadline deadline) override {
        held.insert(held.end(), payloads.begin(), payloads.end());
        auto bytes = socket.ReceiveFrame(32 << 20, deadline);
        Reader reader(bytes);
        Require(reader.U32() == spanSizes.size() && reader.U32() == remoteRailCount,
                "FastKV: RDMA destination shape mismatch");
        std::vector<Remote> remote;
        remote.reserve(spanSizes.size());
        for (size_t size : spanSizes) {
            Remote target;
            target.address = reader.U64();
            target.size = reader.U64();
            target.preferredMask = wire == RdmaWire::Classic ? (uint32_t(1) << remoteRailCount) - 1 : reader.U32();
            Require(target.size == size, "FastKV: RDMA destination size mismatch");
            target.keys.reserve(remoteRailCount);
            for (size_t j = 0; j < remoteRailCount; ++j)
                target.keys.push_back(reader.U32());
            remote.push_back(std::move(target));
        }
        reader.End();

        uint64_t total = 0, sequence = 0;
        auto post = [&](const Buffer &source, size_t localOffset, size_t b, size_t offset, uint32_t n,
                        const std::vector<std::pair<size_t, size_t>> &selected,
                        const Registrations &regs) {
            const auto [localIdx, remoteIdx] = selected[sequence++ % selected.size()];
            auto &link = *Link(localIdx, remoteIdx);
            if (link.outstanding >= 32)
                link.Poll(socket, deadline, false);
            ibv_sge sge{};
            sge.addr = uint64_t(reinterpret_cast<uintptr_t>(source.Data())) + localOffset;
            sge.length = n;
            sge.lkey = regs[localIdx]->mr->lkey;
            ibv_send_wr wr{}, *bad = nullptr;
            wr.wr_id = link.nextId++;
            wr.sg_list = &sge;
            wr.num_sge = 1;
            wr.opcode = IBV_WR_RDMA_WRITE;
            wr.send_flags = IBV_SEND_SIGNALED;
            Require(offset <= UINT64_MAX - remote[b].address, "FastKV: remote address overflow");
            wr.wr.rdma.remote_addr = remote[b].address + offset;
            wr.wr.rdma.rkey = remote[b].keys[remoteIdx];
            Require(!ibv_post_send(link.qp, &wr, &bad), "FastKV: ibv_post_send failed");
            ++link.outstanding;
            total += n;
        };

        struct Pending {
            size_t payload = 0, span = 0;
            size_t offset = 0, spanOffset = 0;
            uint32_t neededLocalMask = 0;
            Registrations direct;
        };
        std::vector<std::vector<std::pair<size_t, size_t>>> spanLinks(remote.size());
        std::deque<Pending> pending;
        size_t span = 0;
        for (size_t i = 0; i < payloads.size(); ++i) {
            const auto &payload = payloads[i];
            if (!payload.Size())
                continue;
            while (span < remote.size() && !remote[span].size)
                ++span;
            Pending work;
            work.payload = i;
            work.span = span;
            const auto &srcRails = LocalRails(payload);
            for (size_t left = payload.Size(); left;) {
                Require(span < remote.size() && remote[span].size && remote[span].size <= left,
                        "FastKV: invalid RDMA destination span");
                spanLinks[span] = SelectLinks(srcRails, remote[span]);
                for (const auto &pair : spanLinks[span])
                    work.neededLocalMask |= (uint32_t(1) << pair.first);
                left -= remote[span++].size;
            }
            // A zero device budget explicitly disallows transport-owned staging.
            if (payload.Kind() == MemoryKind::Host || !windows.Limit(payload.Device()) ||
                Registered(payload, work.neededLocalMask))
                work.direct = RegisterMask(payload, work.neededLocalMask);
            else if (payload.Preallocated())
                work.direct = RegisterMask(payload, work.neededLocalMask, true);
            pending.push_back(std::move(work));
        }

        // Give each payload a turn so different GPUs can issue DMA on their
        // local NICs concurrently. Copy an unregistered GPU source once per
        // window, independently of how the peer fragmented its destination.
        while (!pending.empty()) {
            auto work = std::move(pending.front());
            pending.pop_front();
            const auto &payload = payloads[work.payload];
            size_t n = payload.Size() - work.offset, local = work.offset;
            const Buffer *source = &payload;
            const Registrations *regs = &work.direct;
            if (work.direct.empty()) {
                auto &window = Window(payload.Device(), work.neededLocalMask, windows, socket, deadline);
                if (window.used == window.buffer.Size())
                    Drain(socket, deadline);
                n = std::min(n, window.buffer.Size() - window.used);
                local = window.used;
                window.buffer.CopyFromReady(payload, work.offset, local, n);
                window.used += n;
                source = &window.buffer;
                regs = &window.regs;
            } else {
                n = std::min(n, size_t(1) << 20);
            }
            for (size_t sent = 0; sent < n;) {
                const size_t left = size_t(remote[work.span].size) - work.spanOffset;
                const auto chunk = uint32_t(std::min({size_t(1) << 20, n - sent, left}));
                post(*source, local + sent, work.span, work.spanOffset, chunk, spanLinks[work.span], *regs);
                sent += chunk;
                work.spanOffset += chunk;
                if (work.spanOffset == remote[work.span].size) {
                    ++work.span;
                    work.spanOffset = 0;
                }
            }
            work.offset += n;
            if (work.offset < payload.Size())
                pending.push_back(std::move(work));
        }
        Drain(socket, deadline);
        sendWindows.clear();
        Writer done;
        done.U32(Done);
        done.U64(total);
        socket.SendFrame(done.bytes, deadline);
    }

    void Receive(const Socket &socket, const std::vector<Buffer> &buffers, Deadline deadline,
                 const std::function<std::shared_ptr<void>(uint64_t)> &acquireDevice = {}) override {
        held.insert(held.end(), buffers.begin(), buffers.end());
        Writer w;
        w.U32(uint32_t(buffers.size()));
        w.U32(uint32_t(localRails.size()));
        uint64_t total = 0;
        uint64_t deviceMask = 0;
        for (auto &b : buffers) {
            w.U64(uint64_t(reinterpret_cast<uintptr_t>(b.MutableData())));
            w.U64(b.Size());
            total += b.Size();
            uint32_t preferredMask = 0;
            if (b.Size()) {
                for (size_t idx : LocalRails(b))
                    preferredMask |= (uint32_t(1) << idx);
                if (b.Kind() == MemoryKind::Cuda && b.Device() >= 0 && b.Device() < 64)
                    deviceMask |= (uint64_t(1) << b.Device());
            }
            if (wire == RdmaWire::Mesh) w.U32(preferredMask);
            // When every remote rail can reach every local rail, only register on
            // the buffer's local rail(s), cutting MR registrations by N on decode.
            const uint32_t regMask = peerCanReachAllLocal ? preferredMask : anyPeerCanReachLocalMask;
            for (size_t j = 0; j < localRails.size(); ++j) {
                if (b.Size() && (regMask & (uint32_t(1) << j)))
                    w.U32(localRails[j]->Register(b)->mr->rkey);
                else
                    w.U32(0);
            }
        }
        // Acquire the per-GPU gate only after ready/MR prep is complete so the
        // next queued transfer can pipeline its handshake and start immediately.
        std::shared_ptr<void> deviceLease;
        if (acquireDevice && total > 0 && deviceMask)
            deviceLease = acquireDevice(deviceMask);
        socket.SendFrame(w.bytes, deadline);
        auto bytes = socket.ReceiveFrame(64, deadline);
        deviceLease.reset();
        Reader done(bytes);
        Require(done.U32() == Done && done.U64() == total, "FastKV: incomplete RDMA transfer");
        done.End();
        std::set<int> visible;
        for (auto &b : buffers)
            if (b.Kind() == MemoryKind::Cuda && visible.insert(b.Device()).second)
                b.MakeRemoteWritesVisible();
    }
};

RdmaWire DetectWire(const Bytes &frame) {
    Reader reader(frame);
    const uint32_t header = reader.U32();
    if (header == MeshMagic) return RdmaWire::Mesh;
    Require(header >= 1 && header <= 16, "FastKV: invalid RDMA handshake");
    return RdmaWire::Classic;
}

void WaitForPeerQps(const Socket &socket, Deadline deadline) {
    Writer ready;
    ready.U32(Done);
    socket.SendFrame(ready.bytes, deadline);
    const auto ack = socket.ReceiveFrame(64, deadline);
    Reader reader(ack);
    Require(reader.U32() == Done, "FastKV: peer QP not ready");
    reader.End();
}

void ConnectClassic(Connection &connection, const Socket &socket, Bytes peerFrame, Deadline deadline) {
    const size_t count = connection.localRails.size();
    std::vector<std::unique_ptr<QpLink>> diagonal;
    Writer offer;
    offer.U32(uint32_t(count));
    for (size_t i = 0; i < count; ++i) {
        auto &rail = *connection.localRails[i];
        auto link = std::make_unique<QpLink>();
        link->Create(rail, i, i);
        offer.U32(link->qpn);
        offer.U32(link->psn);
        offer.U32(rail.localLid);
        offer.U32(rail.localMtu);
        offer.Blob(rail.localGid.raw, 16);
        diagonal.push_back(std::move(link));
    }
    socket.SendFrame(offer.bytes, deadline);
    if (peerFrame.empty()) {
        peerFrame = socket.ReceiveFrame(16384, deadline);
        if (DetectWire(peerFrame) != RdmaWire::Classic) throw RdmaWireMismatch(RdmaWire::Mesh);
    }
    Reader peer(peerFrame);
    const size_t peers = peer.U32();
    Require(peers >= 1 && peers <= 16, "FastKV: invalid RDMA rail count");
    const size_t used = std::min(count, peers);
    connection.links.resize(used * used);
    connection.remoteRailCount = used;
    connection.anyPeerCanReachLocalMask = (uint32_t(1) << used) - 1;
    for (size_t i = 0; i < peers; ++i) {
        const auto qpn = peer.U32();
        const auto psn = peer.U32();
        PeerDevice endpoint;
        endpoint.lid = peer.U32();
        endpoint.mtu = peer.U32();
        auto gid = peer.Blob(16);
        Require(gid.size() == 16, "FastKV: malformed GID");
        std::memcpy(endpoint.gid.raw, gid.data(), 16);
        if (i < used) {
            diagonal[i]->Connect(endpoint, qpn, psn);
            diagonal[i]->usable = true;
            connection.links[i * used + i] = std::move(diagonal[i]);
        }
    }
    peer.End();
    diagonal.clear();
    connection.localRails.resize(used);
    WaitForPeerQps(socket, deadline);
}
} // namespace

bool RdmaAvailable() {
    int n = 0;
    auto **devices = ibv_get_device_list(&n);
    if (devices)
        ibv_free_device_list(devices);
    return n > 0;
}

std::unique_ptr<RdmaConnection> ConnectRdma(const Socket &socket, const Options &o, Deadline deadline,
                                            bool server, RdmaWire wire) {
    auto connection = std::make_unique<Connection>();
    std::vector<std::string> names = o.rdmaDevices;
    if (names.empty())
        names.emplace_back();
    Require(names.size() <= 16, "FastKV: too many RDMA rails");
    for (auto &name : names)
        connection->localRails.push_back(CreateDeviceRail(name, o));
    Bytes peerFrame;
    if (server) {
        peerFrame = socket.ReceiveFrame(16384, deadline);
        wire = DetectWire(peerFrame);
    }
    connection->wire = wire;
    if (wire == RdmaWire::Classic) {
        ConnectClassic(*connection, socket, std::move(peerFrame), deadline);
        return connection;
    }
    const size_t localN = connection->localRails.size();

    // Round 1: exchange local RDMA device GIDs and tiny host probe targets.
    {
        Writer w;
        w.U32(MeshMagic);
        w.U32(o.rdmaCrossRail ? 1u : 0u);
        w.U32(uint32_t(localN));
        for (auto &r : connection->localRails) {
            w.U32(r->localLid);
            w.U32(r->localMtu);
            w.Blob(r->localGid.raw, 16);
            w.U64(uint64_t(reinterpret_cast<uintptr_t>(r->device->probeBytes)));
            w.U32(r->device->probeMr->rkey);
        }
        socket.SendFrame(w.bytes, deadline);
    }
    std::vector<PeerDevice> peerDevices;
    bool peerCrossRail = false;
    {
        if (peerFrame.empty()) {
            peerFrame = socket.ReceiveFrame(16384, deadline);
            if (DetectWire(peerFrame) != RdmaWire::Mesh) throw RdmaWireMismatch(RdmaWire::Classic);
        }
        Reader r(peerFrame);
        Require(r.U32() == MeshMagic, "FastKV: incompatible RDMA handshake");
        peerCrossRail = r.U32() != 0;
        const size_t remoteM = r.U32();
        Require(remoteM > 0 && remoteM <= 16, "FastKV: invalid RDMA rail count");
        peerDevices.resize(remoteM);
        for (size_t j = 0; j < remoteM; ++j) {
            peerDevices[j].lid = r.U32();
            peerDevices[j].mtu = r.U32();
            auto gid = r.Blob(16);
            Require(gid.size() == 16, "FastKV: malformed GID");
            std::memcpy(peerDevices[j].gid.raw, gid.data(), 16);
            peerDevices[j].probeAddr = r.U64();
            peerDevices[j].probeRkey = r.U32();
        }
        r.End();
    }

    const bool useMesh = o.rdmaCrossRail && peerCrossRail && (localN > 1 || peerDevices.size() > 1);
    size_t N = localN, M = peerDevices.size();
    if (!useMesh) {
        const size_t used = std::min(N, M);
        connection->localRails.resize(used);
        peerDevices.resize(used);
        N = used;
        M = used;
    }
    connection->remoteRailCount = M;
    connection->links.resize(N * M);

    // Round 2: create QPs (N*M for mesh, N diagonal otherwise) and exchange QP numbers.
    {
        Writer w;
        w.U32(uint32_t(N));
        w.U32(uint32_t(M));
        for (size_t i = 0; i < N; ++i) {
            for (size_t j = 0; j < M; ++j) {
                if (!useMesh && i != j)
                    continue;
                auto link = std::make_unique<QpLink>();
                link->Create(*connection->localRails[i], i, j);
                w.U32(link->qpn);
                w.U32(link->psn);
                connection->links[i * M + j] = std::move(link);
            }
        }
        socket.SendFrame(w.bytes, deadline);
    }
    {
        auto bytes = socket.ReceiveFrame(65536, deadline);
        Reader r(bytes);
        Require(r.U32() == M && r.U32() == N, "FastKV: RDMA QP matrix shape mismatch");
        std::vector<uint32_t> peerQpn(M * N, 0), peerPsn(M * N, 0);
        for (size_t j = 0; j < M; ++j) {
            for (size_t i = 0; i < N; ++i) {
                if (!useMesh && i != j)
                    continue;
                peerQpn[j * N + i] = r.U32();
                peerPsn[j * N + i] = r.U32();
            }
        }
        r.End();
        for (size_t i = 0; i < N; ++i) {
            for (size_t j = 0; j < M; ++j) {
                auto *link = connection->Link(i, j);
                if (link)
                    link->Connect(peerDevices[j], peerQpn[j * N + i], peerPsn[j * N + i]);
            }
        }
    }

    // Barrier: both sides must be in RTR/RTS before probing off-diagonal links.
    WaitForPeerQps(socket, deadline);

    // Round 3: verify off-diagonal cross-rail reachability (cached per local NIC + peer GID).
    std::vector<uint32_t> myTxUsable(N, 0);
    std::vector<QpLink *> probing;
    for (size_t i = 0; i < N; ++i) {
        for (size_t j = 0; j < M; ++j) {
            auto *link = connection->Link(i, j);
            if (!link)
                continue;
            if (!useMesh || (i == j && i < std::min(N, M))) {
                link->usable = true;
                myTxUsable[i] |= (uint32_t(1) << j);
                continue;
            }
            const int cached = LookupReachable(connection->localRails[i]->device->name, peerDevices[j].gid);
            if (cached == 1) {
                link->usable = true;
                myTxUsable[i] |= (uint32_t(1) << j);
            } else if (cached == 0) {
                link->usable = false;
            } else {
                ibv_sge sge{};
                sge.addr = uint64_t(reinterpret_cast<uintptr_t>(connection->localRails[i]->device->probeBytes));
                sge.length = 1;
                sge.lkey = connection->localRails[i]->device->probeMr->lkey;
                ibv_send_wr wr{}, *bad = nullptr;
                wr.wr_id = link->nextId++;
                wr.sg_list = &sge;
                wr.num_sge = 1;
                wr.opcode = IBV_WR_RDMA_WRITE;
                wr.send_flags = IBV_SEND_SIGNALED;
                wr.wr.rdma.remote_addr = peerDevices[j].probeAddr;
                wr.wr.rdma.rkey = peerDevices[j].probeRkey;
                if (!ibv_post_send(link->qp, &wr, &bad)) {
                    link->outstanding = 1;
                    probing.push_back(link);
                } else {
                    StoreReachable(connection->localRails[i]->device->name, peerDevices[j].gid, false);
                }
            }
        }
    }
    if (!probing.empty()) {
        const auto probeDeadline = std::min(deadline, std::chrono::steady_clock::now() + std::chrono::milliseconds(150));
        size_t remaining = probing.size();
        while (remaining && std::chrono::steady_clock::now() < probeDeadline) {
            socket.CheckRunning(deadline);
            bool progressed = false;
            for (auto *&link : probing) {
                if (!link)
                    continue;
                ibv_wc wc{};
                int c = ibv_poll_cq(link->cq, 1, &wc);
                if (c > 0) {
                    progressed = true;
                    link->outstanding = 0;
                    const bool ok = (wc.status == IBV_WC_SUCCESS);
                    link->usable = ok;
                    if (ok)
                        myTxUsable[link->localRail] |= (uint32_t(1) << link->remoteRail);
                    StoreReachable(connection->localRails[link->localRail]->device->name,
                                   peerDevices[link->remoteRail].gid, ok);
                    link = nullptr;
                    --remaining;
                } else if (c < 0) {
                    progressed = true;
                    link->usable = false;
                    StoreReachable(connection->localRails[link->localRail]->device->name,
                                   peerDevices[link->remoteRail].gid, false);
                    link = nullptr;
                    --remaining;
                }
            }
            if (!progressed && remaining)
                std::this_thread::sleep_for(std::chrono::microseconds(20));
        }
        for (auto *link : probing) {
            if (!link)
                continue;
            link->usable = false;
            StoreReachable(connection->localRails[link->localRail]->device->name,
                           peerDevices[link->remoteRail].gid, false);
        }
    }

    // Exchange bidirectional usability matrix and tear down dead off-diagonal QPs cleanly.
    {
        Writer w;
        w.U32(Done);
        w.U32(uint32_t(N));
        w.U32(uint32_t(M));
        for (size_t i = 0; i < N; ++i)
            w.U32(myTxUsable[i]);
        socket.SendFrame(w.bytes, deadline);
    }
    std::vector<uint32_t> peerTxUsable(M, 0);
    {
        auto bytes = socket.ReceiveFrame(4096, deadline);
        Reader r(bytes);
        Require(r.U32() == Done && r.U32() == M && r.U32() == N, "FastKV: RDMA probe sync mismatch");
        for (size_t j = 0; j < M; ++j)
            peerTxUsable[j] = r.U32();
        r.End();
    }

    const uint32_t allLocalMask = (uint32_t(1) << N) - 1u;
    bool allReachable = (M > 0);
    uint32_t anyLocal = 0;
    for (size_t i = 0; i < N; ++i) {
        for (size_t j = 0; j < M; ++j) {
            auto *link = connection->Link(i, j);
            if (!link)
                continue;
            const bool bidir = ((myTxUsable[i] & (uint32_t(1) << j)) != 0) &&
                               ((peerTxUsable[j] & (uint32_t(1) << i)) != 0);
            if (!bidir) {
                link->Close();
                connection->links[i * M + j].reset();
            } else {
                link->usable = true;
            }
        }
    }
    for (size_t j = 0; j < M; ++j) {
        uint32_t peerReach = 0;
        for (size_t i = 0; i < N; ++i) {
            auto *link = connection->Link(i, j);
            if (link && link->usable)
                peerReach |= (uint32_t(1) << i);
        }
        anyLocal |= peerReach;
        if ((peerReach & allLocalMask) != allLocalMask)
            allReachable = false;
    }
    connection->peerCanReachAllLocal = allReachable;
    connection->anyPeerCanReachLocalMask = anyLocal;
    return connection;
}
#endif
} // namespace fastkv
