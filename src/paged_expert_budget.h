#pragma once

#include "weight_trace.h"
#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>

namespace fastllm {
namespace expert_budget {
namespace fs = std::filesystem;

/**
 * 取主机可用内存和各级容器剩余额度中的最小值。读取失败时要求显式配置预算。
 * @param audit 是否记录原始内存读数。
 * @param systemRoot 系统目录根。推理固定读取系统根，独立预算测试传入隔离的文件快照。
 * @return 估算时的可用字节数。
 */
inline uint64_t AvailableHost(bool audit, const fs::path &systemRoot = "/") {
    std::ifstream info(systemRoot / "proc/meminfo");
    std::string key, line;
    uint64_t available = 0;
    while (info >> key) {
        if (key == "MemAvailable:") {
            info >> available;
            break;
        }
        std::getline(info, line);
    }
    if (!available)
        throw std::runtime_error("set --paged-experts-host-memory-gb: missing MemAvailable");
    if (available > uint64_t(INT64_MAX) / 1024)
        throw std::overflow_error("paged expert storage size");
    available *= 1024;
    if (audit)
        WriteWeightTrace("[page-audit] host available=%llu\n", static_cast<unsigned long long>(available));
    // 容器的限制可能位于本 cgroup 的任一祖先。读取 v2 和 v1 的剩余额度。
    std::ifstream groups(systemRoot / "proc/self/cgroup");
    if (!groups)
        throw std::runtime_error("set --paged-experts-host-memory-gb: missing /proc/self/cgroup");
    while (std::getline(groups, line)) {
        size_t a = line.find(':'), b = line.find(':', a + 1);
        if (a == std::string::npos || b == std::string::npos)
            continue;
        auto controllers = line.substr(a + 1, b - a - 1);
        bool v2 = controllers.empty();
        if (!v2 && ("," + controllers + ",").find(",memory,") == std::string::npos)
            continue;
        fs::path root = systemRoot / (v2 ? "sys/fs/cgroup" : "sys/fs/cgroup/memory");
        // 根组的相对路径为空。拼接空路径会多一个尾斜杠，导致向上遍历时重复读取根组。
        const auto relative = fs::path(line.substr(b + 1)).lexically_normal().relative_path();
        fs::path dir = relative.empty() ? root : root / relative;
        // cgroup namespace 可能只挂载当前容器的根，宿主路径在挂载点内不可见。
        if (!fs::is_directory(dir))
            dir = root;
        if (!fs::is_directory(root))
            throw std::runtime_error("set --paged-experts-host-memory-gb: missing cgroup mount");
        for (;;) {
            std::string limit;
            auto limitPath = dir / (v2 ? "memory.max" : "memory.limit_in_bytes");
            if (!fs::exists(limitPath) && (!v2 || dir != root))
                throw std::runtime_error("set --paged-experts-host-memory-gb: missing " + limitPath.string());
            if (fs::exists(limitPath) && !(std::ifstream(limitPath) >> limit))
                throw std::runtime_error("set --paged-experts-host-memory-gb: cannot read " + limitPath.string());
            if (!limit.empty() && limit != "max") {
                uint64_t used;
                if (!(std::ifstream(dir / (v2 ? "memory.current" : "memory.usage_in_bytes")) >> used))
                    throw std::runtime_error("set --paged-experts-host-memory-gb: missing cgroup usage");
                uint64_t max = std::stoull(limit);
                if (audit)
                    WriteWeightTrace("[page-audit] cgroup limit=%llu used=%llu\n",
                                     static_cast<unsigned long long>(max), static_cast<unsigned long long>(used));
                available = std::min(available, max > used ? max - used : 0);
            }
            if (dir == root || dir == dir.root_path())
                break;
            dir = dir.parent_path();
        }
    }
    return available;
}

/**
 * 仅在需要磁盘分层时预留 10 GiB，余额不足时返回零。
 * @param available 主机和容器共同允许的可用字节数。
 * @param full 全部路由专家的字节数。
 * @return 自动模式下可用于锁页缓存的总字节数。
 */
inline uint64_t Automatic(uint64_t available, uint64_t full) {
    constexpr uint64_t reserve = 10ull << 30;
    return available >= full ? full : (available > reserve ? available - reserve : 0);
}

/**
 * 校验无磁盘模式必须容纳全部专家。
 * @param disk 是否启用磁盘层。
 * @param budget CPU 总预算字节数。
 * @param full 全部专家字节数。
 */
inline void CheckStorage(bool disk, uint64_t budget, uint64_t full) {
    if (!disk && budget < full)
        throw std::runtime_error("insufficient --paged-experts-host-memory-gb");
}

/**
 * 对一个普通路由层按完整专家行向下取整，并校验所需 GPU 槽是否可用。
 * @param budget CPU 总预算字节数。
 * @param full 全部专家字节数。
 * @param layers 模型隐藏层总数，正整数。
 * @param experts 每层专家数。
 * @param rowBytes 本层一个完整专家的字节数，正整数。
 * @param k 手动指定的有效槽数或自动规划的最小槽数。
 * @param topK 单个 Token 选择的专家数。
 * @return 本层主机缓存行数，槽位不足或低于路由下限时抛出异常。
 */
inline size_t HostRows(uint64_t budget, uint64_t full, int layers, int experts, uint64_t rowBytes, int k, int topK) {
    const auto rows = budget >= full ? uint64_t(experts) : std::min<uint64_t>(experts, budget / layers / rowBytes);
    if (k < topK || uint64_t(k) > rows)
        throw std::runtime_error("expert slots exceed CPU budget or are below top_k");
    return static_cast<size_t>(rows);
}

} // namespace expert_budget
} // namespace fastllm
