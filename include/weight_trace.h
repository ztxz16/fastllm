#pragma once

#include <cerrno>
#include <cstdio>
#include <vector>
#if defined(__linux__)
#include <unistd.h>
#endif

namespace fastllm {
/**
 * 在进程内拼好整条权重诊断，再写入共享的标准错误流。
 *
 * Linux 多个 rank 的 stderr 指向同一日志，直接 fprintf 可能在 128 字节处分段，
 * 将另一进程的记录插入地址中间。常规短记录使用一次 write，长路径按实际长度扩容。
 * 写入中断时重试，其他输出错误不改变推理结果，缺失证据由验收器判失败。
 *
 * @param format 含行尾换行符的格式串。
 * @param args 对应的权重、地址或容量等字段，调用期间由记录方持有。
 */
template <typename... Args>
inline void WriteWeightTrace(const char *format, Args... args) {
    char buffer[512];
    int length = std::snprintf(buffer, sizeof(buffer), format, args...);
    if (length <= 0)
        return;

    std::vector<char> extended;
    const char *data = buffer;
    if (static_cast<size_t>(length) >= sizeof(buffer)) {
        extended.resize(static_cast<size_t>(length) + 1);
        if (std::snprintf(extended.data(), extended.size(), format, args...) != length)
            return;
        data = extended.data();
    }

#if defined(__linux__)
    size_t remaining = static_cast<size_t>(length);
    while (remaining) {
        const ssize_t written = ::write(STDERR_FILENO, data, remaining);
        if (written < 0 && errno == EINTR)
            continue;
        if (written <= 0)
            return;
        data += written;
        remaining -= static_cast<size_t>(written);
    }
#else
    std::fwrite(data, 1, static_cast<size_t>(length), stderr);
#endif
}
} // namespace fastllm
