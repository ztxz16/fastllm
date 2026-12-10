#include "utils/host_nvfp4.h"
#include <algorithm>
#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#if defined(_MSC_VER)
#include <dxgi1_4.h>
#endif
#elif defined(__linux__)
#include <unistd.h>
#endif

namespace fastllm {
bool HostExpertPinHeadroom() {
#if defined(_WIN32)
    MEMORYSTATUSEX m{};
    m.dwLength = sizeof(m);
    if (!GlobalMemoryStatusEx(&m)) return false;
    const uint64_t floor = std::min<uint64_t>(3584ULL << 20, m.ullTotalPhys / 8);
    return m.ullAvailPhys > floor;
#elif defined(__linux__)
    const long available = sysconf(_SC_AVPHYS_PAGES), page = sysconf(_SC_PAGESIZE);
    return available > 0 && page > 0 && uint64_t(available) * page > (1ULL << 30);
#else
    return false;
#endif
}

size_t HostExpertPinBudget(const char *luid, unsigned nodeMask, size_t &pageSize) {
    pageSize = 0;
    if (!HostExpertPinHeadroom()) return 0;
#if defined(_WIN32)
    SYSTEM_INFO sys{};
    GetSystemInfo(&sys);
    pageSize = sys.dwPageSize;
    MEMORYSTATUSEX m{};
    m.dwLength = sizeof(m);
    if (!GlobalMemoryStatusEx(&m)) return 0;
    uint64_t limit = m.ullTotalPhys / 3;
#if defined(_MSC_VER)
    // DXGI reports the calling process's non-local memory budget. Match
    // the actual CUDA adapter on hybrid graphics laptops.
    HMODULE dxgi = LoadLibraryExW(L"dxgi.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
    if (!dxgi) return 0;
    auto create = reinterpret_cast<decltype(&CreateDXGIFactory1)>(GetProcAddress(dxgi, "CreateDXGIFactory1"));
    IDXGIFactory1 *factory = nullptr;
    if (create && luid && nodeMask && SUCCEEDED(create(IID_PPV_ARGS(&factory)))) {
        IDXGIAdapter1 *adapter = nullptr;
        for (UINT i = 0; factory->EnumAdapters1(i, &adapter) == S_OK; ++i) {
            DXGI_ADAPTER_DESC1 desc{};
            IDXGIAdapter3 *budget = nullptr;
            if (SUCCEEDED(adapter->GetDesc1(&desc)) && !std::memcmp(&desc.AdapterLuid, luid, 8) &&
                SUCCEEDED(adapter->QueryInterface(IID_PPV_ARGS(&budget)))) {
                for (UINT node = 0; node < 32; ++node) {
                    if (!(nodeMask & (1u << node))) continue;
                    DXGI_QUERY_VIDEO_MEMORY_INFO info{};
                    if (FAILED(budget->QueryVideoMemoryInfo(node, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, &info)) ||
                        !info.Budget) continue;
                    const uint64_t reserve = std::max<uint64_t>(1ULL << 30, info.Budget / 20);
                    const uint64_t free = info.Budget - std::min(info.Budget, info.CurrentUsage);
                    limit = std::min<uint64_t>(limit, free > reserve ? free - reserve : 0);
                }
                budget->Release();
            }
            adapter->Release();
        }
        factory->Release();
    }
    FreeLibrary(dxgi);
#endif
    return size_t(limit);
#elif defined(__linux__)
    const long page = sysconf(_SC_PAGESIZE), available = sysconf(_SC_AVPHYS_PAGES);
    if (page <= 0 || available <= 0) return 0;
    pageSize = size_t(page);
    return size_t(available) / 2 * pageSize;
#else
    return 0;
#endif
}

}
