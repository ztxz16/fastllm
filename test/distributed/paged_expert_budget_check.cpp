#include "paged_expert_budget.h"
#include <iostream>

/**
 * 独立验证四层、每层四个 1 GiB 专家的容量规划。复用正式预算代码，不分配权重。
 * @param argc 参数个数，含程序名。
 * @param argv 依次为内存快照根目录、预算字节数或 auto、磁盘开关和每层槽数。
 * @return 成功输出预算和行数并返回 0。预期拒绝由外层按退出码及错误原因核对。
 */
int main(int argc, char **argv) {
    using namespace fastllm::expert_budget;
    if (argc != 5)
        return 2;
    constexpr uint64_t row = 1ull << 30, full = row * 16;
    try {
        const std::string mode = argv[2];
        const bool disk = std::stoi(argv[3]) != 0;
        const int k = std::stoi(argv[4]);
        const uint64_t budget = mode == "auto" ? Automatic(AvailableHost(true, argv[1]), full) : std::stoull(mode);
        std::cout << "budget=" << budget << std::endl;
        CheckStorage(disk, budget, full);
        const size_t rows = HostRows(budget, full, 4, 4, row, k, 1);
        std::cout << "rows=" << rows << " used=" << rows * row * 4 << std::endl;
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << std::endl;
        return 1;
    }
}
