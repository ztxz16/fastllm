#pragma once
#include <algorithm>
#include <cmath>
namespace fastllm::magi2 {
// Time in ms per head. A step overlaps W1/W2 with the next layer's
// weight transfer, while routing and the host result copy serialize.
struct HeadCost {
    double cpu, gpu, link, route;
    int choose(int gpus, double cacheHeads) const {
        if (gpus <= 0 || 16 % gpus || !(cpu > 0 && gpu > 0 && link > 0 && route >= 0) ||
            !std::isfinite(cpu + gpu + link + route))
            return 0;
        auto time = [&](int h) {
            int local = (16 - h) / gpus;
            double transfer = link * std::max(0., local - cacheHeads);
            double device = std::max(gpu * local, transfer);
            // Leave headroom for CPU scheduling and route skew across layers.
            return h * route + std::max(device, cpu * h * 1.10);
        };
        double base = time(0), best = base;
        int result = 0;
        for (int h = gpus; h < 16; h += gpus) {
            double next = time(h);
            if (next < best) {
                result = h;
                best = next;
            }
        }
        // A single extra dispatch and the shared PCIe path can erase small
        // predicted wins, especially when only a few CPU workers are free.
        return best < base * .92 ? result : 0;
    }
};
} // namespace fastllm::magi2
