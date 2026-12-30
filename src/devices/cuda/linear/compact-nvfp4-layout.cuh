#pragma once

#include <algorithm>
#include <stdexcept>

// Same bytes as 16 canonical rows. Keep a header for every output channel,
// even for merged Q/K/V and gate/up projections with distinct tensor scales.
namespace compact_mma {
struct alignas(16) Tile {
    unsigned q[16][4];
    uint8_t scale[16][2];
};
static_assert(sizeof(Tile) == 16 * 18);

template<bool Pack>
static __global__ void reorder(uint8_t *canonical, uint8_t *tiled, int groups, int rows) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * groups) return;
    int row = i / groups, j = i % groups;
    int pitch = 4 + groups * 18;
    uint8_t *line = canonical + row * pitch;
    uint8_t *panel = tiled + (row & ~15) * pitch;
    int r = row & 15;
    if (j == 0) {
        auto &src = *reinterpret_cast<unsigned *>(line);
        auto &dst = reinterpret_cast<unsigned *>(panel)[r];
        if constexpr (Pack) dst = src;
        else src = dst;
    }
    Tile &tile = reinterpret_cast<Tile *>(panel + 64)[j];
    uint8_t *block = line + 4 + j * 18;
    auto *q = reinterpret_cast<uint8_t *>(tile.q[r]);
#pragma unroll
    for (int b = 0; b < 2; ++b) {
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            if constexpr (Pack) q[b * 8 + v] = block[b * 9 + v];
            else block[b * 9 + v] = q[b * 8 + v];
        }
        if constexpr (Pack) tile.scale[r][b] = block[b * 9 + 8];
        else block[b * 9 + 8] = tile.scale[r][b];
    }
}

// Called on the owning device, outside graph capture. Use the common scratch
// pool for a bounded panel, never keep an additional copy of a projection.
template<bool Pack>
static bool changeLayout(fastllm::Data &w) {
    const int groups = w.dims[1] / 32;
    const size_t pitch = 4 + 18 * groups;
    const int rows = std::min(w.dims[0], int((8u << 20) / pitch) & ~15);
    if (!rows || w.GetBytes() != pitch * w.dims[0]) return false;
    size_t available = 0;
    bool own = false;
    auto *tmp = static_cast<uint8_t *>(FastllmBorrowDequantScratch(pitch * rows, &available, &own));
    if (!tmp || available < pitch * rows) {
        FastllmReleaseDequantScratch(tmp, own);
        return false;
    }
    cudaError_t status = cudaSuccess;
    for (int i = 0; i < w.dims[0]; i += rows) {
        auto *data = static_cast<uint8_t *>(w.cudaData) + pitch * i;
        const int count = std::min(rows, w.dims[0] - i);
        reorder<Pack><<<(count * groups + 255) / 256, 256, 0, cudaStreamPerThread>>>(
            Pack ? data : tmp, Pack ? tmp : data, groups, count);
        status = cudaGetLastError();
        if (status != cudaSuccess) break;
        status = cudaMemcpyAsync(data, tmp, count * pitch, cudaMemcpyDeviceToDevice, cudaStreamPerThread);
        if (status != cudaSuccess) break;
    }
    if (status == cudaSuccess) status = cudaStreamSynchronize(cudaStreamPerThread);
    FastllmReleaseDequantScratch(tmp, own);
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
    w.cudaNativeNvfp4Layout = w.IsRepacked = Pack;
    return true;
}
} // namespace compact_mma
