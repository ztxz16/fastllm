#pragma once

#include "devices/cuda/fastllm-cuda-device-scope.h"
#include "linear/packed-half-weights.h"
#include "models/qwen4-hc-repack-sm75.cuh"
#include "moe/fastllm-moe-gguf-soa-layout.cuh"
#include "linear/qwen4-projection-sm70.cuh"

// Inverse of the in-place CUDA weight layouts. Restore the original quantized bits,
// including scale metadata, without dequantizing or rounding through FP16.
namespace fastllm_gguf_soa_sm75 {

template<int T>
__global__ void RestoreDense(const uint8_t *src, uint8_t *dst, int blocks) {
    using Tile = typename SoaTileOf<T>::Type;
    const int lane = threadIdx.x;
    const auto &t = reinterpret_cast<const Tile *>(src)[size_t(blockIdx.x) * blocks + blockIdx.y];
    uint8_t *raw = dst + ((size_t(blockIdx.x) * 32 + lane) * blocks + blockIdx.y) * (sizeof(Tile) / 32);
    if constexpr (T == kTypeIQ4XS) {
        memcpy(raw, &t.d_sc[lane], 8);
        for (int k = 0; k < 8; ++k) memcpy(raw + 8 + 16 * k, &t.qs[k][lane], 16);
    } else {
        if constexpr (T == kTypeQ6K) {
            memcpy(raw + 192, &t.sc[lane], 16);
            memcpy(raw + 208, &t.d[lane], 2);
        } else {
            memcpy(raw, &t.dm_sc[lane], 16);
        }
        // Each 32-value group is stored as four words of interleaved nibbles.
#pragma unroll 1
        for (int k = 0; k < 8; ++k) {
            const uint4 *low;
            if constexpr (T == kTypeQ6K) low = &t.ql[k][lane];
            else low = &t.qs[k][lane];
            for (int i = 0; i < 32; ++i) {
                const int q = reinterpret_cast<const uint8_t *>(low)[i / 8 * 4 + i % 4];
                const int nibble = (q >> (4 * (i / 4 % 2))) & 15;
                if constexpr (T == kTypeQ6K) {
                    auto &lo = raw[k / 4 * 64 + k % 2 * 32 + i];
                    auto &hi = raw[128 + k / 4 * 32 + i];
                    const int h = reinterpret_cast<const uint8_t *>(&t.qh[k][lane])[i / 16 * 4 + i % 4];
                    const int pair = (h >> (2 * (i / 4 % 4))) & 3;
                    lo = k % 4 < 2 ? nibble : lo | (nibble << 4);
                    hi = k % 4 == 0 ? pair : hi | (pair << (2 * (k % 4)));
                } else {
                    auto &lo = raw[(T == kTypeQ5K ? 48 : 16) + k / 2 * 32 + i];
                    lo = k % 2 == 0 ? nibble : lo | (nibble << 4);
                    if constexpr (T == kTypeQ5K) {
                        const int bit = (t.qh[k][lane] >> (i % 4 * 8 + i / 4)) & 1;
                        raw[16 + i] = k == 0 ? bit : raw[16 + i] | (bit << k);
                    }
                }
            }
        }
    }
}

} // namespace fastllm_gguf_soa_sm75

namespace fastllm_moe_soa_sm75 {

template<int T, bool GateUp>
__global__ void RestoreExpert(const uint8_t *src, uint8_t *dst) {
    using Tiles = ExpertTiles<T>;
    using Tile = std::conditional_t<GateUp, typename Tiles::GuTile, typename Tiles::DnTile>;
    const Tile *tiles = reinterpret_cast<const Tile *>(src);
    constexpr int blocks = GateUp ? kNbGU : kNbDown;
    const int id = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = id / blocks, sb = id % blocks;
    uint8_t *raw = dst + id * SoaMoeBlockBytes(T);
    const int block = row % 16 * kNbGU + sb;
    // Gate/up tiles alternate every 64 rows. Down tiles are sliced by K
    // and keep their block scales in a separate plane after the last tile.
    for (int q = 0; q < 4; ++q) {
        const int tile = GateUp ? row % kDFf / 64 * 8 + row / kDFf * 4 + row / 16 % 4
                                : (4 * sb + q) * (kDModel / 64) + row / 64;
        const auto &t = tiles[tile];
        const int idx = GateUp ? 4 * block + q : row % 64;
        if constexpr (T == kTypeQ4K) {
            if (q == 0) {
                if constexpr (GateUp) memcpy(raw, &t.dm[block], 4);
                else memcpy(raw, reinterpret_cast<const uint32_t *>(tiles + 256) + sb * kDModel + row, 4);
            }
            memcpy(raw + 16 + 32 * q, &t.qs0[idx], 16);
            memcpy(raw + 32 + 32 * q, &t.qs1[idx], 16);
            const uint32_t packed = t.sc_lo[idx] | (uint32_t(t.sc_hi[idx]) << 16);
            uint8_t *s = raw + 4;
            for (int j = 0; j < 2; ++j) {
                const int k = 2 * q + j;
                const int scale = (packed >> (12 * j)) & 63;
                const int minVal = (packed >> (12 * j + 6)) & 63;
                if (k < 4) {
                    s[k] = scale;
                    s[k + 4] = minVal;
                } else {
                    s[k - 4] |= (scale >> 4) << 6;
                    s[k] |= (minVal >> 4) << 6;
                    s[k + 4] = (scale & 15) | ((minVal & 15) << 4);
                }
            }
        } else if constexpr (T == kTypeIQ1M) {
            memcpy(raw + 8 * q, reinterpret_cast<const uint8_t *>(t.qs) + 8 * idx, 8);
            memcpy(raw + 32 + 4 * q, &t.qh[idx], 4);
            memcpy(raw + 48 + 2 * q, &t.sc[idx], 2);
        } else {
            if (q == 0) {
                if constexpr (GateUp) memcpy(raw, &t.d[block], 2);
                else memcpy(raw, reinterpret_cast<const uint16_t *>(tiles + 256) + sb * kDModel + row, 2);
            }
            constexpr int width = T == kTypeIQ2S ? 8 : 16;
            memcpy(raw + 2 + width * q, reinterpret_cast<const uint8_t *>(t.qs) + width * idx, width);
            if constexpr (T == kTypeIQ3S || T == kTypeIQ2S) {
                constexpr int offset = T == kTypeIQ3S ? 74 : 34;
                memcpy(raw + offset + 8 * q, reinterpret_cast<const uint8_t *>(t.signs) + 8 * idx, 8);
                memcpy(raw + 66 + 2 * q, &t.qh[idx], 2);
                if constexpr (T == kTypeIQ3S) raw[106 + q] = t.scales[idx];
                else memcpy(raw + 74 + 2 * q, &t.scales[idx], 2);
            } else if constexpr (T == kTypeIQ3XXS) {
                memcpy(raw + 66 + 8 * q, reinterpret_cast<const uint8_t *>(t.ss) + 8 * idx, 8);
            } else if constexpr (T == kTypeIQ2XS) {
                memcpy(raw + 66 + 2 * q, &t.scales[idx], 2);
            }
        }
    }
}

template<int T>
inline void LaunchRestoreExpert(bool gateUp, const uint8_t *src, uint8_t *dst, cudaStream_t stream) {
    if (gateUp) RestoreExpert<T, true><<<2 * kDFf * kNbGU / 128, 128, 0, stream>>>(src, dst);
    else if constexpr (T != kTypeIQ1M)
        RestoreExpert<T, false><<<kDModel * kNbDown / 128, 128, 0, stream>>>(src, dst);
}

} // namespace fastllm_moe_soa_sm75

bool FastllmCudaUnpackWeight(const fastllm::Data &weight, void *destination) {
    using namespace fastllm::sm75;
    namespace dense = fastllm_gguf_soa_sm75;
    namespace moe = fastllm_moe_soa_sm75;
    namespace hc = fastllm::qwen4;
    const Layout layout = StoredLayout(weight.cudaData);
    if (layout == Layout::Plain) return false;
    const int type = weight.ggmlType;
    const size_t bytes = weight.GetBytes();
    const bool gate = layout == Layout::ExpertGateUp;
    const bool expert = gate || layout == Layout::ExpertDown;
    int blocks = 0;
    size_t tileBytes = bytes;
    if (layout == Layout::Dense) {
        if (weight.dims.size() != 2 || !dense::IsSupportedShape(type, weight.dims[1], weight.dims[0]))
            throw std::runtime_error("Invalid SM75 dense weight shape");
        blocks = weight.dims[1] / 256;
        tileBytes = 32u * size_t(blocks) * dense::BlockBytes(type);
        if (bytes != tileBytes * (weight.dims[0] / 32)) throw std::runtime_error("Invalid SM75 dense weight size");
    } else if (expert) {
        const int count = gate ? 2 * moe::kDFf * moe::kNbGU : moe::kDModel * moe::kNbDown;
        if (!bytes || bytes != count * moe::SoaMoeBlockBytes(type) || (!gate && type == moe::kTypeIQ1M))
            throw std::runtime_error("Invalid SM75 expert weight");
    } else if (layout == Layout::Fp8Projection) {
        if (weight.dataType != fastllm::FP8_E4M3 || weight.dims.size() != 2 ||
            (weight.dims[1] != 1024 && weight.dims[1] != 2048 && weight.dims[1] != 4096) ||
            weight.dims[0] % 128 ||
            bytes != size_t(weight.dims[0]) * weight.dims[1])
            throw std::runtime_error("Invalid SM70 FP8 projection shape");
        tileBytes = 128u * weight.dims[1];
    } else if (weight.dataType == fastllm::DATA_GGUF_FORMAT) {
        if (type != GGML_TYPE_Q8_0 || bytes != hc::HcQ8Bytes)
            throw std::runtime_error("Invalid SM75 Q8 HC weight");
    } else if (weight.dataType != fastllm::FLOAT16 || bytes != hc::HcElements * sizeof(half)) {
        throw std::runtime_error("Invalid SM75 HC weight");
    }

    auto check = [](cudaError_t status) {
        if (status != cudaSuccess)
            throw std::runtime_error(std::string("CUDA weight transfer failed: ") + cudaGetErrorString(status));
    };
    const int device = GetPointerDeviceId(weight.cudaData);
    if (device < 0) throw std::runtime_error("Cannot determine CUDA weight device");
    fastllm::CudaDeviceScope scope({device});
    cudaStream_t stream = cudaStreamPerThread;
    cudaStreamCaptureStatus capture;
    check(cudaStreamIsCapturing(stream, &capture));
    if (capture != cudaStreamCaptureStatusNone)
        throw std::runtime_error("Cannot transfer packed weights during CUDA graph capture");

    // Copies write directly to the new storage. Moves reuse a bounded staging
    // allocation, even for large vocabulary heads. No persistent weight copy.
    const size_t step = std::min(bytes, std::max<size_t>(1, (4u << 20) / tileBytes) * tileBytes);
    void *buffer = nullptr;
    if (!destination) check(cudaMalloc(&buffer, step));
    std::unique_ptr<void, decltype(&cudaFree)> scratch(buffer, &cudaFree);
    for (size_t offset = 0; offset < bytes; offset += step) {
        const size_t len = std::min(step, bytes - offset);
        auto *src = static_cast<uint8_t *>(weight.cudaData) + offset;
        auto *dst = destination ? static_cast<uint8_t *>(destination) + offset : static_cast<uint8_t *>(buffer);
        if (layout == Layout::Dense) {
            const dim3 grid(len / tileBytes, blocks);
            switch (type) {
                case dense::kTypeQ4K: dense::RestoreDense<dense::kTypeQ4K><<<grid, 32, 0, stream>>>(src, dst, blocks); break;
                case dense::kTypeQ5K: dense::RestoreDense<dense::kTypeQ5K><<<grid, 32, 0, stream>>>(src, dst, blocks); break;
                case dense::kTypeQ6K: dense::RestoreDense<dense::kTypeQ6K><<<grid, 32, 0, stream>>>(src, dst, blocks); break;
                case dense::kTypeIQ4XS: dense::RestoreDense<dense::kTypeIQ4XS><<<grid, 32, 0, stream>>>(src, dst, blocks); break;
                default: throw std::runtime_error("Unknown SM75 dense layout");
            }
        } else if (expert) {
            switch (type) {
                case moe::kTypeIQ3S: moe::LaunchRestoreExpert<moe::kTypeIQ3S>(gate, src, dst, stream); break;
                case moe::kTypeIQ3XXS: moe::LaunchRestoreExpert<moe::kTypeIQ3XXS>(gate, src, dst, stream); break;
                case moe::kTypeIQ2S: moe::LaunchRestoreExpert<moe::kTypeIQ2S>(gate, src, dst, stream); break;
                case moe::kTypeIQ2XS: moe::LaunchRestoreExpert<moe::kTypeIQ2XS>(gate, src, dst, stream); break;
                case moe::kTypeIQ2XXS: moe::LaunchRestoreExpert<moe::kTypeIQ2XXS>(gate, src, dst, stream); break;
                case moe::kTypeIQ1M: moe::LaunchRestoreExpert<moe::kTypeIQ1M>(gate, src, dst, stream); break;
                case moe::kTypeQ4K: moe::LaunchRestoreExpert<moe::kTypeQ4K>(gate, src, dst, stream); break;
                default: throw std::runtime_error("Unknown SM75 expert layout");
            }
        } else if (layout == Layout::Fp8Projection) {
            hc::ReorderProjection<false>(src, dst, len, weight.dims[1], stream);
        } else if (weight.dataType == fastllm::DATA_GGUF_FORMAT) {
            hc::LaunchSm75HcQ8Unpack(layout == Layout::HcUp, src, dst, false, stream);
        } else {
            hc::LaunchSm75HcUnpack(layout == Layout::HcDown ? hc::Sm75HcKind::Down256x8192
                                                           : hc::Sm75HcKind::Up8192x256, src, dst, stream);
        }
        check(cudaGetLastError());
        if (!destination) check(cudaMemcpyAsync(src, dst, len, cudaMemcpyDeviceToDevice, stream));
    }
    check(cudaStreamSynchronize(stream));
    if (!destination) ReleaseWeight(weight.cudaData);
    return true;
}
