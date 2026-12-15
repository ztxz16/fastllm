/*
 * Dense Marlin W8A16 FP8 and W4A16 NVFP4 launchers for FastLLM.
 * Kernel body vendored from vLLM csrc/quantization/marlin (Apache-2.0).
 * FP8 uses four stages for the SM80/SM86 64x256x64 prefill tile and two
 * stages otherwise. NVFP4 on SM80+ uses four stages, matching
 * vLLM's ops.marlin_gemm(b_q_type=float4_e2m1f) dispatch.
 */

#include "fastllm-cuda.cuh"
#include "sm75-linear.cuh"
#include "devices/cuda/fastllm-dflash-graph.h"
#include <cuda_bf16.h>
#include "../models/qwen4-kernel-image.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <map>
#include <set>
#include <tuple>
#include <vector>

#define MARLIN_NAMESPACE_NAME fastllm_marlin_dense_fp8
#include "marlin_dense_fp8/kernel.h"
#include "marlin_dense_fp8/marlin_template.h"

namespace {

using KernelFn = void (*)(MARLIN_KERNEL_PARAMS);

static bool DeviceOk(int *deviceArch = nullptr) {
#ifdef CUDA_NO_TENSOR_CORE
    if (deviceArch != nullptr) *deviceArch = 0;
    return false;
#else
    int dev = 0, major = 0, minor = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess)
        return false;
    if (cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess)
        return false;
    const int arch = major * 10 + minor;
    if (deviceArch != nullptr) *deviceArch = arch;
    return arch >= 75;
#endif
}

static int DeviceArch() {
    int dev = 0, major = 0, minor = 0;
    if (cudaGetDevice(&dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor,
                               dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor,
                               dev) != cudaSuccess) {
        return 0;
    }
    return major * 10 + minor;
}

static bool IsAmpereFp8Device(int deviceArch) {
    return deviceArch == 80 || deviceArch == 86;
}

// Explicit FE4M3 group128 (group_blocks=8) + channelwise (-1).
#define RET_K_STAGES(STAGES, THREADS, TM, TN, TK, M8, GB)                        \
    return MARLIN_NAMESPACE_NAME::Marlin<                                       \
        vllm::kFloat16.id(), vllm::kFE4M3fn.id(), vllm::kFloat16.id(),         \
        vllm::kFloat16.id(), (THREADS), (TM), (TN), (TK), (M8), (STAGES), (GB), false>
#define RET_K(THREADS, TM, TN, TK, M8, GB)                                      \
    RET_K_STAGES(2, THREADS, TM, TN, TK, M8, GB)

static KernelFn PickKernel(int sizeM, int threadK, int threadN, int groupBlocks,
                           bool m8, int deviceArch, int &threads) {
    threads = 0;
    const int tm = (m8 || sizeM <= 8) ? 1 : std::min(4, (sizeM + 15) / 16);
    const bool useM8 = m8 || sizeM <= 8;

    if (groupBlocks != 8 && groupBlocks != -1) return nullptr;

    if (!useM8 && sizeM >= 64 && IsAmpereFp8Device(deviceArch) &&
        threadK == 64 && threadN == 256) {
        // M64/N256/K64, 256 threads, four asynchronous copy stages.
        threads = 256;
        if (groupBlocks == 8) RET_K_STAGES(4, 256, 4, 16, 4, false, 8);
        RET_K_STAGES(4, 256, 4, 16, 4, false, -1);
    }

    if (useM8) {
        if (threadK == 128 && threadN == 128) {
            threads = 256;
            if (groupBlocks == 8) RET_K(256, 1, 8, 8, true, 8);
            RET_K(256, 1, 8, 8, true, -1);
        }
        if (threadK == 64 && threadN == 128) {
            threads = 128;
            if (groupBlocks == 8) RET_K(128, 1, 8, 4, true, 8);
            RET_K(128, 1, 8, 4, true, -1);
        }
        if (threadK == 128 && threadN == 64) {
            threads = 128;
            if (groupBlocks == 8) RET_K(128, 1, 4, 8, true, 8);
            RET_K(128, 1, 4, 8, true, -1);
        }
        return nullptr;
    }

    if (threadK == 64 && threadN == 256 && tm >= 1 && tm <= 4) {
        threads = 256;
        if (groupBlocks == 8) {
            if (tm == 1) RET_K(256, 1, 16, 4, false, 8);
            if (tm == 2) RET_K(256, 2, 16, 4, false, 8);
            if (tm == 3) RET_K(256, 3, 16, 4, false, 8);
            if (tm == 4) RET_K(256, 4, 16, 4, false, 8);
        } else {
            if (tm == 1) RET_K(256, 1, 16, 4, false, -1);
            if (tm == 2) RET_K(256, 2, 16, 4, false, -1);
            if (tm == 3) RET_K(256, 3, 16, 4, false, -1);
            if (tm == 4) RET_K(256, 4, 16, 4, false, -1);
        }
    }
    if (threadK == 64 && threadN == 128) {
        threads = 128;
        if (groupBlocks == 8) {
            if (tm == 1) RET_K(128, 1, 8, 4, false, 8);
            if (tm == 2) RET_K(128, 2, 8, 4, false, 8);
            if (tm == 3) RET_K(128, 3, 8, 4, false, 8);
            if (tm == 4) RET_K(128, 4, 8, 4, false, 8);
        } else {
            if (tm == 1) RET_K(128, 1, 8, 4, false, -1);
            if (tm == 2) RET_K(128, 2, 8, 4, false, -1);
            if (tm == 3) RET_K(128, 3, 8, 4, false, -1);
            if (tm == 4) RET_K(128, 4, 8, 4, false, -1);
        }
    }
    if (threadK == 128 && threadN == 64) {
        threads = 128;
        if (groupBlocks == 8) {
            if (tm == 1) RET_K(128, 1, 4, 8, false, 8);
            if (tm == 2) RET_K(128, 2, 4, 8, false, 8);
            if (tm == 3) RET_K(128, 3, 4, 8, false, 8);
            if (tm == 4) RET_K(128, 4, 4, 8, false, 8);
        } else {
            if (tm == 1) RET_K(128, 1, 4, 8, false, -1);
            if (tm == 2) RET_K(128, 2, 4, 8, false, -1);
            if (tm == 3) RET_K(128, 3, 4, 8, false, -1);
            if (tm == 4) RET_K(128, 4, 4, 8, false, -1);
        }
    }
    if (threadK == 128 && threadN == 128) {
        threads = 256;
        if (tm == 1) {
            if (groupBlocks == 8) RET_K(256, 1, 8, 8, false, 8);
            RET_K(256, 1, 8, 8, false, -1);
        }
        if (deviceArch == 75 && groupBlocks == 8) {
            if (tm == 2) RET_K(256, 2, 8, 8, false, 8);
            if (tm == 3) RET_K(256, 3, 8, 8, false, 8);
            if (tm == 4) RET_K(256, 4, 8, 8, false, 8);
        }
    }
    return nullptr;
}
#undef RET_K
#undef RET_K_STAGES

// BF16 activations and E4M3 weights with exact E8M0 block-32 scales.
// Keep the existing FP16/group-128 kernels and dispatch unchanged.
static KernelFn PickBf16Mxfp8Kernel(int rows, int tile, bool parallelReduce = false, bool floatOutput = false) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    // Do not instantiate BF16 MMA for Turing device images. The host-side
    // architecture guard keeps these calls on the ordinary CUDA fallback.
    return nullptr;
#else
    if (tile == 2) {
        if (rows > 8 || floatOutput) return nullptr;
#define MXFP8_WIDE(P) \
        return MARLIN_NAMESPACE_NAME::Marlin< \
            vllm::kBFloat16.id(), vllm::kFE4M3fn.id(), vllm::kBFloat16.id(), \
            vllm::kFE8M0fnu.id(), 256, 1, 8, 8, true, 4, 2, false, \
            true, false, false, false, P>
        if (parallelReduce) MXFP8_WIDE(true);
        MXFP8_WIDE(false);
#undef MXFP8_WIDE
    }
    if (floatOutput) {
#define MXFP8_FLOAT(TN, TK) \
        return MARLIN_NAMESPACE_NAME::Marlin< \
            vllm::kBFloat16.id(), vllm::kFE4M3fn.id(), vllm::kBFloat16.id(), \
            vllm::kFE8M0fnu.id(), 128, 1, TN, TK, true, 4, 2, false, \
            true, false, false, false, false, true>
        if (rows > 8) return nullptr;
        if (tile == 1) MXFP8_FLOAT(4, 8);
        MXFP8_FLOAT(8, 4);
#undef MXFP8_FLOAT
    }
    if (parallelReduce) {
#define MXFP8_PARALLEL(TN, TK) \
        return MARLIN_NAMESPACE_NAME::Marlin< \
            vllm::kBFloat16.id(), vllm::kFE4M3fn.id(), vllm::kBFloat16.id(), \
            vllm::kFE8M0fnu.id(), 128, 1, TN, TK, true, 4, 2, false, \
            true, false, false, false, true>
        if (tile == 1) MXFP8_PARALLEL(4, 8);
        MXFP8_PARALLEL(8, 4);
#undef MXFP8_PARALLEL
    }
#define MXFP8(TM, M8, TN, TK) \
    return MARLIN_NAMESPACE_NAME::Marlin< \
        vllm::kBFloat16.id(), vllm::kFE4M3fn.id(), vllm::kBFloat16.id(), \
        vllm::kFE8M0fnu.id(), 128, TM, TN, TK, M8, 4, 2, false>
    if (tile == 1) {
        if (rows <= 8) MXFP8(1, true, 4, 8);
        if (rows <= 16) MXFP8(1, false, 4, 8);
        if (rows <= 32) MXFP8(2, false, 4, 8);
        if (rows <= 48) MXFP8(3, false, 4, 8);
        MXFP8(4, false, 4, 8);
    }
    if (rows <= 8) MXFP8(1, true, 8, 4);
    if (rows <= 16) MXFP8(1, false, 8, 4);
    if (rows <= 32) MXFP8(2, false, 8, 4);
    if (rows <= 48) MXFP8(3, false, 8, 4);
    MXFP8(4, false, 8, 4);
#undef MXFP8
#endif
}

#if defined(FASTLLM_ENABLE_MXFP8_LINEAR_SM103)
template<int Stages> static KernelFn VerifyQueryProjection() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    return nullptr;
#else
    return MARLIN_NAMESPACE_NAME::Marlin<
        vllm::kBFloat16.id(), vllm::kFE4M3fn.id(), vllm::kBFloat16.id(), vllm::kFE8M0fnu.id(),
        128, 1, 8, 4, true, Stages, 2, false, false, false, false, false, false, false, true>;
#endif
}
template<int Stages> static KernelFn VerifyQkvProjection() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    return nullptr;
#else
    return MARLIN_NAMESPACE_NAME::Marlin<
        vllm::kBFloat16.id(), vllm::kFE4M3fn.id(), vllm::kBFloat16.id(), vllm::kFE8M0fnu.id(),
        128, 1, 8, 4, true, Stages, 2, false, true, false, false, false, true, false, false, true>;
#endif
}
#endif

// Exact storage layout of the BF16/E4M3/E8M0 kernel above. B and the
// reduction tile alias; scales and the four-stage A pipeline follow them.
// Reserving the device's entire shared memory prevents other graph branches
// from occupying the same SM even when most of that reservation is unused.
static int Bf16Mxfp8SharedBytes(int rows, int tile, int stages = 4) {
    const int threadN = tile == 1 ? 64 : 128;
    const int threadK = tile == 0 ? 64 : 128;
    const int mBlocks = rows <= 8 ? 1 : std::min(4, (rows + 15) / 16);
    const int tileM = rows <= 8 ? 8 : 16 * mBlocks;
    const int bPipeline = stages * threadN * threadK;
    const int reduction = (2 * (threadN / 16) + 1) * 16 * mBlocks * 16;
    const int bReductionBias = std::max(std::max(bPipeline, reduction),
        std::min(bPipeline, reduction) + threadN * 2);
    const int scales = stages * (threadK / 32) * threadN;
    const int aPipeline = stages * tileM * threadK * 2;
    return bReductionBias + scales + aPipeline;
}

// Explicit FE2M1 + special FE4M3 scale, group16 (group_blocks=1).
// Only SM75 selects stages=2; newer architectures select stages=4.
// The SM75 64x256x64 prefill tile specializes the fixed dense reduction
// flags to remove unused bias/atomic paths and register spills. Bias
// remains in the outer epilogue. Small-M and SM80+ keep their pipeline.
#define RET_FP4(STAGES, THREADS, TM, TN, TK, M8)                            \
    return MARLIN_NAMESPACE_NAME::Marlin<                                   \
        vllm::kFloat16.id(), vllm::kFE2M1f.id(), vllm::kFloat16.id(),       \
        vllm::kFE4M3fn.id(), (THREADS), (TM), (TN), (TK), (M8),             \
        (STAGES), 1, false,                                                 \
        ((STAGES) == 2 && (THREADS) == 256 && (TM) == 4 &&                  \
         (TN) == 16 && (TK) == 4 && !(M8))>
#define RET_FP4_FOR_ARCH(THREADS, TM, TN, TK, M8)                             \
    do {                                                                      \
        if (stages == 2) RET_FP4(2, THREADS, TM, TN, TK, M8);                \
        RET_FP4(4, THREADS, TM, TN, TK, M8);                                 \
    } while (0)

static KernelFn PickFp4Kernel(int sizeM, int threadK, int threadN,
                              bool m8, int stages, int &threads) {
    threads = 0;
    if (stages != 2 && stages != 4) return nullptr;
    const int tm = (m8 || sizeM <= 8) ? 1 :
                   std::min(4, (sizeM + 15) / 16);
    const bool useM8 = m8 || sizeM <= 8;

    if (useM8) {
        // These dense calls always have no bias/atomics and use FP32 reduction.
        // Specialize those fixed flags without changing the tile, weight layout,
        // or scratch requirements. Keep other architectures on their old path.
        if (stages == 4 && DeviceArch() == 120) {
#define RET_FP4_DENSE(THREADS, TN, TK) \
            return MARLIN_NAMESPACE_NAME::Marlin< \
                vllm::kFloat16.id(), vllm::kFE2M1f.id(), vllm::kFloat16.id(), \
                vllm::kFE4M3fn.id(), THREADS, 1, TN, TK, true, 4, 1, false, true>
            if (threadK == 128 && threadN == 128) {
                threads = 256; RET_FP4_DENSE(256, 8, 8);
            }
            if (threadK == 64 && threadN == 128) {
                threads = 128; RET_FP4_DENSE(128, 8, 4);
            }
            if (threadK == 128 && threadN == 64) {
                threads = 128; RET_FP4_DENSE(128, 4, 8);
            }
#undef RET_FP4_DENSE
        }
        if (threadK == 128 && threadN == 128) {
            threads = 256;
            RET_FP4_FOR_ARCH(256, 1, 8, 8, true);
        }
        if (threadK == 64 && threadN == 128) {
            threads = 128;
            RET_FP4_FOR_ARCH(128, 1, 8, 4, true);
        }
        if (threadK == 128 && threadN == 64) {
            threads = 128;
            RET_FP4_FOR_ARCH(128, 1, 4, 8, true);
        }
        return nullptr;
    }

    // M=9..16 still uses the small-batch 128x128 priority in vLLM, but with
    // the regular (non-m8) output path.
    if (threadK == 128 && threadN == 128 && tm == 1) {
        threads = 256;
        RET_FP4_FOR_ARCH(256, 1, 8, 8, false);
    }
    if (threadK == 64 && threadN == 256 && tm >= 1 && tm <= 4) {
        threads = 256;
        if (tm == 1) RET_FP4_FOR_ARCH(256, 1, 16, 4, false);
        if (tm == 2) RET_FP4_FOR_ARCH(256, 2, 16, 4, false);
        if (tm == 3) RET_FP4_FOR_ARCH(256, 3, 16, 4, false);
        RET_FP4_FOR_ARCH(256, 4, 16, 4, false);
    }
    if (threadK == 64 && threadN == 128) {
        threads = 128;
        if (tm == 1) RET_FP4_FOR_ARCH(128, 1, 8, 4, false);
        if (tm == 2) RET_FP4_FOR_ARCH(128, 2, 8, 4, false);
        if (tm == 3) RET_FP4_FOR_ARCH(128, 3, 8, 4, false);
        RET_FP4_FOR_ARCH(128, 4, 8, 4, false);
    }
    if (threadK == 128 && threadN == 64) {
        threads = 128;
        if (tm == 1) RET_FP4_FOR_ARCH(128, 1, 4, 8, false);
        if (tm == 2) RET_FP4_FOR_ARCH(128, 2, 4, 8, false);
        if (tm == 3) RET_FP4_FOR_ARCH(128, 3, 4, 8, false);
        RET_FP4_FOR_ARCH(128, 4, 4, 8, false);
    }
    return nullptr;
}
// Only instantiate the m<=8 residual variants. The original kernel table
// and its prefill / non-residual dispatch remain unchanged.
static KernelFn PickFp4AddKernel(int threadK, int threadN, int stages, int &threads) {
#define ADD_KERNEL(STAGES, THREADS, TN, TK) \
    MARLIN_NAMESPACE_NAME::Marlin<vllm::kFloat16.id(), vllm::kFE2M1f.id(), \
        vllm::kFloat16.id(), vllm::kFE4M3fn.id(), THREADS, 1, TN, TK, true, \
        STAGES, 1, false, true, true>
#define PICK_ADD(THREADS, TN, TK) \
    do { threads = THREADS; return stages == 2 ? ADD_KERNEL(2, THREADS, TN, TK) \
                                              : ADD_KERNEL(4, THREADS, TN, TK); } while (0)
    if (stages != 2 && stages != 4) return nullptr;
    if (threadK == 128 && threadN == 128) PICK_ADD(256, 8, 8);
    if (threadK == 64 && threadN == 128) PICK_ADD(128, 8, 4);
    if (threadK == 128 && threadN == 64) PICK_ADD(128, 4, 8);
    return nullptr;
#undef PICK_ADD
#undef ADD_KERNEL
}

static KernelFn PickFp4SwigluKernel(int stages) {
#define FP4_SWIGLU(STAGES) \
    MARLIN_NAMESPACE_NAME::Marlin<vllm::kFloat16.id(), vllm::kFE2M1f.id(), \
        vllm::kFloat16.id(), vllm::kFE4M3fn.id(), 256, 1, 8, 8, true, \
        STAGES, 1, false, true, false, true>
    return stages == 2 ? FP4_SWIGLU(2) : FP4_SWIGLU(4);
#undef FP4_SWIGLU
}

#undef RET_FP4_FOR_ARCH
#undef RET_FP4

static bool SelectTile(int sizeM, int sizeN, int sizeK, int deviceArch, int groupBlocks,
                       int &threadK, int &threadN) {
    // Deep K tiles amortize the reduction for medium-width Turing projections.
    if (deviceArch == 75 && groupBlocks == 8 && sizeM > 8 && sizeM <= 64 && sizeN >= 4096 &&
        sizeN < 8192 && sizeK >= 2048 && sizeN % 128 == 0 && sizeK % 128 == 0) {
        threadK = 128;
        threadN = 128;
        return true;
    }
    // On Turing the wider N tile also pays off at decode/verify sizes if
    // there are enough output columns, or multiple complete M64 tiles.
    // Narrow outputs and small K need the extra parallelism of N128.
    const bool wideTuring = deviceArch == 75 && sizeM > 8 && sizeK >= 3072 &&
        (sizeM >= 128 || (sizeN >= 8192 && sizeK >= 4096));
    const bool widePrefill = (deviceArch == 75 || IsAmpereFp8Device(deviceArch)) && sizeM >= 256;
    if ((wideTuring || widePrefill) && sizeN >= 4096 && sizeK >= 1024 &&
        sizeK % 64 == 0 && sizeN % 256 == 0) {
        threadK = 64;
        threadN = 256;
        return true;
    }
    static const int smallM[][2] = {{64, 128}, {128, 64}, {128, 128}};
    // On Turing, the 256-thread tile amortizes the fixed M8 reduction cost
    // better than either 128-thread tile. Keep the established priority on
    // newer architectures until it is benchmarked there.
    static const int smallMTuring[][2] = {{128, 128}, {64, 128}, {128, 64}};
    static const int largeM[][2] = {{64, 128}, {128, 64}, {64, 256}, {128, 128}};
    const int (*cfgs)[2] = sizeM <= 8
        ? (deviceArch == 75 ? smallMTuring : smallM) : largeM;
    int n = sizeM <= 8 ? 3 : 4;
    for (int i = 0; i < n; i++) {
        if (sizeK % cfgs[i][0] == 0 && sizeN % cfgs[i][1] == 0) {
            threadK = cfgs[i][0];
            threadN = cfgs[i][1];
            return true;
        }
    }
    return false;
}

static bool SelectFp4Tile(int sizeM, int sizeN, int sizeK,
                          int &threadK, int &threadN) {
    // A narrower N tile gives small-M matrices more independent output
    // stripes and less cross-CTA reduction. Bound this policy to the tested
    // SM120 shape range; wide matrices and other architectures keep their
    // original priority. The limit scales with the device's SM count.
    if (sizeM >= 1 && sizeM <= 8 && sizeN >= 2048 && sizeN % 64 == 0 &&
        sizeK >= 1024 && sizeK <= 32768 && sizeK % 128 == 0 && DeviceArch() == 120) {
        int device = 0, sms = 0;
        if (cudaGetDevice(&device) == cudaSuccess &&
            cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device) == cudaSuccess &&
            sizeN / 64 <= sms) {
            threadK = 128;
            threadN = 64;
            return true;
        }
    }
    static const int smallM[][2] = {{128, 128}, {64, 128}, {128, 64}};
    static const int largeM[][2] = {{64, 256}, {64, 128}, {128, 64}};
    const int (*configs)[2] = sizeM <= 16 ? smallM : largeM;
    for (int i = 0; i < 3; i++) {
        if (sizeK % configs[i][0] == 0 &&
            sizeN % configs[i][1] == 0) {
            threadK = configs[i][0];
            threadN = configs[i][1];
            return true;
        }
    }
    return false;
}

template<int Stages> static KernelFn Sm89Nvfp4SplitKernel(bool small) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    return nullptr;
#else
    if (small) return MARLIN_NAMESPACE_NAME::Marlin<
        vllm::kFloat16.id(), vllm::kFE2M1f.id(), vllm::kFloat16.id(), vllm::kFE4M3fn.id(),
        128, 1, 4, 8, true, Stages, 1, false, true, false, false, false, true>;
    return MARLIN_NAMESPACE_NAME::Marlin<
        vllm::kFloat16.id(), vllm::kFE2M1f.id(), vllm::kFloat16.id(), vllm::kFE4M3fn.id(),
        128, 2, 8, 4, false, Stages, 1, false, true, false, false, false, true>;
#endif
}

// Halve N and double the grid only for stripes that never cross a column
// boundary. This preserves the FP32 split-K reduction and scratch size.
static void TuneSm89Nvfp4Launch(int rows, int n, int k, int threadN, int threadK,
                                KernelFn &kernel, int &threads, int &blocks, int &shared) {
    if (blocks != 128 || (rows != 7 && rows != 8 && rows != 28 && rows != 32)) return;
    const bool small = rows <= 8;
    if (threadN != (small ? 128 : 256) || threadK != (small ? 128 : 64)) return;
    // Extra CTAs regress the longest K projection for a single request.
    if (!((n == 512 && k == 2048) ||
          (n == 2048 && (k == 2048 || k == 6144 || (!small && k == 10240))))) return;
    const int kt = k / threadK, nt = n / threadN;
    const int iters = (kt * nt + blocks - 1) / blocks;
    if (nt > blocks || kt % iters != 0) return;

    constexpr int stages = 3;
    const int tileN = threadN / 2;
    const int b = stages * tileN * threadK / 2;
    const int red = (2 * (tileN / 16) + 1) * 16 * (small ? 1 : 2) * 16;
    const int bRedBias = std::max(std::max(b, red), std::min(b, red) + tileN * 2);
    const int scales = stages * (threadK / 16) * tileN;
    const int bytes = bRedBias + scales + stages * (small ? 8 : 32) * threadK * 2;
    if (bytes > shared) return;

    KernelFn candidate = Sm89Nvfp4SplitKernel<stages>(small);
    if (!candidate) return;
    cudaFuncAttributes attr{};
    if (cudaFuncGetAttributes(&attr, candidate) != cudaSuccess) {
        cudaGetLastError();
        return;
    }
    if (attr.binaryVersion < 80 || attr.ptxVersion < 80) return;
    kernel = candidate;
    threads = 128;
    blocks *= 2;
    shared = bytes;
}

// The original launch reserves all 64 KiB of SM75 shared memory for one
// resident CTA. These measured M=1..8 shapes can use two resident CTAs without
// changing the weight layout or growing the per-weight reduction scratch.
// Enable tuning by default only for the measured 68-SM Turing device and
// shapes. Other shapes, prefill, and architectures keep their dispatch;
// FASTLLM_CUDA_NVFP4_SM75_DECODE_TUNE=0 restores the untuned launch.
static int Sm75Nvfp4DecodeTuneMode() {
    static const int mode = []() {
        const char *value = std::getenv("FASTLLM_CUDA_NVFP4_SM75_DECODE_TUNE");
        if (value == nullptr) return 3;
        if (!std::strcmp(value, "1")) return 3;
        if (!std::strcmp(value, "linear")) return 1;
        if (!std::strcmp(value, "swiglu")) return 2;
        return 0;
    }();
    return mode;
}

static bool Sm75Nvfp4DecodeTuneShape(int sizeM, int sizeN, int sizeK, bool swiglu) {
    if (sizeM < 1 || sizeM > 8 ||
        !(Sm75Nvfp4DecodeTuneMode() & (swiglu ? 2 : 1))) return false;
    return swiglu ? sizeN == 17408 && sizeK == 5120 :
        sizeN == 5120 && (sizeK == 3072 || sizeK == 8704);
}

static bool TuneSm75Nvfp4DecodeLaunch(
        int device, int arch, int sizeM, int sizeN, int sizeK,
        int sms, bool swiglu, KernelFn &kernel, int &threads,
        int &blocks, int &shared) {
    if (arch != 75 || sms != 68 ||
        !Sm75Nvfp4DecodeTuneShape(sizeM, sizeN, sizeK, swiglu)) return false;

    int tunedThreads = threads;
    KernelFn tunedKernel = swiglu ? kernel :
        PickFp4Kernel(sizeM, 128, 64, true, 2, tunedThreads);
    if (tunedKernel == nullptr) return false;
    constexpr int tunedShared = 32 * 1024;
    // The paired N128/K128 epilogue needs 22 KiB; the N64/K128 projection
    // needs 13 KiB. 32 KiB admits two CTAs while retaining a safety margin.
    // At two CTAs/SM, N<=128 uses at most the existing sms*8*256 FP32
    // scratch elements and fewer than the existing sms*4 lock entries.
    static thread_local std::map<std::pair<int, KernelFn>, int> residency;
    const auto key = std::make_pair(device, tunedKernel);
    auto it = residency.find(key);
    if (it == residency.end()) {
        int active = 0;
        if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                &active, tunedKernel, tunedThreads, tunedShared) != cudaSuccess) {
            return false;
        }
        it = residency.emplace(key, active).first;
    }
    // Marlin uses inter-CTA spin barriers. Never launch more persistent
    // CTAs than can be resident together on the device.
    if (it->second < 2) return false;
    kernel = tunedKernel;
    threads = tunedThreads;
    blocks = 2 * sms;
    shared = tunedShared;
    static thread_local std::set<std::pair<int, std::pair<int, int>>> reported;
    if (reported.emplace(device, std::make_pair(sizeM, swiglu ? -sizeK : sizeK)).second) {
        printf("[Fastllm] SM75 NVFP4 decode tuned GPU %d: M=%d N=%d K=%d "
               "swiglu=%d blocks=%d threads=%d shared=%d.\n",
               device, sizeM, sizeN, sizeK, swiglu ? 1 : 0,
               blocks, threads, shared);
    }
    return true;
}


// SM75 dense NVFP4 Marlin launch tuning for steady-state small-M decode/verify
// shapes (C1..C4: M=1..32) when falling back to Marlin (e.g. M=25..32 on
// o_proj/qkv_ctx/fc_proj). Preserves exact Marlin NVFP4->FP16 dequant and FP32
// accumulation; leaves prefill (M>32) and other SMs untouched.
static bool TuneSm75Nvfp4SmallMLaunch(
        int device, int arch, int sizeM, int sizeN, int sizeK,
        int sms, int maxShared, KernelFn &kernel, int &threads,
        int &blocks, int &shared) {
    if (arch != 75 || sms != 68 || sizeM < 1 || sizeM > 32 ||
        sizeK % 128 != 0 || sizeN % 64 != 0) {
        return false;
    }
    int wantK = 0, wantN = 0, wantBlocks = 0, wantShared = maxShared;
    if (sizeN == 512 && sizeK == 2048) {
        wantK = 128; wantN = 64; wantBlocks = 32;
        wantShared = (sizeM <= 16) ? maxShared : 32 * 1024;
    } else if (sizeN == 124160 && sizeK == 2048) {
        if (sizeM <= 16) {
            wantK = 128; wantN = 128; wantBlocks = 128; wantShared = 32 * 1024;
        } else {
            wantK = 128; wantN = 64; wantBlocks = 136; wantShared = 32 * 1024;
        }
    } else if ((sizeN == 2048 && (sizeK == 2048 || sizeK == 6144 || sizeK == 10240)) ||
               ((sizeN == 2560 || sizeN == 12288) && sizeK == 2048)) {
        wantK = 128; wantN = 64;
        if (sizeN == 2048 && sizeK == 2048 && sizeM <= 8) {
            wantBlocks = 64; wantShared = maxShared;
        } else {
            wantBlocks = (sizeM > 16 && (sizeN == 2048 || sizeN == 2560) && sizeK != 6144)
                ? 136 : 128;
            wantShared = 32 * 1024;
        }
    } else {
        return false;
    }
    if ((wantBlocks + 1) * wantN > sms * 256 || wantBlocks >= sms * 4 || wantShared > maxShared) {
        return false;
    }
    int tunedThreads = 0;
    KernelFn tunedKernel = PickFp4Kernel(sizeM, wantK, wantN, sizeM <= 8, 2, tunedThreads);
    if (tunedKernel == nullptr) return false;
    static thread_local std::map<std::tuple<int, KernelFn, int>, int> residency;
    const auto key = std::make_tuple(device, tunedKernel, wantShared);
    auto it = residency.find(key);
    if (it == residency.end()) {
        int active = 0;
        if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                &active, tunedKernel, tunedThreads, wantShared) != cudaSuccess) {
            return false;
        }
        it = residency.emplace(key, active).first;
    }
    if (wantBlocks > it->second * sms) return false;
    kernel = tunedKernel;
    threads = tunedThreads;
    blocks = wantBlocks;
    shared = wantShared;
    return true;
}

// SM75 zero-spinlock direct-Marlin NVFP4 HMMA kernel.
// Reads the exact existing Marlin-packed b_q_weight (128-bit uint4 coalesced)
// and S0E5M3 b_scales (uint2), decodes NVFP4->FP16 in registers with zero
// weight shared memory, accumulates in FP32 via mma.sync.aligned.m16n8k8,
// multiplies by FP32 global_scale, and writes FP16 output.
__device__ __forceinline__ uint32_t Sm75Nvfp4DecodePairBits(uint32_t word, half2 scale) {
    uint32_t bits = ((word & 0x00080008u) << 12) | ((word & 0x00070007u) << 9);
    half2 h = __hmul2(*reinterpret_cast<half2 *>(&bits), scale);
    return *reinterpret_cast<uint32_t *>(&h);
}

__device__ __forceinline__ half2 Sm75Nvfp4S0E5M3ToHalf2(uint32_t byteVal) {
    return __half2half2(__ushort_as_half((uint16_t)((byteVal & 0xFFu) << 7)));
}

struct DraftFeatures {
    const half *data[5];
};
template<bool Bf16>
__device__ __forceinline__ uint32_t LoadDraftPair(const half *src) {
    const uint32_t word = __ldg(reinterpret_cast<const uint32_t *>(src));
    if constexpr (!Bf16) return word;
    const half2 pair = __floats2half2_rn(__uint_as_float(word << 16), __uint_as_float(word & 0xffff0000u));
    return *reinterpret_cast<const uint32_t *>(&pair);
}

template <int NT, int K_WARPS, int SPLIT_K, bool Finish = false, bool Bf16 = false, bool Gather = false, bool Gate = false>
__global__ __launch_bounds__(K_WARPS * (Gate ? 64 : 32))
void Sm75Nvfp4MarlinDirectSw4Kernel(
        const half * __restrict__ X,
        const uint32_t * __restrict__ W,
        const uint8_t * __restrict__ S,
        const float * __restrict__ globalScale,
        half * __restrict__ C,
        float * __restrict__ scratch,
        int M, int N, int K, unsigned *arrival, DraftFeatures features) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    constexpr int BN = 64;
    constexpr int BM = NT * 8;
    constexpr int THREADS = K_WARPS * 32;

    const int side = Gate ? threadIdx.x / THREADS : 0;
    const int tile64 = blockIdx.x + side * gridDim.x;
    const int skIdx = (SPLIT_K > 1) ? blockIdx.y : 0;
    const int nBase = tile64 * BN;

    const int tid = Gate ? threadIdx.x % THREADS : threadIdx.x;
    const int wk = tid >> 5;
    const int lane = tid & 31;
    const int groupID = lane >> 2;
    const int tidInGroup = lane & 3;

    const int numGroups = K >> 4;
    const int gStart = (SPLIT_K > 1) ? (numGroups * skIdx) / SPLIT_K : 0;
    const int gEnd   = (SPLIT_K > 1) ? (numGroups * (skIdx + 1)) / SPLIT_K : numGroups;
    const size_t wGroupStride = (size_t)(N >> 6) * 128;

    float d0[4][NT], d1[4][NT], d2[4][NT], d3[4][NT];
#pragma unroll
    for (int s = 0; s < 4; ++s)
#pragma unroll
        for (int nt = 0; nt < NT; ++nt)
            d0[s][nt] = d1[s][nt] = d2[s][nt] = d3[s][nt] = 0.0f;

    const half *xRowPtr[NT];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        int r = nt * 8 + groupID;
        xRowPtr[nt] = X + (size_t)(r < M ? r : 0) * K;
    }

    int g = gStart + wk;
    if (g < gEnd) {
        uint4 qw = __ldg(reinterpret_cast<const uint4 *>(W + (size_t)g * wGroupStride + (size_t)tile64 * 128) + lane);
        uint2 su = __ldg(reinterpret_cast<const uint2 *>(S + (size_t)g * N + (size_t)tile64 * 64 + groupID * 8));
        uint32_t b_k0[NT], b_k1[NT];
        int kOff0 = g * 16 + tidInGroup * 2;
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            b_k0[nt] = LoadDraftPair<Bf16>((Gather ? features.data[kOff0 >> 11] + groupID * 2048 + (kOff0 & 2047) : xRowPtr[nt] + kOff0));
            b_k1[nt] = LoadDraftPair<Bf16>((Gather ? features.data[kOff0 >> 11] + groupID * 2048 + (kOff0 & 2047) : xRowPtr[nt] + kOff0) + 8);
        }

        for (;;) {
            int gNext = g + K_WARPS;
            uint4 qwNext;
            uint2 suNext;
            uint32_t bk0Next[NT], bk1Next[NT];
            if (gNext < gEnd) {
                qwNext = __ldg(reinterpret_cast<const uint4 *>(W + (size_t)gNext * wGroupStride + (size_t)tile64 * 128) + lane);
                suNext = __ldg(reinterpret_cast<const uint2 *>(S + (size_t)gNext * N + (size_t)tile64 * 64 + groupID * 8));
                int kN0 = gNext * 16 + tidInGroup * 2;
#pragma unroll
                for (int nt = 0; nt < NT; ++nt) {
                    bk0Next[nt] = LoadDraftPair<Bf16>((Gather ? features.data[kN0 >> 11] + groupID * 2048 + (kN0 & 2047) : xRowPtr[nt] + kN0));
                    bk1Next[nt] = LoadDraftPair<Bf16>((Gather ? features.data[kN0 >> 11] + groupID * 2048 + (kN0 & 2047) : xRowPtr[nt] + kN0) + 8);
                }
            }

            uint32_t qArr[4] = {qw.x, qw.y, qw.z, qw.w};
            half2 s0Arr[4] = {
                Sm75Nvfp4S0E5M3ToHalf2(su.x),        Sm75Nvfp4S0E5M3ToHalf2(su.x >> 8),
                Sm75Nvfp4S0E5M3ToHalf2(su.y),        Sm75Nvfp4S0E5M3ToHalf2(su.y >> 8)
            };
            half2 s1Arr[4] = {
                Sm75Nvfp4S0E5M3ToHalf2(su.x >> 16),  Sm75Nvfp4S0E5M3ToHalf2(su.x >> 24),
                Sm75Nvfp4S0E5M3ToHalf2(su.y >> 16),  Sm75Nvfp4S0E5M3ToHalf2(su.y >> 24)
            };
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                uint32_t q = qArr[s];
                uint32_t a0_k0 = Sm75Nvfp4DecodePairBits(q, s0Arr[s]);
                uint32_t a1_k0 = Sm75Nvfp4DecodePairBits(q >> 8, s1Arr[s]);
                uint32_t a0_k1 = Sm75Nvfp4DecodePairBits(q >> 4, s0Arr[s]);
                uint32_t a1_k1 = Sm75Nvfp4DecodePairBits(q >> 12, s1Arr[s]);
#pragma unroll
                for (int nt = 0; nt < NT; ++nt) {
                    fastllm_sm75::Mma(d0[s][nt], d1[s][nt], d2[s][nt], d3[s][nt],
                                     a0_k0, a1_k0, b_k0[nt]);
                    fastllm_sm75::Mma(d0[s][nt], d1[s][nt], d2[s][nt], d3[s][nt],
                                     a0_k1, a1_k1, b_k1[nt]);
                }
            }
            if (gNext >= gEnd) break;
            g = gNext;
            qw = qwNext;
            su = suNext;
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                b_k0[nt] = bk0Next[nt];
                b_k1[nt] = bk1Next[nt];
            }
        }
    }

    const float gs = __ldg(globalScale);
    if constexpr (K_WARPS == 1 && SPLIT_K == 1) {
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            int col0 = nBase + s * 16 + groupID, col1 = col0 + 8;
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                int r0 = nt * 8 + tidInGroup * 2, r1 = r0 + 1;
                if (r0 < M) {
                    C[(size_t)r0 * N + col0] = __float2half_rn(d0[s][nt] * gs);
                    C[(size_t)r0 * N + col1] = __float2half_rn(d2[s][nt] * gs);
                }
                if (r1 < M) {
                    C[(size_t)r1 * N + col0] = __float2half_rn(d1[s][nt] * gs);
                    C[(size_t)r1 * N + col1] = __float2half_rn(d3[s][nt] * gs);
                }
            }
        }
    } else if constexpr (Gate) {
        // The two sets of warps read the same input but project the two
        // halves of the gate/up matrix. Preserve the original BF16 boundary.
        static_assert(NT == 1 && K_WARPS == 4 && SPLIT_K == 1);
        __shared__ float4 tmp[2][4][32];
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            tmp[side][wk][lane] = {d0[s][0], d1[s][0], d2[s][0], d3[s][0]};
            __syncthreads();
            if (side == 0) {
                const int row = tid >> 4, col = tid & 15;
                const int l = (col & 7) * 4 + (row >> 1), v = (col >> 3) * 2 + (row & 1);
                half h[2];
#pragma unroll
                for (int p = 0; p < 2; ++p) {
                    float sum = 0.f;
#pragma unroll
                    for (int w = 0; w < 4; ++w) sum += reinterpret_cast<const float *>(&tmp[p][w][l])[v];
                    h[p] = __float2half_rz(__bfloat162float(__float2bfloat16_rn(__half2float(__float2half_rn(sum * gs)))));
                }
                const half act = __hdiv(h[0], __hadd(__float2half(1.f), hexp(-h[0]))) * h[1];
                reinterpret_cast<__nv_bfloat16 *>(C)[row * (N / 2) + nBase + 16 * s + col] =
                    __float2bfloat16_rn(__half2float(act));
            }
            if (s != 3) __syncthreads();
        }
    } else {
        __shared__ float red[K_WARPS][16][BM + 1];

#pragma unroll
        for (int s = 0; s < 4; ++s) {
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                int c0 = nt * 8 + tidInGroup * 2;
                red[wk][groupID    ][c0 + 0] = d0[s][nt];
                red[wk][groupID    ][c0 + 1] = d1[s][nt];
                red[wk][groupID + 8][c0 + 0] = d2[s][nt];
                red[wk][groupID + 8][c0 + 1] = d3[s][nt];
            }
            __syncthreads();
            constexpr int ELEMS = 16 * BM;
            for (int idx = tid; idx < ELEMS; idx += THREADS) {
                int tok = idx >> 4, nLoc = idx & 15;
                if (tok < M) {
                    float sum = 0.0f;
#pragma unroll
                    for (int k = 0; k < K_WARPS; ++k) sum += red[k][nLoc][tok];
                    size_t off = (size_t)tok * N + nBase + s * 16 + nLoc;
                    if constexpr (SPLIT_K == 1) {
                        C[off] = __float2half_rn(sum * gs);
                    } else {
                        scratch[(size_t)skIdx * M * N + off] = sum;
                    }
                }
            }
            if (s + 1 < 4) __syncthreads();
        }
        if constexpr (Finish) {
            static_assert(NT == 1 && SPLIT_K > 1);
            // One counter per 64 columns in the zeroed Marlin lock array.
            // The last block sums FP32 planes in the original split order.
            __shared__ int last;
            __syncthreads();
            if (tid == 0) {
                __threadfence();
                last = atomicInc(arrival + tile64, SPLIT_K - 1) == SPLIT_K - 1;
                __threadfence();
            }
            __syncthreads();
            if (!last) return;
#pragma unroll
            for (int pos = tid; pos < 8 * 64; pos += THREADS) {
                const int idx = (pos >> 6) * N + nBase + (pos & 63);
                const float val = fastllm_sm75::SumSplits<SPLIT_K>(scratch, 8 * N, idx);
                const half h = __float2half_rn(val * gs);
                if constexpr (Bf16 || Gather) reinterpret_cast<__nv_bfloat16 *>(C)[idx] = __float2bfloat16_rn(__half2float(h));
                else C[idx] = h;
            }
        }

    }
#endif
}

template <int Splits>
__global__ void Sm75Nvfp4Finish(const float *partials, const float *scale, half *output, int count) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count) {
        output[idx] = __float2half_rn(fastllm_sm75::SumSplits<Splits>(partials, count, idx) * __ldg(scale));
    }
}

template <int Tiles, int Warps, int Splits>
static bool LaunchSm75Nvfp4(const half *input, const uint32_t *weight,
                            const uint8_t *scales, const float *globalScale, half *output,
                            int rows, int columns, int inner) {
    if (!Qwen4HasKernelImage<Sm75Nvfp4MarlinDirectSw4Kernel<Tiles, Warps, Splits>, 75>()) return false;
    fastllm_sm75::SplitPartials workspace;
    const int count = rows * columns;
    if constexpr (Splits > 1) {
        if (!workspace.Allocate((size_t)Splits * count)) return false;
    }
    Sm75Nvfp4MarlinDirectSw4Kernel<Tiles, Warps, Splits><<<dim3(columns / 64, Splits), Warps * 32, 0, cudaStreamPerThread>>>(
        input, weight, scales, globalScale, output, workspace.Get(), rows, columns, inner, nullptr, {});
    if constexpr (Splits > 1) {
        if (cudaGetLastError() != cudaSuccess) return false;
        Sm75Nvfp4Finish<Splits><<<(count + 255) / 256, 256, 0, cudaStreamPerThread>>>(
            workspace.Get(), globalScale, output, count);
    }
    return cudaGetLastError() == cudaSuccess;
}

static bool TrySm75Nvfp4DirectGemm(
        int arch, int sms,
        const void *a, const uint32_t *b_q_weight, const void *b_scales,
        const float *global_scale, void *c,
        int size_m, int size_n, int size_k) {
    if (arch != 75 || sms != 68 || size_m < 1 || size_m > 32 ||
        (size_n % 64) != 0 || (size_k % 64) != 0 ||
        (uintptr_t(a) & 15) != 0 || (uintptr_t(b_q_weight) & 15) != 0 ||
        (uintptr_t(b_scales) & 7) != 0) {
        return false;
    }

    int kw = 0, sk = 0;
    if (size_n == 512 && size_k == 2048) {
        kw = 4; sk = 8;
    } else if ((size_n == 2048 || size_n == 2560) && size_k == 2048) {
        if (size_m > 24) return false;
        kw = 4; sk = 4;
    } else if (size_n == 2048 && size_k == 6144) {
        kw = 4; sk = (size_m <= 8) ? 8 : 4;
    } else if (size_n == 2048 && size_k == 10240) {
        if (size_m > 24) return false;
        kw = 4; sk = (size_m <= 16) ? 8 : 4;
    } else if (size_n == 12288 && size_k == 2048) {
        kw = 4; sk = 1;
    } else if (size_n == 124160 && size_k == 2048) {
        sk = 1;
        if (size_m <= 8) kw = 2;
        else if (size_m <= 16) kw = 1;
        else if (size_m <= 24) kw = 4;
        else kw = 2;
    } else {
        return false;
    }

    auto launch = [&](auto ntTag) {
        constexpr int NT = decltype(ntTag)::value;
        using Launch = decltype(&LaunchSm75Nvfp4<NT, 1, 1>);
        Launch fn = nullptr;
        if (sk == 8) fn = LaunchSm75Nvfp4<NT, 4, 8>;
        else if (sk == 4) fn = LaunchSm75Nvfp4<NT, 4, 4>;
        else if (kw == 4) fn = LaunchSm75Nvfp4<NT, 4, 1>;
        else if (kw == 2) fn = LaunchSm75Nvfp4<NT, 2, 1>;
        else fn = LaunchSm75Nvfp4<NT, 1, 1>;
        return fn(static_cast<const half *>(a), b_q_weight,
                  static_cast<const uint8_t *>(b_scales), global_scale, static_cast<half *>(c),
                  size_m, size_n, size_k);
    };

    if (size_m <= 8)       return launch(std::integral_constant<int, 1>{});
    if (size_m <= 16)      return launch(std::integral_constant<int, 2>{});
    if (size_m <= 24)      return launch(std::integral_constant<int, 3>{});
    return launch(std::integral_constant<int, 4>{});
}

static bool PrepareKernels(int device) {
    int prev = -1;
    cudaGetDevice(&prev);
    if (prev != device && cudaSetDevice(device) != cudaSuccess) return false;

    const int deviceArch = DeviceArch();
    int maxShared = 0;
    bool ok = cudaDeviceGetAttribute(&maxShared,
                                     cudaDevAttrMaxSharedMemoryPerBlockOptin,
                                     device) == cudaSuccess &&
              maxShared > 0;
    static const int tiles[][2] = {{64, 128}, {128, 64}, {128, 128}, {64, 256}};
    if (ok) {
        // Cover every non-m8 thread_m specialization. In particular, rows
        // 33..48 select thread_m=3; without preparing that specialization its
        // first real launch can fail with too much dynamic shared memory.
        for (int m : {4, 8, 16, 32, 48, 64}) {
            for (auto &t : tiles) {
                for (int gb : {8, -1}) {
                    int threads = 0;
                    KernelFn k = PickKernel(m, t[0], t[1], gb, m <= 8,
                                            deviceArch, threads);
                    if (k == nullptr) continue;
                    if (cudaFuncSetAttribute(
                            k, cudaFuncAttributeMaxDynamicSharedMemorySize,
                            maxShared) != cudaSuccess) {
                        ok = false;
                        break;
                    }
                }
                if (!ok) break;
            }
            if (!ok) break;
        }
    }
    if (prev >= 0 && prev != device) cudaSetDevice(prev);
    return ok;
}

static bool EnsureKernels(int device) {
    static std::mutex mu;
    static std::vector<int8_t> ready;
    std::lock_guard<std::mutex> lock(mu);
    if (device < 0) return false;
    if ((int)ready.size() <= device) ready.resize(device + 1, -1);
    if (ready[device] < 0) ready[device] = PrepareKernels(device) ? 1 : 0;
    return ready[device] == 1;
}

static bool PrepareFp4Kernels(int device) {
    int previous = -1;
    cudaGetDevice(&previous);
    if (previous != device && cudaSetDevice(device) != cudaSuccess) return false;

    int major = 0, minor = 0, maxShared = 0;
    bool ok = cudaDeviceGetAttribute(&major,
                                     cudaDevAttrComputeCapabilityMajor,
                                     device) == cudaSuccess &&
              cudaDeviceGetAttribute(&minor,
                                     cudaDevAttrComputeCapabilityMinor,
                                     device) == cudaSuccess &&
              cudaDeviceGetAttribute(&maxShared,
                                     cudaDevAttrMaxSharedMemoryPerBlockOptin,
                                     device) == cudaSuccess &&
              major * 10 + minor >= 75 && maxShared > 0;
    const int stages = major == 7 && minor == 5 ? 2 : 4;
    static const int tiles[][2] = {
        {128, 128}, {64, 128}, {128, 64}, {64, 256}};
    if (ok) {
        for (int m : {4, 8, 16, 32, 48, 64}) {
            for (auto &tile : tiles) {
                int threads = 0;
                KernelFn kernel = PickFp4Kernel(
                    m, tile[0], tile[1], m <= 8, stages, threads);
                if (kernel == nullptr) continue;
                if (cudaFuncSetAttribute(
                        kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                        maxShared) != cudaSuccess) {
                    ok = false;
                    break;
                }
            }
            if (!ok) break;
        }
    }
    if (previous >= 0 && previous != device) cudaSetDevice(previous);
    return ok;
}

static bool EnsureFp4Kernels(int device) {
    static std::mutex mutex;
    static std::vector<int8_t> ready;
    std::lock_guard<std::mutex> lock(mutex);
    if (device < 0) return false;
    if ((int)ready.size() <= device) ready.resize(device + 1, -1);
    if (ready[device] < 0) {
        ready[device] = PrepareFp4Kernels(device) ? 1 : 0;
    }
    return ready[device] == 1;
}

// A graph keeps this reduction workspace across replays. Allocate the largest
// tile once per device, outside the transient graph and prefill arenas.
static float *MarlinReductionWorkspace(int device, int sms) {
    struct Workspace {
        std::mutex mutex;
        void *ptr = nullptr;
    };
    static std::vector<Workspace> buffers(FastllmCudaGetDeviceCount());
    if (device < 0 || size_t(device) >= buffers.size()) return nullptr;
    auto &buffer = buffers[device];
    std::lock_guard<std::mutex> lock(buffer.mutex);
    if (!buffer.ptr && FastllmCudaTryDirectMalloc(&buffer.ptr, size_t(sms) * 64 * 256 * sizeof(float)) !=
                       FASTLLM_CUDA_TRY_MALLOC_SUCCESS) return nullptr;
    return static_cast<float *>(buffer.ptr);
}

}  // namespace

bool fastllm_sm75::TryNvfp4DraftHead(const half *input, const uint32_t *weight,
                                    const uint8_t *scales, const float *globalScale,
                                    half *output, int rows, int columns, int inner) {
    // A wide shortlist already supplies enough N tiles. Avoid a split-K reduction.
    if (rows < 1 || rows > 8 || inner != 2048 || columns < 65536 || columns % 64 ||
        (uintptr_t(input) & 15) || (uintptr_t(weight) & 15) || (uintptr_t(scales) & 7)) return false;
    return LaunchSm75Nvfp4<1, 2, 1>(input, weight, scales, globalScale, output, rows, columns, inner);
}

extern "C" bool FastllmCudaMarlinNVFP4DecodeTuneEnabled(
        int size_m, int size_n, int size_k, bool swiglu) {
    if (!Sm75Nvfp4DecodeTuneShape(size_m, size_n, size_k, swiglu)) return false;
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess) return false;
    static thread_local std::map<int, bool> devices;
    auto it = devices.find(device);
    if (it == devices.end()) {
        int arch = 0, sms = 0;
        bool supported = DeviceOk(&arch) && arch == 75 &&
            cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device) == cudaSuccess &&
            sms == 68;
        it = devices.emplace(device, supported).first;
    }
    return it->second;
}

extern "C" bool FastllmCudaMarlinNVFP4Supported(int size_n, int size_k) {
    if (!DeviceOk() || size_n <= 0 || size_k <= 0 ||
        size_n % 64 != 0 || size_k % 64 != 0 ||
        !((size_k % 64 == 0 && size_n % 128 == 0) ||
          (size_k % 128 == 0 && size_n % 64 == 0))) {
        return false;
    }
    int device = 0;
    return cudaGetDevice(&device) == cudaSuccess &&
           EnsureFp4Kernels(device);
}

extern "C" bool FastllmCudaMarlinHalfFP8Gemm(
        const void *a, const uint32_t *b_q_weight, const void *b_scales,
        void *c, int size_m, int size_n, int size_k, int group_size,
        int *workspace) {
    int deviceArch = 0;
    if (!DeviceOk(&deviceArch) || size_m <= 0 || size_n <= 0 || size_k <= 0) {
        return false;
    }
    if (group_size != 128 && group_size != -1) return false;
    if (size_n % 64 != 0 || size_k % 64 != 0) return false;
    if (group_size == 128 && size_k % 128 != 0) return false;

    int dev = 0, sms = 0, maxShared = 0;
    cudaGetDevice(&dev);
    if (!EnsureKernels(dev)) return false;
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    cudaDeviceGetAttribute(&maxShared, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
    if (sms <= 0 || maxShared <= 0) return false;

    float *cTmp = MarlinReductionWorkspace(dev, sms);
    if (!cTmp) return false;
    FastllmCudaGraphRecordSharedResource(cTmp);
    FastllmCudaGraphRecordSharedResource(workspace);

    int numGroups = (group_size == -1) ? 1 : (size_k / group_size);
    int groupBlocks = (group_size == -1) ? -1 : (group_size / 16);

    // A Marlin kernel invocation can process many complete 64-row blocks, but
    // its internal parallel count is deliberately integral. Launch the bulk
    // and the final partial block separately; otherwise e.g. M=534 computes
    // only 512 rows and leaves the tail uninitialised.
    int row = 0;
    int remaining = size_m;
    const int maxParallel = size_n <= 4096 ? 128 : 16;
    while (remaining > 0) {
        int chunkM = remaining;
        if (remaining >= 64) {
            chunkM = std::min(remaining / 64, maxParallel) * 64;
        }

        int threadK = 0, threadN = 0;
        if (!SelectTile(chunkM, size_n, size_k, deviceArch, groupBlocks,
                        threadK, threadN)) {
            return false;
        }

        int threads = 0;
        bool m8 = chunkM <= 8;
        KernelFn kernel = PickKernel(chunkM, threadK, threadN, groupBlocks,
                                     m8, deviceArch, threads);
        if (kernel == nullptr) return false;

        const half *chunkA = reinterpret_cast<const half *>(a) +
                             (size_t)row * size_k;
        half *chunkC = reinterpret_cast<half *>(c) + (size_t)row * size_n;
        kernel<<<sms, threads, maxShared, cudaStreamPerThread>>>(
            reinterpret_cast<const int4 *>(chunkA),
            reinterpret_cast<const int4 *>(b_q_weight),
            reinterpret_cast<int4 *>(chunkC),
            reinterpret_cast<int4 *>(cTmp),
            nullptr, nullptr,
            reinterpret_cast<const int4 *>(b_scales),
            nullptr, nullptr, nullptr,
            numGroups, chunkM, size_n, size_k, size_k, workspace,
            /*has_bias=*/false, /*use_atomic_add=*/false,
            /*use_fp32_reduce=*/true, maxShared);
        if (cudaPeekAtLastError() != cudaSuccess) return false;

        row += chunkM;
        remaining -= chunkM;
    }
    return true;
}

static bool BFloat16MXFP8Gemm(
        const void *a, const uint32_t *weight, const uint8_t *scales,
        void *c, int rows, int columns, int inner, int *workspace, bool floatOutput) {
    int arch = 0;
    if (!DeviceOk(&arch) || arch < 80 || rows <= 0 || columns <= 0 ||
        inner <= 0 || columns % 64 || inner % 64 ||
        (columns % 128 && inner % 128) || !a || !weight || !scales ||
        !c || !workspace || (floatOutput && rows > 8)) return false;
    int device = 0, sms = 0, shared = 0;
    cudaGetDevice(&device);
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device);
    cudaDeviceGetAttribute(&shared, cudaDevAttrMaxSharedMemoryPerBlockOptin, device);
    // Small-M parallel reduction needs two 16-row fragments per CTA, at
    // most 2 * sms * 16 * 128 floats; this existing workspace is larger.
    if (sms <= 0 || shared <= 0) return false;
    float *cTmp = MarlinReductionWorkspace(device, sms);
    if (!cTmp) return false;
    FastllmCudaGraphRecordSharedResource(cTmp);
    FastllmCudaGraphRecordSharedResource(workspace);
    const int tile = columns % 128 != 0 ? 1 : 0;
    // Configure every tail specialization before entering a capture. A later
    // prefill may have a different tail, but the captured scratch never moves.
    static thread_local std::map<int, bool> prepared;
    if (!prepared.count(device)) {
        cudaStreamCaptureStatus capture;
        if (cudaStreamIsCapturing(cudaStreamPerThread, &capture) != cudaSuccess ||
            capture != cudaStreamCaptureStatusNone) return false;
        for (int kind : {0, 1}) for (int m : {8, 16, 32, 48, 64}) {
            if (cudaFuncSetAttribute(PickBf16Mxfp8Kernel(m, kind),
                    cudaFuncAttributeMaxDynamicSharedMemorySize, shared) != cudaSuccess)
                return false;
        }
        for (int kind : {0, 1}) {
            if (cudaFuncSetAttribute(PickBf16Mxfp8Kernel(8, kind, true),
                    cudaFuncAttributeMaxDynamicSharedMemorySize,
                    Bf16Mxfp8SharedBytes(8, kind)) != cudaSuccess) return false;
        }
        for (int kind : {0, 1}) {
            if (cudaFuncSetAttribute(PickBf16Mxfp8Kernel(8, kind, false, true),
                    cudaFuncAttributeMaxDynamicSharedMemorySize,
                    Bf16Mxfp8SharedBytes(8, kind)) != cudaSuccess) return false;
        }
        if (arch == 90) for (bool reduce : {false, true}) {
            if (cudaFuncSetAttribute(PickBf16Mxfp8Kernel(8, 2, reduce),
                    cudaFuncAttributeMaxDynamicSharedMemorySize,
                    Bf16Mxfp8SharedBytes(8, 2)) != cudaSuccess) return false;
        }
        bool verifyEightStages = false;
#ifdef FASTLLM_ENABLE_MXFP8_LINEAR_SM103
        if (arch == 103 && sms == 148 && Bf16Mxfp8SharedBytes(6, 0, 8) <= shared) {
            verifyEightStages = cudaFuncSetAttribute(VerifyQkvProjection<8>(),
                cudaFuncAttributeMaxDynamicSharedMemorySize, Bf16Mxfp8SharedBytes(6, 0, 8)) == cudaSuccess;
            if (!verifyEightStages) cudaGetLastError();
        }
#endif
        prepared.emplace(device, verifyEightStages);
    }
    for (int row = 0; row < rows;) {
        int count = rows - row;
        if (count >= 64) count = std::min(count / 64, 128) * 64;
        int chunkTile = tile;
        // Hopper: wider K tiles shorten the short-batch weight pipeline.
        // Single-row, FP32-output and other architectures retain their dispatch.
        if (!floatOutput && rows >= 2 && rows <= 8 && arch == 90 &&
            inner % 128 == 0 && columns % 128 == 0) {
            if (columns <= 1024) chunkTile = 1;
            else if (inner >= 1280) chunkTile = 2;
        }
        // Avoid the serial split-K dependency chain only for thin small-M
        // projections. Wider tiles have few contributors and favor the old
        // reduction. Keep the partition, MMA order, and FP32 summation order.
        const int threadN = chunkTile == 1 ? 64 : 128;
        const bool parallelReduce = !floatOutput && count <= 8 && inner >= 512 &&
                                    columns / threadN <= sms / 4;
        KernelFn kernel = PickBf16Mxfp8Kernel(count, chunkTile, parallelReduce, floatOutput);
        int launchShared = Bf16Mxfp8SharedBytes(count, chunkTile);
        if (launchShared > shared) return false;
        dim3 grid(sms);
#ifdef FASTLLM_ENABLE_MXFP8_LINEAR_SM103
        if (arch == 103 && sms == 148 && rows == 6 && columns == 32768 && inner == 1280 && !floatOutput) {
            kernel = VerifyQueryProjection<4>();
            grid.y = 2;
        } else if (arch == 103 && sms == 148 && rows == 6 && columns == 1792 && inner == 5120 && !floatOutput) {
            if (prepared.at(device)) {
                // All eight 64-K tiles in a stripe can be in flight together.
                kernel = VerifyQkvProjection<8>();
                launchShared = Bf16Mxfp8SharedBytes(6, 0, 8);
            } else {
                kernel = VerifyQkvProjection<4>();
            }
        }
#endif
        kernel<<<grid, chunkTile == 2 ? 256 : 128, launchShared, cudaStreamPerThread>>>(
            reinterpret_cast<const int4 *>(static_cast<const uint16_t *>(a) + (size_t)row * inner),
            reinterpret_cast<const int4 *>(weight),
            reinterpret_cast<int4 *>(static_cast<char *>(c) + (size_t)row * columns * (floatOutput ? 4 : 2)),
            reinterpret_cast<int4 *>(cTmp), nullptr, nullptr,
            reinterpret_cast<const int4 *>(scales), nullptr, nullptr, nullptr,
            inner / 32, count, columns, inner, inner, workspace,
            false, false, true, shared);
        if (cudaPeekAtLastError() != cudaSuccess) return false;
        row += count;
    }
    return true;
}

extern "C" bool FastllmCudaDsparkContextProjection(const void *a, const void *weights, void *output, int rows) {
#if defined(FASTLLM_ENABLE_MXFP8_LINEAR_SM103) && (!defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800)
    if (!a || !weights || !output || rows < 2 || rows > 8) return false;
    KernelFn kernel = MARLIN_NAMESPACE_NAME::Marlin<
        vllm::kBFloat16.id(), vllm::kFE4M3fn.id(), vllm::kBFloat16.id(), vllm::kFE8M0fnu.id(),
        128, 1, 8, 4, true, 4, 2, false, true, false, false, false, true, false, false, false, true>;
    constexpr int sms = 148;
    const int shared = Bf16Mxfp8SharedBytes(rows, 0);
    static thread_local std::map<int, bool> devices;
    int device = FastllmCudaGetDevice();
    if (!devices.count(device)) {
        if (FastllmCudaGraphIsCapturingFast()) return false;
        int arch = 0, count = 0;
        bool ready = DeviceOk(&arch) && arch == 103 &&
            cudaDeviceGetAttribute(&count, cudaDevAttrMultiProcessorCount, device) == cudaSuccess && count == sms &&
            cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, shared) == cudaSuccess;
        if (!ready) cudaGetLastError();
        devices.emplace(device, ready);
    }
    if (!devices.at(device)) return false;
    // Each captured invocation owns its partials and locks, including when two
    // different requests execute concurrently on the same device.
    constexpr size_t partialBytes = 3 * 2 * sms * 16 * 128 * sizeof(float);
    constexpr size_t lockBytes = 3 * sms * 4 * sizeof(int);
    void *scratch = nullptr;
    if (FastllmCudaTryMalloc(&scratch, partialBytes + lockBytes) != FASTLLM_CUDA_TRY_MALLOC_SUCCESS) return false;
    int *locks = reinterpret_cast<int *>(static_cast<char *>(scratch) + partialBytes);
    cudaError_t status = cudaMemsetAsync(locks, 0, lockBytes, cudaStreamPerThread);
    if (status == cudaSuccess) {
        kernel<<<dim3(sms, 3), 128, shared, cudaStreamPerThread>>>(
            static_cast<const int4 *>(a), static_cast<const int4 *>(weights), static_cast<int4 *>(output),
            static_cast<int4 *>(scratch), nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            160, rows, 512, 5120, 5120, locks, false, false, true, shared);
        status = cudaGetLastError();
    }
    if (!FastllmCudaFreeAfterCurrentThreadStream(scratch)) FastllmCudaFree(scratch);
    if (status != cudaSuccess) FastllmCudaSetThreadError();
    return status == cudaSuccess;
#else
    return false;
#endif
}

extern "C" bool FastllmCudaMarlinBFloat16MXFP8Gemm(
        const void *a, const uint32_t *weight, const uint8_t *scales,
        void *c, int rows, int columns, int inner, int *workspace) {
    return BFloat16MXFP8Gemm(a, weight, scales, c, rows, columns, inner, workspace, false);
}

extern "C" bool FastllmCudaMarlinBFloat16MXFP8GemmToFloat(
        const void *a, const uint32_t *weight, const uint8_t *scales,
        float *c, int rows, int columns, int inner, int *workspace) {
    return BFloat16MXFP8Gemm(a, weight, scales, c, rows, columns, inner, workspace, true);
}

static bool LaunchDraftNvfp4Sm75(const fastllm::Data &input, const fastllm::Data &weight,
                                fastllm::Data &output, const std::vector<fastllm::Data> *features, bool swiglu) {
    using namespace fastllm;
    const int arch = FastllmCudaRuntimeArch();
    if ((arch != 75 && arch != 89) || weight.dataType != NVFP4_BLOCK_16 ||
        input.dims.empty() || weight.dims.size() != 2 || input.dims.back() != 2048 ||
        input.dataDevice != CUDA || weight.dataDevice != CUDA || !input.cudaData || !weight.cudaData ||
        input.dataDeviceIds != weight.dataDeviceIds || input.dataDeviceIds.size() != 1 ||
        input.dataDeviceIds[0] != FastllmCudaGetDevice() || !FastllmCudaHasNVFP4MarlinLayout(weight) ||
        (uintptr_t(input.cudaData) & 3) || (uintptr_t(weight.cudaData) & 15)) return false;
    const int n = weight.dims[0], k = weight.dims[1];
    const bool bf = input.dataType == BFLOAT16;
    // Only replace the launches which can absorb a gather, conversion or SwiGLU.
    if (arch == 89 && !bf && !features && !swiglu) return false;
    DraftFeatures sources{};
    if (swiglu) {
        if (input.dataType != FLOAT16 || n != 12288 || k != 2048 || input.Count(0) != 8 * k ||
            output.cpuData || (output.cudaData && (arch != 89 || output.dataType != BFLOAT16 ||
            output.dataDevice != CUDA || output.dataDeviceIds != input.dataDeviceIds ||
            output.expansionBytes < size_t(8) * (n / 2) * 2))) return false;
    } else if (features) {
        // The verification graph captures five contiguous FP16 taps. Read
        // them directly in K order and keep the exact split-K summation.
        if (features->size() != 5 || n != 2048 || k != 10240 || input.dims != std::vector<int>({1, 8, 2048})) return false;
        for (int i = 0; i < 5; ++i) {
            const auto &f = (*features)[i];
            if (f.dataType != FLOAT16 || f.dataDevice != CUDA || f.dataDeviceIds != input.dataDeviceIds ||
                !f.cudaData || (uintptr_t(f.cudaData) & 3) || f.dims != input.dims || f.strides != input.strides) return false;
            sources.data[i] = static_cast<const half *>(f.cudaData);
        }
    } else if ((!bf && input.dataType != FLOAT16) || k != 2048 || input.Count(0) != 8 * k ||
               (bf ? (n != 512 && n != 2560) : (n != 2048 && n != 2560))) return false;
    int sms = 0;
    if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, input.dataDeviceIds[0]) != cudaSuccess ||
        (arch == 75 ? sms != 68 : sms < 64) || input.strides.size() != input.dims.size()) return false;
    int stride = 1;
    for (int i = int(input.dims.size()) - 1; i >= 0; --i) {
        if (input.strides[i] != stride) return false;
        stride *= input.dims[i];
    }
    // Marlin stores its synchronization words and global scale after the packed scales.
    const auto *sc = static_cast<const uint8_t *>(weight.cudaData) + size_t(n) * k / 2;
    auto *locks = reinterpret_cast<unsigned *>(const_cast<uint8_t *>(sc + size_t(n) * k / 16));
    const auto *gs = reinterpret_cast<const float *>(locks + sms * 4);
    if (swiglu) {
        if (!Qwen4HasKernelImage<Sm75Nvfp4MarlinDirectSw4Kernel<1, 4, 1, false, false, false, true>, 75>()) return false;
        auto dims = input.dims;
        dims.back() = n / 2;
        output.dataType = BFLOAT16;
        output.UpdateUnitSize();
        output.Resize(dims);
        output.ToDevice(CUDA, input.dataDeviceIds, false);
        output.Allocate(false);
        Sm75Nvfp4MarlinDirectSw4Kernel<1, 4, 1, false, false, false, true><<<96, 256, 0, cudaStreamPerThread>>>(
            static_cast<const half *>(input.cudaData), static_cast<const uint32_t *>(weight.cudaData), sc, gs,
            static_cast<half *>(output.cudaData), nullptr, 8, n, k, nullptr, {});
        return cudaGetLastError() == cudaSuccess;
    }
    auto launch = [&](auto bfTag, auto skTag, auto gatherTag) {
        constexpr bool Gather = decltype(gatherTag)::value;
        constexpr bool Bf = decltype(bfTag)::value;
        constexpr int Sk = decltype(skTag)::value;
        if (!Qwen4HasKernelImage<Sm75Nvfp4MarlinDirectSw4Kernel<1, 4, Sk, true, Bf, Gather>, 75>()) return false;
        fastllm_sm75::SplitPartials work;
        if (!work.Allocate(size_t(Sk) * 8 * n)) return false;
        auto dims = input.dims;
        dims.back() = n;
        const auto outType = Gather ? BFLOAT16 : input.dataType;
        if (output.cudaData && (output.dataType != outType || output.dataDeviceIds != input.dataDeviceIds ||
            output.dataDevice != CUDA || output.expansionBytes < size_t(8) * n * 2)) return false;
        output.dataType = outType;
        output.UpdateUnitSize();
        output.Resize(dims);
        output.ToDevice(CUDA, input.dataDeviceIds, false);
        output.Allocate(false);
        FastllmCudaGraphRecordSharedResource(locks);
        Sm75Nvfp4MarlinDirectSw4Kernel<1, 4, Sk, true, Bf, Gather><<<dim3(n / 64, Sk), 128, 0, cudaStreamPerThread>>>(
            static_cast<const half *>(input.cudaData), static_cast<const uint32_t *>(weight.cudaData), sc, gs,
            static_cast<half *>(output.cudaData), work.Get(), 8, n, k, locks, sources);
        return cudaGetLastError() == cudaSuccess;
    };
    using K8 = std::integral_constant<int, 8>;
    using K4 = std::integral_constant<int, 4>;
    if (features) return launch(std::false_type{}, K8{}, std::true_type{});
    if (!bf) return launch(std::false_type{}, K4{}, std::false_type{});
    if (n == 512) return launch(std::true_type{}, K8{}, std::false_type{});
    return launch(std::true_type{}, K4{}, std::false_type{});
}

bool FastllmCudaDFlashNvfp4Sm75(const fastllm::Data &input, const fastllm::Data &weight,
                                fastllm::Data &output, const std::vector<fastllm::Data> *features) {
    return LaunchDraftNvfp4Sm75(input, weight, output, features, false);
}

bool FastllmCudaDFlashNvfp4SwigluSm75(const fastllm::Data &input, const fastllm::Data &weight,
                                      fastllm::Data &output) {
    return LaunchDraftNvfp4Sm75(input, weight, output, nullptr, true);
}

extern "C" bool FastllmCudaMarlinHalfNVFP4Gemm(
        const void *a, const uint32_t *b_q_weight, const void *b_scales,
        const float *global_scale, void *c,
        int size_m, int size_n, int size_k, int *workspace, void *c_tmp) {
    if (!FastllmCudaMarlinNVFP4Supported(size_n, size_k) ||
        a == nullptr || b_q_weight == nullptr ||
        b_scales == nullptr || global_scale == nullptr || c == nullptr ||
        workspace == nullptr || size_m <= 0 || size_n <= 0 || size_k <= 0) {
        return false;
    }

    int device = 0, sms = 0, maxShared = 0;
    cudaGetDevice(&device);
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device);
    cudaDeviceGetAttribute(&maxShared,
                           cudaDevAttrMaxSharedMemoryPerBlockOptin, device);
    if (sms <= 0 || maxShared <= 0) return false;

    const int arch = DeviceArch();
    if (arch == 75 && size_m <= 32 &&
        TrySm75Nvfp4DirectGemm(arch, sms, a, b_q_weight, b_scales,
                               global_scale, c, size_m, size_n, size_k)) {
        return true;
    }

    float *cTmp = static_cast<float *>(c_tmp);
    if (!cTmp) cTmp = MarlinReductionWorkspace(device, sms);
    if (!cTmp) return false;
    FastllmCudaGraphRecordSharedResource(cTmp);
    FastllmCudaGraphRecordSharedResource(workspace);

    const int stages = arch == 75 ? 2 : 4;
    const int numGroups = size_k / 16;
    int row = 0;
    int remaining = size_m;
    const int maxParallel = size_n <= 4096 ? 128 : 16;
    while (remaining > 0) {
        int chunkM = remaining;
        if (remaining >= 64) {
            chunkM = std::min(remaining / 64, maxParallel) * 64;
        }

        int threadK = 0, threadN = 0;
        if (!SelectFp4Tile(chunkM, size_n, size_k, threadK, threadN)) {
            return false;
        }
        // Narrow outputs have too few N stripes to use one CTA per SM
        // without spending most of the step combining partial K reductions.
        const int stripes = size_n / 64;
        int blocks = sms;
        if (arch == 120 && chunkM <= 8 && size_n % 64 == 0 && size_k >= 1024 &&
            size_k % 128 == 0 && stripes >= 1 && stripes <= sms / 3) {
            threadN = 64;
            threadK = 128;
            blocks = stripes * 3;
        }
        int threads = 0;
        KernelFn kernel = PickFp4Kernel(
            chunkM, threadK, threadN, chunkM <= 8, stages, threads);
        if (kernel == nullptr) return false;

        int launchShared = maxShared;
        if (arch == 89 && chunkM == size_m) {
            TuneSm89Nvfp4Launch(chunkM, size_n, size_k, threadN, threadK,
                                kernel, threads, blocks, launchShared);
        }
        bool tunedSm75 = false;
        if (size_m <= 8) {
            tunedSm75 = TuneSm75Nvfp4DecodeLaunch(
                device, arch, chunkM, size_n, size_k, sms, false,
                kernel, threads, blocks, launchShared);
        }
        if (!tunedSm75 && arch == 75 && size_m <= 32) {
            TuneSm75Nvfp4SmallMLaunch(
                device, arch, chunkM, size_n, size_k, sms, maxShared,
                kernel, threads, blocks, launchShared);
        }

        const half *chunkA = reinterpret_cast<const half *>(a) +
                             (size_t)row * size_k;
        half *chunkC = reinterpret_cast<half *>(c) +
                       (size_t)row * size_n;
        kernel<<<blocks, threads, launchShared, cudaStreamPerThread>>>(
            reinterpret_cast<const int4 *>(chunkA),
            reinterpret_cast<const int4 *>(b_q_weight),
            reinterpret_cast<int4 *>(chunkC),
            reinterpret_cast<int4 *>(cTmp),
            nullptr, nullptr,
            reinterpret_cast<const int4 *>(b_scales), global_scale,
            nullptr, nullptr,
            numGroups, chunkM, size_n, size_k, size_k, workspace,
            /*has_bias=*/false, /*use_atomic_add=*/false,
            /*use_fp32_reduce=*/true, launchShared);
        if (cudaPeekAtLastError() != cudaSuccess) return false;

        row += chunkM;
        remaining -= chunkM;
    }
    return true;
}

extern "C" bool FastllmCudaMarlinNVFP4AddSupported(int size_n, int size_k) {
    if (!DeviceOk() || size_n <= 0 || size_k <= 0 || size_n % 128 || size_k % 128)
        return false;
    int device = 0, maxShared = 0, threadK = 0, threadN = 0, threads = 0;
    if (cudaGetDevice(&device) != cudaSuccess ||
        !SelectFp4Tile(8, size_n, size_k, threadK, threadN)) return false;
    KernelFn kernel = PickFp4AddKernel(threadK, threadN, DeviceArch() == 75 ? 2 : 4, threads);
    if (!kernel) return false;
    static thread_local std::map<std::pair<int, KernelFn>, bool> ready;
    const auto key = std::make_pair(device, kernel);
    auto it = ready.find(key);
    if (it != ready.end()) return it->second;
    cudaStreamCaptureStatus capture;
    if (cudaStreamIsCapturing(cudaStreamPerThread, &capture) != cudaSuccess ||
        capture != cudaStreamCaptureStatusNone) return false;
    cudaFuncAttributes attr{};
    bool ok = cudaDeviceGetAttribute(&maxShared, cudaDevAttrMaxSharedMemoryPerBlockOptin,
                                     device) == cudaSuccess && maxShared > 0 &&
        cudaFuncGetAttributes(&attr, kernel) == cudaSuccess && attr.maxThreadsPerBlock >= threads &&
        cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             maxShared) == cudaSuccess;
    if (!ok) cudaGetLastError();
    ready.emplace(key, ok);
    return ok;
}

extern "C" bool FastllmCudaMarlinHalfNVFP4Add(
        const void *a, const uint32_t *b_q_weight, const void *b_scales,
        const float *global_scale, void *c, int size_m, int size_n, int size_k,
        int *workspace, void *c_tmp) {
    if (size_m < 2 || size_m > 8 || !a || !b_q_weight || !b_scales ||
        !global_scale || !c || !workspace || !c_tmp ||
        !FastllmCudaMarlinNVFP4AddSupported(size_n, size_k)) return false;
    int device = 0, sms = 0, maxShared = 0, threadK = 0, threadN = 0, threads = 0;
    cudaGetDevice(&device);
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device);
    cudaDeviceGetAttribute(&maxShared, cudaDevAttrMaxSharedMemoryPerBlockOptin, device);
    if (sms <= 0 || maxShared <= 0 ||
        !SelectFp4Tile(size_m, size_n, size_k, threadK, threadN)) return false;
    KernelFn kernel = PickFp4AddKernel(threadK, threadN, DeviceArch() == 75 ? 2 : 4, threads);
    if (!kernel) return false;
    kernel<<<sms, threads, maxShared, cudaStreamPerThread>>>(
        reinterpret_cast<const int4*>(a), reinterpret_cast<const int4*>(b_q_weight),
        reinterpret_cast<int4*>(c), reinterpret_cast<int4*>(c_tmp), nullptr, nullptr,
        reinterpret_cast<const int4*>(b_scales), global_scale, nullptr, nullptr,
        size_k / 16, size_m, size_n, size_k, size_k, workspace,
        false, false, true, maxShared);
    // After a launch, failures are errors: never retry by adding residual twice.
    if (cudaGetLastError() != cudaSuccess) throw "NVFP4 residual GEMM launch failed";
    return true;
}

extern "C" bool FastllmCudaMarlinNVFP4SwigluSupported(int size_n, int size_k) {
    const int arch = DeviceArch();
    if (!DeviceOk() || (arch != 75 && arch != 120) || size_n < 256 || size_n % 256 ||
        size_k < 128 || size_k % 128) return false;
    // Pair gate/up tiles only in the measured wide-matrix range on SM120.
    // Small matrices keep their existing narrow tile and separate activation.
    if (arch == 120 && (size_n < 16384 || size_n > 65536 ||
                       size_k < 4096 || size_k > 32768)) return false;
    int device = 0, maxShared = 0;
    if (cudaGetDevice(&device) != cudaSuccess) return false;
    static thread_local std::map<int, bool> ready;
    auto it = ready.find(device);
    if (it != ready.end()) return it->second;
    cudaStreamCaptureStatus capture;
    if (cudaStreamIsCapturing(cudaStreamPerThread, &capture) != cudaSuccess ||
        capture != cudaStreamCaptureStatusNone) return false;
    cudaFuncAttributes attr{};
    KernelFn kernel = PickFp4SwigluKernel(DeviceArch() == 75 ? 2 : 4);
    bool ok = cudaDeviceGetAttribute(&maxShared, cudaDevAttrMaxSharedMemoryPerBlockOptin,
                                     device) == cudaSuccess && maxShared > 0 &&
        cudaFuncGetAttributes(&attr, kernel) == cudaSuccess && attr.maxThreadsPerBlock >= 256 &&
        cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, maxShared) == cudaSuccess;
    if (!ok) cudaGetLastError();
    ready.emplace(device, ok);
    return ok;
}

extern "C" bool FastllmCudaMarlinHalfNVFP4Swiglu(
        const void *a, const uint32_t *b_q_weight, const void *b_scales,
        const float *global_scale, void *c, int size_m, int size_n, int size_k,
        int *workspace, void *c_tmp) {
    if (size_m < 1 || size_m > 8 ||
        (size_m == 1 && !FastllmCudaMarlinNVFP4DecodeTuneEnabled(1, size_n, size_k, true)) ||
        !a || !b_q_weight || !b_scales ||
        !global_scale || !c || !workspace || !c_tmp ||
        !FastllmCudaMarlinNVFP4SwigluSupported(size_n, size_k)) return false;
    int device = 0, sms = 0, maxShared = 0;
    cudaGetDevice(&device);
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device);
    cudaDeviceGetAttribute(&maxShared, cudaDevAttrMaxSharedMemoryPerBlockOptin, device);
    if (sms <= 0 || maxShared <= 0) return false;
    KernelFn kernel = PickFp4SwigluKernel(DeviceArch() == 75 ? 2 : 4);
    int threads = 256, blocks = sms, launchShared = maxShared;
    TuneSm75Nvfp4DecodeLaunch(
        device, DeviceArch(), size_m, size_n, size_k, sms, true,
        kernel, threads, blocks, launchShared);
    kernel<<<blocks, threads, launchShared, cudaStreamPerThread>>>(
        reinterpret_cast<const int4*>(a), reinterpret_cast<const int4*>(b_q_weight),
        reinterpret_cast<int4*>(c), reinterpret_cast<int4*>(c_tmp), nullptr, nullptr,
        reinterpret_cast<const int4*>(b_scales), global_scale, nullptr, nullptr,
        size_k / 16, size_m, size_n, size_k, size_k, workspace,
        false, false, true, launchShared);
    if (cudaGetLastError() != cudaSuccess) throw "NVFP4 SwiGLU GEMM launch failed";
    return true;
}
