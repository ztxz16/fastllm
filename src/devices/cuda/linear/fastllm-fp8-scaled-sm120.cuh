#pragma once
#include "cute/tensor.hpp"
#include "cutlass/cutlass.h"
#include "cutlass/epilogue/collective/collective_builder.hpp"
#include "cutlass/epilogue/fusion/sm90_callbacks_tma_warpspecialized.hpp"
#include "cutlass/gemm/collective/collective_builder.hpp"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/kernel/gemm_universal.hpp"
#include "cutlass/util/packed_stride.hpp"
#include <stdexcept>
#include <string>
#include <type_traits>

namespace fastllm::cuda_scaled_fp8 {
using namespace cute;
using namespace cutlass::epilogue::fusion;
using F8 = cutlass::float_e4m3_t;
using BF = cutlass::bfloat16_t;
template <int M, int N, int K, class O = BF, bool InputScaleFirst = false, class Rounded = O> struct Config {
    using ElementOutput = O;
    static constexpr bool inputScaleFirst = InputScaleFirst;
    using Tile = Shape<Int<M>, Int<N>, Int<K>>;
    using Cluster = Shape<_1, _1, _1>;
    using WScale = Sm90RowBroadcast<0, Tile, float, float, Stride<_0, _1, _0>>;
    using XScale = Sm90ColBroadcast<0, Tile, float, float, Stride<_1, _0, _0>>;
    using ScaledAccumulator =
        Sm90EVT<Sm90Compute<cutlass::multiplies, float, float, cutlass::FloatRoundStyle::round_to_nearest>,
                std::conditional_t<InputScaleFirst, XScale, WScale>, Sm90AccFetch>;
    using Scaled =
        Sm90EVT<Sm90Compute<cutlass::multiplies, Rounded, float, cutlass::FloatRoundStyle::round_to_nearest>,
                std::conditional_t<InputScaleFirst, WScale, XScale>, ScaledAccumulator>;
    using Output = std::conditional_t<std::is_same_v<O, Rounded>, Scaled,
        Sm90EVT<Sm90Compute<cutlass::epilogue::thread::Identity, O, float, cutlass::FloatRoundStyle::round_to_nearest>,
                Scaled>>;
    using Epilogue = typename cutlass::epilogue::collective::CollectiveBuilder<
        cutlass::arch::Sm120, cutlass::arch::OpClassTensorOp, Tile, Cluster,
        cutlass::epilogue::collective::EpilogueTileAuto, float, float, void, cutlass::layout::RowMajor, 8, O,
        cutlass::layout::RowMajor, 16 / sizeof(O), cutlass::epilogue::collective::EpilogueScheduleAuto,
        Output>::CollectiveOp;
    using Mainloop = typename cutlass::gemm::collective::CollectiveBuilder<
        cutlass::arch::Sm120, cutlass::arch::OpClassTensorOp, F8, cutlass::layout::RowMajor, 16, F8,
        cutlass::layout::ColumnMajor, 16, float, Tile, Cluster,
        cutlass::gemm::collective::StageCountAutoCarveout<sizeof(typename Epilogue::SharedStorage)>,
        cutlass::gemm::collective::KernelScheduleAuto>::CollectiveOp;
    using Kernel = cutlass::gemm::kernel::GemmUniversal<Shape<int, int, int, int>, Mainloop, Epilogue>;
    using Gemm = cutlass::gemm::device::GemmUniversalAdapter<Kernel>;
};
inline void check(cutlass::Status status) {
    if (status != cutlass::Status::kSuccess)
        throw std::runtime_error(std::string("FP8 scaled GEMM: ") + cutlassGetStatusString(status));
}

template <class C, bool AllowFallback = false>
bool launch(const void *x, const void *w, const float *xs, const float *ws, void *y, int m, int n, int k,
            int device, int multiprocessors, void *workspace, size_t workspaceBytes, cudaStream_t stream) {
    using Kernel = typename C::Kernel;
    using Gemm = typename C::Gemm;
    auto sa = cutlass::make_cute_packed_stride(typename Kernel::StrideA{}, make_shape(m, k, 1));
    auto sb = cutlass::make_cute_packed_stride(typename Kernel::StrideB{}, make_shape(n, k, 1));
    auto outputStride = cutlass::make_cute_packed_stride(typename Kernel::StrideD{}, make_shape(m, n, 1));
    typename C::Scaled::Arguments scale{{C::inputScaleFirst ? ws : xs}, {{C::inputScaleFirst ? xs : ws}, {}, {}}, {}};
    typename C::Output::Arguments epilogue;
    if constexpr (std::is_same_v<typename C::Scaled, typename C::Output>) epilogue = scale;
    else epilogue = {scale, {}};
    cutlass::KernelHardwareInfo hardware;
    hardware.device_id = device;
    hardware.sm_count = multiprocessors;
    typename Gemm::Arguments args{cutlass::gemm::GemmUniversalMode::kGemm,
                                  {m, n, k, 1},
                                  {static_cast<const F8 *>(x), sa, static_cast<const F8 *>(w), sb},
                                  {epilogue, nullptr, outputStride, static_cast<typename C::ElementOutput *>(y), outputStride},
                                  hardware};
    const auto supported = Gemm::can_implement(args);
    if (supported != cutlass::Status::kSuccess) {
        if constexpr (AllowFallback) return false;
        check(supported);
    }
    if (Gemm::get_workspace_size(args) > workspaceBytes) {
        if constexpr (AllowFallback) return false;
        throw std::runtime_error("FP8 scaled GEMM workspace overflow");
    }
    Gemm gemm;
    check(gemm.initialize(args, workspace, stream));
    check(gemm.run(stream));
    return true;
}
} // namespace fastllm::cuda_scaled_fp8
