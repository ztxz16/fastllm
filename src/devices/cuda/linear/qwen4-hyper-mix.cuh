// Included by fastllm-linear-fp16.cu to share its projection and conversion primitives.
#if !defined(USE_ROCM)
namespace fastllm::qwen4 {
namespace {
static bool RunHyperMix(const Data &normalized, const Data *halfNormalized, Data &down,
                 Data &inject, Data &up, int groups, DataType mixedType, Data &mixed, Data &injection,
                 const Data *scales, const Data *affine) {
    const int arch = FastllmCudaRuntimeArch();
    const auto &devices = normalized.dataDeviceIds;
    const bool packedUp = up.dataType == DATA_GGUF_FORMAT && up.ggmlType == GGML_TYPE_Q8_0 &&
        arch == 75 && scales && up.dataDevice == CUDA && up.dataDeviceIds == devices &&
        !up.multiDeviceData && GetSm75HcKind(up.cudaData, FastllmCudaGetDevice()) == Sm75HcKind::Up8192x256;
    if (devices.size() != 1 || devices.front() != FastllmCudaGetDevice() ||
        (mixedType != FLOAT32 && mixedType != FLOAT16) || groups <= 0 || !DenseOn(normalized, devices) || normalized.dataType != FLOAT32 ||
        !DenseOn(down, devices) || !DenseOn(inject, devices) ||
        down.dataType != FLOAT16 || inject.dataType != FLOAT16 ||
        (!packedUp && (up.dataType != FLOAT16 || !DenseOn(up, devices))) ||
        down.dims.size() != 2 || (arch != 60 && arch < 70)) return false;
    const int width = normalized.dims.back(), rank = down.dims[0];
    const uint64_t count = normalized.Count(0) / width;
#ifdef CUDA_NO_TENSOR_CORE
    // The legacy single-row projection uses an eight-lane tree.
    if (arch != 60 || count < 2 || count >= 8) return false;
#endif
    if (width % groups || down.dims[1] != width || up.dims != std::vector<int>{width,rank} ||
        inject.dims != std::vector<int>{groups,width} ||
        rank > INT_MAX - groups ||
        count == 0 || count > INT_MAX / std::max(width,rank+groups) ||
        (halfNormalized && (!DenseOn(*halfNormalized,devices) || halfNormalized->dataType != FLOAT16 ||
                            halfNormalized->dims != normalized.dims))) return false;
    if (scales &&
        (groups != 4 || width % 16 || count < 32 ||
         !halfNormalized || !affine || !DenseOn(*scales, devices) || !DenseOn(*affine, devices) ||
         scales->dataType != FLOAT32 || scales->dims != std::vector<int>{int(count), groups} ||
         affine->dataType != FLOAT32 || affine->Count(0) != size_t(width) ||
         SharesStorage(mixed, *scales) || SharesStorage(injection, *scales) ||
         SharesStorage(mixed, *affine) || SharesStorage(injection, *affine))) return false;
    const Data &source = halfNormalized ? *halfNormalized : normalized;
    for (const Data *read : std::array<const Data *,5>{&normalized, &source, &down, &inject, &up})
        if (SharesStorage(mixed, *read) || SharesStorage(injection, *read)) return false;
    if (SharesStorage(mixed, injection)) return false;
    // Let a configured kernel policy evaluate its FP32 projection candidates.
    if (!halfNormalized && kernels::Enabled()) return false;
    const uint64_t tcMaxN = (arch == 75) ? 32ULL : (uint64_t)HyperProjectTcMaxN();
    // Exactly 32 factored rows must consume the RMS scales in the GEMM path.
    if (count <= tcMaxN && !(arch == 75 && scales) && !(arch == 70 && halfNormalized && count >= 8)) {
        const bool tcReady = arch >= 75 && count >= 2 && (width & 7) == 0 && (rank & 7) == 0 &&
                             ((rank + 15) / 16 + (groups + 15) / 16) <= 64;
        if (scales || count == 0 || groups != 4 ||
            (width & 7) != 0 || (!tcReady && (count > 8 || width > 8192)) || (rank & 7) != 0) return false;
        auto dims = normalized.dims;
        dims.back() = groups;
        if (!PrepareOutput(injection, FLOAT32, dims, FastllmCudaGetDevice())) return false;
        dims.back() = width / groups;
        if (!PrepareOutput(mixed, mixedType, dims, FastllmCudaGetDevice())) return false;

        Data lowRank;
        auto lrDims = normalized.dims;
        lrDims.back() = rank;
        // The SM75 tensor-core down projection produces FP32 activations.
        const DataType lrType = tcReady && arch >= 80 ? FLOAT16 : FLOAT32;
        if (!PrepareOutput(lowRank, lrType, lrDims, FastllmCudaGetDevice())) return false;
        AssertInFastLLM(Qwen4HyperProjectReference(source, down, inject, lowRank, injection, groups),
                        "Qwen HC decode projection failed");
        AssertInFastLLM(Qwen4RunProjectedMix(nullptr, nullptr, normalized, lowRank, up, mixed, groups),
                        "Qwen HC decode mix failed");
        return true;
    }
#ifdef CUDA_NO_TENSOR_CORE
    // The legacy prefill GEMMs accumulate into FP32.
    return false;
#else
    const int rows = int(count);
    auto allocate = [&](Data &output, DataType type, std::vector<int> shape) {
        AssertInFastLLM(PrepareOutput(output, type, shape, FastllmCudaGetDevice()),
                        "Qwen HC output allocation failed.");
    };
    auto dims = normalized.dims;
    dims.back() = groups;
    allocate(injection, FLOAT32, dims);
    dims.back() = width/groups;
    allocate(mixed, mixedType, dims);
    Data lowRank;
    allocate(lowRank, FLOAT16, {rows, rank});
    // Overlap independent projections without padding the 256-column GEMM.
    const bool parallel = arch == 75 && scales && rows >= 512 && width == 8192 && rank == 256;
    HyperProjectCase operation{&source, &down, &inject, &lowRank, &injection, groups, parallel};
    AssertInFastLLM(RunHyperProject(&operation, 3), "Qwen HC down/injection projection failed.");
    if (arch == 75 && scales && TrySm75UpMix(normalized, *scales, *affine, lowRank, up, mixed))
        return true;
    if (packedUp) {
        Data scratch;
        auto *u = HyperPrefillWeight(up, scratch, devices.front());
        AssertInFastLLM(u && Qwen4RunProjectedMix(scales, affine, normalized, lowRank, *u, mixed, groups),
                        "Qwen HC Q8 up projection fallback failed.");
        return true;
    }
    // Preserve the down projection's split-K reduction. Tile only the up
    // projection and consume each FP16 tile while it is resident in L2.
    if (arch == 89 && scales && rows == 2048 && width == 8192 && rank == 256) {
        constexpr int tile = 512;
        for (int first = rows - tile; first >= 0; first -= tile) {
            auto view = [&](Data &dst, const Data &src, int cols) {
                dst.FakeFrom(src, size_t(first) * cols * src.unitSize);
                dst.Resize({tile, cols});
            };
            Data residualTile, scaleTile, lowTile, outTile;
            view(residualTile, normalized, width);
            view(scaleTile, *scales, groups);
            view(lowTile, lowRank, rank);
            view(outTile, mixed, width / groups);
            AssertInFastLLM(Qwen4RunProjectedMix(&scaleTile, affine, residualTile, lowTile, up, outTile, groups),
                            "Qwen HC tiled up projection or grouped residual mix failed.");
        }
        return true;
    }
    AssertInFastLLM(Qwen4RunProjectedMix(scales, affine, normalized, lowRank, up, mixed, groups),
                    "Qwen HC up projection or grouped residual mix failed.");
    return true;
#endif
}
} // namespace

bool TryHyperMix(bool independentDecode, const Data &normalized, const Data *halfNormalized, Data &down,
                 Data &inject, Data &up, int groups, DataType mixedType, Data &mixed, Data &injection) {
    if (TryPackedHyperMix(normalized, down, up, &inject, groups, mixedType, mixed, &injection)) return true;
    if (normalized.dims.empty() || normalized.dims.back() <= 0) return false;
    const auto rows = normalized.Count(0) / normalized.dims.back();
    const int arch = FastllmCudaRuntimeArch();
    const uint64_t tcMaxN = (arch == 75) ? 32ULL : (uint64_t)HyperProjectTcMaxN();
    return (independentDecode || (halfNormalized ? (arch >= 80 ? (rows >= 2) : (arch == 70 ? (rows >= 8) : (rows >= 32))) : (rows <= tcMaxN))) &&
        RunHyperMix(normalized, halfNormalized, down, inject, up, groups, mixedType, mixed, injection, nullptr, nullptr);
}

bool TryFactoredHyperMix(const Data &residual, const Data &projection, const Data &scales, const Data &affine,
                         Data &down, Data &inject, Data &up, int groups, Data &mixed, Data &injection, DataType mixedType) {
    if (down.dataType == DATA_GGUF_FORMAT && up.dataType == DATA_GGUF_FORMAT &&
        down.ggmlType == GGML_TYPE_Q8_0 && up.ggmlType == GGML_TYPE_Q8_0 &&
        inject.dataType == FLOAT16 && FastllmCudaRuntimeArch() == 75) {
        const int device = FastllmCudaGetDevice();
        Data wd, wu;
        auto *d = HyperPrefillWeight(down, wd, device);
        auto *u = GetSm75HcKind(up.cudaData, device) == Sm75HcKind::Up8192x256
            ? &up : HyperPrefillWeight(up, wu, device);
        // A factored norm contains scales, not a dense activation. Neither the
        // scales nor the repacked weights can be used by generic GGUF Linear.
        AssertInFastLLM(d && u && RunHyperMix(residual, &projection, *d, inject, *u, groups, mixedType,
                                             mixed, injection, &scales, &affine),
                        "Qwen HC Q8 factored projection failed.");
        return true;
    }
    Data wd;
    Data *dPtr = &down;
    if (down.dataDevice == CUDA && down.dataType == FLOAT16 && down.cudaData && down.dataDeviceIds.size() == 1) {
        const int dev = down.dataDeviceIds[0];
        if (GetSm75HcKind(down.cudaData, dev) != Sm75HcKind::None) {
            if (!UnpackSm75HcFp16Weight(down, wd, dev, cudaStreamPerThread)) return false;
            dPtr = &wd;
        }
    }
    return RunHyperMix(residual, &projection, *dPtr, inject, up, groups, mixedType, mixed, injection, &scales, &affine);
}
}
#endif
