// Included in kernels.cu, inside fastllm::ernie55.
namespace {
__global__ void UnpackDsaMapping(const __nv_fp8_e4m3 *w, const float *scales, bf16 *mapping,
                                  int rows, int blockRows, int blockCols) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < rows * 512)
        mapping[i] = bf16(float(w[i]) * scales[(i / 512 / blockRows) * ((512 + blockCols - 1) / blockCols) +
                                               i % 512 / blockCols]);
}

__global__ void ExpandDsaRows(const bf16 *input, const bf16 *rope, bf16 *key, bf16 *value, int heads) {
    const int row = blockIdx.y, h = blockIdx.x, d = threadIdx.x;
    const auto *src = input + (size_t(row) * heads + h) * 448;
    const size_t slot = (size_t(row) * heads + h) * 256 + d;
    key[slot] = d < 192 ? src[d] : rope[row * 64 + d - 192];
    value[slot] = src[192 + d];
}
} // namespace

bool PrepareDsaMapping(const Data &w, Data &out) {
    if (w.dataType != FP8_E4M3 || w.dims.size() != 2 || w.dims[1] != 512 || w.blockK <= 0 || w.blockM <= 0)
        return false;
    Data scales(FLOAT32, {int(w.scales.size())}, w.scales);
    scales.ToDevice(CUDA, w.dataDeviceIds);
    Allocate(out, w, BFLOAT16, w.dims);
    UnpackDsaMapping<<<(w.Count(0) + 255) / 256, 256, 0, cudaStreamPerThread>>>(
        static_cast<const __nv_fp8_e4m3 *>(w.cudaData), static_cast<const float *>(scales.cudaData),
        static_cast<bf16 *>(out.cudaData), w.dims[0], w.blockK, w.blockM);
    // The loader prepares weights on its stream before handing them to rank workers.
    AssertInFastLLM(cudaStreamSynchronize(cudaStreamPerThread) == cudaSuccess, "ERNIE MLA mapping upload failed");
    return true;
}

void ProjectDsaLatent(const Data &x, const Data &mapping, bool values, Data &out) {
    const int n = x.dims[0], heads = x.dims[1], inner = values ? 512 : 192, width = values ? 256 : 512;
    Allocate(out, x, BFLOAT16, {n, heads, width});
    const float one = 1.f, zero = 0.f;
    auto *weight = static_cast<const bf16 *>(mapping.cudaData) + (values ? 192 * 512 : 0);
    auto status = cublasGemmStridedBatchedEx(getFastllmCublasHandle(), values ? CUBLAS_OP_T : CUBLAS_OP_N,
        CUBLAS_OP_N, width, n, inner, &one, weight, CUDA_R_16BF, 512, 448 * 512,
        x.cudaData, CUDA_R_16BF, heads * x.dims[2], x.dims[2], &zero, out.cudaData,
        CUDA_R_16BF, heads * width, width, heads, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    AssertInFastLLM(status == CUBLAS_STATUS_SUCCESS, "ERNIE absorbed MLA projection failed");
}

bool SupportsDsaPrefill() {
    cudaFuncAttributes attr{};
    return cudaFuncGetAttributes(&attr, dsa::SparseAttention<false>) == cudaSuccess && attr.ptxVersion >= 80;
}

void AttendDsaRows(const Data &q, const Data &qPe, const Data &latent, const Data &pe,
                   const Data &ids, const Data &sink, int first, int position, int rows, Data &out) {
    const size_t offset = size_t(first) * dsa::Heads;
    const int denseRows = std::clamp(dsa::Candidates - position, 0, rows);
    dsa::SparseAttention<false><<<rows, dsa::Warps * 32, 0, cudaStreamPerThread>>>(
        static_cast<const bf16 *>(q.cudaData) + offset * dsa::Latent,
        static_cast<const bf16 *>(qPe.cudaData) + offset * dsa::Rope,
        static_cast<const bf16 *>(latent.cudaData), static_cast<const bf16 *>(pe.cudaData),
        static_cast<const int *>(ids.cudaData), static_cast<const float *>(sink.cudaData), position, denseRows,
        static_cast<bf16 *>(out.cudaData) + offset * dsa::Latent, nullptr, 0, nullptr);
    AssertInFastLLM(cudaGetLastError() == cudaSuccess, "ERNIE sparse MLA launch failed");
}

namespace {
__global__ void CommitLatent(const GraphStep *steps, int layer, const bf16 *latent,
                             const bf16 *rope, const bf16 *index) {
    const int row = blockIdx.x, i = threadIdx.x, pos = steps[row].position;
    const auto &cache = steps[row].layers[layer];
    auto *kv = static_cast<bf16 *>(cache.ptr[0]) + size_t(pos) * 512;
    for (int d = i; d < 512; d += blockDim.x) kv[d] = latent[row * 512 + d];
    if (i < 64) static_cast<bf16 *>(cache.ptr[1])[size_t(pos) * 64 + i] = rope[row * 64 + i];
    if (i < 128) static_cast<bf16 *>(cache.ptr[2])[size_t(pos) * 128 + i] = index[row * 128 + i];
}

__global__ void MergeLatentTiles(const bf16 *partials, const float *lse, int tiles, bf16 *out) {
    const int head = blockIdx.x, row = blockIdx.y, d = threadIdx.x;
    __shared__ float weights[dsa::Candidates / dsa::DecodeTile];
    if (d == 0) {
        float maximum = -CUDART_INF_F, sum = 0.f;
        for (int t = 0; t < tiles; ++t) {
            weights[t] = lse[(row * tiles + t) * dsa::Heads + head];
            maximum = fmaxf(maximum, weights[t]);
        }
        for (int t = 0; t < tiles; ++t) {
            weights[t] = isfinite(weights[t]) ? expf(weights[t] - maximum) : 0.f;
            sum += weights[t];
        }
        if (sum > 0.f) for (int t = 0; t < tiles; ++t) weights[t] /= sum;
    }
    __syncthreads();
    float v = 0.f;
    for (int t = 0; t < tiles; ++t)
        if (weights[t] > 0.f) v += weights[t] * float(partials[((row * tiles + t) * dsa::Heads + head) * 512 + d]);
    out[(row * dsa::Heads + head) * 512 + d] = bf16(v);
}
} // namespace

void GraphCommitLatent(const GraphStep *steps, int layer, const Data &latent, const Data &rope, const Data &index) {
    CommitLatent<<<latent.dims[0], 128, 0, cudaStreamPerThread>>>(steps, layer, static_cast<const bf16 *>(latent.cudaData),
        static_cast<const bf16 *>(rope.cudaData), static_cast<const bf16 *>(index.cudaData));
}
void GraphAttendLatent(const GraphStep *steps, int layer, const Data &q, const Data &qPe, const Data *ids,
                       const Data &sink, Data &out) {
    const int batch = q.dims[0], tiles = dsa::Candidates / dsa::DecodeTile;
    Data partial, lse;
    Allocate(partial, q, BFLOAT16, {batch, tiles, dsa::Heads, 512});
    Allocate(lse, q, FLOAT32, {batch, tiles, dsa::Heads});
    Allocate(out, q, BFLOAT16, {batch, dsa::Heads, 512});
    dsa::SparseAttention<true><<<dim3(batch, tiles), dsa::Warps * 32, 0, cudaStreamPerThread>>>(
        static_cast<const bf16 *>(q.cudaData), static_cast<const bf16 *>(qPe.cudaData), nullptr, nullptr,
        ids ? static_cast<const int *>(ids->cudaData) : nullptr, static_cast<const float *>(sink.cudaData),
        0, 0, static_cast<bf16 *>(partial.cudaData), steps, layer, static_cast<float *>(lse.cudaData));
    MergeLatentTiles<<<dim3(dsa::Heads, batch), 512, 0, cudaStreamPerThread>>>(static_cast<const bf16 *>(partial.cudaData),
        static_cast<const float *>(lse.cudaData), tiles, static_cast<bf16 *>(out.cudaData));
    AssertInFastLLM(cudaGetLastError() == cudaSuccess, "ERNIE compact decode attention launch failed");
}

void StoreExpandedDsa(const Data &projected, const Data &rope, int first, Data &keys, Data &values) {
    const int heads = projected.dims.back() / 448;
    const size_t base = size_t(first) * heads * 256;
    ExpandDsaRows<<<dim3(heads, projected.dims[0]), 256, 0, cudaStreamPerThread>>>(
        static_cast<const bf16 *>(projected.cudaData), static_cast<const bf16 *>(rope.cudaData) + size_t(first) * 64,
        static_cast<bf16 *>(keys.cudaData) + base, static_cast<bf16 *>(values.cudaData) + base, heads);
}
