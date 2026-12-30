#include "sm75.cuh"

namespace fastllm::mistral5 {

void MatrixEngine::init(Storage &gpu, cudaStream_t s) {
    stream = s;
    require(cublasCreate(&h) == CUBLAS_STATUS_SUCCESS && cublasSetStream(h, s) == CUBLAS_STATUS_SUCCESS &&
                cublasSetMathMode(h, CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION) == CUBLAS_STATUS_SUCCESS,
            "SM7x prefill cuBLAS setup failed");
    constexpr size_t bytes = 8ull << 20;
    require(cublasSetWorkspace(h, gpu.make<unsigned char>(bytes), bytes) == CUBLAS_STATUS_SUCCESS,
            "SM7x cuBLAS workspace setup failed");
    a = gpu.make<half>(2 * Elements);
    b = a + Elements;
    // Only the leading real columns are consumed. Initialize the pad once.
    check(cudaMemsetAsync(b, 0, Elements * sizeof(half), s));
    c = gpu.make<float>(Out);
    bad = gpu.make<unsigned>(RowWords + ColWords);
}

void MatrixEngine::close() {
    if (h) cublasDestroy(h);
    h = nullptr;
}

void MatrixEngine::gemm(int rows, int cols, int k) {
    auto submit = [&] {
        const float alpha = 1.f / (1 << 19), beta = 0.f;
        return cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, rows, cols, k, &alpha, a, CUDA_R_16F, k,
                            b, CUDA_R_16F, k, &beta, c, CUDA_R_32F, rows, CUBLAS_COMPUTE_32F,
                            CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    };
    require(submit() == CUBLAS_STATUS_SUCCESS, "SM7x dense GEMM failed");
}

template <class T, class Flush>
void MatrixEngine::run(int n, int m, int k, const BF *weights, const BF *x, int pitch, T *dst, int ld,
                       Flush flush) {
    for (int j = 0; j < n;) {
        int cols = std::min(std::min(n - j, MaxCols), (Elements / k) / 128 * 128);
        int padded = planColumns(cols);
        int step = std::min(std::min(Elements / k, MaxRows), Out / padded) / 128 * 128;
        check(cudaMemsetAsync(bad + RowWords, 0, ColWords * sizeof(unsigned), stream));
        EncodeHalf<6><<<dim3((k + 1023) / 1024, cols), 128, 0, stream>>>(x + j * pitch, pitch, b, k, bad + RowWords);
        for (int i = 0; i < m; i += step) {
            int rows = std::min(step, m - i);
            check(cudaMemsetAsync(bad, 0, RowWords * sizeof(unsigned), stream));
            EncodeHalf<13><<<dim3((k + 1023) / 1024, rows), 128, 0, stream>>>(weights + i * k, k, a, k, bad);
            gemm(rows, padded, k);
            // Only the encoded activations survive across row tiles.
            // Borrow the spent weight plane until the next EncodeHalf.
            static_assert((MaxRows + MaxCols + 2) * sizeof(unsigned) <= Elements * sizeof(half));
            auto rowList = reinterpret_cast<unsigned *>(a);
            auto colList = rowList + MaxRows + 1;
            ListExceptions<<<1, 64, 0, stream>>>(bad, bad + RowWords, rows, cols, rowList, colList);
            RepairProjection<<<768, 128, 0, stream>>>(
                c, rows, cols, bad, rowList, colList, weights + i * k, x + j * pitch, k, pitch);
            FromFloat<<<dim3((rows + 127) / 128, (cols + 3) / 4), 128, 0, stream>>>(
                c, rows, dst + j * ld + i, ld, cols);
            if constexpr (!std::is_same_v<Flush, std::nullptr_t>) flush(j, i, cols, rows);
        }
        j += cols;
    }
}

void MatrixEngine::relayTo(int n, int m, int k, const BF *weight, const BF *src, BF *stage, BF *out, int ld,
                           SideStream &relay) {
    run(n, m, k, weight, src, k, stage, m, [&](int j, int i, int cols, int rows) {
        relay.fork(stream, [&](cudaStream_t lane) {
            check(cudaMemcpy2DAsync(out + j * ld + i, ld * sizeof(BF), stage + j * m + i, m * sizeof(BF),
                                    rows * sizeof(BF), cols, cudaMemcpyDeviceToDevice, lane));
        });
    });
    relay.join(stream);
}

template <int Dim, class T>
static void gemv(int n, int rows, const BF *w, const BF *x, T *out, int lhs, int dst, cudaStream_t stream) {
    int whole = n / 4 * 4;
    int blocks = (rows + 3) / 4;
    if (whole) PrefillGemv<4, Dim><<<dim3(blocks, whole / 4), 128, 0, stream>>>(rows, w, x, out, lhs, dst);
    x += whole * lhs;
    out += whole * dst;
    switch (n - whole) {
        case 3: PrefillGemv<3, Dim><<<blocks, 128, 0, stream>>>(rows, w, x, out, lhs, dst); break;
        case 2: PrefillGemv<2, Dim><<<blocks, 128, 0, stream>>>(rows, w, x, out, lhs, dst); break;
        case 1: PrefillGemv<1, Dim><<<blocks, 128, 0, stream>>>(rows, w, x, out, lhs, dst); break;
    }
    check(cudaGetLastError());
}

template <int Dim, class T>
static void project(int n, int rows, const BF *w, const BF *x, T *out, int lhs, int dst, cudaStream_t stream) {
    int tile = rows % TileM ? 0 : n / TileN * TileN;
    if (tile) {
        tiled<Dim>(tile, rows, w, x, lhs, out, dst, stream);
        n -= tile;
        x += tile * lhs;
        out += tile * dst;
    }
    gemv<Dim>(n, rows, w, x, out, lhs, dst, stream);
}

template<class T>
void MatrixEngine::multiply(int n, int rows, int k, const BF *weight, const BF *src, T *out, int lhs, int dst) {
    if (eligible(n, rows)) return run(n, rows, k, weight, src, lhs, out, dst);
    switch (k) {
        case Hidden:
            return project<Hidden>(n, rows, weight, src, out, lhs, dst, stream);
        case 2 * Hidden:
            return project<2 * Hidden>(n, rows, weight, src, out, lhs, dst, stream);
        case Heads * V:
            return project<Heads * V>(n, rows, weight, src, out, lhs, dst, stream);
        case Queries:
            return project<Queries>(n, rows, weight, src, out, lhs, dst, stream);
        case DenseDim:
            return project<DenseDim>(n, rows, weight, src, out, lhs, dst, stream);
        case Latent:
            return project<Latent>(n, rows, weight, src, out, lhs, dst, stream);
        default:
            require(false, "unsupported SM7x projection width");
    }
}

template void MatrixEngine::multiply(int, int, int, const BF *, const BF *, BF *, int, int);
template void MatrixEngine::multiply(int, int, int, const BF *, const BF *, float *, int, int);

} // namespace fastllm::mistral5
