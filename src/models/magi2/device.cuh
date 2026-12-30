#pragma once
#include "magi.h"
#include "video_blocks.h"
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cublas_v2.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <type_traits>

namespace fastllm::magi2 {
using B = __nv_bfloat16;
using U = unsigned char;
inline void cudaCheck(cudaError_t rc, const char *op) {
    if (rc != cudaSuccess)
        throw std::runtime_error(string(op) + ": " + cudaGetErrorString(rc));
}
#define GPU(op) ::fastllm::magi2::cudaCheck((op), #op)
inline void blas(cublasStatus_t r) {
    require(r == CUBLAS_STATUS_SUCCESS, "cuBLAS error " + std::to_string(int(r)));
}
inline int grid(size_t n) {
    return int((n + 255) / 256);
}
struct Handle {
    cublasHandle_t h = nullptr;
    Handle() {
        blas(cublasCreate(&h));
        blas(cublasSetMathMode(h, CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION));
    }
    ~Handle() { cublasDestroy(h); }
};
inline cublasHandle_t handle() {
    thread_local Handle inst;
    return inst.h;
}
template <class T> struct Buf {
    std::shared_ptr<void> owner;
    T *p = nullptr;
    size_t n = 0;
    Buf() = default;
    explicit Buf(size_t count) : n(count) {
        require(n > 0 && n <= size_t(-1) / sizeof(T), "invalid allocation");
        GPU(cudaMallocAsync(&p, n * sizeof(T), 0));
        owner = {p, [](void *p) { cudaFreeAsync(p, 0); }};
    }
    Buf(size_t count, const void *ptr) : Buf(count) {
        GPU(cudaMemcpy(p, ptr, n * sizeof(T), cudaMemcpyHostToDevice));
    }
    explicit Buf(const vector<T> &x) : Buf(x.size(), x.data()) {}
    vector<T> host() const {
        vector<T> a(n);
        GPU(cudaMemcpy(a.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
        return a;
    }
    void clear() { GPU(cudaMemsetAsync(p, 0, n * sizeof(T))); }
};
template <class T> Buf<T> upload(const Tensor &t) {
    size_t n = t.bytes / sizeof(T);
    if (!t.resident)
        return Buf<T>(n, t.data);
    Buf<T> alias;
    alias.owner = t.resident;
    alias.p = static_cast<T *>(alias.owner.get());
    alias.n = n;
    return alias;
}
template <class T> Buf<T> read(const Checkpoint &ck, const string &k, size_t n) {
    auto &t = ck.at(k);
    t.check(std::is_same_v<T, B> ? "BF16" : "F32", n);
    return upload<T>(t);
}
template <class T> constexpr auto typeOf = std::is_same_v<T, B> ? CUDA_R_16BF : CUDA_R_32F;
template <class T> void mm(const T *x, const T *w, T *y, int rows, int in, int out) {
    if (!rows)
        return;
    const float alpha = 1, beta = 0;
    auto t = typeOf<T>;
    blas(cublasGemmEx(handle(), CUBLAS_OP_T, CUBLAS_OP_N, out, rows, in, &alpha, w, t, in, x, t, in, &beta, y, t,
                      out, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
}
#ifdef __CUDACC__
__device__ inline float warpSum(float v) {
    for (int i = 16; i; i >>= 1)
        v += __shfl_xor_sync(0xffffffff, v, i);
    return v;
}
__device__ inline float blockSum(float v) {
    __shared__ float s[32];
    int i = threadIdx.x;
    v = warpSum(v);
    if (!(i % 32))
        s[i / 32] = v;
    __syncthreads();
    v = warpSum(i % 32 < blockDim.x / 32 ? s[i % 32] : 0.f);
    __syncthreads();
    return v;
}
__device__ inline float blockMax256(float v) {
    __shared__ float partial[256];
    int t = threadIdx.x;
    partial[t] = v;
    __syncthreads();
    for (int step = 128; step; step /= 2) {
        if (t < step)
            partial[t] = fmaxf(partial[t], partial[t + step]);
        __syncthreads();
    }
    return partial[0];
}
__device__ inline float sigmoid(float x) {
    return 1.f / (1.f + expf(-x));
}
template <class D, class T> __global__ void castKernel(const T *x, D *y, size_t n) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n)
        y[i] = D(float(x[i]));
}
template <class D, class T> Buf<D> convert(const T *x, size_t n) {
    Buf<D> out(n);
    castKernel<<<grid(n), 256>>>(x, out.p, n);
    return out;
}
template <class T> vector<float> download(const Buf<T> &x) {
    return convert<float>(x.p, x.n).host();
}
template <class I, class O, class W>
__global__ void normKernel(const I *x, O *y, const W *w, int dim, float shift, float eps) {
    size_t base = size_t(blockIdx.x) * dim;
    float r = 0;
    for (int j = threadIdx.x; j < dim; j += blockDim.x) {
        float a = float(x[base + j]);
        r += a * a;
    }
    float inv = rsqrtf(blockSum(r) / dim + eps);
    for (int j = threadIdx.x; j < dim; j += blockDim.x)
        y[base + j] = O(float(x[base + j]) * inv * (w ? float(w[j]) + shift : 1.f));
}
template <class T> __global__ void addKernel(T *x, const T *y, size_t n) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n)
        x[i] = T(float(x[i]) + float(y[i]));
}
template <class T> void add(Buf<T> &x, const Buf<T> &y) {
    require(x.n == y.n, "residual shape");
    addKernel<<<grid(x.n), 256>>>(x.p, y.p, x.n);
}
__global__ void swiglu7(const B *, B *, int, size_t);
#endif
void attention(B *, B *, B *, B *, float *, int, int, int, int, VideoBlocks = {});
bool supportsSageAttention();
// One workspace per attention call, reused across KV heads and query tiles.
struct VideoSelector {
    VideoSelector(VideoBlocks, int pages);
    void pool(const B *q, const B *k, int stride);
    int select(int first);

    const VideoBlocks plan;
    const int pages;
    Buf<B> means;
    Buf<int> indices;
    Buf<VideoSample> samples;

  private:
    Buf<float> scores, sorted;
    Buf<int> offsets, ids, ranked;
    Buf<U> scratch;
    void sortRows(int segments, void *storage, size_t &bytes);
};
struct ExpertSlice {
    const U *gate, *gateScale, *down, *downScale;
    const float *gateGlobal, *downGlobal;
    int first, count;
    // The calibration probe reads a full input but writes a single head.
    int inputHeads = 16, outputHeads = 16;
};
constexpr int expertChunk = 24576;
struct HostBatch;
void routeHost(const Checkpoint &, const string &, const B *, HostBatch &);
// One byte per local expert. The mask is the union across all row chunks.
using ExpertUse = std::array<U, 16 * 256>;
using BeforeExperts = std::function<void(const ExpertUse &)>;
void expertHeads(const Checkpoint &, const string &, const ExpertSlice &, const B *, B *, int,
                 ExpertUse * = nullptr, const BeforeExperts & = {});
class ExpertPipeline {
    struct Impl;
    std::unique_ptr<Impl> impl;

  public:
    ExpertPipeline(Checkpoint &, const Options &, int rows, int videoRows = 0);
    ~ExpertPipeline();
    void run(int layer, const B *input, B *output);
    void attend(B *qkv, B *y, float *lse, VideoBlocks blocks = {});
    bool tensorParallel() const;
    void eachRank(const std::function<void(int, const Checkpoint &)> &);
    void localExperts(int rank, int layer, const B *input, B *output);
};
Buf<B> projection(const Checkpoint &, const string &, const B *, int, int, int, const int *, int qkvRank = -1);
void validateNV(const Checkpoint &);
} // namespace fastllm::magi2
