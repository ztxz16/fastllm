#pragma once
#include "fastllm-kernel-benchmark.cuh"
#include <cub/block/block_radix_sort.cuh>
#include <cub/block/block_reduce.cuh>
#include <cub/block/block_scan.cuh>

namespace fastllm_topk_logits {
constexpr int Threads = 256, Capacity = FastllmCudaLogitsTopKCapacity, RowTile = 64;
using Candidate = FastllmCudaTopKCandidate;
struct Rows { FastllmCudaTopKRow row[RowTile]; };
struct Workspace {
    Candidate *first, *second;
    int *nanCounts;
    size_t bytes;
    Workspace(void *base, int batch, int vocab) {
        const size_t blocks = (size_t(vocab) + 1023) / 1024;
        const size_t rows = std::min(batch, RowTile);
        const size_t pairs = rows * blocks * Capacity * sizeof(Candidate);
        bytes = 2 * pairs + ((rows * blocks * sizeof(int) + 255) / 256) * 256;
        first = static_cast<Candidate *>(base);
        second = base ? reinterpret_cast<Candidate *>(static_cast<char *>(base) + pairs) : nullptr;
        nanCounts = base ? reinterpret_cast<int *>(static_cast<char *>(base) + 2 * pairs) : nullptr;
    }
};

// CUB's stable block sort retains token order at score ties. Every merge
// consumes consecutive original token ranges, so this remains true at every
// level. No full-vocabulary sort or serial per-token heap is needed.
// The ordinary selector signals unusable rows to its caller. The sharded
// sampler instead preserves the numeric candidates and the radix rank of NaNs.
__device__ void StoreCandidate(Candidate *output, FastllmCudaTopKShard *sharded,
        int blocks, int rank, Candidate value, int nanCount) {
    if (blocks == 1 && sharded) {
        sharded[blockIdx.y].candidates[rank] = value;
        if (rank == 0) sharded[blockIdx.y].nanCount = min(nanCount, Capacity);
    } else {
        if (blocks == 1 && rank == 0 && (nanCount || !isfinite(value.score))) value.token = -1;
        output[(size_t(blockIdx.y) * blocks + blockIdx.x) * Capacity + rank] = value;
    }
}

__device__ __forceinline__ uint32_t FloatToDescOrder(float v) {
    const uint32_t bits = __float_as_uint(v);
    const uint32_t asc = (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
    return ~asc;
}
__device__ __forceinline__ float DescOrderToFloat(uint32_t desc) {
    const uint32_t asc = ~desc;
    const uint32_t bits = (asc & 0x80000000u) ? (asc & 0x7fffffffu) : ~asc;
    return __uint_as_float(bits);
}

__global__ __launch_bounds__(256, 4)
void SelectInputFast16(Rows rows, int vocab, int blocks, Candidate *output, int *nanCounts, FastllmCudaTopKShard *sharded) {
    using SortMax = cub::BlockRadixSort<float, Threads, 1>;
    using Sort1 = cub::BlockRadixSort<uint64_t, Threads, 1>;
    using ReduceInt = cub::BlockReduce<int, Threads>;
    using ScanInt = cub::BlockScan<int, Threads>;
    __shared__ union {
        typename SortMax::TempStorage sortMax;
        typename Sort1::TempStorage sort1;
        typename ReduceInt::TempStorage reduce;
        typename ScanInt::TempStorage scan;
    } storage;
    __shared__ uint64_t sSurv[1024];
    __shared__ float sTau;
    __shared__ int sCount;
    __shared__ int sNanTotal;

    const auto request = rows.row[blockIdx.y];
    const int blockBase = blockIdx.x * (Threads * 16);
    float scores[16];
    int nanCount = 0;
    float threadMax = -INFINITY;
    const bool aligned = ((uintptr_t(request.logits + blockBase) & 15) == 0);
    const bool compactKey = (vocab < (1 << 18));

#pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int base = blockBase + it * (Threads * 4) + threadIdx.x * 4;
        if (aligned && base + 4 <= vocab) {
            const float4 v = *reinterpret_cast<const float4*>(request.logits + base);
            const float raw[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float val = __fmul_rn(raw[j], request.inverseTemperature);
                nanCount += isnan(val);
                const float sc = isnan(val) ? -INFINITY : (val == 0.f ? 0.f : val);
                scores[it * 4 + j] = sc;
                threadMax = fmaxf(threadMax, sc);
            }
        } else {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int tok = base + j;
                const float val = tok < vocab ? __fmul_rn(request.logits[tok], request.inverseTemperature) : -INFINITY;
                nanCount += isnan(val);
                const float sc = isnan(val) ? -INFINITY : (val == 0.f ? 0.f : val);
                scores[it * 4 + j] = sc;
                threadMax = fmaxf(threadMax, sc);
            }
        }
    }

    const int blockNan = ReduceInt(storage.reduce).Sum(nanCount);
    if (!threadIdx.x) {
        nanCounts[blockIdx.y * blocks + blockIdx.x] = blockNan;
        sNanTotal = blockNan;
        sCount = 0;
    }
    __syncthreads();

    // Theorem: the 64th largest of 256 per-thread maxima is <= the true 64th largest element,
    // and at most 63*16 = 1008 elements can be strictly > tau.
    float tMaxArr[1] = {threadMax};
    SortMax(storage.sortMax).SortDescending(tMaxArr);
    if (threadIdx.x == Capacity - 1) sTau = tMaxArr[0];
    __syncthreads();
    const float tau = sTau;

    auto packKey = [&](float sc, int tok) -> uint64_t {
        const uint32_t d = FloatToDescOrder(sc);
        if (compactKey) {
            const uint32_t tid18 = (tok < vocab) ? uint32_t(tok) : ((1u << 18) - 1u);
            return (uint64_t(d) << 18) | tid18;
        }
        const uint32_t id32 = (tok < vocab) ? uint32_t(tok) : uint32_t(INT_MAX);
        return (uint64_t(d) << 32) | id32;
    };

#pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int base = blockBase + it * (Threads * 4) + threadIdx.x * 4;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float sc = scores[it * 4 + j];
            if (sc >= tau) {
                const int pos = atomicAdd(&sCount, 1);
                if (pos < 1024) {
                    sSurv[pos] = packKey(sc, base + j);
                }
            }
        }
    }
    __syncthreads();

    int total = sCount;
    __syncthreads();
    if (total > 1024) {
        // Guaranteed: at most 63*16 = 1008 elements are strictly > tau.
        if (!threadIdx.x) sCount = 0;
        __syncthreads();
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int base = blockBase + it * (Threads * 4) + threadIdx.x * 4;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float sc = scores[it * 4 + j];
                if (sc > tau) {
                    const int pos = atomicAdd(&sCount, 1);
                    if (pos < 1024) {
                        sSurv[pos] = packKey(sc, base + j);
                    }
                }
            }
        }
        __syncthreads();
        int cur = sCount;
        const int need = Capacity - cur;
        if (need > 0) {
            int filled = 0;
            for (int it = 0; it < 4 && filled < need; ++it) {
                const int base = blockBase + it * (Threads * 4) + threadIdx.x * 4;
                int localEq = 0;
#pragma unroll
                for (int j = 0; j < 4; ++j) localEq += (scores[it * 4 + j] == tau);
                int off = 0, totEq = 0;
                ScanInt(storage.scan).ExclusiveSum(localEq, off, totEq);
                __syncthreads();
                if (localEq > 0 && filled + off < need) {
                    int w = filled + off;
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        if (scores[it * 4 + j] == tau && w < need) {
                            sSurv[cur + w] = packKey(tau, base + j);
                            ++w;
                        }
                    }
                }
                filled += totEq;
            }
            total = cur + min(filled, need);
        } else {
            total = cur;
        }
        __syncthreads();
    }

    const int finalNan = sNanTotal;
    auto sort256 = [&](uint64_t (&k1)[1]) {
        if (compactKey) Sort1(storage.sort1).Sort(k1, 0, 50);
        else Sort1(storage.sort1).Sort(k1);
    };
    uint64_t k1[1];
    if (total <= Threads) {
        k1[0] = threadIdx.x < total ? sSurv[threadIdx.x] : ~0ULL;
        sort256(k1);
    } else {
        // Reduce up to 4 chunks of 256 survivors down to 4*64=256 using Sort1 only (eliminates Sort4 smem/regs!).
        const int nChunks = (total + Threads - 1) >> 8;
        uint64_t topBuf[1] = {~0ULL};
        for (int ch = 0; ch < nChunks; ++ch) {
            const int idx = ch * Threads + threadIdx.x;
            k1[0] = idx < total ? sSurv[idx] : ~0ULL;
            sort256(k1);
            __syncthreads();
            if (threadIdx.x < Capacity) {
                sSurv[ch * Capacity + threadIdx.x] = k1[0];
            }
            __syncthreads();
        }
        k1[0] = threadIdx.x < (nChunks * Capacity) ? sSurv[threadIdx.x] : ~0ULL;
        sort256(k1);
        (void)topBuf;
    }
    if (threadIdx.x < Capacity) {
        const uint64_t kv = k1[0];
        float sc;
        int tok;
        if (kv == ~0ULL) {
            sc = -INFINITY;
            tok = -1;
        } else if (compactKey) {
            const uint32_t id18 = uint32_t(kv & ((1u << 18) - 1u));
            sc = DescOrderToFloat(uint32_t(kv >> 18));
            tok = (id18 == ((1u << 18) - 1u)) ? -1 : int(id18);
        } else {
            const int id = int(uint32_t(kv & 0xffffffffULL));
            sc = DescOrderToFloat(uint32_t(kv >> 32));
            tok = (id == INT_MAX) ? -1 : id;
        }
        StoreCandidate(output, sharded, blocks, threadIdx.x, {sc, tok}, finalNan);
    }
}

template<int Items>
__global__ void SelectInput(Rows rows, int vocab, int blocks, Candidate *output, int *nanCounts, FastllmCudaTopKShard *sharded) {
    using Sort = cub::BlockRadixSort<float, Threads, Items, int>;
    using Reduce = cub::BlockReduce<int, Threads>;
    __shared__ union { typename Sort::TempStorage sort; typename Reduce::TempStorage reduce; } storage;
    float scores[Items]; int ids[Items], nanCount = 0;
    const auto request = rows.row[blockIdx.y];
#pragma unroll
    for (int i = 0; i < Items; ++i) {
        const int token = blockIdx.x * Threads * Items + threadIdx.x * Items + i;
        float value = token < vocab ? __fmul_rn(request.logits[token], request.inverseTemperature) : -INFINITY;
        nanCount += isnan(value);
        scores[i] = isnan(value) ? -INFINITY : value == 0.f ? 0.f : value;
        ids[i] = token < vocab ? token : INT_MAX;
    }
    nanCount = Reduce(storage.reduce).Sum(nanCount);
    if (!threadIdx.x) nanCounts[blockIdx.y * blocks + blockIdx.x] = nanCount;
    __syncthreads();
    Sort(storage.sort).SortDescending(scores, ids);
#pragma unroll
    for (int i = 0; i < Items; ++i) {
        const int rank = threadIdx.x * Items + i;
        if (rank < Capacity) {
            int token = ids[i] == INT_MAX ? -1 : ids[i];
            StoreCandidate(output, sharded, blocks, rank, {scores[i], token}, nanCount);
        }
    }
}

template<int Items>
__global__ void MergeCandidates(const Candidate *input, int inputCount, int blocks,
        int vocabBlocks, const int *nanCounts, Candidate *output, FastllmCudaTopKShard *sharded) {
    using Sort = cub::BlockRadixSort<float, Threads, Items, int>;
    __shared__ typename Sort::TempStorage storage;
    float scores[Items]; int ids[Items];
#pragma unroll
    for (int i = 0; i < Items; ++i) {
        const int offset = blockIdx.x * Threads * Items + threadIdx.x * Items + i;
        Candidate value = offset < inputCount ? input[size_t(blockIdx.y) * inputCount + offset]
            : Candidate{-INFINITY, -1};
        scores[i] = value.score; ids[i] = value.token;
    }
    Sort(storage).SortDescending(scores, ids);
    int nanCount = 0;
    if (blocks == 1 && !threadIdx.x)
        for (int i = 0; i < vocabBlocks; ++i) nanCount += nanCounts[blockIdx.y * vocabBlocks + i];
#pragma unroll
    for (int i = 0; i < Items; ++i) {
        const int rank = threadIdx.x * Items + i;
        if (rank < Capacity) {
            int token = ids[i];
            StoreCandidate(output, sharded, blocks, rank, {scores[i], token}, nanCount);
        }
    }
}

struct Operation {
    const FastllmCudaTopKRow *rows;
    int batch, vocab;
    Candidate *output;
    Workspace workspace;
    cudaStream_t stream;
    FastllmCudaTopKShard *sharded;
};
template<int Items>
bool Run(const Operation &c) {
    constexpr int Tile = Threads * Items;
    const int vocabBlocks = (int64_t(c.vocab) + Tile - 1) / Tile;
    for (int begin = 0; begin < c.batch;) {
        const int count = std::min(RowTile, c.batch - begin);
        Rows rows{};
        for (int i=0;i<count;++i) rows.row[i] = c.rows[begin+i];
        Candidate *a = c.workspace.first, *b = c.workspace.second;
        Candidate *out = c.output ? c.output + size_t(begin) * Capacity : nullptr;
        auto *sharded = c.sharded ? c.sharded + begin : nullptr;
        if constexpr (Items == 16) {
            {
                SelectInputFast16<<<dim3(vocabBlocks,count),Threads,0,c.stream>>>(
                    rows, c.vocab, vocabBlocks, vocabBlocks == 1 ? out : a, c.workspace.nanCounts, sharded);
            }
        } else {
            SelectInput<Items><<<dim3(vocabBlocks,count),Threads,0,c.stream>>>(
                rows, c.vocab, vocabBlocks, vocabBlocks == 1 ? out : a, c.workspace.nanCounts, sharded);
        }
        int blocks = vocabBlocks;
        while (blocks > 1) {
            const int next = (int64_t(blocks) * Capacity + Tile - 1) / Tile;
            MergeCandidates<Items><<<dim3(next,count),Threads,0,c.stream>>>(
                a, blocks * Capacity, next, vocabBlocks, c.workspace.nanCounts, next == 1 ? out : b, sharded);
            blocks = next; std::swap(a,b);
        }
        begin += count;
    }
    return cudaGetLastError() == cudaSuccess;
}
bool Run(void *opaque, int implementation) {
    const auto &c = *static_cast<Operation *>(opaque);
    if (implementation == 1) return Run<8>(c);
    if (implementation == 2) return Run<16>(c);
    return Run<4>(c);
}

using Json = json11::Json;
const fastllm::kernels::Family family{9,"sampling.logits_topk",__DATE__ " " __TIME__,{
    {"cuda.sampling.topk.tile1024",Json::object{{"backend","cuda"},{"operation","stable partial selection, 1024 values per tile"},{"rows","arbitrary; bounded 32-row scratch tiles"},{"top_k","1..64"},{"architecture","portable CUDA block primitives"}}},
    {"cuda.sampling.topk.tile2048",Json::object{{"backend","cuda"},{"operation","stable partial selection, 2048 values per tile"},{"rows","arbitrary; bounded 32-row scratch tiles"},{"top_k","1..64"},{"architecture","portable CUDA block primitives"}}},
    {"cuda.sampling.topk.tile4096",Json::object{{"backend","cuda"},{"operation","stable partial selection, 4096 values per tile"},{"rows","arbitrary; bounded 32-row scratch tiles"},{"top_k","1..64"},{"architecture","portable CUDA block primitives"}}}
}};
const bool registered = [] { fastllm::kernels::Register(&family); return true; }();
std::string Unsupported(void *, int) { return ""; }
double Measure(void *opaque, int impl, int repeats) {
    auto &c = *static_cast<Operation *>(opaque);
    struct Resources {
        cudaStream_t stream;
        cudaEvent_t a=nullptr,b=nullptr;
        cudaGraph_t graph=nullptr;
        cudaGraphExec_t exec=nullptr;
        bool capturing=false;
        ~Resources() {
            if (capturing && cudaStreamEndCapture(stream,&graph)!=cudaSuccess) cudaGetLastError();
            if (exec) cudaGraphExecDestroy(exec);
            if (graph) cudaGraphDestroy(graph);
            if (a) cudaEventDestroy(a);
            if (b) cudaEventDestroy(b);
        }
    } resources{c.stream};
    using fastllm::kernels::CudaCheck;
    CudaCheck(cudaEventCreate(&resources.a)); CudaCheck(cudaEventCreate(&resources.b));
    CudaCheck(cudaStreamBeginCapture(c.stream,cudaStreamCaptureModeThreadLocal));
    resources.capturing=true;
    const bool ok=Run(opaque,impl);
    const auto ended=cudaStreamEndCapture(c.stream,&resources.graph);resources.capturing=false;
    CudaCheck(ended);
    if (!ok) return -1.;
    CudaCheck(cudaGraphInstantiate(&resources.exec,resources.graph,nullptr,nullptr,0));
    CudaCheck(cudaGraphLaunch(resources.exec,c.stream));
    CudaCheck(cudaEventRecord(resources.a,c.stream));
    for (int i=0;i<repeats;++i) CudaCheck(cudaGraphLaunch(resources.exec,c.stream));
    CudaCheck(cudaEventRecord(resources.b,c.stream)); CudaCheck(cudaEventSynchronize(resources.b));
    float ms; CudaCheck(cudaEventElapsedTime(&ms,resources.a,resources.b));
    return ms/repeats;
}
bool Validate(void *opaque, int impl, double &l2, std::string &reason) {
    auto &c = *static_cast<Operation *>(opaque);
    const size_t bytes = size_t(c.batch) * Capacity * sizeof(Candidate);
    std::vector<unsigned char> original(bytes), reference(bytes), actual(bytes);
    using fastllm::kernels::CudaCheck;
    auto read = [&](auto &v) {
        CudaCheck(cudaMemcpyAsync(v.data(),c.output,bytes,cudaMemcpyDeviceToHost,c.stream));
        CudaCheck(cudaStreamSynchronize(c.stream));
    };
    read(original);
    bool ok=Run(opaque,0); read(reference);
    ok=Run(opaque,impl)&&ok; read(actual);
    CudaCheck(cudaMemcpyAsync(c.output,original.data(),bytes,cudaMemcpyHostToDevice,c.stream));
    CudaCheck(cudaStreamSynchronize(c.stream));
    l2=0.;
    if (!ok || reference != actual) { reason="candidate scores or token/tie order differ"; return false; }
    return true;
}
} // namespace fastllm_topk_logits

size_t FastllmCudaLogitsTopKWorkspaceBytes(int batch, int vocab) {
    if (batch <= 0 || vocab <= 0) return 0;
    return fastllm_topk_logits::Workspace(nullptr,batch,vocab).bytes;
}
static bool SelectLogitsTopK(const FastllmCudaTopKRow *rows, int batch, int vocab,
        FastllmCudaTopKCandidate *output, void *workspace, size_t workspaceBytes, void *stream, FastllmCudaTopKShard *sharded) {
    using namespace fastllm_topk_logits;
    const size_t bytes = FastllmCudaLogitsTopKWorkspaceBytes(batch,vocab);
    if (!rows || (!output && !sharded) || !workspace || !bytes || workspaceBytes < bytes || uintptr_t(workspace)%256) return false;
    for (int i=0;i<batch;++i)
        if (!rows[i].logits || !std::isfinite(rows[i].inverseTemperature) || rows[i].inverseTemperature <= 0.f) return false;
    Operation op{rows,batch,vocab,output,Workspace(workspace,batch,vocab),
        stream ? static_cast<cudaStream_t>(stream) : cudaStreamPerThread, sharded};
    int selected = ((vocab >= 32768 && batch >= 8) ? 2 : ((vocab >= 16384 && batch >= 4) ? 1 : 0));
    if (fastllm::kernels::Enabled()) {
        fastllm::kernels::Signature sig;
        sig.fields={9,FastllmCudaRuntimeArch(),FastllmCudaGetDevice(),batch,vocab,1,Capacity};
        cudaStreamCaptureStatus status; fastllm::kernels::CudaCheck(cudaStreamIsCapturing(op.stream,&status));
        selected=fastllm::kernels::Select({&family,sig,&op,
            sharded || status != cudaStreamCaptureStatusNone || FastllmCudaGraphMemoryPoolActive(),
            Unsupported,Measure,Validate,fastllm::kernels::CudaHardware,0});
    }
    return Run(&op,std::max(0,selected));
}

bool FastllmCudaLogitsTopK(const FastllmCudaTopKRow *rows, int batch, int vocab,
        FastllmCudaTopKCandidate *output, void *workspace, size_t workspaceBytes, void *stream) {
    return SelectLogitsTopK(rows, batch, vocab, output, workspace, workspaceBytes, stream, nullptr);
}
