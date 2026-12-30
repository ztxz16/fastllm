#pragma once
#include "utils/decode_graph.h"
#include "devices/cuda/fastllm-cuda-lt-policy.h"

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cublasLt.h>
#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

// Tune small BF16 GEMMs using algorithms supported by the current GPU/library.
// Callers can request a fixed reduction order. Calls use the per-thread default stream.
namespace fastllm_bf16_lt {
constexpr size_t workspaceBytes = 8ull << 20;
constexpr int halfPrefillPlan = -3; // FP16 accumulation, unsplit GEMM, zero workspace
constexpr int prefillReferenceRows = 2048;
constexpr int untimedBf16Plan = -4; // Same workspace and FP32 reduction constraints as a timed plan.
constexpr int maxCandidates = 8;
constexpr int timingRepeats = 32;
constexpr int timingSamples = 2;
// M, N, K, alignments(A,B,C/D), storage, reference rows, output stride.
// An output panel shares the parent matrix's row stride, even for the tail.
using Key = std::array<int, 9>;

inline void CheckCuda(cudaError_t status) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string("BF16 cuBLASLt: ") + cudaGetErrorString(status));
    }
}

inline bool CheckBlas(cublasStatus_t status) {
    if (status == CUBLAS_STATUS_SUCCESS) return true;
    if (status == CUBLAS_STATUS_NOT_SUPPORTED || status == CUBLAS_STATUS_ARCH_MISMATCH ||
        status == CUBLAS_STATUS_ALLOC_FAILED) return false;
    // Unsupported algorithms may fall back; execution/internal errors must
    // propagate instead of silently submitting another GEMM on a failed stream.
    throw std::runtime_error("BF16 cuBLASLt status " + std::to_string(static_cast<int>(status)));
}

struct Plan {
    cublasLtMatmulDesc_t op = nullptr;
    cublasLtMatrixLayout_t a = nullptr, b = nullptr, c = nullptr;
    cublasLtMatmulAlgo_t algo{};
    bool valid = false;
    size_t workspaceSize = 0;
    uint64_t lastUse = 0;

    ~Plan() {
        if (op) cublasLtMatmulDescDestroy(op);
        if (a) cublasLtMatrixLayoutDestroy(a);
        if (b) cublasLtMatrixLayoutDestroy(b);
        if (c) cublasLtMatrixLayoutDestroy(c);
    }
};

struct SearchResources {
    cublasLtMatmulPreference_t preference = nullptr;
    cudaEvent_t begin = nullptr, end = nullptr;

    ~SearchResources() {
        if (begin) cudaEventDestroy(begin);
        if (end) cudaEventDestroy(end);
        if (preference) cublasLtMatmulPreferenceDestroy(preference);
    }
};

struct SearchGraph {
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t executable = nullptr;
    bool capturing = false;

    ~SearchGraph() {
        // Run may throw while recording a candidate. End that capture before
        // returning to the caller so its stream remains usable.
        if (capturing) cudaStreamEndCapture(cudaStreamPerThread, &graph);
        if (executable) cudaGraphExecDestroy(executable);
        if (graph) cudaGraphDestroy(graph);
    }
};

// Buffers are leased, not permanently assigned to host-thread identities.
// CUDA user-object callbacks only return a lease; they never call CUDA APIs.
struct Workspace {
    int device;
    void *data = nullptr;
    bool inUse = true;
    explicit Workspace(int device) : device(device) {}
};

struct WorkspacePool {
    std::mutex mutex;
    std::map<int, std::vector<std::unique_ptr<Workspace>>> devices;
};

inline WorkspacePool &Pool() {
    // User-object callbacks may arrive after host-thread/static destruction.
    // Keep this bounded cache alive until CUDA releases the process context.
    static auto *pool = new WorkspacePool;
    return *pool;
}

inline void ReturnWorkspace(Workspace *workspace) {
    if (!workspace) return;
    auto &pool = Pool();
    std::lock_guard<std::mutex> guard(pool.mutex);
    workspace->inUse = false;
}

inline void CUDART_CB ReturnGraphWorkspace(void *ptr) {
    ReturnWorkspace(static_cast<Workspace *>(ptr));
}

// Opt-in sharing for graphs whose owner already serializes their replay.
// Unrelated graphs retain independent leases, including across worker teardown.
inline std::shared_ptr<Workspace> &SerialGraphWorkspace() {
    static thread_local std::shared_ptr<Workspace> workspace;
    return workspace;
}

inline void CUDART_CB ReleaseSharedGraphWorkspace(void *ptr) {
    delete static_cast<std::shared_ptr<Workspace> *>(ptr);
}

inline Workspace *AcquireWorkspace(int device, int arch) {
    Workspace *workspace = nullptr;
    auto &pool = Pool();
    {
        std::lock_guard<std::mutex> guard(pool.mutex);
        auto &buffers = pool.devices[device];
        for (auto &buffer : buffers) {
            if (!buffer->inUse) {
                workspace = buffer.get();
                workspace->inUse = true;
                break;
            }
        }
        if (!workspace && buffers.size() < (arch == 103 ? 48u : 16u)) {
            buffers.emplace_back(new Workspace(device));
            workspace = buffers.back().get();
        }
    }
    if (!workspace) return nullptr;
    // Never allocate/synchronize while holding a lock shared by ranks or a
    // CUDA destructor callback. Existing cached allocations need no CUDA call.
    try {
        if (!workspace->data) {
            CheckCuda(cudaPeekAtLastError());
            cudaError_t status = cudaMalloc(&workspace->data, workspaceBytes);
            if (status == cudaErrorMemoryAllocation) {
                cudaError_t pending = cudaGetLastError();
                if (pending != cudaErrorMemoryAllocation) CheckCuda(pending);
                ReturnWorkspace(workspace);
                return nullptr;
            }
            CheckCuda(status);
        }
    } catch (...) {
        ReturnWorkspace(workspace);
        throw;
    }
    return workspace;
}

struct State {
    int device;
    int arch;
    cublasLtHandle_t handle = nullptr;
    Workspace *eager = nullptr, *spare = nullptr;
    unsigned long long captureId = 0;
    Workspace *captured = nullptr; // borrowed only while captureId is active
    std::map<Key, std::unique_ptr<Plan>> plans;
    uint64_t planClock = 0;

    explicit State(int device) : device(device) {
        int major = 0, minor = 0;
        CheckCuda(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device));
        CheckCuda(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device));
        arch = major * 10 + minor;
    }
    ~State() {
        int previous = -1;
        cudaGetDevice(&previous);
        if (cudaSetDevice(device) == cudaSuccess) {
            // Only eager calls use this thread's scratch. Graphs own separate
            // leases and can outlive this state, handle and plan descriptors.
            if (!eager || cudaStreamSynchronize(cudaStreamPerThread) == cudaSuccess)
                ReturnWorkspace(eager);
            ReturnWorkspace(spare); // never used by GPU work
            plans.clear();
            if (handle) cublasLtDestroy(handle);
            if (previous >= 0 && previous != device) cudaSetDevice(previous);
        }
    }
};

inline State *GetState(int device, bool capture, bool needsWorkspace = true) {
    static thread_local std::map<int, std::unique_ptr<State>> local;
    auto found = local.find(device);
    if (found == local.end()) {
        if (capture) return nullptr;
        auto state = std::make_unique<State>(device);
        if (!CheckBlas(cublasLtCreate(&state->handle))) return nullptr;
        found = local.emplace(device, std::move(state)).first;
    }
    auto &state = *found->second;
    if (!capture) {
        state.captured = nullptr;
        state.captureId = 0;
        if (!needsWorkspace) return &state;
        if (!state.eager) state.eager = AcquireWorkspace(device, state.arch);
        if (!state.eager) return nullptr; // retry once other owners return leases
#if CUDART_VERSION >= 11030
        // Allocate before capture, never within it. One reserve is enough for
        // the next capture; another eager call can prepare the following one.
        if (!SerialGraphWorkspace() && !state.spare) state.spare = AcquireWorkspace(device, state.arch);
#endif
    }
    return &state;
}

inline std::shared_ptr<Workspace> CreateSerialGraphWorkspace() {
#if CUDART_VERSION >= 11030
    cudaStreamCaptureStatus capture;
    CheckCuda(cudaStreamIsCapturing(cudaStreamPerThread, &capture));
    if (capture != cudaStreamCaptureStatusNone) return {};
    int device = 0;
    CheckCuda(cudaGetDevice(&device));
    State *state = GetState(device, false);
    if (!state) return {};
    Workspace *workspace = state->spare ? state->spare : AcquireWorkspace(device, state->arch);
    if (!workspace) return {};
    state->spare = nullptr;
    return std::shared_ptr<Workspace>(workspace, ReturnWorkspace);
#else
    return {}; // Graph resource ownership is unavailable on older runtimes.
#endif
}

inline void *CaptureWorkspace(State &state) {
#if CUDART_VERSION >= 11030
    cudaStreamCaptureStatus status;
    unsigned long long id = 0;
    cudaGraph_t graph = nullptr;
#if CUDART_VERSION >= 12000
    CheckCuda(cudaStreamGetCaptureInfo(cudaStreamPerThread, &status, &id, &graph));
#else
    CheckCuda(cudaStreamGetCaptureInfo_v2(cudaStreamPerThread, &status, &id,
                                         &graph, nullptr, nullptr));
#endif
    if (status != cudaStreamCaptureStatusActive || !graph)
        throw std::runtime_error("BF16 cuBLASLt capture is not active");
    if (id != state.captureId) {
        const auto &shared = SerialGraphWorkspace();
        Workspace *workspace = shared ? shared.get() : state.spare;
        if (!workspace || workspace->device != state.device) return nullptr;
        void *reference = workspace;
        cudaHostFn_t release = ReturnGraphWorkspace;
        if (shared) {
            // Every graph (and its clones/executables) retains the shared lease.
            // The model or capture worker may disappear before replay completes.
            reference = new std::shared_ptr<Workspace>(shared);
            release = ReleaseSharedGraphWorkspace;
        } else state.spare = nullptr;
        cudaUserObject_t owner = nullptr;
        cudaError_t result = cudaUserObjectCreate(&owner, reference,
            release, 1, cudaUserObjectNoDestructorSync);
        if (result != cudaSuccess) {
            release(reference);
            CheckCuda(result);
        }
        result = cudaGraphRetainUserObject(graph, owner, 1, cudaGraphUserObjectMove);
        if (result != cudaSuccess) {
            // The CUDA callback returns the lease, including failed captures.
            cudaUserObjectRelease(owner, 1);
            CheckCuda(result);
        }
        state.captureId = id;
        state.captured = workspace;
    }
    return state.captured->data;
#else
    return nullptr; // older runtimes keep the existing GemmEx capture path
#endif
}

// Per-thread default stream only. The captured graph retains the scratch lease.
inline void *BorrowWorkspace(size_t bytes) {
    if (bytes > workspaceBytes) return nullptr;
    int device = 0;
    cudaStreamCaptureStatus status;
    CheckCuda(cudaGetDevice(&device));
    CheckCuda(cudaStreamIsCapturing(cudaStreamPerThread, &status));
    bool capturing = status != cudaStreamCaptureStatusNone;
    State *state = GetState(device, capturing);
    if (!state) return nullptr;
    return capturing ? CaptureWorkspace(*state) : state->eager->data;
}

inline int Alignment(const void *p) {
    uintptr_t value = reinterpret_cast<uintptr_t>(p);
    int alignment = 1;
    while (alignment < 256 && (value & (alignment * 2 - 1)) == 0) alignment *= 2;
    return alignment;
}

inline bool Run(State &s, Plan &p, const cublasLtMatmulAlgo_t &algo,
                const void *weight, const void *input, void *output, void *workspace, cudaStream_t stream = cudaStreamPerThread,
                bool halfScalars = false) {
    const float alpha = 1.0f, beta = 0.0f;
    const half one = __float2half(1.0f), zero = __float2half(0.0f);
    return CheckBlas(cublasLtMatmul(s.handle, p.op, halfScalars ? static_cast<const void *>(&one) : &alpha, weight, p.a, input, p.b,
        halfScalars ? static_cast<const void *>(&zero) : &beta, output, p.c, output, p.c, &algo, workspace, workspace ? workspaceBytes : 0, stream));
}

inline bool MakeLayouts(Plan &p, const Key &key) {
    const int M = key[0], N = key[1], K = key[2];
    const auto dtype = static_cast<cudaDataType_t>(key[6]);
    cublasOperation_t trans = CUBLAS_OP_T;
    // FP32 router outputs use BF16 operands with FP32 accumulation.
    const auto operandType = dtype == CUDA_R_32F ? CUDA_R_16BF : dtype;
    const bool halfCompute = key[7] == halfPrefillPlan;
    if (!CheckBlas(cublasLtMatmulDescCreate(&p.op, halfCompute ? CUBLAS_COMPUTE_16F : CUBLAS_COMPUTE_32F,
                                            halfCompute ? CUDA_R_16F : CUDA_R_32F)) ||
        !CheckBlas(cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSA, &trans, sizeof(trans))) ||
        !CheckBlas(cublasLtMatrixLayoutCreate(&p.a, operandType, K, N, K)) ||
        !CheckBlas(cublasLtMatrixLayoutCreate(&p.b, operandType, K, M, K)) ||
        !CheckBlas(cublasLtMatrixLayoutCreate(&p.c, dtype, N, M, key[8] ? key[8] : N))) return false;
    return true;
}

// Keep Lt's recommendation for an unsplit GEMM. For split-K, try larger
// split counts first and keep Lt's order among equally partitioned candidates.
inline void PreferSplitK(cublasLtMatmulHeuristicResult_t *candidates, int count, bool forceSplitK = false) {
    uint32_t splits[maxCandidates]{};
    for (int i = 0; i < count; ++i) {
        uint32_t split = 0;
        size_t written = 0;
        if (CheckBlas(cublasLtMatmulAlgoConfigGetAttribute(&candidates[i].algo,
                CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &split, sizeof(split), &written)))
            splits[i] = split;
        if (!forceSplitK && i == 0 && splits[0] <= 1) return;
        for (int j = i; j > 0 && splits[j] > splits[j - 1]; --j) {
            std::swap(splits[j], splits[j - 1]);
            std::swap(candidates[j], candidates[j - 1]);
        }
    }
}

inline bool IsLargeBf16Projection(int m, int n, int k) {
    return (m >= 192 && m <= 512 && k == 4096 && n == 2192) ||
           (m >= 33 && m <= 512 && n >= 65536);
}

inline void MakePlan(State &s, Plan &p, const Key &key,
                     const void *weight, const void *input, void *output, bool heuristicOnly = false) {
    if (!MakeLayouts(p, key)) return;
    const int M = key[0];
    const auto dtype = static_cast<cudaDataType_t>(key[6]);

    SearchResources search;
    if (!CheckBlas(cublasLtMatmulPreferenceCreate(&search.preference))) return;
    // Allow unsplit GEMM or split-K with FP32 intermediate results. This avoids
    // BF16 partial-sum rounding, but does NOT reproduce the single-row GEMV tree.
    // The search budget also affects the order of workspace-free algorithms.
    // The FP16 path only executes an unsplit candidate requiring zero bytes.
    const bool halfComputePlan = key[7] == halfPrefillPlan;
    const bool sm70HalfPlan = halfComputePlan && !heuristicOnly && s.arch == 70;
    const size_t limit = heuristicOnly ? (halfComputePlan ? 16ull << 20 : 0) :
                         sm70HalfPlan ? 0 : workspaceBytes;
    uint32_t reduction = CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE;
    if (!CheckBlas(cublasLtMatmulPreferenceSetAttribute(search.preference,
            CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &limit, sizeof(limit))) ||
        !CheckBlas(cublasLtMatmulPreferenceSetAttribute(search.preference,
            CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK, &reduction, sizeof(reduction)))) return;
    const cublasLtMatmulPreferenceAttributes_t attributes[] = {
        CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_A_BYTES, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_B_BYTES,
        CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_C_BYTES, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_D_BYTES};
    for (int i = 0; i < 4; ++i) {
        uint32_t alignment = key[3 + std::min(i, 2)];
        if (!CheckBlas(cublasLtMatmulPreferenceSetAttribute(search.preference,
                attributes[i], &alignment, sizeof(alignment)))) return;
    }
    const bool sm103TunedLarge = s.arch == 103 && !heuristicOnly && key[7] == 0 &&
        (dtype == CUDA_R_32F || (dtype == CUDA_R_16BF && IsLargeBf16Projection(M, key[1], key[2])));
    constexpr int maxLargeCandidates = 16;
    cublasLtMatmulHeuristicResult_t candidates[maxLargeCandidates]{};
    int count = 0;
    const int queryCount = (sm103TunedLarge || sm70HalfPlan) ? maxLargeCandidates : maxCandidates;
    if (!CheckBlas(cublasLtMatmulAlgoGetHeuristic(s.handle, p.op, p.a, p.b, p.c, p.c,
            search.preference, queryCount, candidates, &count)) || count == 0) return;
    if (heuristicOnly) {
        // The reference layout can exceed the actual buffers. Query it without
        // executing a trial. Unsplit GEMM keeps the reduction independent of M.
        for (int i = 0; i < count; ++i) {
            uint32_t split = 0;
            size_t written = 0;
            if (candidates[i].state == CUBLAS_STATUS_SUCCESS && !candidates[i].workspaceSize &&
                CheckBlas(cublasLtMatmulAlgoConfigGetAttribute(&candidates[i].algo,
                    CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &split, sizeof(split), &written)) && split <= 1) {
                p.algo = candidates[i].algo;
                p.workspaceSize = candidates[i].workspaceSize;
                p.valid = true;
                break;
            }
        }
        return;
    }
    auto end = std::remove_if(candidates, candidates + count, [&](const auto &candidate) {
        if (candidate.state != CUBLAS_STATUS_SUCCESS || candidate.workspaceSize > limit) return true;
        if (sm103TunedLarge || sm70HalfPlan) {
            uint32_t split = 0;
            size_t written = 0;
            if (!CheckBlas(cublasLtMatmulAlgoConfigGetAttribute(&candidate.algo,
                    CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &split, sizeof(split), &written)) || split > 1)
                return true;
        }
        return false;
    });
    if (end == candidates) return;
    // First-use timing can change the BF16 reduction across TP ranks and restarts.
    const bool blackwell = s.arch / 10 == 10;
    const bool stableBf16 = dtype == CUDA_R_16BF && (M == 1 || s.arch == 90 || blackwell) && !sm103TunedLarge;
    const bool sm103SmallIndexer = s.arch == 103 && dtype == CUDA_R_16BF && key[1] == 2192 && key[2] == 4096 && M >= 16 && M <= 64;
    if (stableBf16 && blackwell && M > 1) PreferSplitK(candidates, int(end - candidates), sm103SmallIndexer);
    const bool useHeuristic = !sm70HalfPlan && (stableBf16 || key[7] == untimedBf16Plan ||
        !fastllm::GraphCaptureScope::Allowed());
    const int repeats = sm70HalfPlan ? 6 : ((sm103TunedLarge && dtype == CUDA_R_16BF && key[1] >= 65536) ? 12 : timingRepeats);
    const int samples = sm70HalfPlan ? 2 : (sm103TunedLarge ? 4 : timingSamples);
    if (!useHeuristic) {
        CheckCuda(cudaEventCreate(&search.begin));
        CheckCuda(cudaEventCreate(&search.end));
    }
    float best = std::numeric_limits<float>::max();
    for (auto candidate = candidates; candidate != end; ++candidate) {
        const auto &algo = candidate->algo;
        void *candidateWorkspace = candidate->workspaceSize ? s.eager->data : nullptr;
        if (!Run(s, p, algo, weight, input, output, candidateWorkspace, cudaStreamPerThread, halfComputePlan)) continue;
        if (useHeuristic) {
            p.algo = algo;
            p.workspaceSize = candidate->workspaceSize;
            p.valid = true;
            return;
        }
        if (sm70HalfPlan) {
            CheckCuda(cudaStreamSynchronize(cudaStreamPerThread));
            float ms = std::numeric_limits<float>::max();
            bool ok = true;
            for (int sample = 0; sample < samples && ok; ++sample) {
                CheckCuda(cudaEventRecord(search.begin, cudaStreamPerThread));
                for (int repeat = 0; repeat < repeats; ++repeat) {
                    if (!Run(s, p, algo, weight, input, output, candidateWorkspace, cudaStreamPerThread, true)) {
                        ok = false;
                        break;
                    }
                }
                if (!ok) break;
                CheckCuda(cudaEventRecord(search.end, cudaStreamPerThread));
                CheckCuda(cudaStreamSynchronize(cudaStreamPerThread));
                float elapsed = 0.0f;
                CheckCuda(cudaEventElapsedTime(&elapsed, search.begin, search.end));
                ms = std::min(ms, elapsed);
            }
            if (ok && ms < best) {
                best = ms;
                p.algo = algo;
                p.workspaceSize = candidate->workspaceSize;
                p.valid = true;
            }
            continue;
        }
        // First use only, before the caller's model capture. Timing individual
        // launches also measures CPU submission gaps, which can reorder these
        // few-microsecond GEMMs when TP workers tune concurrently. Submit the
        // repetitions as one graph, then discard all temporary graph resources.
        // Inputs/weights must not alias output; every GEMM uses beta = 0 and
        // shares the existing eager workspace on the same stream.
        SearchGraph trial;
        CheckCuda(cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeThreadLocal));
        trial.capturing = true;
#if CUDART_VERSION >= 11030
        // Capture real event nodes so host submission gaps are outside the
        // measured interval, even when cudaGraphLaunch itself is instrumented.
        CheckCuda(cudaEventRecordWithFlags(search.begin, cudaStreamPerThread, cudaEventRecordExternal));
#endif
        bool success = true;
        for (int repeat = 0; repeat < repeats; ++repeat) {
            if (!Run(s, p, algo, weight, input, output, s.eager->data)) {
                success = false;
                break;
            }
        }
#if CUDART_VERSION >= 11030
        if (success)
            CheckCuda(cudaEventRecordWithFlags(search.end, cudaStreamPerThread, cudaEventRecordExternal));
#endif
        cudaError_t captured = cudaStreamEndCapture(cudaStreamPerThread, &trial.graph);
        trial.capturing = false;
        if (!success && captured == cudaErrorStreamCaptureInvalidated) {
            // An unsupported BLAS candidate may invalidate its capture. End it
            // and clear only that expected error before trying another candidate.
            cudaError_t pending = cudaGetLastError();
            if (pending != cudaSuccess && pending != cudaErrorStreamCaptureInvalidated)
                CheckCuda(pending);
            continue;
        }
        CheckCuda(captured);
        if (!success) continue;
        CheckCuda(cudaGraphInstantiate(&trial.executable, trial.graph, nullptr, nullptr, 0));
        // Exclude first-launch graph setup. Repeated samples reduce transient
        // scheduling noise without adding any persistent device allocation.
        CheckCuda(cudaGraphLaunch(trial.executable, cudaStreamPerThread));
        CheckCuda(cudaStreamSynchronize(cudaStreamPerThread));
        float ms = std::numeric_limits<float>::max();
        for (int sample = 0; sample < samples; ++sample) {
#if CUDART_VERSION < 11030
            CheckCuda(cudaEventRecord(search.begin, cudaStreamPerThread));
#endif
            CheckCuda(cudaGraphLaunch(trial.executable, cudaStreamPerThread));
#if CUDART_VERSION < 11030
            CheckCuda(cudaEventRecord(search.end, cudaStreamPerThread));
#endif
            CheckCuda(cudaStreamSynchronize(cudaStreamPerThread));
            float elapsed = 0.0f;
            CheckCuda(cudaEventElapsedTime(&elapsed, search.begin, search.end));
            ms = std::min(ms, elapsed);
        }
        if (ms < best) {
            best = ms;
            p.algo = algo;
            p.workspaceSize = candidate->workspaceSize;
            p.valid = true;
        }
    }
}

inline bool Matmul(const void *input, const void *weight, void *output, int M, int K, int N,
                   cudaDataType_t outputType = CUDA_R_16BF, int referenceRows = 0, bool heuristicOnly = false,
                   cublasComputeType_t compute = CUBLAS_COMPUTE_32F, int outputStride = 0) {
    // This bounds tuning cost, not model/architecture-specific dispatch.
    if (outputStride && (outputStride < N || !heuristicOnly || referenceRows <= 0 ||
                         outputType != CUDA_R_16BF || compute != CUBLAS_COMPUTE_32F)) return false;
    const bool prefill = referenceRows == prefillReferenceRows || outputStride != 0;
    if (M <= 0 || N <= 0 || K <= 0) return false;
    const bool halfCompute = compute == CUBLAS_COMPUTE_16F;
    const bool largeBf16 = outputType == CUDA_R_16BF && !heuristicOnly && !referenceRows &&
        IsLargeBf16Projection(M, N, K);
    if (halfCompute) {
        const bool sm120Heur = heuristicOnly && !referenceRows && M >= 32;
        const bool sm70Prefill = !heuristicOnly && !referenceRows && M >= 1024 && N >= 2048;
        if (outputType != CUDA_R_16F || (!sm120Heur && !sm70Prefill) || (N % 8) || (K % 8)) return false;
    } else if (outputType == CUDA_R_16BF) {
        if (!prefill && !heuristicOnly && !largeBf16 && (M > (referenceRows ? 256 : 32) ||
            (referenceRows && (referenceRows != 32 || M % referenceRows)))) return false;
    } else if (outputType == CUDA_R_32F) {
        if (referenceRows || heuristicOnly || M < 64 || M > 512 || K % 8 || N % 8) return false;
    } else if (outputType == CUDA_R_16F) {
        // Large decode heads amortize tuning and saturate Hopper bandwidth.
        // Other shapes retain their native GEMV and exact-row reduction tree.
        if (M < 1 || M >= 32 || N < 65536 || (N % 8) || (K % 8)) return false;
    } else return false;
    if (referenceRows && outputType != CUDA_R_16BF) return false;
    cudaStreamCaptureStatus capture;
    CheckCuda(cudaStreamIsCapturing(cudaStreamPerThread, &capture));
    int device = 0;
    CheckCuda(cudaGetDevice(&device));
    State *s = GetState(device, capture != cudaStreamCaptureStatusNone, !prefill && !heuristicOnly && !halfCompute);
    if (!s || (referenceRows && s->arch != (prefill ? 120 : 90))) return false;
    if (halfCompute && ((heuristicOnly && s->arch != 120) || (!heuristicOnly && s->arch != 70))) return false;
    if ((outputType == CUDA_R_32F || largeBf16) && s->arch != 103) return false;
    Key key{M, N, K, Alignment(weight), Alignment(input), Alignment(output), static_cast<int>(outputType), halfCompute ? halfPrefillPlan : (heuristicOnly && !outputStride) ? -2 : referenceRows, outputStride};
    if (s->arch == 120 && outputType == CUDA_R_16BF && key[7] == 0 && fastllm::CudaLtHeuristicScope::Active()) {
        key[7] = untimedBf16Plan;
    }
    if (prefill) {
        if (std::min({key[3], key[4], key[5]}) < 16) return false;
        key[3] = key[4] = key[5] = 16;
    }
    auto found = s->plans.find(key);
    if (found == s->plans.end()) {
        if (capture != cudaStreamCaptureStatusNone) return false;
        const size_t maxPlans = s->arch == 103 ? 512 : 64;
        while (s->plans.size() > maxPlans - (referenceRows ? 2 : 1)) {
            // Shape order is not recency: erasing begin() repeatedly evicts
            // small hot batches after larger batches fill the bounded cache.
            auto oldest = std::min_element(s->plans.begin(), s->plans.end(),
                [](const auto &a, const auto &b) { return a.second->lastUse < b.second->lastUse; });
            s->plans.erase(oldest);
        }
        auto plan = std::make_unique<Plan>();
        if (referenceRows) {
            // Keep the reference tile and reduction configuration and vary only M.
            Key reference = key; reference[0] = referenceRows; reference[7] = prefill ? -1 : 0;
            auto original = s->plans.find(reference);
            if (original == s->plans.end()) {
                auto base = std::make_unique<Plan>();
                MakePlan(*s, *base, reference, weight, input, output, prefill);
                original = s->plans.emplace(reference, std::move(base)).first;
            }
            if (original->second->valid && MakeLayouts(*plan, key)) {
                cublasLtMatmulHeuristicResult_t checked{};
                plan->algo = original->second->algo;
                plan->valid = CheckBlas(cublasLtMatmulAlgoCheck(s->handle, plan->op,
                    plan->a, plan->b, plan->c, plan->c, &plan->algo, &checked)) &&
                    checked.state == CUBLAS_STATUS_SUCCESS && checked.workspaceSize <= (prefill ? 0 : workspaceBytes);
                plan->workspaceSize = plan->valid ? checked.workspaceSize : 0;
            }
        } else MakePlan(*s, *plan, key, weight, input, output, heuristicOnly);
        found = s->plans.emplace(key, std::move(plan)).first;
    }
    Plan &p = *found->second;
    p.lastUse = ++s->planClock;
    if (!p.valid) return false;
    if (prefill || heuristicOnly || p.workspaceSize == 0)
        return Run(*s, p, p.algo, weight, input, output, nullptr, cudaStreamPerThread, halfCompute);
    void *workspace = capture == cudaStreamCaptureStatusNone
        ? s->eager->data : CaptureWorkspace(*s);
    return workspace && Run(*s, p, p.algo, weight, input, output, workspace, cudaStreamPerThread, halfCompute);
}

} // namespace fastllm_bf16_lt
