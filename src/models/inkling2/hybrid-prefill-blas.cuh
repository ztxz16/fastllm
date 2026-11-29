// Compact checkpoint planes use the original interleaved gate/up rows. Cache
// hits use the decoder's canonical rows and its already expanded block scales.
__device__ float promptE4M3(uint8_t byte) {
    return __half2float(__ushort_as_half(((byte & 128) << 8) | ((byte & 127) << 7))) * 256.f;
}

template<bool Fp4, class T>
__global__ void expandPromptWeights(const uint8_t *raw, const uint8_t *resident, size_t stride,
        const PromptSlot *slots, const float *outer, T *dense, int n, int k, int groups, bool up) {
    const int e = blockIdx.y;
    const size_t elements = size_t(n) * k, i = 4 * (size_t(blockIdx.x) * blockDim.x + threadIdx.x);
    if (i >= elements) return;
    const size_t codes = Fp4 ? elements / 2 : elements, scales = elements / (Fp4 ? 16 : 32);
    const int slot = slots[e].resident;
    const auto *hit = slot < 0 ? nullptr : resident + size_t(slot) * stride;
    const int row = i / k;
    const size_t j = hit || !up ? i : size_t(2 * (row % (n / 2)) + row / (n / 2)) * k + i % k;
    const uint8_t *bytes;
    float factor;
    if constexpr (Fp4) {
        const auto *block = hit ? hit + (i / 16) * 12 : nullptr;
        bytes = hit ? block + (i % 16) / 2 : raw + e * codes + j / 2;
        if constexpr (std::is_same_v<T, half>)
            factor = hit ? (outer[e] ? *reinterpret_cast<const float *>(block + 8) / outer[e] : 0.f)
                         : promptE4M3(raw[groups * codes + e * scales + j / 16]);
        else
            factor = hit ? *reinterpret_cast<const float *>(block + 8)
                         : promptE4M3(raw[groups * codes + e * scales + j / 16]) * outer[e];
    } else {
        bytes = hit ? hit + i : raw + e * codes + j;
        factor = hit ? reinterpret_cast<const float *>(hit + codes)[i / 32]
                     : ldexpf(1.f, int(raw[groups * codes + e * scales + j / 32]) - 127);
    }
    struct alignas(4 * sizeof(T)) Four { T v[4]; };
    Four out;
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        float value;
        if constexpr (Fp4) value = fp4Value((bytes[t / 2] >> (4 * (t % 2))) & 15);
        else value = promptE4M3(bytes[t]);
        out.v[t] = T(value * factor);
    }
    reinterpret_cast<Four *>(dense)[(size_t(e) * elements + i) / 4] = out;
}

__global__ void gatherPromptBatch(const float *input, const float *scores, const int *routes, float *out,
                                  float *weights, int top, int k) {
    const int row = blockIdx.x, r = routes[row];
    for (int j = threadIdx.x; j < k; j += blockDim.x)
        out[size_t(row) * k + j] = r < 0 ? 0.f : input[size_t(r / top) * k + j];
    if (!threadIdx.x) weights[row] = r < 0 ? 0.f : scores[r];
}

__global__ void finishPromptBatch(float *dots, float *out, const int *routes, const float *outer,
                                  const float *scale, int pitch, int k) {
    const int row = blockIdx.x, dst = out ? routes[row] : row;
    if (dst < 0) return;
    const float w = outer ? outer[row / pitch] : 1.f, a = scale ? scale[row] : 1.f;
    for (int j = threadIdx.x; j < k; j += blockDim.x)
        (out ? out : dots)[size_t(dst) * k + j] = (dots[size_t(row) * k + j] * w) * a;
}

struct BlasPromptGroup {
    std::vector<int> experts;
    std::vector<PromptSlot> slots;
    size_t order, slotTable, outer[2]{};
    int pitch = 0;
};

template<class T>
bool HostExperts::portablePrefill(const Config &c, const Matrix &x, const Matrix &scores, const HybridMoeRoutes &plan,
                     float *result) const {
    constexpr bool narrow = std::is_same_v<T, half>;
    const bool exactShape = !cycle->batchedPromptGemm;
    // On the legacy GEMM route, unaligned checkpoint DMA costs more than the
    // existing two-slot uploader. Fall back when aligned host packing is unavailable.
    if (exactShape && !gate.promptCodes.owned) return false;
    const size_t weightElements = size_t(gate.rows) * gate.cols;
    // Reuse one dense weight buffer for both GEMMs. Bound the batch even
    // when the shared prefill arena can hold all experts simultaneously.
    const int limit = std::max<size_t>(1, std::min<size_t>(c.experts, (32u << 20) / (weightElements * sizeof(T))));
    PromptWeightStage stage(cache, gate, limit, true);
    if (!stage.capacity) return false;

    const auto experts = promptExpertOrder(plan);
    const int width = std::max(gate.cols, down.cols);
    const size_t bytesPerRow = sizeof(float) * (width + std::max(gate.rows, down.rows) + 1) +
                               (narrow ? sizeof(half) * width + sizeof(float) : 0);
    const size_t rowBudget = std::max<size_t>(1, (64u << 20) / bytesPerRow);
    std::vector<BlasPromptGroup> groups;
    PromptTables tables;
    int maxRows = 0, maxBatch = 0;
    for (int i = 0; i < int(experts.size());) {
        auto &g = groups.emplace_back();
        // Split a skewed batch before padding would take more activation
        // workspace than two copies of its actual routes.
        int total = 0;
        while (i < int(experts.size()) && int(g.experts.size()) < stage.capacity) {
            const int e = experts[i], rows = plan.grouped[e].size();
            const int pitch = std::max(g.pitch, rows), batch = g.experts.size() + 1;
            if (size_t(rows) > rowBudget) return false;
            if (batch > 1 && (pitch * batch > 2 * (total + rows) || size_t(pitch) * batch > rowBudget)) break;
            total += rows;
            g.pitch = pitch;
            ++i;
            g.experts.push_back(e);
            const int slot = cycle->policy.Slot(layer * c.experts + e);
            g.slots.push_back({slot < 0 ? -1 : slot - cache.slotBase});
        }
        const int batch = g.experts.size(), padded = g.pitch * batch;
        maxRows = std::max(maxRows, padded);
        maxBatch = std::max(maxBatch, batch);
        std::vector<int> order(padded, -1);
        for (int j = 0; j < batch; ++j) {
            const auto &r = plan.grouped[g.experts[j]];
            std::copy(r.begin(), r.end(), order.begin() + j * g.pitch);
        }
        g.order = tables.append(order);
        g.slotTable = tables.append(g.slots);
        if (gate.fp4) {
            std::vector<float> factors(batch);
            for (int j = 0; j < 2; ++j) {
                for (int e = 0; e < batch; ++e) factors[e] = (j ? down : gate).hostOuter[g.experts[e]];
                g.outer[j] = tables.append(factors);
            }
        }
    }
    if (!maxRows) return false;
    const auto arena = CurrentPrefillWorkspace();
    const size_t denseBytes = maxBatch * weightElements * sizeof(T);
    void *ptr = arena ? arena->Allocate(denseBytes) : nullptr;
    const bool borrowed = ptr != nullptr;
    if (!borrowed) {
        const auto status = FastllmCudaTryMalloc(&ptr, denseBytes);
        if (status == FASTLLM_CUDA_TRY_MALLOC_CAPACITY_FAILURE) return false;
        if (status != FASTLLM_CUDA_TRY_MALLOC_SUCCESS) throw std::runtime_error("Inkling prefill weight allocation failed");
    }
    std::shared_ptr<void> dense(ptr, [arena, borrowed](void *p) {
        if (borrowed) arena->FreeAfterStream(p, cudaStreamPerThread);
        else if (!FastllmCudaFreeAfterStream(p, cudaStreamPerThread)) FastllmCudaFree(p);
    });
    tables.upload();
    Buffer<half> normalized(narrow ? size_t(maxRows) * width : 0, arena);
    Buffer<float> scales(narrow ? maxRows : 0, arena);
    Matrix input = prepareInput(x), packed(maxRows, width, arena), dots(maxRows, std::max(gate.rows, down.rows), arena);
    Matrix selected(maxRows, 1, arena), parts(x.rows * c.topK, down.rows);
    auto stream = cudaStreamPerThread;
    stage.begin(cache, cycle->prefillUploads, gate, down, groups.front(), !plan.misses.empty());
    for (size_t i = 0; i < groups.size(); ++i) {
        const auto &g = groups[i];
        const int batch = g.experts.size(), rows = batch * g.pitch;
        const auto *order = tables.get<int>(g.order);
        gatherPromptBatch<<<rows, 256, 0, stream>>>(input.p, scores.p, order, packed.p, selected.p, c.topK, gate.cols);
        for (bool up : {true, false}) {
            const auto &w = up ? gate : down;
            if (!stage.uploads) stage.upload(w, up, g.experts, g.slots);
            stage.wait(up);
            const auto *outer = w.fp4 ? tables.get<float>(g.outer[!up]) : nullptr;
            const size_t elements = size_t(w.rows) * w.cols;
            const auto expand = w.fp4 ? expandPromptWeights<true, T> : expandPromptWeights<false, T>;
            expand<<<dim3((elements / 4 + 255) / 256, batch), 256, 0, stream>>>(
                stage.destination(up), cache.data.p + (up ? 0 : cache.gateBytes), cache.stride,
                tables.get<PromptSlot>(g.slotTable), outer, static_cast<T *>(dense.get()), w.rows, w.cols, batch, up && !w.promptCodes.owned);
            stage.projected(up);
            if (stage.uploads) {
                if (up) stage.upload(down, false, g.experts, g.slots);
                else if (i + 1 < groups.size()) stage.upload(gate, true, groups[i + 1].experts, groups[i + 1].slots);
            }
            const void *operand = packed.p;
            if constexpr (narrow) {
                normalizePrefillRows<<<rows, 256, 0, stream>>>(packed.p, normalized.p, scales.p, w.cols, w.fp4);
                operand = normalized.p;
            }
            const float one = 1.f, zero = 0.f;
            constexpr auto dtype = narrow ? CUDA_R_16F : CUDA_R_32F;
            constexpr auto compute = narrow ? CUBLAS_COMPUTE_32F : CUBLAS_COMPUTE_32F_PEDANTIC;
            cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
            if (exactShape) {
                // Keep the existing reduction shape and FP4 outer-scale epilogue
                // on older backends. Upload and expansion are still batched.
                if (up) check(cudaMemsetAsync(dots.p, 0, size_t(rows) * w.rows * sizeof(float), stream));
                for (int e = 0; e < batch; ++e) {
                    const int tokens = plan.grouped[g.experts[e]].size();
                    const float alpha = w.fp4 && narrow ? w.hostOuter[g.experts[e]] : 1.f;
                    status = cublasGemmEx(getFastllmCublasHandle(), CUBLAS_OP_T, CUBLAS_OP_N,
                        w.rows, tokens, w.cols, &alpha, static_cast<const T *>(dense.get()) + e * elements,
                        dtype, w.cols, static_cast<const T *>(operand) + size_t(e) * g.pitch * w.cols,
                        dtype, w.cols, &zero, dots.p + size_t(e) * g.pitch * w.rows, CUDA_R_32F,
                        w.rows, compute, CUBLAS_GEMM_DEFAULT);
                    if (status != CUBLAS_STATUS_SUCCESS) break;
                }
            } else {
                status = cublasGemmStridedBatchedEx(getFastllmCublasHandle(), CUBLAS_OP_T, CUBLAS_OP_N,
                    w.rows, g.pitch, w.cols, &one, dense.get(), dtype, w.cols, elements, operand, dtype, w.cols,
                    int64_t(g.pitch) * w.cols, &zero, dots.p, CUDA_R_32F, w.rows, int64_t(g.pitch) * w.rows,
                    batch, compute, CUBLAS_GEMM_DEFAULT);
            }
            if (status == CUBLAS_STATUS_ARCH_MISMATCH || status == CUBLAS_STATUS_NOT_SUPPORTED ||
                status == CUBLAS_STATUS_ALLOC_FAILED) return false;
            if (status != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("Inkling batched prefill GEMM failed");
            if (narrow || !up) finishPromptBatch<<<rows, 256, 0, stream>>>(
                dots.p, up ? nullptr : parts.p, order, narrow && !exactShape ? outer : nullptr, scales.p, g.pitch, w.rows);
            if (up) activate(dots.p, selected.p, packed.p, rows);
        }
    }
    reduceExpertRows<<<dim3((down.rows + 255) / 256, x.rows), 256, 0, stream>>>(
        parts.p, nullptr, result, c.topK, down.rows);
    admitPromptMisses(plan, c.experts);
    check(cudaGetLastError());
    return true;
}
