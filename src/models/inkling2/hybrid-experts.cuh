// Host expert weights stay on their configured CPU/NUMA nodes. Only routed
// expert records and activations cross the device boundary.
struct CpuExpertGroup {
    int expert, first, rows;
};

struct HybridHostRows final : MultiThreadBaseOp {
    const Projection &weight;
    const std::vector<CpuExpertGroup> &groups;
    float *output;
    const float *rowScales;
    uint8_t *input;
    size_t inputStride;
    int node, nodes, worker, workers;
    HybridHostRows(const Projection &w, const std::vector<CpuExpertGroup> &g, const float *scales, uint8_t *x, size_t stride, float *y,
                   int n, int count, int t, int nt)
        : weight(w), groups(g), output(y), rowScales(scales), input(x), inputStride(stride), node(n), nodes(count), worker(t), workers(nt) {}
    void Run() override {
        const int begin = weight.rows * worker / workers, end = weight.rows * (worker + 1) / workers;
        std::vector<float> decoded;
        for (const auto &g : groups) {
            if (g.expert % nodes != node) continue;
            const auto &p = weight.host[g.expert];
            auto *x = input + size_t(g.first) * inputStride;
            auto *bf16 = reinterpret_cast<uint16_t *>(x);
            float *result = output + size_t(g.first) * weight.rows;
            if (weight.unpackHostRow) {
                decoded.resize(weight.cols);
                const auto *in = reinterpret_cast<const float *>(x);
                for (int j = begin; j < end; ++j) {
                    weight.unpackHostRow(p.data + size_t(j) * weight.rowBytes, decoded.data(), weight.cols);
                    for (int i = 0; i < g.rows; ++i)
                        result[size_t(i) * weight.rows + j] = std::inner_product(decoded.begin(), decoded.end(),
                                in + size_t(i) * weight.cols, 0.f);
                }
            } else if (weight.ggufSlots) {
                const auto t = ggml_type(weight.ggufType);
                const bool bf = t == GGML_TYPE_BF16;
                const auto a = bf ? BFLOAT16 : DataType(DATA_GGUF_FORMAT + int(weight.hostInputType));
                const auto b = bf ? BFLOAT16 : DataType(DATA_GGUF_FORMAT + int(t));
                FastllmGemm(g.rows, weight.cols, weight.rows, x, inputStride, p.data, weight.rowBytes,
                            result, weight.rows * sizeof(float), begin, end, a, b, FLOAT32);
            } else if (weight.fp4) {
                FastllmGemm(g.rows, weight.cols, weight.rows, bf16, inputStride,
                            p.data, weight.cols / 16 * 12, result, weight.rows * sizeof(float),
                            begin, end, BFLOAT16, NVFP4_BLOCK_16, FLOAT32);
            } else {
                MultiThreadLinearBFloat16FP8E4M3Op(bf16, p.data, nullptr, result, g.rows,
                    weight.cols, weight.rows, begin, end, p.scales, 1, weight.group).Run();
            }
            if (rowScales || (weight.ggufSlots && *p.scales != 1.f)) {
                for (int i = 0; i < g.rows; ++i) {
                    const float scale = rowScales ? rowScales[g.first + i] : *p.scales;
                    float *out = result + size_t(i) * weight.rows;
                    for (int j = begin; j < end; ++j) out[j] *= scale;
                }
            }
        }
    }
};

struct HostProjectionInput {
    std::vector<uint8_t> values;
    size_t stride = 0;
    std::vector<float> scales;
    std::vector<int> firstRoute;

    void prepare(const Projection &w, const float *input, int count, const std::vector<int> *routes = nullptr,
                 int routesPerInput = 1, int inputRows = 0) {
        const auto a = w.hostInputType;
        stride = ggml_row_size(a, w.cols);
        values.resize(size_t(count) * stride);
        scales.resize(w.fp4 && !w.plainInput() ? count : 0);
        if (routesPerInput > 1) firstRoute.assign(inputRows, -1);
        for (int i = 0; i < count; ++i) {
            const int row = routes ? (*routes)[i] / routesPerInput : i;
            uint8_t *packed = values.data() + size_t(i) * stride;
            auto *dst = reinterpret_cast<uint16_t *>(packed);
            if (routesPerInput > 1) {
                int &first = firstRoute[row];
                if (first >= 0) {
                    std::memcpy(packed, values.data() + size_t(first) * stride, stride);
                    if (!scales.empty()) scales[i] = scales[first];
                    continue;
                }
                first = i;
            }
            const float *x = input + size_t(row) * w.cols;
            if (a == GGML_TYPE_F32) {
                std::memcpy(packed, x, stride);
            } else if (a != GGML_TYPE_BF16) {
                iqk_quantize_row_q8_K(x, packed, w.cols, a, ggml_type(w.ggufType));
            } else if (!scales.empty()) {
                // Removing 512 * outer keeps reconstructed FP4 * E4M3 exact in BF16.
                float peak = 0;
                for (int j = 0; j < w.cols; ++j) peak = std::max(peak, std::abs(x[j]));
                scales[i] = peak / 3.f;
                const double inverse = scales[i] ? 1. / scales[i] : 0.;
                for (int j = 0; j < w.cols; ++j) dst[j] = Float32ToBFloat16RNEBits(float(x[j] * inverse));
            } else {
                std::transform(x, x + w.cols, dst, Float32ToBFloat16RNEBits);
            }
        }
    }
};

void hostProjection(const Projection &w, const std::vector<CpuExpertGroup> &groups,
                    HostProjectionInput &input, std::vector<float> &output) {
    auto *pool = GetAlivePool();
    const auto interval = pool->curActivateThreadInterval;
    std::vector<std::vector<int>> workers;
#ifdef USE_NUMAS
    if (w.device == ExpertDevice::Numa) workers = GetNumasExpertWorkerIds();
#endif
    if (workers.empty() || std::any_of(workers.begin(), workers.end(), [](const auto &v) { return v.empty(); })) {
        workers.assign(1, {});
        for (int t = interval.first; t < interval.second; ++t) workers[0].push_back(t);
    }
    if (workers[0].empty()) throw std::runtime_error("Inkling host experts need an active CPU worker");
    std::vector<HybridHostRows> tasks;
    size_t count = 0;
    for (const auto &v : workers) count += v.size();
    tasks.reserve(count);
    for (size_t n = 0; n < workers.size(); ++n) for (size_t t = 0; t < workers[n].size(); ++t) {
        tasks.emplace_back(w, groups, input.scales.empty() ? nullptr : input.scales.data(), input.values.data(), input.stride, output.data(), n, workers.size(), t, workers[n].size());
        pool->PushOp(workers[n][t], &tasks.back());
    }
    for (const auto &v : workers) for (int t : v) pool->Wait(t);
}

// The same two indexed MergeMOE projections serve permanent and replaceable slots.
// Slot pointers are immutable; readers wait for the latest publication for their layer.
struct HybridExpertRecords {
    struct Slots { int base, resident, staging; };
    const int count, resident, slotBase;
    size_t gateBytes = 0, stride = 0;
    Buffer<uint8_t> data;
    Buffer<uint8_t *> weights;
    Buffer<float *> scales;
    CudaIndexedMoeSlots view{};
    HybridMoeGraphSlots staging;
    MoeDecodeOverlapScheduler timing;
    cudaEvent_t start = nullptr, middle = nullptr, done = nullptr;
    cuda::HybridMoeAdmissions::Publication publication;
    static int permanentSlots(int slots) { return slots - std::min(16, std::max(1, slots / 8)); }
    HybridExpertRecords(Slots layout, const Projection &gate, const Projection &down)
        : count(layout.resident + layout.staging), resident(layout.resident), slotBase(layout.base) {
        const int slots = count;
        if (!slots) return;
        gateBytes = gate.recordBytes;
        stride = gateBytes + down.recordBytes;
        data = Buffer<uint8_t>(size_t(slots) * stride);
        // Packed GGUF kernels address the slot buffer directly. Only native
        // projections consume a table of weight pointers.
        if (!gate.ggufSlots || !down.ggufSlots) {
            weights = Buffer<uint8_t *>(2 * slots);
            std::vector<uint8_t *> w(2 * slots);
            for (int i = 0; i < slots; ++i) {
                w[i] = data.p + size_t(i) * stride;
                w[slots + i] = w[i] + gateBytes;
            }
            check(cudaMemcpy(weights.p, w.data(), w.size() * sizeof(w[0]), cudaMemcpyHostToDevice));
            view = {weights.p, weights.p + slots, nullptr, nullptr, gate.group, 1, down.group, 1};
        }
        if (!gate.fp4 && gate.ggufType < 0) {
            scales = Buffer<float *>(2 * slots);
            std::vector<float *> s(2 * slots);
            for (int i = 0; i < slots; ++i) {
                auto *base = data.p + size_t(i) * stride;
                s[i] = reinterpret_cast<float *>(base + size_t(gate.rows) * gate.cols);
                s[slots + i] = reinterpret_cast<float *>(base + gateBytes + size_t(down.rows) * down.cols);
            }
            check(cudaMemcpy(scales.p, s.data(), s.size() * sizeof(s[0]), cudaMemcpyHostToDevice));
            view.gateScales = scales.p;
            view.downScales = scales.p + slots;
        }
        staging.keys.assign(count - resident, -1);
        if (!layout.staging) {
            for (int i = 0; i < slots; ++i) upload(i, i, gate, down);
        }
    }
    void project(const Projection &w, bool gateUp, float *input, const int *slots, float *out,
                 int routes, int copies, cudaStream_t stream) const {
        if (w.ggufSlots)
            w.ggufSlots(data.p + (gateUp ? 0 : gateBytes), stride, slots, input, out, routes, copies,
                        w.cols, w.rows, w.rowBytes, stream);
        else if (gateUp) CudaMoeGraphSlotGate(view, input, slots, out, routes / copies, copies, w.cols, w.rows / 2, stream);
        else CudaMoeGraphSlotDown(view, input, slots, out, routes, w.rows, w.cols, stream);
    }
    ~HybridExpertRecords() {
        for (auto event : {start, middle, done}) if (event) cudaEventDestroy(event);
    }
    void upload(int expert, int slot, const Projection &gate, const Projection &down) {
        auto *dst = data.p + size_t(slot) * stride;
        check(cudaMemcpy(dst, gate.host[expert].data, gateBytes, cudaMemcpyHostToDevice));
        check(cudaMemcpy(dst + gateBytes, down.host[expert].data, stride - gateBytes, cudaMemcpyHostToDevice));
    }
    void admit(int expert, int slot, const Projection &gate, const Projection &down,
               cudaStream_t stream, cuda::ImmutableHostUploadRing *ring = nullptr) {
        const int staged = staging.Find(expert);
        auto *dst = data.p + size_t(slot) * stride;
        if (staged >= 0) {
            auto *src = data.p + size_t(resident + staged) * stride;
            check(cudaMemcpyAsync(dst, src, stride, cudaMemcpyDeviceToDevice, stream));
            return;
        }
        auto copy = [&](uint8_t *destination, const uint8_t *source, size_t bytes) {
            check(ring ? ring->Copy(destination, source, bytes, stream)
                       : cudaMemcpyAsync(destination, source, bytes, cudaMemcpyHostToDevice, stream));
        };
        copy(dst, gate.host[expert].data, gateBytes);
        copy(dst + gateBytes, down.host[expert].data, stride - gateBytes);
    }
    void record(cudaEvent_t &event) {
        if (!event) check(cudaEventCreate(&event));
        check(cudaEventRecord(event, cudaStreamPerThread));
    }
};

// Two staging slots let the copy engine fill the next expert while the
// compute stream is consuming the current one. All layers share the host ring.
struct PrefillExpertUploads {
    cudaStream_t stream = nullptr;
    cudaEvent_t ready[2]{}, consumed[2]{};
    std::unique_ptr<cuda::HostUploadRing> ring;
    ~PrefillExpertUploads() {
        if (stream) cudaStreamSynchronize(stream);
        for (auto e : ready) if (e) cudaEventDestroy(e);
        for (auto e : consumed) if (e) cudaEventDestroy(e);
        if (stream) cudaStreamDestroy(stream);
    }
    void begin(int lanes = 2) {
        if (!stream) {
            check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        }
        for (int i = 0; i < lanes; ++i) {
            if (!ready[i]) check(cudaEventCreateWithFlags(&ready[i], cudaEventDisableTiming));
            if (!consumed[i]) check(cudaEventCreateWithFlags(&consumed[i], cudaEventDisableTiming));
            check(cudaEventRecord(consumed[i], cudaStreamPerThread));
        }
    }
    void load(int lane, int e, HybridExpertRecords &cache, const Projection &gate, const Projection &down) {
        if (!ring) {
            int device;
            check(cudaGetDevice(&device));
            ring = std::make_unique<cuda::HostUploadRing>(device);
        }
        check(cudaStreamWaitEvent(stream, consumed[lane], 0));
        cache.staging.keys[lane] = -1;
        auto *dst = cache.data.p + size_t(cache.resident + lane) * cache.stride;
        check(ring->Copy(dst, gate.host[e].data, cache.gateBytes, stream));
        check(ring->Copy(dst + cache.gateBytes, down.host[e].data, cache.stride - cache.gateBytes, stream));
        check(cudaEventRecord(ready[lane], stream));
        cache.staging.keys[lane] = e;
    }
};

// One admission budget covers the entire target forward, including repeated visits
// to a physical layer. Each partition owns stable local CUDA slot tables.
#ifdef __linux__
bool hasPromptWeights(const Projection &gate, const Projection &down) {
    return gate.fp4 == down.fp4 && gate.promptCodes.data && gate.promptScales.data &&
           down.promptCodes.data && down.promptScales.data;
}
// Host-packed planes are page aligned, so consecutive misses can use bulk DMA
// even when the original tensor starts at an unaligned file offset.
bool preparePromptRows(Projection &gate, Projection &down) {
    PromptWeightPlane planes[4];
    for (int phase = 0; phase < 2; ++phase) {
        auto &w = phase ? down : gate;
        for (int i = 0; i < 2; ++i) {
            auto &out = planes[phase * 2 + i];
            const auto &in = i ? w.promptScales : w.promptCodes;
            const size_t row = w.cols / (i ? w.group : w.fp4 ? 2 : 1);
            const size_t length = w.host.size() * w.rows * row;
            if (!out.allocatePinned(length, false)) return false;
            auto *dst = static_cast<uint8_t *>(out.base);
            if (phase) std::memcpy(dst, in.data, length);
            else for (size_t e = 0; e < w.host.size(); ++e) {
                const size_t first = e * w.rows;
                for (int j = 0; j < w.rows; ++j) {
                    const int src = 2 * (j % (w.rows / 2)) + j / (w.rows / 2);
                    std::memcpy(dst + (first + j) * row, in.data + (first + src) * row, row);
                }
            }
        }
    }
    gate.promptCodes.swap(planes[0]);
    gate.promptScales.swap(planes[1]);
    down.promptCodes.swap(planes[2]);
    down.promptScales.swap(planes[3]);
    return true;
}
#ifdef FASTLLM_INKLING_GROUPED_SM120
bool preparePromptTiles(Projection &gate, Projection &down);
#endif
#endif
struct HybridCacheCycle final : ExpertCacheCycle {
    struct Layer { HybridExpertRecords &records; Projection &gate, &down; };
    std::vector<Layer> layers;
    const int experts;
    const std::vector<HybridExpertRecords::Slots> layout;
    MoeFrequencyPolicy policy;
    cuda::HybridMoeAdmissions admissions;
    PrefillExpertUploads prefillUploads;
    template<class T> static std::vector<T> repeat(const std::vector<T> &values, int each) {
        std::vector<T> result;
        result.reserve(values.size() * each);
        for (const auto &v : values) result.insert(result.end(), each, v);
        return result;
    }
    static std::vector<int> partitions(size_t layers, int each) {
        std::vector<int> ids(layers);
        std::iota(ids.begin(), ids.end(), 0);
        return repeat(ids, each);
    }
    static std::vector<int> slotPartitions(const std::vector<HybridExpertRecords::Slots> &layout) {
        std::vector<int> ids;
        for (size_t i = 0; i < layout.size(); ++i) ids.insert(ids.end(), layout[i].resident, int(i));
        return ids;
    }
    HybridCacheCycle(const std::vector<uint64_t> &bytes, int experts, std::vector<HybridExpertRecords::Slots> slots)
        : experts(experts), layout(std::move(slots)),
          policy(partitions(bytes.size(), experts), slotPartitions(layout),
                 bytes.size(), GetMoeCacheConfig(), repeat(bytes, experts)) {}
    cuda::HybridMoeAdmissions::Publication &uploadAdmission(MoeFrequencyPolicy::Admission a,
            cudaStream_t stream, cuda::ImmutableHostUploadRing *ring = nullptr) {
        const int index = a.key / experts;
        auto &layer = layers.at(index);
        layer.records.admit(a.key % experts, a.slot - layer.records.slotBase, layer.gate, layer.down, stream, ring);
        return layer.records.publication;
    }
    std::shared_ptr<CudaWorkspace> borrowPrefillWorkspace(size_t bytes, int keep) override {
        if (!bytes) return {};
        // The decoder mutex serializes forwards. The staging suffix stays writable
        // throughout prefill. Prefer wide records so large temporaries fit one region.
        std::vector<int> order(layers.size());
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
            return layers[a].records.stride > layers[b].records.stride;
        });
        std::vector<CudaWorkspace::Region> regions;
        std::vector<std::pair<int, int>> spans;
        size_t capacity = 0;
        for (int layer : order) {
            auto &records = layers[layer].records;
            const int resident = records.resident;
            if (resident <= keep || records.stride % 256) continue; // CudaWorkspace region alignment
            const int count = std::min<size_t>(resident - keep, 1 + (bytes - capacity - 1) / records.stride);
            const int first = resident - count;
            const size_t size = size_t(count) * records.stride;
            regions.push_back({records.data.p + size_t(first) * records.stride, size});
            spans.emplace_back(records.slotBase + first, records.slotBase + resident);
            records.publication.wait(cudaStreamPerThread, false);
            capacity += size;
            if (capacity >= bytes) break;
        }
        if (regions.empty()) return {};
        int device;
        check(cudaGetDevice(&device));
        auto arena = std::make_shared<CudaWorkspace>(device, std::move(regions), [this, spans] {
            for (auto span : spans) for (int i = span.first; i < span.second; ++i)
                policy.SetSlotAvailable(i, true);
        });
        for (auto span : spans) for (int i = span.first; i < span.second; ++i)
            policy.SetSlotAvailable(i, false);
        return arena;
    }
#ifdef __linux__
    bool nativePrompt = false, batchedPromptGemm = false;
    void preparePromptDma(bool native) {
        batchedPromptGemm = FastllmCudaRuntimeArch() >= 80;
#ifdef FASTLLM_INKLING_GROUPED_SM120
        nativePrompt = native;
#else
        (void)native;
#endif
        size_t bytes = 0;
        for (auto &l : layers)
            for (auto *w : {&l.gate, &l.down}) bytes += w->promptCodes.bytes + w->promptScales.bytes;
        if (!bytes) return;
        // Keep the CPU decode weights and at least half of the remaining host
        // memory free. If pinned tiles do not fit, use the checkpoint planes.
        const long pages = sysconf(_SC_AVPHYS_PAGES), page = sysconf(_SC_PAGESIZE);
        if (pages > 0 && page > 0 && bytes <= uint64_t(pages) * page / 2) {
            for (auto &l : layers) {
                if (!hasPromptWeights(l.gate, l.down)) continue;
#ifdef FASTLLM_INKLING_GROUPED_SM120
                if (nativePrompt && preparePromptTiles(l.gate, l.down)) continue;
#endif
                if (!nativePrompt && (preparePromptRows(l.gate, l.down) || !batchedPromptGemm)) continue;
                for (auto *w : {&l.gate, &l.down})
                    for (auto *p : {&w->promptCodes, &w->promptScales}) p->pin();
            }
        }
    }
#endif
    void beginStep() override { policy.BeginStep(); }
    void endStep() override {
        admissions.publish(policy, cudaStreamPerThread, [&](int key) { return key / experts; },
            [&](auto a, cudaStream_t stream, cuda::ImmutableHostUploadRing *ring) -> auto & {
                return uploadAdmission(a, stream, ring);
            });
    }
};

// A retained expert can avoid one upload per visit. Redistribute equal-sized
// records, preserving the byte budget, decode floor and staging capacity.
static std::vector<HybridExpertRecords::Slots> planHostSlots(const std::vector<uint64_t> &bytes,
        const std::vector<int> &visits, int slots, int experts, int topK) {
    const int resident = HybridExpertRecords::permanentSlots(slots), staging = slots - resident;
    const int floor = std::min(topK, resident);
    std::vector<HybridExpertRecords::Slots> layout(bytes.size(), {0, floor, staging});
    std::map<uint64_t, std::vector<int>> bySize;
    for (int i = 0; i < int(bytes.size()); ++i) bySize[bytes[i]].push_back(i);
    for (auto &entry : bySize) {
        auto &layers = entry.second;
        std::stable_sort(layers.begin(), layers.end(), [&](int a, int b) { return visits[a] > visits[b]; });
        int remaining = int(layers.size()) * (resident - floor);
        for (size_t i = 0; remaining && i < layers.size();) {
            size_t end = i + 1;
            while (end < layers.size() && visits[layers[end]] == visits[layers[i]]) ++end;
            const int count = int(end - i);
            const int share = std::min(remaining, count * (experts - staging - floor));
            for (size_t j = i; j < end; ++j)
                layout[layers[j]].resident += share / count + (int(j - i) < share % count);
            remaining -= share;
            i = end;
        }
    }
    int base = 0;
    for (auto &layer : layout) { layer.base = base; base += layer.resident; }
    return layout;
}
std::unique_ptr<HybridCacheCycle> planHybridCache(const Config &c, const Placement &p,
        const std::map<std::string, TensorRange> &files, int &slots) {
    std::vector<uint64_t> recordBytes;
    std::vector<int> allVisits(c.layers), hostVisits;
    for (int layer : c.visits) ++allVisits.at(layer);
    for (int i = 0; i < c.layers; ++i) {
        if (p.experts[i] == ExpertDevice::Cuda) continue;
        const auto prefix = "model.llm.layers." + std::to_string(i) + ".mlp.experts.";
        hostVisits.push_back(allVisits[i]);
        recordBytes.push_back(Projection::hostBytes(files.at(prefix + "w13_weight"), 2 * c.intermediate, c.hidden)
                            + Projection::hostBytes(files.at(prefix + "w2_weight"), c.hidden, c.intermediate));
    }
    const uint64_t bytes = std::accumulate(recordBytes.begin(), recordBytes.end(), uint64_t{0});
    slots = int(std::min<uint64_t>(c.experts, GetMoeCudaCacheDeviceBytes(p.gpu) / bytes));
    printf("[Inkling] hybrid expert cache: %d/%d slots per host layer on average, %.1f MiB including staging\n",
           slots, c.experts, double(bytes * slots) / (1024 * 1024));
    if (!slots || slots == c.experts) return nullptr;
    return std::make_unique<HybridCacheCycle>(recordBytes, c.experts,
        planHostSlots(recordBytes, hostVisits, slots, c.experts, c.topK));
}

__global__ void gatherExpertRows(const float *input, const float *scores, const int *order, float *packed,
                                 float *packedScores, int top, int hidden) {
    const int row = blockIdx.y, route = order[row];
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col < hidden) packed[size_t(row) * hidden + col] = input[size_t(route / top) * hidden + col];
    if (!col) packedScores[row] = scores[route];
}

// For native NVFP4 the block scale divided by the expert's outer scale
// is E4M3. Its product with an E2M1 code is exactly representable in FP16.
template<bool Fp4, class T>
__global__ void unpackPrefillExpert(const uint8_t *record, T *out, int elements, float outer) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= elements) return;
    if constexpr (Fp4) {
        const uint8_t *block = record + size_t(i / 16) * 12;
        const int nibble = (block[(i % 16) / 2] >> (4 * (i & 1))) & 15;
        float scale = *reinterpret_cast<const float *>(block + 8);
        if constexpr (std::is_same_v<T, half>) scale = outer ? scale / outer : 0.f;
        out[i] = T(fp4Value(nibble) * scale);
    } else {
        const float *scales = reinterpret_cast<const float *>(record + elements);
        out[i] = fp8Value(record[i]) * scales[i / 32];
    }
}

__global__ void normalizePrefillRows(const float *input, half *out, float *scales, int cols, bool fp4) {
    const int row = blockIdx.x;
    const size_t base = size_t(row) * cols;
    float peak = 0.f;
    for (int j = threadIdx.x; j < cols; j += blockDim.x) peak = fmaxf(peak, fabsf(input[base + j]));
    __shared__ float maxima[8];
    for (int d = 16; d; d /= 2) peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, d));
    if (!(threadIdx.x & 31)) maxima[threadIdx.x / 32] = peak;
    __syncthreads();
    peak = maxima[threadIdx.x % 8];
    for (int d = 4; d; d /= 2) peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, d));
    // MXFP8 reconstruction is already rounded. A power of two keeps its
    // significand intact when bringing the row into the normal FP16 range.
    const float scale = fp4 ? peak / 3.f : peak > 0 ? ldexpf(1.f, max(-126, ilogbf(peak) - 14)) : 0.f;
    if (!threadIdx.x) scales[row] = scale;
    for (int j = threadIdx.x; j < cols; j += blockDim.x)
        out[base + j] = __float2half_rn(scale ? input[base + j] / scale : 0.f);
}

__global__ void restorePrefillScale(float *dots, const float *scales, int cols) {
    const int row = blockIdx.y, col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col < cols) dots[size_t(row) * cols + col] *= scales[row];
}

template<class T>
void projectPrefillExpert(const T *weight, float outer, const float *input, float *output,
                          half *normalized, float *scales, int rows, int cols, int tokens) {
    constexpr bool factored = std::is_same_v<T, half>;
    constexpr auto dtype = factored ? CUDA_R_16F : CUDA_R_32F;
    constexpr auto compute = factored ? CUBLAS_COMPUTE_32F : CUBLAS_COMPUTE_32F_PEDANTIC;
    const void *activations = input;
    if constexpr (factored) {
        normalizePrefillRows<<<tokens, 256, 0, cudaStreamPerThread>>>(input, normalized, scales, cols, true);
        activations = normalized;
    }
    const float zero = 0.f;
    if (cublasGemmEx(getFastllmCublasHandle(), CUBLAS_OP_T, CUBLAS_OP_N, rows, tokens, cols,
                    &outer, weight, dtype, cols, activations, dtype, cols, &zero, output, CUDA_R_32F,
                    rows, compute, CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("Inkling grouped prefill GEMM failed");
    if constexpr (factored)
        restorePrefillScale<<<dim3((rows + 255) / 256, tokens), 256, 0, cudaStreamPerThread>>>(output, scales, rows);
}

__global__ void reduceExpertRows(const float *parts, const int *inverse, float *out, int top, int hidden,
                                 const int *slots = nullptr, const float *host = nullptr) {
    const int row = blockIdx.y, col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= hidden) return;
    float sum = 0;
    for (int i = 0; i < top; ++i) {
        const int route = row * top + i;
        const float *source = slots && slots[route] < 0 ? host : parts;
        sum += source[size_t(inverse ? inverse[route] : route) * hidden + col];
    }
    out[size_t(row) * hidden + col] = sum;
}

#include "hybrid-graph.cuh"
#ifdef __linux__
#include "hybrid-prefill.cuh"
#endif

class HostExperts final : public RoutedExperts {
    std::shared_ptr<HybridGraphStorage> graphStorage;
    mutable HybridExpertRecords cache;
    HybridCacheCycle *cycle;
    int layer = 0;
    void select(const Config &c, const Matrix &router, const float *bias, const Buffer<int> &ids,
                const Matrix &scores) const {
        Data logits(FLOAT32, {router.rows, c.experts}, CUDA, router.p);
        Data biasView(FLOAT32, {c.experts}, CUDA, const_cast<float *>(bias));
        Data indices(INT32, {router.rows, c.topK}, CUDA, ids.p);
        Data scales(FLOAT32, indices.dims, CUDA, scores.p);
        if (!FastllmCudaFusedSigmoidSelectExpert(logits, &biasView, indices, scales, c.topK, true, c.routeScale)) {
            Matrix probabilities(router.rows, c.experts);
            Data probs(FLOAT32, logits.dims, CUDA, probabilities.p);
            if (!FastllmCudaSigmoid(logits, probs) ||
                !FastllmCudaSelectExpert(probs, &biasView, indices, scales, c.topK, true, c.routeScale))
                throw std::runtime_error("Inkling expert routing geometry");
        }
    }

    Matrix prepareInput(const Matrix &x) const {
        if (gate.plainInput()) return x;
        Matrix result(x.rows, x.cols);
        quantizeInto(InputRow{x.p}, result.p, x.rows, x.cols, gate.fp4, smCount);
        return result;
    }
    void activate(float *pair, float *scores, float *mid, int routes) const {
        RoutedSiTU<float> source{pair, scores, gateCap, upCap};
        if (down.plainInput()) {
            const size_t n = size_t(routes) * down.cols;
            ggufRoutedActivation<<<(n + 255) / 256, 256, 0, cudaStreamPerThread>>>(source, mid, routes, down.cols);
        } else quantizeInto(source, mid, routes, down.cols, down.fp4, smCount);
    }

    void projectSlots(int rows, int top, float *input, int *ids, float *scores, float *output,
                      const Matrix &pair, const Matrix &mid) const {
        const int routes = rows * top, inter = down.cols;
        if (gate.plainInput() || down.plainInput()) {
            const auto stream = cudaStreamPerThread;
            Matrix parts(top == 1 ? 0 : routes, down.rows);
            cache.project(gate, true, input, ids, pair.p, routes, top, stream);
            activate(pair.p, scores, mid.p, routes);
            cache.project(down, false, mid.p, ids, top == 1 ? output : parts.p, routes, 1, stream);
            if (top > 1)
                reduceExpertRows<<<dim3((down.rows + 255) / 256, rows), 256, 0, stream>>>(
                    parts.p, nullptr, output, top, down.rows);
            return;
        }
        Data in(FLOAT32, {rows, gate.cols}, CUDA, input), out(FLOAT32, in.dims, CUDA, output);
        Data ix(INT32, {rows, top}, CUDA, ids), score(FLOAT32, ix.dims, CUDA, scores);
        Data g(FLOAT32, {routes, 2 * inter}, CUDA, pair.p), m(FLOAT32, {routes, inter}, CUDA, mid.p);
        if (!RunCudaIndexedMoeSlots(cache.view, in, ix, score, g, m, out, inter, *this))
            throw std::runtime_error("Inkling cached expert projection failed");
    }

#ifdef __linux__
    void admitPromptMisses(const HybridMoeRoutes &plan, int experts) const {
        // Finish every cache hit before admitting an expert into a permanent slot.
        for (int e : plan.misses) {
            const auto a = plan.selectPrefill(cycle->policy, layer * experts, e);
            if (a.slot >= 0) {
                cycle->uploadAdmission(a, cudaStreamPerThread);
                cycle->policy.Admit(layer, a);
            }
        }
    }
#endif
#if defined(FASTLLM_INKLING_GROUPED_SM120) && defined(__linux__)
    bool nativePrefill(const Config &c, const Matrix &x, const Buffer<int> &ids, const Matrix &scores,
                       const HybridMoeRoutes &plan, float *result) const {
        if (!cycle || !hasPromptWeights(gate, down)) return false;
        PromptWeightStage stage(cache, gate, c.experts);
        if (!stage.capacity) return false;
        const int rows = x.rows, total = rows * c.topK, keyBase = layer * c.experts;
        Buffer<native::Block16> input(gate.fp4 ? size_t(rows) * c.hidden / 16 : 0);
        PromptTables tables;
        size_t ranks = 0;
        if (gate.fp4) quantizeFp4Into(InputRow{x.p}, input.p, rows, c.hidden, smCount);
        else {
            std::vector<int> host(total);
            for (const auto &group : plan.grouped)
                for (int i = 0; i < int(group.size()); ++i) host[group[i]] = i;
            ranks = tables.append(host);
        }
        Rows<__nv_bfloat16> parts(total, c.hidden);
        const auto order = promptExpertOrder(plan);
        std::vector<PromptGroup> groups;
        for (int i = 0; i < int(order.size()); i += stage.capacity) {
            groups.emplace_back();
            auto &group = groups.back();
            group.experts.assign(order.begin() + i, order.begin() + std::min(int(order.size()), i + stage.capacity));
            for (int e : group.experts) {
                int slot = cycle->policy.Slot(keyBase + e);
                group.slots.push_back({slot < 0 ? -1 : slot - cache.slotBase});
            }
            group.prepare(tables, plan, gate, down, stage.guard);
        }
        if (groups.empty()) return false;
        tables.upload();
        PromptBatchScratch scratch(gate, down, groups, total, smCount);
        stage.begin(cache, cycle->prefillUploads, gate, down, groups.front(), !plan.misses.empty());
        for (size_t i = 0; i < groups.size(); ++i) {
            const auto *next = i + 1 < groups.size() ? &groups[i + 1] : nullptr;
            PromptExpertBatch batch{c, x, scores.p, gate, down, cache, stage, groups[i], next, tables, scratch};
            if (gate.fp4) batch.fp4(input.p, parts.p);
            else batch.mxfp8(ids.p, tables.get<int>(ranks), smCount, parts.p);
        }
        sumNativeRoutes<><<<(size_t(rows) * c.hidden + 255) / 256, 256, 0, cudaStreamPerThread>>>(
            parts.p, result, rows, c.hidden, c.topK, c.hidden, c.hidden);
        admitPromptMisses(plan, c.experts);
        check(cudaGetLastError());
        return true;
    }
#endif

#ifdef __linux__
    template<class T>
    bool portablePrefill(const Config &c, const Matrix &x, const Matrix &scores, const HybridMoeRoutes &plan,
                         float *result) const;
#endif

    // Route once per prompt window. Process hits before changing residency, and
    // reuse each uploaded expert for all its routes before recycling the slot.
    template<class T>
    void runGroupedPrefill(const Config &c, const Matrix &x, float *result, const float *bias) const {
        const int rows = x.rows, top = c.topK, routes = rows * top, h = c.hidden, inter = c.intermediate;
        Buffer<int> ids(routes);
        Matrix scores(rows, top);
        select(c, routeLogits(x, routerWeight), bias, ids, scores);
        std::vector<int> hostIds(routes);
        check(cudaMemcpy(hostIds.data(), ids.p, routes * sizeof(int), cudaMemcpyDeviceToHost));
        auto *policy = cycle ? &cycle->policy : nullptr;
        const int keyBase = layer * c.experts;
        HybridMoeRoutes plan(hostIds, c.experts, rows, keyBase, true, policy, cache.timing, 0);
#if defined(FASTLLM_INKLING_GROUPED_SM120) && defined(__linux__)
        if (cycle && cycle->nativePrompt && nativePrefill(c, x, ids, scores, plan, result)) return;
#endif
#ifdef __linux__
        if (cycle && hasPromptWeights(gate, down) && !gate.promptCodes.tiled) {
            const bool useHalf = gate.fp4 ? std::is_same_v<T, half>
                                          : cycle->batchedPromptGemm && gate.exactHalfWeights && down.exactHalfWeights;
            if (useHalf ? portablePrefill<half>(c, x, scores, plan, result)
                     : portablePrefill<float>(c, x, scores, plan, result)) return;
        }
#endif
        std::vector<int> experts(plan.hits), order, inverse(routes);
        experts.insert(experts.end(), plan.misses.begin(), plan.misses.end());
        order.reserve(routes);
        int maxGroup = 0;
        for (int e : experts) {
            const auto &group = plan.grouped[e];
            maxGroup = std::max(maxGroup, int(group.size()));
            for (int route : group) {
                inverse[route] = int(order.size());
                order.push_back(route);
            }
        }
        Buffer<int> positions(routes), reverse(routes);
        check(cudaMemcpy(positions.p, order.data(), routes * sizeof(int), cudaMemcpyHostToDevice));
        check(cudaMemcpy(reverse.p, inverse.data(), routes * sizeof(int), cudaMemcpyHostToDevice));
        constexpr bool factored = std::is_same_v<T, half>;
        const size_t routeBytes = sizeof(float) * size_t(h + 3 * inter + 1) +
            (factored ? sizeof(half) * std::max(h, inter) + sizeof(float) : 0);
        const int tile = std::min(maxGroup, std::max(1, int(std::min<size_t>(65535, (64ULL << 20) / routeBytes))));
        Matrix input = prepareInput(x), parts(routes, h), packed(tile, h), pair(tile, 2 * inter), mid(tile, inter), scale(tile, 1);
        Rows<T> gateWeight(2 * inter, h), downWeight(h, inter);
        Rows<half> normalized(factored ? tile : 0, std::max(h, inter));
        Buffer<float> rowScales(factored ? tile : 0);
        auto unpack = unpackPrefillExpert<true, T>;
        if constexpr (!factored) {
            if (!gate.fp4) unpack = unpackPrefillExpert<false, T>;
        }
        cache.publication.wait(cudaStreamPerThread, false);
        auto *uploads = cycle && cache.staging.keys.size() >= 2 && !plan.misses.empty() ? &cycle->prefillUploads : nullptr;
        auto prefetch = [&](size_t i) {
            if (i < plan.misses.size()) uploads->load(i % 2, plan.misses[i], cache, gate, down);
        };
        if (uploads) {
            uploads->begin();
            prefetch(0);
            prefetch(1);
        }
        int offset = 0, seenMisses = 0;
        for (int e : experts) {
            int slot = policy ? policy->Slot(keyBase + e) : e;
            const bool miss = slot < 0;
            if (miss && uploads) {
                slot = cache.resident + seenMisses % 2;
                check(cudaStreamWaitEvent(cudaStreamPerThread, uploads->ready[seenMisses % 2], 0));
            } else if (miss) {
                const int staged = cache.staging.Find(e);
                slot = cache.resident + std::max(0, staged);
                if (staged < 0) {
                    cache.admit(e, slot, gate, down, cudaStreamPerThread);
                    cache.staging.keys[0] = e;
                }
            } else if (policy) slot -= cache.slotBase;
            const int group = int(plan.grouped[e].size());
            const uint8_t *record = cache.data.p + size_t(slot) * cache.stride;
            const float gateScale = factored ? gate.hostOuter[e] : 1.f;
            const float downScale = factored ? down.hostOuter[e] : 1.f;
            unpack<<<(2 * inter * h + 255) / 256, 256, 0, cudaStreamPerThread>>>(
                record, gateWeight.p, 2 * inter * h, gateScale);
            unpack<<<(inter * h + 255) / 256, 256, 0, cudaStreamPerThread>>>(
                record + cache.gateBytes, downWeight.p, inter * h, downScale);
            for (int i = 0; i < group; i += tile) {
                const int n = std::min(tile, group - i);
                gatherExpertRows<<<dim3((h + 255) / 256, n), 256, 0, cudaStreamPerThread>>>(
                    input.p, scores.p, positions.p + offset + i, packed.p, scale.p, top, h);
                projectPrefillExpert(gateWeight.p, gateScale, packed.p, pair.p, normalized.p, rowScales.p, 2 * inter, h, n);
                activate(pair.p, scale.p, mid.p, n);
                float *dst = parts.p + size_t(offset + i) * h;
                projectPrefillExpert(downWeight.p, downScale, mid.p, dst, normalized.p, rowScales.p, h, inter, n);
            }
            if (miss) {
                auto a = plan.selectPrefill(*policy, keyBase, e);
                if (a.slot >= 0) {
                    cycle->uploadAdmission(a, cudaStreamPerThread);
                    policy->Admit(layer, a);
                }
                if (uploads) {
                    check(cudaEventRecord(uploads->consumed[seenMisses % 2], cudaStreamPerThread));
                    prefetch(seenMisses + 2);
                    ++seenMisses;
                }
            }
            offset += group;
        }
        reduceExpertRows<<<dim3((h + 255) / 256, rows), 256, 0, cudaStreamPerThread>>>(
            parts.p, reverse.p, result, top, h);
        check(cudaGetLastError());
    }

    void runChunk(const Config &c, const Matrix &x, float *result, const float *bias, bool prefill) const {
        const int rows = x.rows, top = c.topK, routes = rows * top, h = c.hidden, inter = c.intermediate;
        Buffer<int> ids(routes);
        Matrix scores(rows, top);
        select(c, routeLogits(x, routerWeight), bias, ids, scores);
        if (cache.resident == c.experts) {
            Matrix input = prepareInput(x), pair(routes, 2 * inter), mid(routes, inter);
            projectSlots(rows, top, input.p, ids.p, scores.p, result, pair, mid);
            return;
        }
        if (auto *scratch = DecodeGraphScratch::active) {
            Matrix input = prepareInput(x);
            graphStorage->run(*scratch, cache, cycle, layer, c, gate, down, input, ids, scores, result, smCount);
            return;
        }
        cache.publication.wait(cudaStreamPerThread, false);
        std::vector<int> hostIds(routes);
        check(cudaMemcpy(hostIds.data(), ids.p, routes * sizeof(int), cudaMemcpyDeviceToHost));
        auto &timing = cache.timing;
        auto *frequency = cycle ? &cycle->policy : nullptr;
        const int keyBase = layer * c.experts, slotBase = cache.slotBase;
        HybridMoeRoutes plan(hostIds, c.experts, rows, keyBase, prefill, frequency, timing,
                             cache.count - cache.resident);
        const auto &misses = plan.misses;
        const int staged = plan.staged, residentRows = plan.residentRows;
        std::vector<int> order, gpuSlots, inverse(routes);
        auto append = [&](int e, int slot) {
            for (int r : plan.grouped[e]) {
                inverse[r] = order.size();
                order.push_back(r);
                if (slot >= 0) gpuSlots.push_back(slot);
            }
        };
        for (int e : plan.hits) append(e, frequency->Slot(keyBase + e) - slotBase);
        using Clock = std::chrono::steady_clock;
        const auto uploadStart = Clock::now();
        for (int i = 0; i < staged; ++i) {
            cache.staging.keys[i] = -1;
            cache.upload(misses[i], cache.resident + i, gate, down);
            cache.staging.keys[i] = misses[i];
            append(misses[i], cache.resident + i);
        }
        if (staged) timing.copiedExpert.Observe(std::chrono::duration<double, std::micro>(Clock::now() - uploadStart).count() / staged);
        const int gpu = order.size(), cpu = routes - gpu;
        std::vector<CpuExpertGroup> cpuGroups;
        for (int i = staged; i < int(misses.size()); ++i) {
            int e = misses[i];
            cpuGroups.push_back({e, int(order.size()) - gpu, int(plan.grouped[e].size())});
            append(e, -1);
        }
        Buffer<int> positions(routes), reverse(routes), slots(gpu);
        auto copyIds = [](int *dst, const std::vector<int> &src) {
            if (!src.empty()) check(cudaMemcpyAsync(dst, src.data(), src.size() * sizeof(int), cudaMemcpyHostToDevice, cudaStreamPerThread));
        };
        copyIds(positions.p, order);
        copyIds(reverse.p, inverse);
        copyIds(slots.p, gpuSlots);
        Matrix input = prepareInput(x), packed(routes, h), parts(routes, h), routeScore(routes, 1);
        gatherExpertRows<<<dim3((h + 255) / 256, routes), 256, 0, cudaStreamPerThread>>>(
            input.p, scores.p, positions.p, packed.p, routeScore.p, top, h);
        std::vector<float> hostIn(size_t(cpu) * h);
        if (cpu) check(cudaMemcpy(hostIn.data(), packed.p + size_t(gpu) * h, hostIn.size() * sizeof(float), cudaMemcpyDeviceToHost));
        Matrix gateGpu(gpu, 2 * inter), midGpu(gpu, inter);
        auto submit = [&](int first, int n) {
            if (!n) return;
            projectSlots(n, 1, packed.p + size_t(first) * h, slots.p + first, routeScore.p + first,
                         parts.p + size_t(first) * h, gateGpu, midGpu);
        };
        if (gpu) {
            cache.record(cache.start);
            submit(0, residentRows);
            cache.record(cache.middle);
            submit(residentRows, gpu - residentRows);
            cache.record(cache.done);
        }
        if (cpu) {
            std::vector<float> hostPair(size_t(cpu) * 2 * inter), hostMid(size_t(cpu) * inter), hostOut(size_t(cpu) * h);
            auto started = Clock::now();
            HostProjectionInput input;
            input.prepare(gate, hostIn.data(), cpu);
            hostProjection(gate, cpuGroups, input, hostPair);
            double cpuUs = std::chrono::duration<double, std::micro>(Clock::now() - started).count();
            Matrix pair(cpu, 2 * inter), mid(cpu, inter);
            check(cudaMemcpy(pair.p, hostPair.data(), hostPair.size() * sizeof(float), cudaMemcpyHostToDevice));
            activate(pair.p, routeScore.p + gpu, mid.p, cpu);
            check(cudaMemcpy(hostMid.data(), mid.p, hostMid.size() * sizeof(float), cudaMemcpyDeviceToHost));
            started = Clock::now();
            input.prepare(down, hostMid.data(), cpu);
            hostProjection(down, cpuGroups, input, hostOut);
            cpuUs += std::chrono::duration<double, std::micro>(Clock::now() - started).count();
            HybridMoeRoutes::ObserveCpu(timing, rows, cpu, cpuUs);
            check(cudaMemcpy(parts.p + size_t(gpu) * h, hostOut.data(), hostOut.size() * sizeof(float), cudaMemcpyHostToDevice));
        }
        reduceExpertRows<<<dim3((h + 255) / 256, rows), 256, 0, cudaStreamPerThread>>>(parts.p, reverse.p, result, top, h);
        check(cudaGetLastError());
        if (gpu) {
            check(cudaEventSynchronize(cache.done));
            auto observe = [](auto &estimate, cudaEvent_t a, cudaEvent_t b, int n) {
                if (n) { float ms; check(cudaEventElapsedTime(&ms, a, b)); estimate.Observe(1000. * ms / n); }
            };
            observe(timing.residentExpert, cache.start, cache.middle, residentRows);
            observe(timing.stagedExpert, cache.middle, cache.done, gpu - residentRows);
        }
        ++timing.calls;
        if (frequency && prefill) {
            for (int i = 0; i < staged; ++i) {
                auto a = plan.selectPrefill(*frequency, keyBase, misses[i]);
                if (a.slot >= 0) {
                    cycle->uploadAdmission(a, cudaStreamPerThread);
                    frequency->Admit(layer, a);
                }
            }
        }
    }
public:
    HostExperts(const std::map<std::string, TensorRange> &files, const std::string &name, const Config &c,
                ExpertDevice where, ExpertLoadContext &topology, const Data &router, int slots, HybridCacheCycle *cycle,
                std::shared_ptr<HybridGraphStorage> storage)
        : RoutedExperts(files, name, c, where, topology, router), graphStorage(std::move(storage)),
          cache(cycle ? cycle->layout.at(cycle->layers.size()) : HybridExpertRecords::Slots{0, slots, 0}, gate, down),
          cycle(cycle) {
        if (cycle) {
            cycle->admissions.attach(cache.publication);
            layer = cycle->layers.size();
            cycle->layers.push_back({cache, gate, down});
        }
    }
    Matrix run(const Config &c, const Matrix &x, const float *bias, ExpertPhase phase, Rows<__nv_bfloat16> *, Rows<__nv_bfloat16> *, int) const override {
        Matrix out(x.rows, c.hidden);
        if (phase == ExpertPhase::Prefill && cache.count && gate.ggufType < 0 &&
            size_t(x.rows) * c.topK >= size_t(32) * c.experts) {
            // Keep ordered contributions so the final top-k sum preserves its arithmetic order.
            const int window = std::max(1, int(std::min<size_t>(65535,
                (256ULL << 20) / (sizeof(float) * size_t(c.topK) * c.hidden))));
            const auto project = gate.fp4 && FastllmCudaRuntimeArch() >= 75
                ? &HostExperts::runGroupedPrefill<half> : &HostExperts::runGroupedPrefill<float>;
            for (int i = 0; i < x.rows; i += window)
                (this->*project)(c, x.slice(i, std::min(window, x.rows - i)), out.p + size_t(i) * c.hidden, bias);
            return out;
        }
        // The gather and indexed GEMVs use a grid.y entry per route. Keep the
        // packed CPU/GPU scratch bounded independently of total prompt length.
        const size_t perRoute = sizeof(float) * size_t(5 * c.hidden + 6 * c.intermediate);
        const int chunk = std::max(1, int(std::min<size_t>(65535, (64ULL << 20) / perRoute) / c.topK));
        for (int i = 0; i < x.rows; i += chunk)
            runChunk(c, x.slice(i, std::min(chunk, x.rows - i)), out.p + size_t(i) * c.hidden, bias, phase == ExpertPhase::Prefill);
        return out;
    }
};

#ifdef __linux__
#include "hybrid-prefill-blas.cuh"
#endif
