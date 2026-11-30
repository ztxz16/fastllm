// Versioned host tensors attached to a media prefill RPC. KV output still uses
// the ordinary model state codec and its private receive/commit lifecycle.
using PDTensorList = std::map<std::string, std::vector<std::unique_ptr<Data>>>;
static constexpr size_t MaxPDMediaBytes = size_t(128) << 20;

static void PackPDMedia(const ResponseContext &ctx, fastkv::Writer &metadata, fastkv::Message &request) {
    size_t count = 0, bytes = 0;
    for (const auto &group : ctx.multimodalInput)
        count += group.second.size();
    Check(count > 0 && count <= 64, "invalid number of media tensors");
    metadata.U32(uint32_t(count));
    for (const auto &group : ctx.multimodalInput)
        for (const auto *tensor : group.second) {
            Check(tensor && tensor->cpuData && tensor->dataDevice == CPU,
                  "PD media inputs must be host tensors");
            const size_t n = tensor->GetBytes();
            Check(n > 0 && n <= MaxPDMediaBytes - bytes, "PD media payload too large");
            bytes += n;
            metadata.String(group.first);
            metadata.U32(tensor->dataType);
            metadata.Ints(tensor->dims);
            auto buffer = fastkv::Buffer::Allocate(n);
            buffer.Write(tensor->cpuData, 0, n);
            request.buffers.push_back(std::move(buffer));
        }
}

static PDTensorList ReadPDMedia(fastkv::Reader &reader, const fastkv::Message &request) {
    const auto count = reader.U32();
    Check(count > 0 && count <= 64 && count == request.buffers.size(), "invalid PD media tensor count");
    PDTensorList tensors;
    size_t bytes = 0;
    for (const auto &buffer : request.buffers) {
        auto name = reader.String(64);
        auto type = DataType(reader.U32());
        auto dims = reader.Ints(4);
        Check(!name.empty() && !dims.empty() && (type == FLOAT32 || type == INT32),
              "invalid PD media descriptor");
        size_t n = sizeof(float);
        for (auto dim : dims) {
            Check(dim > 0 && size_t(dim) <= MaxPDMediaBytes / n, "invalid PD media shape");
            n *= dim;
        }
        Check(n == buffer.Size() && n <= MaxPDMediaBytes - bytes, "invalid PD media tensor size");
        auto tensor = std::make_unique<Data>(type, dims);
        tensor->Allocate();
        buffer.Read(tensor->cpuData, 0, n);
        bytes += n;
        tensors[name].push_back(std::move(tensor));
    }
    return tensors;
}
