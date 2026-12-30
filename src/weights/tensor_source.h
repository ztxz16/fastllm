#pragma once
#include "fastllm.h"
#include "utils.h"
#include <cstdio>
#include <memory>

namespace fastllm {
    struct TensorFileRange {
        std::string file;
        uint64_t offset = 0, bytes = 0;
        void Read(uint8_t *destination) const { Read(destination, 0, bytes); }
        void Read(uint8_t *destination, uint64_t start, size_t count) const {
            AssertInFastLLM(start <= bytes && count <= bytes - start, "Invalid tensor range in " + file);
            FILE *stream = fopen(file.c_str(), "rb");
            AssertInFastLLM(stream != nullptr, "cannot open " + file);
#if defined(_WIN32) || defined(_WIN64)
            _fseeki64(stream, offset + start, SEEK_SET);
#else
            fseeko(stream, (off_t)(offset + start), SEEK_SET);
#endif
            size_t got = fread(destination, 1, count, stream);
            fclose(stream);
            AssertInFastLLM(got == count, "truncated tensor in " + file);
        }
    };

// Logical weights assembled from several checkpoint tensors. Ordinary tensors
// retain the direct file path; compound sources own format validation/readback.
struct TensorSource {
    virtual ~TensorSource() = default;
    // DATA_AUTO_NONE leaves destination precision to the ordinary loader.
    virtual DataType StoredType() const = 0;
    virtual uint8_t *Read(DataType destination) const = 0;
    virtual void Configure(Data &weight) const = 0;
};
}
