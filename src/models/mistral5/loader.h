#pragma once
#include <memory>
#include <string>
#include <cstddef>

namespace fastllm::mistral5 {
struct Expert;
// At plan time only tensor metadata and final locations are retained.
class Reader {
    struct State;
    std::unique_ptr<State> state;
public:
    explicit Reader(const std::string &dir);
    ~Reader();
    Reader(const Reader &) = delete;
    void tensor(const std::string &name, void *dst, const char *type, int rows, int cols,
                int device, int part = -1);
    void expert(const std::string &base, Expert *row, int device);
    void flush(int threads);
    void finish(int threads);
};
}
