#pragma once
#include "magi.h"
#include <cstdlib>
#include <fstream>

namespace fastllm::magi2 {
// Private workspace for uploads, decoded frames or a pending output.
struct Scratch {
    fs::path dir;
    explicit Scratch(const fs::path &parent = fs::temp_directory_path()) {
        string pattern = (parent / ".magi-XXXXXX").string();
        require(mkdtemp(pattern.data()) != nullptr, "cannot create temporary directory");
        dir = pattern;
    }
    Scratch(const Scratch &) = delete;
    Scratch &operator=(const Scratch &) = delete;
    ~Scratch() {
        std::error_code ec;
        fs::remove_all(dir, ec);
    }
    template <class T> fs::path save(const string &name, const T &buf) const {
        auto path = dir / name;
        std::ofstream f(path, std::ios::binary);
        f.write(reinterpret_cast<const char *>(buf.data()), buf.size() * sizeof(typename T::value_type));
        f.close();
        require(bool(f), "cannot write " + name);
        return path;
    }
};
} // namespace fastllm::magi2
