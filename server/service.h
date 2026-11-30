#pragma once
#include "shared.h"
namespace serving {
class Service {
    struct Impl;
    std::unique_ptr<Impl> impl;

  public:
    explicit Service(const Options &);
    ~Service();
    void handle(std::string method, std::string path, std::string body, ClientPtr);
};
Handler gateway(const Options &);
} // namespace serving
