#pragma once
#include "shared.h"
#include "fastllm.h"
namespace serving {
// Own tensors until LaunchResponseTokens transfers them to its ResponseContext.
struct MediaInput {
    std::map<std::string, std::vector<std::unique_ptr<fastllm::Data>>> tensors;
    std::map<std::string, std::vector<fastllm::Data *>> view() const;
    void transfer();
};
MediaInput prepareMedia(const Json &model, const Json &messages, std::vector<int> &tokens,
                        const ClientPtr &client, const std::string &trustedHost = {});
} // namespace serving
