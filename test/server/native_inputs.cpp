// Read JSON chat-template variables from stdin; emit the exact model inputs for golden checks.
#include "input.h"
#include "media.h"
#include <cstring>
#include <iostream>
int main(int argc, char **argv) {
    if (argc != 2)
        return 2;
    try {
        serving::ModelInput model(argv[1], size_t(serving::Options{}.tokenizerCacheMiB) << 20);
        serving::ModelInput uncached(argv[1], 0);
        auto config = serving::readJson(std::string(argv[1]) + "/config.json");
        std::string line;
        while (std::getline(std::cin, line)) {
            auto vars = serving::Json::parse(line);
            auto prompt = vars.is_string() ? vars.get<std::string>() : model.render(vars);
            auto tokens = uncached.encode(prompt);
            if (model.encode(prompt) != tokens || model.encode(prompt, "input-parity") != tokens)
                throw std::runtime_error("Session prefix changed model inputs");
            std::string raw;
            for (int id : tokens)
                raw += model.decode(id);
            serving::Json out = {{"prompt", prompt}, {"raw", raw}};
            if (vars.is_object()) {
                auto media = serving::prepareMedia(config, vars.at("messages"), tokens,
                                                   std::make_shared<serving::Client>());
                for (auto &kv : media.tensors)
                    if (kv.first != "pixel_values") {
                        auto &t = *kv.second.at(0);
                        std::vector<int> values(t.Count(0));
                        std::memcpy(values.data(), t.cpuData, values.size() * sizeof(int));
                        out[kv.first] = values;
                    }
            }
            out["ids"] = tokens;
            std::cout << out.dump(-1, ' ', false, serving::Json::error_handler_t::replace) << std::endl;
        }
    } catch (const std::exception &e) {
        std::cerr << e.what() << "\n";
        return 1;
    }
}
