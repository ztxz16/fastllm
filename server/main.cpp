#include "service.h"
#include <curl/curl.h>
#include <iostream>
int main(int argc, char **argv) {
    using namespace serving;
    if (argc == 1 || (argc <= 3 && std::string(argv[argc - 1]) == "--help")) {
        std::cout
            << "fastllm-server [server|serve] MODEL [--model_name NAME] [--host HOST] [--port PORT]\n"
               "  --tp N|cuda:IDS --ep N --attn-dp-size N --device DEVICE --moe_device DEVICE\n"
               "  --dtype TYPE --atype TYPE --moe_atype TYPE --kv_cache_dtype TYPE\n"
               "  --draft PATH [--draft_tokens N | --dspark auto] --dspark-tp-size N --dspark-dp-size N\n"
               "    auto (Naive PD decode): start at 3, switch to 7 after 8 rounds at batch <= 128, back to 3 at >= 160\n"
               "  --threads N --max_batch N --tokens N --max_context_length N --chunked_prefill_size N\n"
               "  --tokenizer_cache_mib MiB (generation, 0 disables)\n"
               "  --api_key KEY --enable_thinking BOOL --api_threads N --queue_limit N\n"
               "  --deployment FILE --node gateway|NODE_NAME (existing PD deployment JSON)\n"
               "  --request_timeout_seconds N --ngram_device DEVICE --fast_prefill\n"
               "  --role standalone|decode|prefill --pd JSON | --pd_config FILE\n"
               "  --role gateway --replicas FILE [--host HOST] [--port PORT]\n";
        return argc == 1 ? 2 : 0;
    }
    try {
        auto opt = parseOptions(argc, argv);
        if (curl_global_init(CURL_GLOBAL_DEFAULT) != CURLE_OK)
            throw std::runtime_error("Cannot initialize libcurl");
        if (opt.role == "gateway")
            listen(opt, gateway(opt));
        else {
            Service service(opt);
            listen(opt, [&](auto method, auto path, auto data, auto client) {
                service.handle(std::move(method), std::move(path), std::move(data), std::move(client));
            });
        }
        curl_global_cleanup();
    } catch (const std::exception &e) {
        std::cerr << e.what() << "\n";
        return 1;
    } catch (const char *e) {
        std::cerr << (e ? e : "Runtime error") << "\n";
        return 1;
    }
    return 0;
}
