#include "arguments.h"
#include <iostream>

int main(int argc, char **argv) try {
    using namespace fastllm::magi2;
    Options o;
    auto option = [&](const string &k, const string &v) {
        using cli::number;
        if (k == "--prompt")
            o.prompt = v;
        else if (k == "--image")
            o.image = v;
        else if (k == "--output")
            o.output = v;
        else if (k == "--width")
            o.width = number<int>(v);
        else if (k == "--height")
            o.height = number<int>(v);
        else if (k == "--seconds")
            o.seconds = number<double>(v);
        else if (k == "--fps")
            o.fps = number<double>(v);
        else if (k == "--steps")
            o.steps = number<int>(v);
        else if (k == "--seed")
            o.seed = number<uint64_t>(v);
        else
            throw std::runtime_error("unknown option " + k);
    };
    if (!cli::parse(argc, argv, o, option)) {
        std::cout << "magi2_generate --model DIR --prompt TEXT [--image FILE] [--output clip.mp4] "
                     "[--width 896 --height 512 --seconds 5 --fps 12.5 --steps 16 --seed 42 "
                  << cli::engineHelp << "]\n";
        return 0;
    }
    generate(o);
    std::cout << o.output << "\n";
    return 0;
} catch (const std::exception &e) {
    std::cerr << "magi2: " << e.what() << "\n";
    return 1;
}
