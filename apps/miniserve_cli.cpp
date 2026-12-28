// Command-line text generation.

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cstdio>
#include <iostream>
#include <string>
#include <string_view>
#include <thread>

#include "help.hpp"
#include "make_backend.hpp"
#include "miniserve/core/error.hpp"
#include "miniserve/core/raw_clock.hpp"
#include "miniserve/model/generate.hpp"
#include "miniserve/tokenizer/tokenizer.hpp"

namespace {

using miniserve::Error;
using miniserve::ErrorCode;

constexpr std::string_view kUsage =
    "usage: miniserve-cli --model DIR --prompt TEXT [options]\n"
    "  --max-tokens N           tokens to generate (default 128)\n"
    "  --raw                    do not apply the chat template\n"
    "  --temperature X          0 is greedy (default 0)\n"
    "  --top-k N                (default 0, off)\n"
    "  --top-p X                (default 1, off)\n"
    "  --repetition-penalty X   (default 1, off)\n"
    "  --seed N                 (default 0)\n"
    "  --backend NAME           cpu or cuda (default cpu)\n"
    "  --kernels NAME           CPU: scalar, avx2 or vnni (default: fastest available)\n"
    "  --threads N              (default: one per logical CPU)\n";

struct Options {
    std::string model;
    std::string prompt;
    bool raw = false;
    std::string backend = "cpu";
    std::string kernels;
    std::size_t threads = 0;
    miniserve::GenerateOptions generate;
};

template <typename T>
T parse_number(std::string_view flag, std::string_view text) {
    T value{};
    const auto result = std::from_chars(text.data(), text.data() + text.size(), value);
    if (result.ec != std::errc() || result.ptr != text.data() + text.size()) {
        throw Error(ErrorCode::invalid_argument, "bad value for " + std::string(flag));
    }
    return value;
}

Options parse_options(int argc, char** argv) {
    Options options;
    options.generate.sampling.temperature = 0;
    for (int i = 1; i < argc; ++i) {
        const std::string_view flag = argv[i];
        if (flag == "--raw") {
            options.raw = true;
            continue;
        }
        if (i + 1 >= argc) {
            throw Error(ErrorCode::invalid_argument, "missing value for " + std::string(flag));
        }
        const std::string_view value = argv[++i];
        auto& sampling = options.generate.sampling;
        if (flag == "--model") {
            options.model = value;
        } else if (flag == "--threads") {
            options.threads = parse_number<std::size_t>(flag, value);
        } else if (flag == "--backend") {
            options.backend = value;
        } else if (flag == "--kernels") {
            options.kernels = value;
        } else if (flag == "--prompt") {
            options.prompt = value;
        } else if (flag == "--max-tokens") {
            options.generate.max_new_tokens = parse_number<std::size_t>(flag, value);
        } else if (flag == "--temperature") {
            sampling.temperature = parse_number<float>(flag, value);
        } else if (flag == "--top-k") {
            sampling.top_k = parse_number<std::uint32_t>(flag, value);
        } else if (flag == "--top-p") {
            sampling.top_p = parse_number<float>(flag, value);
        } else if (flag == "--repetition-penalty") {
            sampling.repetition_penalty = parse_number<float>(flag, value);
        } else if (flag == "--seed") {
            sampling.seed = parse_number<std::uint64_t>(flag, value);
        } else {
            throw Error(ErrorCode::invalid_argument, "unknown option " + std::string(flag));
        }
    }
    if (options.model.empty() || options.prompt.empty()) {
        throw Error(ErrorCode::invalid_argument, "--model and --prompt are required");
    }
    return options;
}

double seconds_since(miniserve::RawClock::time_point start) {
    return std::chrono::duration<double>(miniserve::RawClock::now() - start).count();
}

void run(const Options& options) {
    const auto load_start = miniserve::RawClock::now();
    const miniserve::Tokenizer tokenizer =
        miniserve::Tokenizer::from_file(options.model + "/tokenizer.json");
    miniserve::ThreadPool pool(
        options.threads != 0 ? options.threads : std::max(1U, std::thread::hardware_concurrency()));
    const auto loaded =
        miniserve::apps::make_backend(options.backend, options.model, options.kernels, &pool);
    miniserve::Backend& backend = *loaded.backend;
    std::fprintf(stderr, "loaded in %.1f s (%s, %zu threads)\n", seconds_since(load_start),
                 loaded.description.c_str(), pool.size());

    const miniserve::ChatMessage message{"user", options.prompt};
    const auto prompt = options.raw ? tokenizer.encode(options.prompt)
                                    : miniserve::encode_chat(tokenizer, {&message, 1});

    miniserve::StreamDecoder decoder(tokenizer);
    const auto start = miniserve::RawClock::now();
    double first_token = 0;
    std::size_t count = 0;
    miniserve::generate(backend, prompt, options.generate, [&](miniserve::TokenId token) {
        if (count++ == 0) {
            first_token = seconds_since(start);
        }
        std::cout << decoder.push(token) << std::flush;
    });
    std::cout << decoder.flush() << '\n' << std::flush;

    const double total = seconds_since(start);
    std::fprintf(stderr, "prompt %zu tokens, first token after %.2f s\n", prompt.size(),
                 first_token);
    if (count > 1) {
        std::fprintf(stderr, "generated %zu tokens, %.2f tokens/s\n", count,
                     static_cast<double>(count - 1) / (total - first_token));
    }
}

}  // namespace

int main(int argc, char** argv) {
    if (miniserve::apps::wants_help(argc, argv)) {
        std::cout << kUsage;
        return 0;
    }
    try {
        run(parse_options(argc, argv));
        return 0;
    } catch (const Error& error) {
        std::cerr << "error: " << error.what() << '\n';
        if (error.code() == ErrorCode::invalid_argument) {
            std::cerr << kUsage;
        }
    } catch (const std::exception& error) {
        std::cerr << "error: " << error.what() << '\n';
    }
    return 1;
}
