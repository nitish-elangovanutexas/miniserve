// The OpenAI-compatible HTTP server.

#include <algorithm>
#include <charconv>
#include <csignal>
#include <cstdio>
#include <filesystem>
#include <iostream>
#include <string>
#include <string_view>
#include <thread>

#include "help.hpp"
#include "make_backend.hpp"
#include "miniserve/core/error.hpp"
#include "miniserve/loader/model_file.hpp"
#include "miniserve/server/engine.hpp"
#include "miniserve/server/server.hpp"
#include "miniserve/tokenizer/tokenizer.hpp"

namespace {

using miniserve::Error;
using miniserve::ErrorCode;

constexpr std::string_view kUsage =
    "usage: miniserve-server --model DIR [options]\n"
    "  --host ADDRESS         IPv4 address to listen on (default 127.0.0.1)\n"
    "  --port N               0 picks a free one (default 8000)\n"
    "  --model-name NAME      name requests must use (default: the directory's)\n"
    "  --backend NAME         cpu or cuda (default cpu)\n"
    "  --kernels NAME         CPU: scalar, avx2 or vnni (default: fastest available)\n"
    "  --threads N            (default: one per logical CPU)\n"
    "  --kv-blocks N          KV pool size in blocks (default 512)\n"
    "  --block-tokens N       tokens per block (default 16)\n"
    "  --max-running N        requests generating at once (default 32)\n"
    "  --step-tokens N        tokens per forward pass (default 128)\n"
    "  --prefill-chunk N      of which one prompt may take (default 64)\n"
    "  --max-waiting N        queue length before 429 (default 128)\n"
    "  --quantum-tokens N     prompt tokens a client is credited per turn (default 256)\n"
    "  --aging-seconds X      a request waiting this long gets every other turn (default 10)\n"
    "  --no-prefix-cache      do not share KV blocks between prompts\n"
    "  --draft-model DIR      decode speculatively with this smaller model\n"
    "  --draft-tokens N       tokens drafted per step (default 4)\n";

struct Options {
    std::string model;
    std::string draft_model;
    std::string backend = "cpu";
    std::string kernels;
    std::size_t threads = 0;
    miniserve::SchedulerOptions scheduler;
    miniserve::server::ServerOptions server;
    bool named = false;
};

template <typename T>
T parse_number(std::string_view flag, std::string_view text, T minimum) {
    T value{};
    const auto result = std::from_chars(text.data(), text.data() + text.size(), value);
    if (result.ec != std::errc() || result.ptr != text.data() + text.size() || value < minimum) {
        throw Error(ErrorCode::invalid_argument, "bad value for " + std::string(flag));
    }
    return value;
}

Options parse_options(int argc, char** argv) {
    Options options;
    for (int i = 1; i < argc; ++i) {
        const std::string_view flag = argv[i];
        if (flag == "--no-prefix-cache") {
            options.scheduler.prefix_caching = false;
            continue;
        }
        if (i + 1 >= argc) {
            throw Error(ErrorCode::invalid_argument, "missing value for " + std::string(flag));
        }
        const std::string_view value = argv[++i];
        const auto count = [&](std::size_t minimum) {
            return parse_number<std::size_t>(flag, value, minimum);
        };
        if (flag == "--model") {
            options.model = value;
        } else if (flag == "--draft-model") {
            options.draft_model = value;
        } else if (flag == "--draft-tokens") {
            options.scheduler.draft_tokens = count(1);
        } else if (flag == "--host") {
            options.server.host = value;
        } else if (flag == "--port") {
            options.server.port = parse_number<std::uint16_t>(flag, value, 0);
        } else if (flag == "--model-name") {
            options.server.model_name = value;
            options.named = true;
        } else if (flag == "--backend") {
            options.backend = value;
        } else if (flag == "--kernels") {
            options.kernels = value;
        } else if (flag == "--threads") {
            options.threads = count(1);
        } else if (flag == "--kv-blocks") {
            options.scheduler.num_blocks = count(1);
        } else if (flag == "--block-tokens") {
            options.scheduler.block_tokens = count(1);
        } else if (flag == "--max-running") {
            options.scheduler.max_running = count(1);
        } else if (flag == "--step-tokens") {
            options.scheduler.step_tokens = count(1);
        } else if (flag == "--prefill-chunk") {
            options.scheduler.prefill_chunk = count(1);
        } else if (flag == "--max-waiting") {
            options.scheduler.max_waiting = count(1);  // 0 would refuse everything
        } else if (flag == "--quantum-tokens") {
            options.scheduler.quantum_tokens = count(1);
        } else if (flag == "--aging-seconds") {
            options.scheduler.aging_seconds = parse_number<double>(flag, value, 0.0);
        } else {
            throw Error(ErrorCode::invalid_argument, "unknown option " + std::string(flag));
        }
    }
    if (options.model.empty()) {
        throw Error(ErrorCode::invalid_argument, "--model is required");
    }
    if (!options.named) {
        const std::filesystem::path path(options.model);
        options.server.model_name =
            (path.has_filename() ? path : path.parent_path()).filename().string();
    }
    return options;
}

miniserve::server::Server* running_server = nullptr;

extern "C" void stop_server(int /*signal*/) {
    if (running_server != nullptr) {
        running_server->stop();  // one write() to an eventfd: async-signal-safe
    }
}

void run(const Options& options) {
    const miniserve::Tokenizer tokenizer =
        miniserve::Tokenizer::from_file(options.model + "/tokenizer.json");
    miniserve::ThreadPool pool(
        options.threads != 0 ? options.threads : std::max(1U, std::thread::hardware_concurrency()));
    const auto target =
        miniserve::apps::make_backend(options.backend, options.model, options.kernels, &pool);
    miniserve::apps::LoadedBackend draft;
    if (!options.draft_model.empty()) {
        draft = miniserve::apps::make_backend(options.backend, options.draft_model, options.kernels,
                                              &pool);
    }
    miniserve::server::Engine engine(*target.backend, tokenizer, options.scheduler, {},
                                     draft.backend.get());
    miniserve::server::Server server(engine, options.server);

    running_server = &server;
    std::signal(SIGINT, stop_server);
    std::signal(SIGTERM, stop_server);
    std::fprintf(stderr, "listening on http://%s:%u (model %s, %s, %zu threads)\n",
                 options.server.host.c_str(), static_cast<unsigned>(server.port()),
                 options.server.model_name.c_str(), target.description.c_str(), pool.size());
    server.run();
    running_server = nullptr;
    std::fprintf(stderr, "stopped\n");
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
