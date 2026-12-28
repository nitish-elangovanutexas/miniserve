// Writes an int8 or int4 copy of a model directory.

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cstdio>
#include <span>
#include <string>
#include <string_view>
#include <thread>

#include "help.hpp"
#include "miniserve/core/error.hpp"
#include "miniserve/core/raw_clock.hpp"
#include "miniserve/quant/quantize_model.hpp"

namespace {

constexpr const char* kUsage =
    "usage: miniserve-quantize --model DIR --out DIR --format int8|int4 [options]\n"
    "  --scale search|max-abs   how block scales are chosen (default: search)\n"
    "  --threads N              (default: one per logical CPU)\n";

}  // namespace

int main(int argc, char** argv) {
    if (miniserve::apps::wants_help(argc, argv)) {
        std::fputs(kUsage, stdout);
        return 0;
    }
    using miniserve::Error;
    using miniserve::ErrorCode;
    try {
        std::string model;
        std::string out;
        std::string format;
        std::string scale = "search";
        std::size_t threads = std::max(1U, std::thread::hardware_concurrency());
        const std::span<char*> args(argv + 1, static_cast<std::size_t>(argc - 1));
        for (std::size_t i = 0; i < args.size(); i += 2) {
            const std::string_view flag = args[i];
            if (i + 1 >= args.size()) {
                throw Error(ErrorCode::invalid_argument, "missing value for " + std::string(flag));
            }
            const std::string_view value = args[i + 1];
            if (flag == "--model") {
                model = value;
            } else if (flag == "--out") {
                out = value;
            } else if (flag == "--format") {
                format = value;
            } else if (flag == "--scale") {
                scale = value;
            } else if (flag == "--threads") {
                const auto result =
                    std::from_chars(value.data(), value.data() + value.size(), threads);
                if (result.ec != std::errc() || result.ptr != value.data() + value.size()) {
                    throw Error(ErrorCode::invalid_argument, "bad value for --threads");
                }
            } else {
                throw Error(ErrorCode::invalid_argument, "unknown option " + std::string(flag));
            }
        }
        if (model.empty() || out.empty() || (format != "int8" && format != "int4") ||
            (scale != "search" && scale != "max-abs")) {
            std::fputs(kUsage, stderr);
            return 2;
        }
        miniserve::ThreadPool pool(threads);
        const auto start = miniserve::RawClock::now();
        const auto summary = miniserve::quantize_model(
            model, out,
            format == "int8" ? miniserve::QuantFormat::kInt8 : miniserve::QuantFormat::kInt4,
            scale == "search" ? miniserve::ScaleChoice::kSearch : miniserve::ScaleChoice::kMaxAbs,
            &pool);
        const double seconds =
            std::chrono::duration<double>(miniserve::RawClock::now() - start).count();
        std::printf("%zu matrices: %zu bytes to %zu in %.1f s\n", summary.matrices,
                    summary.float_bytes, summary.quantized_bytes, seconds);
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "error: %s\n", error.what());
        return 1;
    }
}
