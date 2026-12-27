// Times the kernels on the 0.5B model's shapes, and the whole forward pass on a
// real model. Prints one JSON object per line. bench/*_report.py drives it.
//
//   miniserve-bench kernels
//   miniserve-bench model --model DIR

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <exception>
#include <functional>
#include <memory>
#include <numbers>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "miniserve/core/aligned.hpp"
#include "miniserve/core/error.hpp"
#include "miniserve/loader/model_file.hpp"
#include "miniserve/model/cpu_backend.hpp"
#include "miniserve/model/sampler.hpp"
#include "miniserve/quant/quantized.hpp"
#include "miniserve/runtime/thread_pool.hpp"

namespace {

using miniserve::AlignedVector;
using miniserve::BlockId;
using miniserve::Error;
using miniserve::ErrorCode;
using miniserve::SequenceBatch;
using miniserve::TokenId;

struct Options {
    std::string mode;
    std::string model;
    std::string filter;
    std::string kernels;
    miniserve::KernelOptions tuning;
    std::size_t threads = 1;
    bool static_schedule = false;
    std::size_t block_tokens = 16;
    double min_seconds = 0.2;  // per sample
    int samples = 5;
};

double now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

// Calls `work` in samples of at least min_seconds and prints the median, the
// fastest and the slowest time of one call. `units` is what one call processes
// (floating-point operations or tokens), for a rate.
void measure(const Options& options, const std::string& name, double units, const std::string& unit,
             const std::function<void()>& work) {
    if (name.find(options.filter) == std::string::npos) {
        return;
    }
    work();  // warm the caches and fault in the pages
    std::size_t calls = 1;
    while (true) {
        const double start = now();
        for (std::size_t i = 0; i < calls; ++i) {
            work();
        }
        const double elapsed = now() - start;
        if (elapsed >= options.min_seconds) {
            break;
        }
        calls = elapsed <= 0 ? calls * 16
                             : static_cast<std::size_t>(static_cast<double>(calls) *
                                                        options.min_seconds / elapsed * 1.2) +
                                   1;
    }
    std::vector<double> times;
    for (int sample = 0; sample < options.samples; ++sample) {
        const double start = now();
        for (std::size_t i = 0; i < calls; ++i) {
            work();
        }
        times.push_back((now() - start) / static_cast<double>(calls));
    }
    std::sort(times.begin(), times.end());
    std::printf(
        "{\"name\": \"%s\", \"seconds\": %.9g, \"min\": %.9g, \"max\": %.9g, "
        "\"units\": %.9g, \"unit\": \"%s\"}\n",
        name.c_str(), times[times.size() / 2], times.front(), times.back(), units, unit.c_str());
    std::fflush(stdout);
}

AlignedVector<float> random_floats(std::size_t n, std::uint64_t seed, float scale) {
    miniserve::Rng rng(seed);
    AlignedVector<float> out(n);
    for (float& x : out) {
        x = static_cast<float>(rng.uniform() * 2 - 1) * scale;
    }
    return out;
}

void kernel_benchmarks(const Options& options) {
    const auto kernels = miniserve::make_kernels(options.kernels, options.tuning);
    constexpr std::size_t kHidden = 896;
    constexpr std::size_t kMlp = 4864;
    constexpr std::size_t kVocab = 151936;
    constexpr std::size_t kHead = 64;
    constexpr std::size_t kContext = 512;

    struct Shape {
        const char* name;
        std::size_t out;
        std::size_t in;
        std::vector<std::size_t> rows;
    };
    const std::vector<Shape> shapes = {
        {"linear_attention", kHidden, kHidden, {1, 32}},
        {"linear_mlp_up", kMlp, kHidden, {1, 32}},
        {"linear_mlp_down", kHidden, kMlp, {1, 32}},
        {"linear_lm_head", kVocab, kHidden, {1}},
    };
    const auto multiply = [&](const miniserve::Linear& linear, const std::string& name,
                              std::size_t rows) {
        const auto x = random_floats(rows * linear.in(), 2, 1.0F);
        AlignedVector<float> y(rows * linear.out());
        measure(options, name + "_rows" + std::to_string(rows),
                2.0 * static_cast<double>(rows * linear.out() * linear.in()), "flop",
                [&] { linear.forward(x.data(), rows, y.data()); });
    };
    // A weight matrix is only built if the filter asks for one of its cases.
    const auto wanted = [&](const std::string& name, std::size_t rows) {
        return (name + "_rows" + std::to_string(rows)).find(options.filter) != std::string::npos;
    };
    for (const Shape& shape : shapes) {
        const auto weights = std::make_shared<const AlignedVector<float>>(
            random_floats(shape.out * shape.in, 1, 0.1F));
        const std::string name = shape.name;
        if (std::any_of(shape.rows.begin(), shape.rows.end(),
                        [&](std::size_t rows) { return wanted(name, rows); })) {
            const auto linear = kernels->make_linear(weights, shape.out, shape.in);
            for (const std::size_t rows : shape.rows) {
                multiply(*linear, name, rows);
            }
        }
        for (const auto format : {miniserve::QuantFormat::kInt8, miniserve::QuantFormat::kInt4}) {
            const std::string quantized = name + "_" + std::string(miniserve::name_of(format));
            if (!std::any_of(shape.rows.begin(), shape.rows.end(),
                             [&](std::size_t rows) { return wanted(quantized, rows); })) {
                continue;
            }
            const auto linear = kernels->make_quantized_linear(
                std::make_shared<const miniserve::QuantizedMatrix>(miniserve::quantize(
                    *weights, shape.out, shape.in, format, miniserve::ScaleChoice::kMaxAbs)));
            for (const std::size_t rows : shape.rows) {
                multiply(*linear, quantized, rows);
            }
        }
    }

    const auto x = random_floats(kMlp, 3, 1.0F);
    const auto w = random_floats(kMlp, 4, 1.0F);
    AlignedVector<float> y(kMlp);
    measure(options, "rms_norm_896", 3.0 * kHidden, "flop",
            [&] { kernels->rms_norm(x.data(), w.data(), 1e-6F, y.data(), kHidden); });
    // Rope works in place, so each call rotates the previous result. They must be
    // true rotations: anything that shrinks the values turns them into denormals
    // within a few thousand calls, and the timing into that of the assists.
    AlignedVector<float> head = random_floats(kHead, 5, 1.0F);
    const auto angles = random_floats(kHead / 2, 6, std::numbers::pi_v<float>);
    AlignedVector<float> cos(kHead / 2);
    AlignedVector<float> sin(kHead / 2);
    for (std::size_t i = 0; i < kHead / 2; ++i) {
        cos[i] = std::cos(angles[i]);
        sin[i] = std::sin(angles[i]);
    }
    measure(options, "rope_64", 3.0 * kHead, "flop",
            [&] { kernels->rope(head.data(), cos.data(), sin.data(), kHead / 2); });
    measure(options, "silu_mul_4864", static_cast<double>(kMlp), "value",
            [&] { kernels->silu_mul(x.data(), w.data(), y.data(), kMlp); });
    const auto keys = random_floats(kContext * kHead, 8, 1.0F);
    AlignedVector<float> scores(kContext);
    measure(options, "softmax_512", static_cast<double>(kContext), "value", [&] {
        std::copy_n(x.data(), kContext, scores.data());
        kernels->softmax(scores.data(), kContext);
    });
    const auto query = random_floats(kHead, 9, 1.0F);
    measure(options, "attention_head_512", 4.0 * kContext * kHead, "flop", [&] {
        kernels->attention_scores(keys.data(), kContext, kHead, query.data(), 0.125F,
                                  scores.data());
        kernels->softmax(scores.data(), kContext);
        std::fill_n(y.data(), kHead, 0.0F);
        kernels->weighted_sum(keys.data(), kContext, kHead, scores.data(), y.data());
    });
}

// The pool the options ask for, wired into them.
std::unique_ptr<miniserve::ThreadPool> make_pool(Options& options) {
    auto pool = std::make_unique<miniserve::ThreadPool>(
        options.threads,
        options.static_schedule ? miniserve::Schedule::kStatic : miniserve::Schedule::kDynamic);
    options.tuning.pool = pool.get();
    return pool;
}

void model_benchmarks(const Options& options) {
    if (options.model.empty()) {
        throw Error(ErrorCode::invalid_argument, "model benchmarks need --model");
    }
    miniserve::CpuBackend backend(miniserve::ModelFile(options.model),
                                  miniserve::make_kernels(options.kernels, options.tuning));
    const std::size_t vocab = backend.config().vocab_size;
    constexpr std::size_t kPrompt = 64;
    constexpr std::size_t kBatch = 8;
    constexpr std::size_t kLength = 128;
    miniserve::Rng rng(9);
    std::vector<TokenId> prompt(kPrompt);
    for (TokenId& t : prompt) {
        t = static_cast<TokenId>(rng.next() % vocab);
    }
    const std::size_t per_sequence = (kLength + options.block_tokens - 1) / options.block_tokens;
    backend.reset_kv(kBatch * per_sequence, options.block_tokens);
    std::vector<std::vector<BlockId>> blocks(kBatch);
    for (std::size_t s = 0; s < kBatch; ++s) {
        for (std::size_t b = 0; b < per_sequence; ++b) {
            blocks[s].push_back(static_cast<BlockId>(s * per_sequence + b));
        }
    }
    std::vector<float> logits(kBatch * vocab);

    measure(options, "prefill_64", kPrompt, "token", [&] {
        const SequenceBatch batch{blocks[0], 0, prompt, 1};
        backend.forward({&batch, 1}, std::span(logits).first(vocab));
    });
    // One token at position 64: the cost of a decode step.
    measure(options, "decode_batch1", 1, "token", [&] {
        const SequenceBatch batch{blocks[0], kPrompt, std::span(prompt).first(1), 1};
        backend.forward({&batch, 1}, std::span(logits).first(vocab));
    });
    for (std::size_t s = 1; s < kBatch; ++s) {
        const SequenceBatch batch{blocks[s], 0, prompt, 0};
        backend.forward({&batch, 1}, {});
    }
    measure(options, "decode_batch8", kBatch, "token", [&] {
        std::vector<SequenceBatch> batch;
        batch.reserve(kBatch);
        for (std::size_t s = 0; s < kBatch; ++s) {
            batch.push_back({blocks[s], kPrompt, std::span(prompt).first(1), 1});
        }
        backend.forward(batch, logits);
    });
}

Options parse(std::span<char*> args) {
    Options options;
    if (args.empty()) {
        throw Error(ErrorCode::invalid_argument, "usage: miniserve-bench kernels|model [options]");
    }
    options.mode = args.front();
    for (std::size_t i = 1; i < args.size(); i += 2) {
        const std::string_view flag = args[i];
        if (i + 1 >= args.size()) {
            throw Error(ErrorCode::invalid_argument, "missing value for " + std::string(flag));
        }
        const std::string_view value = args[i + 1];
        const auto number = [&](auto& out) {
            const auto result = std::from_chars(value.data(), value.data() + value.size(), out);
            if (result.ec != std::errc() || result.ptr != value.data() + value.size()) {
                throw Error(ErrorCode::invalid_argument, "bad value for " + std::string(flag));
            }
        };
        if (flag == "--model") {
            options.model = value;
        } else if (flag == "--kernels") {
            options.kernels = value;
        } else if (flag == "--threads") {
            number(options.threads);
        } else if (flag == "--static") {
            std::size_t on = 0;
            number(on);
            options.static_schedule = on != 0;
        } else if (flag == "--block-tokens") {
            number(options.block_tokens);
        } else if (flag == "--kc") {
            number(options.tuning.depth_block);
        } else if (flag == "--pack-a") {
            std::size_t on = 0;
            number(on);
            options.tuning.pack_activations = on != 0;
        } else if (flag == "--filter") {
            options.filter = value;
        } else if (flag == "--samples") {
            number(options.samples);
        } else if (flag == "--min-time") {
            number(options.min_seconds);
        } else {
            throw Error(ErrorCode::invalid_argument, "unknown option " + std::string(flag));
        }
    }
    return options;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        Options options = parse(std::span(argv, static_cast<std::size_t>(argc)).subspan(1));
        const auto pool = make_pool(options);
        if (options.mode == "kernels") {
            kernel_benchmarks(options);
        } else if (options.mode == "model") {
            model_benchmarks(options);
        } else {
            throw Error(ErrorCode::invalid_argument, "unknown mode " + options.mode);
        }
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "error: %s\n", error.what());
        return 1;
    }
}
