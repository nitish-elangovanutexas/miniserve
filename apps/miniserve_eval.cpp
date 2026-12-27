// Compares a quantized model with its original on a text: perplexity of both,
// KL divergence, top-1 agreement, and how long greedy continuations stay the
// same. Prints one JSON object.

#include <algorithm>
#include <charconv>
#include <cstdio>
#include <fstream>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "miniserve/core/error.hpp"
#include "miniserve/loader/model_file.hpp"
#include "miniserve/model/cpu_backend.hpp"
#include "miniserve/model/generate.hpp"
#include "miniserve/quant/quality.hpp"
#include "miniserve/tokenizer/tokenizer.hpp"

namespace {

using miniserve::Error;
using miniserve::ErrorCode;
using miniserve::TokenId;

constexpr const char* kUsage =
    "usage: miniserve-eval --reference DIR --model DIR --text FILE [options]\n"
    "  --max-tokens N      text tokens to score (default 8192)\n"
    "  --window N          tokens of context, restarted each window (default 512)\n"
    "  --prompts N         greedy continuations to compare (default 16)\n"
    "  --prompt-tokens N   their prompt length (default 64)\n"
    "  --generate N        their length (default 64)\n"
    "  --dequantize 0|1    run the model's weights as FP32 (default 0)\n"
    "  --threads N         (default: one per logical CPU)\n";

struct Options {
    std::string reference;
    std::string model;
    std::string text;
    std::size_t max_tokens = 8192;
    std::size_t window = 512;
    std::size_t prompts = 16;
    std::size_t prompt_tokens = 64;
    std::size_t generate = 64;
    std::size_t dequantize = 0;
    std::size_t threads = std::max(1U, std::thread::hardware_concurrency());
};

Options parse(std::span<char*> args) {
    Options options;
    for (std::size_t i = 0; i < args.size(); i += 2) {
        const std::string_view flag = args[i];
        if (i + 1 >= args.size()) {
            throw Error(ErrorCode::invalid_argument, "missing value for " + std::string(flag));
        }
        const std::string_view value = args[i + 1];
        const auto number = [&](std::size_t& out) {
            const auto result = std::from_chars(value.data(), value.data() + value.size(), out);
            if (result.ec != std::errc() || result.ptr != value.data() + value.size()) {
                throw Error(ErrorCode::invalid_argument, "bad value for " + std::string(flag));
            }
        };
        if (flag == "--reference") {
            options.reference = value;
        } else if (flag == "--model") {
            options.model = value;
        } else if (flag == "--text") {
            options.text = value;
        } else if (flag == "--max-tokens") {
            number(options.max_tokens);
        } else if (flag == "--window") {
            number(options.window);
        } else if (flag == "--prompts") {
            number(options.prompts);
        } else if (flag == "--prompt-tokens") {
            number(options.prompt_tokens);
        } else if (flag == "--generate") {
            number(options.generate);
        } else if (flag == "--dequantize") {
            number(options.dequantize);
        } else if (flag == "--threads") {
            number(options.threads);
        } else {
            throw Error(ErrorCode::invalid_argument, "unknown option " + std::string(flag));
        }
    }
    return options;
}

std::string read_prefix(const std::string& path, std::size_t max_bytes) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw Error(ErrorCode::io, "cannot open " + path);
    }
    std::string text(max_bytes, '\0');
    in.read(text.data(), static_cast<std::streamsize>(max_bytes));
    text.resize(static_cast<std::size_t>(in.gcount()));
    // Do not cut a character in two.
    if (text.size() == max_bytes) {
        while (!text.empty() && (static_cast<unsigned char>(text.back()) & 0xC0U) == 0x80U) {
            text.pop_back();
        }
        if (!text.empty()) {
            text.pop_back();
        }
    }
    return text;
}

// Scores every position of one window that has a following token.
void score_window(miniserve::Backend& reference, miniserve::Backend& model,
                  std::span<const TokenId> window, miniserve::QualityMeter& meter) {
    constexpr std::size_t kChunk = 32;  // bounds the logits held at once
    const std::size_t vocab = reference.config().vocab_size;
    const std::size_t positions = window.size() - 1;
    const std::vector<miniserve::BlockId> blocks = {0};
    reference.reset_kv(1, positions);
    model.reset_kv(1, positions);
    std::vector<float> want(kChunk * vocab);
    std::vector<float> got(kChunk * vocab);
    for (std::size_t start = 0; start < positions; start += kChunk) {
        const std::size_t n = std::min(kChunk, positions - start);
        const miniserve::SequenceBatch batch{blocks, start, window.subspan(start, n), n};
        reference.forward({&batch, 1}, std::span(want).first(n * vocab));
        model.forward({&batch, 1}, std::span(got).first(n * vocab));
        for (std::size_t i = 0; i < n; ++i) {
            meter.add(std::span(want).subspan(i * vocab, vocab),
                      std::span(got).subspan(i * vocab, vocab), window[start + i + 1]);
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const Options options = parse(std::span(argv, static_cast<std::size_t>(argc)).subspan(1));
        if (options.reference.empty() || options.model.empty() || options.text.empty() ||
            options.window < 2 || options.max_tokens < 2) {
            std::fputs(kUsage, stderr);
            return 2;
        }
        const auto tokenizer =
            miniserve::Tokenizer::from_file(options.reference + "/tokenizer.json");
        // 8 bytes per token is more than any natural text needs.
        std::vector<TokenId> tokens =
            tokenizer.encode(read_prefix(options.text, options.max_tokens * 8));
        tokens.resize(std::min(tokens.size(), options.max_tokens));

        miniserve::ThreadPool pool(options.threads);
        miniserve::CpuBackend reference(miniserve::ModelFile(options.reference),
                                        miniserve::make_kernels({}, {.pool = &pool}));
        miniserve::CpuBackend model(miniserve::ModelFile(options.model),
                                    miniserve::make_kernels({}, {.pool = &pool}),
                                    {.dequantize_weights = options.dequantize != 0});

        miniserve::QualityMeter meter;
        for (std::size_t start = 0; start + 1 < tokens.size(); start += options.window) {
            const std::size_t n = std::min(options.window, tokens.size() - start);
            if (n >= 2) {
                score_window(reference, model, std::span(tokens).subspan(start, n), meter);
                std::fprintf(stderr, "scored %zu tokens\n", meter.tokens());
            }
        }

        // Prompts spread evenly over the scored text.
        std::size_t compared = 0;
        std::size_t identical = 0;
        std::size_t common = 0;
        miniserve::GenerateOptions greedy;
        greedy.sampling.temperature = 0.0F;
        greedy.max_new_tokens = options.generate;
        for (std::size_t i = 0; i < options.prompts; ++i) {
            const std::size_t start =
                i * (tokens.size() / std::max<std::size_t>(1, options.prompts));
            if (start + options.prompt_tokens > tokens.size()) {
                break;
            }
            const auto prompt = std::span(tokens).subspan(start, options.prompt_tokens);
            const auto want = miniserve::generate(reference, prompt, greedy);
            const auto got = miniserve::generate(model, prompt, greedy);
            const auto differ = std::mismatch(want.begin(), want.end(), got.begin(), got.end());
            const auto same = static_cast<std::size_t>(differ.first - want.begin());
            // A continuation that never differs counts as the full length.
            identical += want == got ? 1U : 0U;
            common += want == got ? options.generate : same;
            ++compared;
            std::fprintf(stderr, "continuation %zu of %zu\n", i + 1, options.prompts);
        }

        std::printf(
            "{\"tokens\": %zu, \"reference_perplexity\": %.6f, \"perplexity\": %.6f, "
            "\"mean_kl\": %.8f, \"top1_agreement\": %.6f, \"continuations\": %zu, "
            "\"identical_continuations\": %zu, \"mean_tokens_before_divergence\": %.2f}\n",
            meter.tokens(), meter.reference_perplexity(), meter.perplexity(), meter.mean_kl(),
            meter.top1_agreement(), compared, identical,
            compared == 0 ? 0.0 : static_cast<double>(common) / static_cast<double>(compared));
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "error: %s\n", error.what());
        return 1;
    }
}
