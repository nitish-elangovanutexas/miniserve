// Compares a quantized model with its original on a text: perplexity of both,
// KL divergence, top-1 agreement, and how long greedy continuations stay the
// same. Prints one JSON object.
//
// Only one of the two models is loaded at a time, so that a pair of FP32 models
// does not have to fit in memory together: the original's logits wait in a
// temporary file.

#include <algorithm>
#include <charconv>
#include <cstdio>
#include <fstream>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "help.hpp"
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

constexpr std::size_t kChunk = 32;  // positions per forward call

// The original's logits, written once and read back in the same order.
class LogitFile {
public:
    LogitFile() : file_(std::tmpfile(), &std::fclose) {
        if (!file_) {
            throw Error(ErrorCode::io, "cannot create a temporary file");
        }
    }
    void write(std::span<const float> values) {
        if (std::fwrite(values.data(), sizeof(float), values.size(), file_.get()) !=
            values.size()) {
            throw Error(ErrorCode::io, "cannot write the temporary file");
        }
    }
    void rewind() {
        if (std::fseek(file_.get(), 0, SEEK_SET) != 0) {
            throw Error(ErrorCode::io, "cannot rewind the temporary file");
        }
    }
    void read(std::span<float> values) {
        if (std::fread(values.data(), sizeof(float), values.size(), file_.get()) != values.size()) {
            throw Error(ErrorCode::io, "cannot read the temporary file");
        }
    }

private:
    std::unique_ptr<std::FILE, int (*)(std::FILE*)> file_;
};

// Runs one window and hands each chunk's logits to `use(start, logits)`. Every
// position that has a following token is scored.
template <typename Use>
void run_window(miniserve::Backend& backend, std::span<const TokenId> window, const Use& use) {
    const std::size_t vocab = backend.config().vocab_size;
    const std::size_t positions = window.size() - 1;
    const std::vector<miniserve::BlockId> blocks = {0};
    backend.reset_kv(1, positions);
    std::vector<float> logits(kChunk * vocab);
    for (std::size_t start = 0; start < positions; start += kChunk) {
        const std::size_t n = std::min(kChunk, positions - start);
        const miniserve::SequenceBatch batch{blocks, start, window.subspan(start, n), n};
        backend.forward({&batch, 1}, std::span(logits).first(n * vocab));
        use(start, std::span(logits).first(n * vocab));
    }
}

// The windows of the scored text that have at least one position to score.
std::vector<std::span<const TokenId>> windows_of(std::span<const TokenId> tokens,
                                                 std::size_t size) {
    std::vector<std::span<const TokenId>> windows;
    for (std::size_t start = 0; start + 1 < tokens.size(); start += size) {
        const std::size_t n = std::min(size, tokens.size() - start);
        if (n >= 2) {
            windows.push_back(tokens.subspan(start, n));
        }
    }
    return windows;
}

// Prompts spread evenly over the scored text.
std::vector<std::span<const TokenId>> prompts_of(std::span<const TokenId> tokens,
                                                 const Options& options) {
    std::vector<std::span<const TokenId>> prompts;
    for (std::size_t i = 0; i < options.prompts; ++i) {
        const std::size_t start = i * (tokens.size() / std::max<std::size_t>(1, options.prompts));
        if (start + options.prompt_tokens > tokens.size()) {
            break;
        }
        prompts.push_back(tokens.subspan(start, options.prompt_tokens));
    }
    return prompts;
}

}  // namespace

int main(int argc, char** argv) {
    if (miniserve::apps::wants_help(argc, argv)) {
        std::fputs(kUsage, stdout);
        return 0;
    }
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
        const auto windows = windows_of(tokens, options.window);
        const auto prompts = prompts_of(tokens, options);
        miniserve::GenerateOptions greedy;
        greedy.sampling.temperature = 0.0F;
        greedy.max_new_tokens = options.generate;

        LogitFile logits;
        std::vector<std::vector<TokenId>> wanted;
        {
            miniserve::CpuBackend reference(miniserve::ModelFile(options.reference),
                                            miniserve::make_kernels({}, {.pool = &pool}));
            for (std::size_t i = 0; i < windows.size(); ++i) {
                run_window(reference, windows[i],
                           [&](std::size_t, std::span<const float> chunk) { logits.write(chunk); });
                std::fprintf(stderr, "reference window %zu of %zu\n", i + 1, windows.size());
            }
            for (const auto prompt : prompts) {
                wanted.push_back(miniserve::generate(reference, prompt, greedy));
            }
        }

        miniserve::CpuBackend model(miniserve::ModelFile(options.model),
                                    miniserve::make_kernels({}, {.pool = &pool}),
                                    {.dequantize_weights = options.dequantize != 0});
        const std::size_t vocab = model.config().vocab_size;
        miniserve::QualityMeter meter;
        std::vector<float> want(kChunk * vocab);
        logits.rewind();
        for (const auto window : windows) {
            run_window(model, window, [&](std::size_t start, std::span<const float> got) {
                const auto chunk = std::span(want).first(got.size());
                logits.read(chunk);
                for (std::size_t i = 0; i < got.size() / vocab; ++i) {
                    meter.add(chunk.subspan(i * vocab, vocab), got.subspan(i * vocab, vocab),
                              window[start + i + 1]);
                }
            });
            std::fprintf(stderr, "scored %zu tokens\n", meter.tokens());
        }

        std::size_t identical = 0;
        std::size_t common = 0;
        for (std::size_t i = 0; i < prompts.size(); ++i) {
            const auto got = miniserve::generate(model, prompts[i], greedy);
            const auto differ =
                std::mismatch(wanted[i].begin(), wanted[i].end(), got.begin(), got.end());
            const auto same = static_cast<std::size_t>(differ.first - wanted[i].begin());
            // A continuation that never differs counts as the full length.
            identical += wanted[i] == got ? 1U : 0U;
            common += wanted[i] == got ? options.generate : same;
            std::fprintf(stderr, "continuation %zu of %zu\n", i + 1, prompts.size());
        }
        const std::size_t compared = prompts.size();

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
