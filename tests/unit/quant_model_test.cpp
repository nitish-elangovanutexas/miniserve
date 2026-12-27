// Quantized models: written by the quantizer, read back by the loader and run.

#include <gtest/gtest.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <memory>
#include <string>
#include <tuple>
#include <vector>

#include "miniserve/core/error.hpp"
#include "miniserve/loader/model_file.hpp"
#include "miniserve/loader/safetensors.hpp"
#include "miniserve/loader/safetensors_writer.hpp"
#include "miniserve/model/cpu_backend.hpp"
#include "miniserve/model/sampler.hpp"
#include "miniserve/quant/quantize_model.hpp"
#include "test_model.hpp"

namespace miniserve {
namespace {

// Widths that are not multiples of the block size, so that padding is exercised.
testing::TinyModelSpec spec(bool tied) {
    return {.hidden = 48,
            .intermediate = 80,
            .layers = 2,
            .heads = 4,
            .kv_heads = 2,
            .vocab = 211,
            .tied = tied};
}

struct QuantizedDir {
    QuantizedDir(QuantFormat format, bool tied) {
        testing::write_tiny_model(original, spec(tied));
        quantize_model(original.path(), quantized.path(), format, ScaleChoice::kSearch);
    }
    testing::TempDir original;
    testing::TempDir quantized;
};

std::vector<TokenId> tokens(std::size_t n) {
    Rng rng(5);
    std::vector<TokenId> out(n);
    for (TokenId& t : out) {
        t = static_cast<TokenId>(rng.next() % spec(true).vocab);
    }
    return out;
}

// Logits of every position, fed `chunk` tokens at a time.
std::vector<float> logits_of(Backend& backend, const std::vector<TokenId>& sequence,
                             std::size_t chunk) {
    const std::size_t vocab = backend.config().vocab_size;
    backend.reset_kv(1, sequence.size());
    const std::vector<BlockId> blocks = {0};
    std::vector<float> logits(sequence.size() * vocab);
    for (std::size_t start = 0; start < sequence.size(); start += chunk) {
        const std::size_t n = std::min(chunk, sequence.size() - start);
        const SequenceBatch batch{blocks, start, std::span(sequence).subspan(start, n), n};
        backend.forward({&batch, 1}, std::span(logits).subspan(start * vocab, n * vocab));
    }
    return logits;
}

std::vector<std::uint32_t> bits(const std::vector<float>& values) {
    std::vector<std::uint32_t> out(values.size());
    std::transform(values.begin(), values.end(), out.begin(),
                   [](float v) { return std::bit_cast<std::uint32_t>(v); });
    return out;
}

double relative_error(const std::vector<float>& got, const std::vector<float>& want) {
    double error = 0;
    double norm = 0;
    for (std::size_t i = 0; i < want.size(); ++i) {
        error += std::pow(double{got[i]} - want[i], 2);
        norm += std::pow(double{want[i]}, 2);
    }
    return std::sqrt(error / norm);
}

class QuantizedModel : public ::testing::TestWithParam<std::tuple<QuantFormat, bool>> {
protected:
    static QuantFormat format() { return std::get<0>(GetParam()); }
    static bool tied() { return std::get<1>(GetParam()); }
    QuantizedDir dirs_{format(), tied()};
};

INSTANTIATE_TEST_SUITE_P(Formats, QuantizedModel,
                         ::testing::Combine(::testing::Values(QuantFormat::kInt8,
                                                              QuantFormat::kInt4),
                                            ::testing::Bool()),
                         [](const auto& param_info) {
                             return std::string(name_of(std::get<0>(param_info.param))) +
                                    (std::get<1>(param_info.param) ? "_tied" : "_untied");
                         });

TEST_P(QuantizedModel, HasTheRequestedFormats) {
    const ModelFile model(dirs_.quantized.path());
    EXPECT_EQ(model.read_quantized("model.layers.0.mlp.up_proj.weight").format, format());
    EXPECT_EQ(model.read_quantized("model.embed_tokens.weight").format, QuantFormat::kInt8);
    EXPECT_EQ(model.has("lm_head.weight.quant"), !tied());
    EXPECT_FALSE(model.is_quantized("model.norm.weight"));
}

// The determinism guarantee, per kernel set. avx2 and vnni share their float
// code and compute the same integers, so they must also agree with each other.
TEST_P(QuantizedModel, ThreadsAndChunkingDoNotChangeAnyBit) {
    const ModelFile model(dirs_.quantized.path());
    const auto sequence = tokens(20);
    std::vector<std::uint32_t> avx2;
    for (const std::string_view name : supported_kernels()) {
        CpuBackend backend(model, make_kernels(name));
        const auto want = bits(logits_of(backend, sequence, sequence.size()));
        for (const std::size_t chunk : {1U, 7U}) {
            EXPECT_EQ(bits(logits_of(backend, sequence, chunk)), want) << name << " " << chunk;
        }
        ThreadPool pool(3);
        CpuBackend threaded(model, make_kernels(name, {.pool = &pool}));
        EXPECT_EQ(bits(logits_of(threaded, sequence, sequence.size())), want) << name;
        if (name == "avx2") {
            avx2 = want;
        } else if (name == "vnni") {
            EXPECT_EQ(want, avx2);
        }
    }
}

TEST_P(QuantizedModel, IsCloseToTheFloatModel) {
    const auto sequence = tokens(20);
    CpuBackend exact(ModelFile(dirs_.original.path()), make_kernels());
    const auto want = logits_of(exact, sequence, sequence.size());
    const ModelFile model(dirs_.quantized.path());
    CpuBackend quantized(model, make_kernels());
    CpuBackend weights_only(model, make_kernels(), {.dequantize_weights = true});
    const double both = relative_error(logits_of(quantized, sequence, sequence.size()), want);
    const double weights = relative_error(logits_of(weights_only, sequence, sequence.size()), want);
    // Random weights are a hard case; this only catches gross mistakes.
    const double bound = format() == QuantFormat::kInt8 ? 0.1 : 0.6;
    EXPECT_GT(both, 0.0);
    EXPECT_LT(both, bound);
    EXPECT_GT(weights, 0.0);
    EXPECT_LT(weights, bound);
}

TEST(QuantizeModel, RefusesToOverwriteItsInputOrQuantizeTwice) {
    const QuantizedDir dirs(QuantFormat::kInt8, true);
    EXPECT_THROW(quantize_model(dirs.original.path(), dirs.original.path(), QuantFormat::kInt8,
                                ScaleChoice::kMaxAbs),
                 Error);
    const testing::TempDir again;
    EXPECT_THROW(quantize_model(dirs.quantized.path(), again.path(), QuantFormat::kInt8,
                                ScaleChoice::kMaxAbs),
                 Error);
}

// Rewrites the quantized model with one change and expects the loader to refuse.
template <typename Change>
void expect_rejected(Change&& change) {
    const QuantizedDir dirs(QuantFormat::kInt8, true);
    const std::string path = dirs.quantized.path() + "/model.safetensors";
    std::vector<std::string> names;
    std::vector<safetensors::Tensor> tensors;
    std::vector<std::vector<std::byte>> data;
    {
        const safetensors::File file(path);
        for (const auto& [name, info] : file.index().tensors) {
            names.push_back(name);
            data.emplace_back(file.data(info).begin(), file.data(info).end());
            tensors.push_back({name, info.dtype, info.shape, {}});
        }
    }
    change(tensors, data);
    for (std::size_t i = 0; i < tensors.size(); ++i) {
        tensors[i].data = data[i];
    }
    safetensors::write(path, tensors);
    EXPECT_THROW(
        {
            const ModelFile model(dirs.quantized.path());
            const CpuBackend backend(model, make_kernels());
        },
        Error);
}

std::size_t index_of(const std::vector<safetensors::Tensor>& tensors, std::string_view name) {
    const auto found =
        std::find_if(tensors.begin(), tensors.end(), [&](const auto& t) { return t.name == name; });
    EXPECT_NE(found, tensors.end()) << name;
    return static_cast<std::size_t>(found - tensors.begin());
}

constexpr std::string_view kValues = "model.layers.1.self_attn.q_proj.weight.quant";
constexpr std::string_view kScales = "model.layers.1.self_attn.q_proj.weight.scale";

TEST(QuantizedLoader, RejectsMinus128InInt8) {
    expect_rejected(
        [](auto& tensors, auto& data) { data[index_of(tensors, kValues)][17] = std::byte{0x80}; });
}

TEST(QuantizedLoader, RejectsANonFiniteScale) {
    expect_rejected([](auto& tensors, auto& data) {
        data[index_of(tensors, kScales)][1] = std::byte{0x7C};
        data[index_of(tensors, kScales)][0] = std::byte{0x00};
    });
}

TEST(QuantizedLoader, RejectsAMissingScale) {
    expect_rejected([](auto& tensors, auto& data) {
        const auto i = static_cast<std::ptrdiff_t>(index_of(tensors, kScales));
        tensors.erase(tensors.begin() + i);
        data.erase(data.begin() + i);
    });
}

TEST(QuantizedLoader, RejectsAWrongShape) {
    expect_rejected([](auto& tensors, auto&) {
        auto& shape = tensors[index_of(tensors, kValues)].shape;
        std::swap(shape[0], shape[1]);
    });
}

TEST(SafetensorsWriter, ReadsBackWhatItWrote) {
    const testing::TempDir dir;
    const std::string path = dir.path() + "/x.safetensors";
    const std::vector<float> values = {1.5F, -2.0F, 0.25F};
    const std::vector<std::uint8_t> bytes = {7, 8};
    const std::vector<safetensors::Tensor> tensors = {
        {"a \"quoted\"\\name\n", safetensors::DType::kF32, {3}, std::as_bytes(std::span(values))},
        {"b", safetensors::DType::kU8, {1, 2}, std::as_bytes(std::span(bytes))},
    };
    safetensors::write(path, tensors, {{"k", "v"}, {"other", "w"}});
    const safetensors::File file(path);
    EXPECT_EQ(file.index().data_start % 8, 0U);
    EXPECT_EQ(file.index().metadata.at("k"), "v");
    EXPECT_EQ(file.index().metadata.at("other"), "w");
    for (const auto& tensor : tensors) {
        const auto& info = file.info(tensor.name);
        EXPECT_EQ(info.shape, tensor.shape);
        EXPECT_EQ(info.dtype, tensor.dtype);
        const auto data = file.data(info);
        ASSERT_EQ(data.size(), tensor.data.size());
        EXPECT_EQ(std::memcmp(data.data(), tensor.data.data(), data.size()), 0);
    }
}

TEST(SafetensorsWriter, RejectsInconsistentTensors) {
    const testing::TempDir dir;
    const std::vector<std::uint8_t> bytes(4);
    const auto data = std::as_bytes(std::span(bytes));
    const std::vector<safetensors::Tensor> wrong_size = {
        {"a", safetensors::DType::kF32, {2}, data}};
    const std::vector<safetensors::Tensor> duplicate = {{"a", safetensors::DType::kU8, {4}, data},
                                                        {"a", safetensors::DType::kU8, {4}, data}};
    EXPECT_THROW(safetensors::write(dir.path() + "/x", wrong_size), Error);
    EXPECT_THROW(safetensors::write(dir.path() + "/x", duplicate), Error);
}

}  // namespace
}  // namespace miniserve
