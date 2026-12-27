// Compares the engine with the activations, logits and greedy output recorded
// from Hugging Face Transformers by tools/dump_reference.py.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <vector>

#include "env.hpp"
#include "miniserve/loader/model_file.hpp"
#include "miniserve/model/cpu_backend.hpp"
#include "miniserve/model/generate.hpp"

namespace miniserve {
namespace {

// Stated tolerances, FP32 engine against FP32 reference.
constexpr double kMaxRelativeL2 = 1e-4;  // any traced tensor
constexpr double kMaxLogitError = 1e-2;  // any single logit

std::vector<float> floats(const safetensors::File& file, const std::string& name) {
    const safetensors::TensorInfo& info = file.info(name);
    std::vector<float> out(static_cast<std::size_t>(info.element_count()));
    widen_to_f32(info.dtype, file.data(info), out);
    return out;
}

std::vector<TokenId> int32s(const safetensors::File& file, const std::string& name) {
    const safetensors::TensorInfo& info = file.info(name);
    EXPECT_EQ(info.dtype, safetensors::DType::kI32);
    std::vector<TokenId> out(static_cast<std::size_t>(info.element_count()));
    if (!out.empty()) {
        std::memcpy(out.data(), file.data(info).data(), out.size() * sizeof(TokenId));
    }
    return out;
}

double relative_l2(std::span<const float> got, const std::vector<float>& want) {
    double error = 0;
    double norm = 0;
    for (std::size_t i = 0; i < want.size(); ++i) {
        const double d = double{got[i]} - double{want[i]};
        error += d * d;
        norm += double{want[i]} * double{want[i]};
    }
    return norm > 0 ? std::sqrt(error / norm) : std::sqrt(error);
}

class ModelParity : public ::testing::Test {
protected:
    void SetUp() override {
        const std::string dir = testing::env("MINISERVE_PARITY_MODEL");
        const std::string reference = dir + "/reference.safetensors";
        std::FILE* f = dir.empty() ? nullptr : std::fopen(reference.c_str(), "rb");
        if (f == nullptr) {
            if (!testing::env("MINISERVE_REQUIRE_FIXTURES").empty()) {
                FAIL() << "missing reference dump " << reference;
            }
            GTEST_SKIP() << "no reference dump; run tools/dump_reference.py";
        }
        std::fclose(f);
        reference_ = std::make_unique<safetensors::File>(reference);
        backend_ = std::make_unique<CpuBackend>(ModelFile(dir), make_scalar_kernels());
        while (reference_->index().tensors.contains("p" + std::to_string(prompts_) + ".tokens")) {
            ++prompts_;
        }
        ASSERT_GT(prompts_, 0U);
    }

    std::unique_ptr<safetensors::File> reference_;
    std::unique_ptr<CpuBackend> backend_;
    std::size_t prompts_ = 0;
};

TEST_F(ModelParity, ActivationsAndLogitsAgree) {
    const std::size_t vocab = backend_->config().vocab_size;
    double worst_relative = 0;
    double worst_logit = 0;
    std::string worst_name;

    for (std::size_t p = 0; p < prompts_; ++p) {
        const std::string prefix = "p" + std::to_string(p) + ".";
        const auto tokens = int32s(*reference_, prefix + "tokens");
        std::size_t compared = 0;

        backend_->set_trace(
            [&](std::string_view name, std::size_t layer, std::span<const float> data) {
                std::string key = prefix + std::string(name);
                if (name == "attn" || name == "mlp" || name == "layer") {
                    key = prefix + "layers." + std::to_string(layer) + "." + std::string(name);
                }
                const auto want = floats(*reference_, key);
                ASSERT_EQ(data.size(), want.size()) << key;
                const double error = relative_l2(data, want);
                if (error > worst_relative) {
                    worst_relative = error;
                    worst_name = key;
                }
                EXPECT_LE(error, kMaxRelativeL2) << key;
                ++compared;
            });

        backend_->reset_kv(1, tokens.size());
        const std::vector<BlockId> blocks = {0};
        std::vector<float> logits(tokens.size() * vocab);
        const SequenceBatch batch{blocks, 0, tokens, tokens.size()};
        backend_->forward({&batch, 1}, logits);
        ASSERT_EQ(compared, 3 * backend_->config().num_layers + 2);

        const auto want = floats(*reference_, prefix + "logits");
        ASSERT_EQ(logits.size(), want.size());
        for (std::size_t i = 0; i < want.size(); ++i) {
            worst_logit = std::max(worst_logit, double{std::fabs(logits[i] - want[i])});
        }
        EXPECT_LE(relative_l2(logits, want), kMaxRelativeL2) << prefix << "logits";
    }
    EXPECT_LE(worst_logit, kMaxLogitError);
    std::printf("worst relative L2 %.3g (%s), worst logit error %.3g\n", worst_relative,
                worst_name.c_str(), worst_logit);
}

TEST_F(ModelParity, GreedyContinuationMatches) {
    for (std::size_t p = 0; p < prompts_; ++p) {
        const std::string prefix = "p" + std::to_string(p) + ".";
        const auto tokens = int32s(*reference_, prefix + "tokens");
        const auto want = int32s(*reference_, prefix + "greedy");
        GenerateOptions options;
        options.sampling.temperature = 0;
        options.max_new_tokens = 64;
        EXPECT_EQ(generate(*backend_, tokens, options), want) << "prompt " << p;
    }
}

}  // namespace
}  // namespace miniserve
