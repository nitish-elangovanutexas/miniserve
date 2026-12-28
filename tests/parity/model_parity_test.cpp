// Compares the engine with the activations, logits and greedy output recorded
// from Hugging Face Transformers by tools/dump_reference.py.
//
// MINISERVE_PARITY_BACKEND=cuda tests the FP16 backend. FP16 cannot meet the
// FP32 tolerances, so its yardstick is Transformers in FP16
// (reference_fp16.safetensors): measured against the same FP32 reference, a
// tensor of the engine's may be no more than twice as far off as that, or, if
// that is more, as far as one FP16 step at its largest value (see DESIGN.md).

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
#ifdef MINISERVE_HAS_CUDA
#include "miniserve/cuda/cuda_backend.hpp"
#endif

namespace miniserve {
namespace {

// Stated tolerances, FP32 engine against FP32 reference.
constexpr double kMaxRelativeL2 = 3e-5;  // any traced tensor
constexpr double kMaxLogitError = 1e-3;  // any single logit
// FP16: how many times Transformers' own FP16 error is allowed, and the floor
// for tensors it gets exactly (the embeddings, where BF16 fits in FP16).
constexpr double kFp16Spread = 2.0;
constexpr double kFp16Floor = 1e-6;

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

bool all_finite(const std::vector<float>& values) {
    return std::all_of(values.begin(), values.end(), [](float v) { return std::isfinite(v); });
}

// The gap between neighbouring FP16 values at the magnitude of x.
double fp16_step(double x) {
    constexpr double kSmallestNormal = 0x1p-14;
    return std::ldexp(1.0, std::ilogb(std::max(std::fabs(x), kSmallestNormal)) - 10);
}

// The relative L2 error that being wrong by one FP16 step, once, at the largest
// value of a tensor amounts to.
double fp16_step_floor(const std::vector<float>& want) {
    double norm = 0;
    double largest = 0;
    for (const float value : want) {
        norm += double{value} * double{value};
        largest = std::max(largest, std::fabs(double{value}));
    }
    return norm > 0 ? fp16_step(largest) / std::sqrt(norm) : fp16_step(0);
}

// The largest logit of one position.
std::size_t top_token(std::span<const float> logits, std::size_t position, std::size_t vocab) {
    const auto row = logits.subspan(position * vocab, vocab);
    return static_cast<std::size_t>(std::max_element(row.begin(), row.end()) - row.begin());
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
        if (testing::env("MINISERVE_PARITY_BACKEND") == "cuda") {
#ifdef MINISERVE_HAS_CUDA
            backend_ = make_cuda_backend(ModelFile(dir));
            const std::string half = dir + "/reference_fp16.safetensors";
            fp16_ = std::make_unique<safetensors::File>(half);
#else
            FAIL() << "built without CUDA";
#endif
        } else {
            backend_ = std::make_unique<CpuBackend>(ModelFile(dir), make_kernels());
        }
        while (reference_->index().tensors.contains("p" + std::to_string(prompts_) + ".tokens")) {
            ++prompts_;
        }
        ASSERT_GT(prompts_, 0U);
    }

    std::unique_ptr<safetensors::File> reference_;
    std::unique_ptr<safetensors::File> fp16_;  // set when testing FP16
    std::unique_ptr<Backend> backend_;
    std::size_t prompts_ = 0;
};

TEST(Fp16Step, IsTheGapBetweenNeighbouringValues) {
    EXPECT_EQ(fp16_step(1.0), 0x1p-10);
    EXPECT_EQ(fp16_step(-1588.0), 1.0);
    EXPECT_EQ(fp16_step(2047.0), 1.0);
    EXPECT_EQ(fp16_step(2048.0), 2.0);
    EXPECT_EQ(fp16_step(0.0), 0x1p-24);  // subnormals are evenly spaced
}

TEST_F(ModelParity, ActivationsAndLogitsAgree) {
    const std::size_t vocab = backend_->config().vocab_size;
    double worst_relative = 0;
    double worst_logit = 0;
    double fp16_worst_logit = 0;  // Transformers in FP16
    std::size_t positions = 0;
    std::size_t disagreements = 0;       // on the most likely next token
    std::size_t fp16_disagreements = 0;  // the same for Transformers in FP16
    std::string worst_name;
    std::size_t tensors = 0;   // compared against the FP16 yardstick
    std::size_t on_floor = 0;  // of those, within their limit only by the floor

    // The limit of one tensor of the FP16 backend, naming it if the floor is
    // what lets it pass.
    const auto fp16_limit = [&](const std::string& key, double error,
                                const std::vector<float>& half, const std::vector<float>& want) {
        const double spread = kFp16Spread * relative_l2(half, want) + kFp16Floor;
        const double floor = fp16_step_floor(want);
        ++tensors;
        if (error > spread && error <= floor) {
            ++on_floor;
            std::printf("on the floor: %s, relative L2 %.3g; twice Transformers %.3g, floor %.3g\n",
                        key.c_str(), error, spread, floor);
        }
        return std::max(spread, floor);
    };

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
                double allowed = kMaxRelativeL2;
                if (fp16_) {
                    const auto half = floats(*fp16_, key);
                    ASSERT_TRUE(all_finite(half)) << key << " is no yardstick";
                    allowed = fp16_limit(key, error, half, want);
                }
                EXPECT_LE(error, allowed) << key;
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
        if (fp16_) {
            const auto half = floats(*fp16_, prefix + "logits");
            ASSERT_EQ(half.size(), want.size());
            ASSERT_TRUE(all_finite(half)) << prefix << "logits are no yardstick";
            for (std::size_t i = 0; i < want.size(); ++i) {
                fp16_worst_logit = std::max(fp16_worst_logit, double{std::fabs(half[i] - want[i])});
            }
            for (std::size_t t = 0; t < tokens.size(); ++t) {
                const std::size_t best = top_token(want, t, vocab);
                disagreements += top_token(logits, t, vocab) != best ? 1U : 0U;
                fp16_disagreements += top_token(half, t, vocab) != best ? 1U : 0U;
            }
            positions += tokens.size();
            const double error = relative_l2(logits, want);
            // Named `allowed` as above: kaggle/run.py reads it from a failure.
            const double allowed = fp16_limit(prefix + "logits", error, half, want);
            EXPECT_LE(error, allowed) << prefix << "logits";
        } else {
            EXPECT_LE(relative_l2(logits, want), kMaxRelativeL2) << prefix << "logits";
        }
    }
    if (fp16_) {
        EXPECT_LE(worst_logit, kFp16Spread * fp16_worst_logit);
        EXPECT_LE(disagreements, 2 * fp16_disagreements + 1);
        std::printf("%zu of %zu tensors pass only by the FP16-step floor\n", on_floor, tensors);
        std::printf(
            "top-1 differs from FP32 at %zu of %zu positions (Transformers FP16: %zu); "
            "worst logit error %.3g (Transformers FP16: %.3g)\n",
            disagreements, positions, fp16_disagreements, worst_logit, fp16_worst_logit);
    } else {
        EXPECT_LE(worst_logit, kMaxLogitError);
    }
    std::printf("worst relative L2 %.3g (%s), worst logit error %.3g\n", worst_relative,
                worst_name.c_str(), worst_logit);
}

TEST_F(ModelParity, GreedyContinuationMatches) {
    if (fp16_) {
        GTEST_SKIP() << "an FP16 greedy run parts from FP32 at the first near tie; "
                        "top-1 agreement is checked instead";
    }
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
