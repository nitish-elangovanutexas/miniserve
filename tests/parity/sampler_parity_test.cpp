// Compares sampling distributions with the Transformers logits processors.

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "env.hpp"
#include "miniserve/loader/model_file.hpp"
#include "miniserve/model/sampler.hpp"

namespace miniserve {
namespace {

std::vector<float> floats(const safetensors::File& file, const std::string& name) {
    const safetensors::TensorInfo& info = file.info(name);
    std::vector<float> out(static_cast<std::size_t>(info.element_count()));
    widen_to_f32(info.dtype, file.data(info), out);
    return out;
}

TEST(SamplerParity, FilteredDistributionsMatchTransformers) {
    const std::string path = testing::env("MINISERVE_FIXTURES") + "/sampler.safetensors";
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (f == nullptr) {
        ASSERT_TRUE(testing::env("MINISERVE_REQUIRE_FIXTURES").empty()) << "missing " << path;
        GTEST_SKIP() << "no reference dump; run tools/dump_reference.py";
    }
    std::fclose(f);
    const safetensors::File file(path);

    std::size_t cases = 0;
    for (;; ++cases) {
        const std::string prefix = "c" + std::to_string(cases) + ".";
        if (!file.index().tensors.contains(prefix + "params")) {
            break;
        }
        const auto params = floats(file, prefix + "params");
        const auto logits = floats(file, prefix + "logits");
        const auto want = floats(file, prefix + "probs");
        const safetensors::TensorInfo& info = file.info(prefix + "seen");
        std::vector<TokenId> seen(static_cast<std::size_t>(info.element_count()));
        std::memcpy(seen.data(), file.data(info).data(), seen.size() * sizeof(TokenId));

        Sampler sampler({.temperature = params[0],
                         .top_k = static_cast<std::uint32_t>(params[1]),
                         .top_p = params[2],
                         .repetition_penalty = params[3]});
        sampler.observe(seen);
        std::vector<float> got(want.size(), 0.0F);
        for (const TokenProbability& t : sampler.distribution(logits)) {
            got[static_cast<std::size_t>(t.token)] = t.probability;
        }
        for (std::size_t i = 0; i < want.size(); ++i) {
            ASSERT_NEAR(got[i], want[i], 1e-5) << prefix << " token " << i;
            ASSERT_EQ(got[i] > 0, want[i] > 0) << prefix << " token " << i;
        }
    }
    EXPECT_GE(cases, 8U);
}

}  // namespace
}  // namespace miniserve
