#include <gtest/gtest.h>

#include <bit>
#include <cmath>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#include "miniserve/core/error.hpp"
#include "miniserve/loader/config.hpp"
#include "miniserve/loader/model_file.hpp"
#include "miniserve/loader/safetensors.hpp"
#include "test_model.hpp"

namespace miniserve {
namespace {

using testing::safetensors_image;

std::string one_tensor(const std::string& dtype, const std::string& shape,
                       const std::string& offsets) {
    return R"({"t":{"dtype":")" + dtype + R"(","shape":)" + shape + R"(,"data_offsets":)" +
           offsets + "}}";
}

safetensors::Index parse(const std::string& header, std::size_t data_bytes) {
    const auto image = safetensors_image(header, data_bytes);
    return safetensors::parse(image);
}

TEST(Safetensors, AcceptsAValidFile) {
    const auto index = parse(R"({"__metadata__":{"format":"pt"},)"
                             R"("b":{"dtype":"BF16","shape":[2,3],"data_offsets":[4,16]},)"
                             R"("a":{"dtype":"F32","shape":[],"data_offsets":[0,4]}}   )",
                             16);
    ASSERT_EQ(index.tensors.size(), 2U);
    EXPECT_EQ(index.metadata.at("format"), "pt");
    EXPECT_EQ(index.tensors.at("b").element_count(), 6U);
    EXPECT_EQ(index.tensors.at("a").element_count(), 1U);
}

TEST(Safetensors, AcceptsEmptyTensors) {
    EXPECT_NO_THROW(parse(one_tensor("F32", "[0,7]", "[0,0]"), 0));
    EXPECT_NO_THROW(parse("{}", 0));
}

struct Bad {
    const char* why;
    std::string header;
    std::size_t data_bytes;
};

TEST(Safetensors, RejectsInvalidHeaders) {
    const std::string f32 = one_tensor("F32", "[2]", "[0,8]");
    const std::vector<Bad> cases = {
        {"empty header", "", 0},
        {"not an object", "[]", 0},
        {"leading space", " {}", 0},
        {"newline padding", "{}\n", 0},
        {"data after object", "{}x", 0},
        {"unknown dtype", one_tensor("F33", "[2]", "[0,8]"), 8},
        {"negative dimension", one_tensor("F32", "[-2]", "[0,8]"), 8},
        {"fractional dimension", one_tensor("F32", "[2.0]", "[0,8]"), 8},
        {"negative offset", one_tensor("F32", "[2]", "[-8,0]"), 8},
        {"reversed offsets", one_tensor("F32", "[2]", "[8,0]"), 8},
        {"one offset", one_tensor("F32", "[2]", "[8]"), 8},
        {"size mismatch", one_tensor("F32", "[3]", "[0,8]"), 8},
        {"data shorter than declared", f32, 7},
        {"data longer than declared", f32, 9},
        {"hole before data", one_tensor("F32", "[2]", "[4,12]"), 12},
        {"extra key", R"({"t":{"dtype":"F32","shape":[0],"data_offsets":[0,0],"x":1}})", 0},
        {"missing key", R"({"t":{"dtype":"F32","shape":[0]}})", 0},
        {"metadata not strings", R"({"__metadata__":{"a":1}})", 0},
        {"sub-byte total", one_tensor("F4", "[3]", "[0,1]"), 1},
        {"element overflow", one_tensor("F32", "[4294967296,4294967296]", "[0,0]"), 0},
        {"overflow hidden by a zero", one_tensor("F32", "[0,4294967296,4294967296]", "[0,0]"), 0},
        {"rank too large", one_tensor("F32", "[1,1,1,1,1,1,1,1,1]", "[0,4]"), 4},
        {"duplicate tensor",
         R"({"t":{"dtype":"F32","shape":[0],"data_offsets":[0,0]},)"
         R"("t":{"dtype":"F32","shape":[0],"data_offsets":[0,0]}})",
         0},
        {"overlap",
         R"({"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]},)"
         R"("b":{"dtype":"F32","shape":[2],"data_offsets":[4,12]}})",
         12},
        {"hole between tensors",
         R"({"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},)"
         R"("b":{"dtype":"F32","shape":[1],"data_offsets":[8,12]}})",
         12},
    };
    for (const Bad& bad : cases) {
        EXPECT_THROW(parse(bad.header, bad.data_bytes), Error) << bad.why;
    }
}

TEST(Safetensors, RejectsBadLengthField) {
    EXPECT_THROW(safetensors::parse({}), Error);
    const std::vector<std::byte> seven(7);
    EXPECT_THROW(safetensors::parse(seven), Error);

    auto image = safetensors_image("{}", 0);
    for (const std::uint64_t length : {std::uint64_t{3}, safetensors::kMaxHeaderBytes + 1,
                                       std::numeric_limits<std::uint64_t>::max(),
                                       std::numeric_limits<std::uint64_t>::max() - 7}) {
        for (std::size_t i = 0; i < 8; ++i) {
            image[i] = static_cast<std::byte>(length >> (8 * i));
        }
        EXPECT_THROW(safetensors::parse(image), Error) << length;
    }
}

TEST(Widen, ConvertsEveryHalfPrecisionPattern) {
    std::vector<std::byte> src(std::size_t{2} * 65536);
    for (std::size_t h = 0; h < 65536; ++h) {
        const auto bits = static_cast<std::uint16_t>(h);
        std::memcpy(src.data() + 2 * h, &bits, 2);
    }
    std::vector<float> dst(65536);

    widen_to_f32(safetensors::DType::kF16, src, dst);
    for (std::size_t h = 0; h < 65536; ++h) {
        const int exponent = static_cast<int>((h >> 10U) & 0x1FU);
        const auto mantissa = static_cast<float>(h & 0x3FFU);
        const float sign = (h & 0x8000U) != 0 ? -1.0F : 1.0F;
        if (exponent == 31) {
            ASSERT_EQ(std::isinf(dst[h]), mantissa == 0) << h;
            ASSERT_EQ(std::isnan(dst[h]), mantissa != 0) << h;
            continue;
        }
        const float expected =
            exponent == 0 ? std::ldexp(mantissa, -24) : std::ldexp(1024 + mantissa, exponent - 25);
        ASSERT_EQ(std::bit_cast<std::uint32_t>(dst[h]),
                  std::bit_cast<std::uint32_t>(sign * expected))
            << h;
    }

    widen_to_f32(safetensors::DType::kBF16, src, dst);
    for (std::size_t h = 0; h < 65536; ++h) {
        ASSERT_EQ(std::bit_cast<std::uint32_t>(dst[h]), static_cast<std::uint32_t>(h) << 16U) << h;
    }
}

TEST(Config, ReadsTheTinyModel) {
    const ModelConfig c = parse_model_config(testing::tiny_config_json({}));
    EXPECT_EQ(c.hidden_size, 32U);
    EXPECT_EQ(c.head_dim(), 8U);
    EXPECT_EQ(c.kv_dim(), 16U);
}

TEST(Config, RejectsUnsupportedAndImpossibleShapes) {
    const std::string good = testing::tiny_config_json({});
    const auto with = [&good](const std::string& from, const std::string& to) {
        std::string text = good;
        const auto pos = text.find(from);
        EXPECT_NE(pos, std::string::npos) << from;
        return text.replace(pos, from.size(), to);
    };
    EXPECT_THROW(parse_model_config(with("qwen2", "llama")), Error);
    EXPECT_THROW(parse_model_config(with("silu", "gelu")), Error);
    EXPECT_THROW(parse_model_config(with(R"("hidden_size": 32)", R"("hidden_size": 30)")), Error);
    EXPECT_THROW(parse_model_config(with(R"("hidden_size": 32)", R"("hidden_size": 0)")), Error);
    EXPECT_THROW(parse_model_config(with(R"("vocab_size": 97)", R"("vocab_size": 99999999999)")),
                 Error);
    EXPECT_THROW(
        parse_model_config(with(R"("num_key_value_heads": 2)", R"("num_key_value_heads": 3)")),
        Error);
    EXPECT_THROW(parse_model_config(with("1e-06", "-1")), Error);
}

TEST(Config, AcceptsNestedRopeParameters) {
    std::string text = testing::tiny_config_json({});
    const std::string flat = R"("rope_theta": 10000.0)";
    text.replace(text.find(flat), flat.size(),
                 R"("rope_parameters": {"rope_theta": 500.0, "rope_type": "default"})");
    EXPECT_EQ(parse_model_config(text).rope_theta, 500.0F);
    text.replace(text.find("default"), 7, "yarn");
    EXPECT_THROW(parse_model_config(text), Error);
}

TEST(Config, ReadsOneOrSeveralEndTokens) {
    EXPECT_EQ(parse_eos_token_ids(R"({"eos_token_id": 5})"), (std::vector<TokenId>{5}));
    EXPECT_EQ(parse_eos_token_ids(R"({"eos_token_id": [5, 9]})"), (std::vector<TokenId>{5, 9}));
    EXPECT_TRUE(parse_eos_token_ids(R"({"eos_token_id": null})").empty());
    EXPECT_THROW(parse_eos_token_ids(R"({"eos_token_id": -1})"), Error);
}

TEST(ModelFile, ChecksTensorsAgainstTheConfig) {
    const testing::TempDir dir;
    testing::write_tiny_model(dir, {});
    EXPECT_NO_THROW(ModelFile(dir.path()));

    // A config that expects one more layer, then one fewer.
    dir.write("config.json", testing::tiny_config_json({.layers = 3}));
    EXPECT_THROW(ModelFile(dir.path()), Error);
    dir.write("config.json", testing::tiny_config_json({.layers = 1}));
    EXPECT_THROW(ModelFile(dir.path()), Error);
    // Right names, wrong shapes.
    dir.write("config.json", testing::tiny_config_json({.intermediate = 96}));
    EXPECT_THROW(ModelFile(dir.path()), Error);
}

TEST(ModelFile, ReportsMissingFiles) {
    const testing::TempDir dir;
    EXPECT_THROW(ModelFile(dir.path()), Error);
    dir.write("config.json", testing::tiny_config_json({}));
    EXPECT_THROW(ModelFile(dir.path()), Error);
}

}  // namespace
}  // namespace miniserve
