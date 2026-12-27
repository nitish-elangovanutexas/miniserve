// The committed reference cases, run against the model's real tokenizer.json.

#include <gtest/gtest.h>

#include <cstdio>
#include <string>
#include <vector>

#include "env.hpp"
#include "miniserve/core/json.hpp"
#include "miniserve/core/mapped_file.hpp"
#include "miniserve/tokenizer/tokenizer.hpp"

namespace miniserve {
namespace {

class TokenizerCases : public ::testing::Test {
protected:
    void SetUp() override {
        const std::string path = testing::env("MINISERVE_TOKENIZER_JSON");
        std::FILE* f = path.empty() ? nullptr : std::fopen(path.c_str(), "rb");
        if (f == nullptr) {
            ASSERT_TRUE(testing::env("MINISERVE_REQUIRE_FIXTURES").empty())
                << "tokenizer.json not found";
            GTEST_SKIP() << "run tools/download_model.py --tokenizer-only";
        }
        std::fclose(f);
        tokenizer_ = std::make_unique<Tokenizer>(Tokenizer::from_file(path));
        cases_ = json::parse(read_text_file(MINISERVE_TOKENIZER_CASES, 1U << 22U));
    }

    std::unique_ptr<Tokenizer> tokenizer_;
    json::Value cases_;
};

TEST_F(TokenizerCases, EncodeAndDecodeMatchTheReference) {
    const json::Array& cases = cases_.at("encode").as_array();
    EXPECT_GE(cases.size(), 20U);
    for (const json::Value& c : cases) {
        const std::string& text = c.at("text").as_string();
        std::vector<TokenId> want;
        for (const json::Value& id : c.at("ids").as_array()) {
            want.push_back(static_cast<TokenId>(id.as_int()));
        }
        EXPECT_EQ(tokenizer_->encode(text), want) << text;
        EXPECT_EQ(tokenizer_->decode(want), c.at("decoded").as_string()) << text;
    }
}

TEST_F(TokenizerCases, ChatTemplateMatchesTheReference) {
    for (const json::Value& c : cases_.at("chat").as_array()) {
        std::vector<ChatMessage> messages;
        for (const json::Value& m : c.at("messages").as_array()) {
            messages.push_back({m.at("role").as_string(), m.at("content").as_string()});
        }
        EXPECT_EQ(apply_chat_template(messages, c.at("add_generation_prompt").as_bool()),
                  c.at("text").as_string());
    }
}

}  // namespace
}  // namespace miniserve
