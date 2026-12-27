#include <gtest/gtest.h>

#include <string>

#include "miniserve/core/error.hpp"
#include "miniserve/core/json.hpp"
#include "miniserve/core/utf8.hpp"

namespace miniserve {
namespace {

TEST(Utf8, DecodesEveryScalarValueItEncodes) {
    for (char32_t cp = 0; cp <= 0x10FFFF; ++cp) {
        if (cp >= 0xD800 && cp <= 0xDFFF) {
            continue;
        }
        std::string encoded;
        utf8::append(encoded, cp);
        const utf8::Decoded d = utf8::decode(encoded, 0);
        ASSERT_EQ(d.length, encoded.size()) << static_cast<unsigned>(cp);
        ASSERT_EQ(d.codepoint, cp);
    }
}

TEST(Utf8, RejectsMalformedSequences) {
    for (const std::string& bad : {
             std::string("\x80"),              // lone continuation
             std::string("\xC0\xAF"),          // overlong
             std::string("\xC1\xBF"),          // overlong
             std::string("\xE0\x80\x80"),      // overlong
             std::string("\xED\xA0\x80"),      // surrogate
             std::string("\xF4\x90\x80\x80"),  // above U+10FFFF
             std::string("\xF5\x80\x80\x80"),  // invalid lead
             std::string("\xE2\x82"),          // truncated
             std::string("a\xFF"),
         }) {
        EXPECT_FALSE(utf8::is_valid(bad));
    }
}

TEST(Utf8, LossyConversionReplacesMaximalSubparts) {
    const std::string r = "\xEF\xBF\xBD";
    EXPECT_EQ(utf8::to_valid("a\xE2\x82"
                             "b"),
              "a" + r + "b");
    EXPECT_EQ(utf8::to_valid("\xF0\x80\x80"), r + r + r);
    EXPECT_EQ(utf8::to_valid("\xC3\xA9\x80"), "\xC3\xA9" + r);
}

TEST(Utf8, CompletePrefixHoldsBackOnlyAnUnfinishedCharacter) {
    EXPECT_EQ(utf8::complete_prefix_length(""), 0U);
    EXPECT_EQ(utf8::complete_prefix_length("ab"), 2U);
    EXPECT_EQ(utf8::complete_prefix_length("a\xE2\x82"), 1U);
    EXPECT_EQ(utf8::complete_prefix_length("a\xE2\x82\xAC"), 4U);
    EXPECT_EQ(utf8::complete_prefix_length("\xF0\x9F\x98"), 0U);
    // Bytes that can never complete are not worth waiting for.
    EXPECT_EQ(utf8::complete_prefix_length("a\x80"), 2U);
    EXPECT_EQ(utf8::complete_prefix_length("\xC0"), 1U);
}

TEST(Json, ParsesNestedValues) {
    const json::Value v =
        json::parse(R"( {"b": [1, -2, 3.5, true, false, null], "a": {"x": "y"}} )");
    const json::Array& b = v.at("b").as_array();
    ASSERT_EQ(b.size(), 6U);
    EXPECT_EQ(b[0].as_int(), 1);
    EXPECT_EQ(b[1].as_int(), -2);
    EXPECT_DOUBLE_EQ(b[2].as_number(), 3.5);
    EXPECT_TRUE(b[3].as_bool());
    EXPECT_TRUE(b[5].is_null());
    EXPECT_EQ(v.at("a").at("x").as_string(), "y");
    EXPECT_EQ(v.find("missing"), nullptr);
}

TEST(Json, KeepsLargeIntegersExact) {
    EXPECT_EQ(json::parse("9223372036854775807").as_int(), 9223372036854775807LL);
    EXPECT_FALSE(json::parse("9223372036854775808").is_int());
}

TEST(Json, DecodesEscapes) {
    EXPECT_EQ(json::parse(R"("\u0041\n\t\"\\\/\u00e9\ud83d\ude00")").as_string(),
              "A\n\t\"\\/\xC3\xA9\xF0\x9F\x98\x80");
}

TEST(Json, RejectsWhatRfc8259Rejects) {
    for (const char* bad : {
             "",      "{",       "[1,]",     "{\"a\":1,}",  "01",          "1.",
             ".5",    "+1",      "1e",       "nul",         "'a'",         "{a:1}",
             "[1] x", R"("\x")", "\"\x01\"", R"("\ud800")", R"("\udc00")", "\"\xC0\xAF\"",
             "/**/1", "NaN",     "1e999",    "-",           "\"abc",       "{\"a\" 1}",
         }) {
        EXPECT_THROW(json::parse(bad), Error) << bad;
    }
}

TEST(Json, RejectsDuplicateKeys) {
    EXPECT_THROW(json::parse(R"({"a":1,"b":2,"a":3})"), Error);
    EXPECT_THROW(json::parse(R"({"a":1,"\u0061":2})"), Error);
}

TEST(Json, BoundsDepthAndSize) {
    const std::string deep = std::string(100000, '[') + std::string(100000, ']');
    EXPECT_THROW(json::parse(deep), Error);
    EXPECT_THROW(json::parse("[1,2,3]", {.max_depth = 8, .max_values = 3}), Error);
    EXPECT_NO_THROW(json::parse("[1,2]", {.max_depth = 8, .max_values = 3}));
}

TEST(Json, QuotesStringsSoThatTheyParseBack) {
    std::string text = "quote\" back\\ newline\n tab\t nul";
    text.push_back('\0');
    text += " \xF0\x9F\x98\x80";
    std::string quoted;
    json::append_quoted(quoted, text);
    EXPECT_EQ(json::parse(quoted).as_string(), text);
}

}  // namespace
}  // namespace miniserve
