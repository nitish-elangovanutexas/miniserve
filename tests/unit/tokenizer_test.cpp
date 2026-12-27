// Tokenizer behaviour that can be checked without the real model: Unicode's own
// NFC conformance file, the split rules, and BPE on a small vocabulary. Id-for-id
// parity with Hugging Face is checked in tests/parity.

#include "miniserve/tokenizer/tokenizer.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <fstream>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "miniserve/core/error.hpp"
#include "miniserve/core/mapped_file.hpp"
#include "miniserve/core/utf8.hpp"
#include "miniserve/tokenizer/unicode.hpp"

namespace miniserve {
namespace {

std::string from_hex_list(const std::string& field) {
    std::istringstream in(field);
    std::string hex;
    std::string out;
    while (in >> hex) {
        unsigned value = 0;
        std::from_chars(hex.data(), hex.data() + hex.size(), value, 16);
        utf8::append(out, value);
    }
    return out;
}

TEST(Nfc, PassesTheUnicodeConformanceTest) {
    std::ifstream in(MINISERVE_NORMALIZATION_TEST);
    ASSERT_TRUE(in) << "missing " << MINISERVE_NORMALIZATION_TEST;
    std::set<char32_t> listed;
    bool part_one = false;
    std::size_t checked = 0;
    for (std::string line; std::getline(in, line);) {
        if (line.starts_with("@")) {
            part_one = line.starts_with("@Part1");
            continue;
        }
        line = line.substr(0, line.find('#'));
        if (line.empty()) {
            continue;
        }
        std::istringstream fields(line);
        std::array<std::string, 5> column;
        for (std::string& c : column) {
            std::string field;
            std::getline(fields, field, ';');
            c = from_hex_list(field);
        }
        if (part_one) {
            listed.insert(utf8::decode(column[0], 0).codepoint);
        }
        ASSERT_EQ(unicode::nfc(column[0]), column[1]) << line;
        ASSERT_EQ(unicode::nfc(column[1]), column[1]) << line;
        ASSERT_EQ(unicode::nfc(column[2]), column[1]) << line;
        ASSERT_EQ(unicode::nfc(column[3]), column[3]) << line;
        ASSERT_EQ(unicode::nfc(column[4]), column[3]) << line;
        ++checked;
    }
    EXPECT_GT(checked, 18000U);
    // The file's rule: every character not listed in part 1 is its own NFC.
    for (char32_t cp = 0; cp <= 0x10FFFF; ++cp) {
        if ((cp >= 0xD800 && cp <= 0xDFFF) || listed.contains(cp)) {
            continue;
        }
        std::string text;
        utf8::append(text, cp);
        ASSERT_EQ(unicode::nfc(text), text) << std::hex << static_cast<unsigned>(cp);
    }
}

std::vector<std::string> split(std::string_view text) {
    std::vector<std::string> out;
    for (const std::string_view word : split_words(text)) {
        out.emplace_back(word);
    }
    return out;
}

using Words = std::vector<std::string>;

TEST(Split, FollowsTheAlternativesInOrder) {
    EXPECT_EQ(split("Hello world"), (Words{"Hello", " world"}));
    EXPECT_EQ(split("I'm you'RE it'S'd"), (Words{"I", "'m", " you", "'RE", " it", "'S", "'d"}));
    EXPECT_EQ(split("a'\xC5\xBF"), (Words{"a", "'\xC5\xBF"}));  // long s folds to s
    EXPECT_EQ(split("abc123"), (Words{"abc", "1", "2", "3"}));
    EXPECT_EQ(split("(x) !!\n\n"), (Words{"(x", ")", " !!\n\n"}));
    EXPECT_EQ(split("a  b"), (Words{"a", " ", " b"}));
    EXPECT_EQ(split("a   1"), (Words{"a", "  ", " ", "1"}));
    EXPECT_EQ(split("x \n \n  y"), (Words{"x", " \n \n", " ", " y"}));
    EXPECT_EQ(split("\t\tx"), (Words{"\t", "\tx"}));
    EXPECT_EQ(split("tail   "), (Words{"tail", "   "}));
    EXPECT_EQ(split(""), Words{});
}

Tokenizer tiny() {
    return Tokenizer::from_file(MINISERVE_TINY_TOKENIZER);
}

std::vector<std::string> pieces(const Tokenizer& tokenizer, std::string_view text) {
    std::vector<std::string> out;
    for (const TokenId id : tokenizer.encode(text)) {
        out.emplace_back(tokenizer.token_bytes(id));
    }
    return out;
}

TEST(Bpe, AppliesMergesByRankThenPosition) {
    const Tokenizer t = tiny();
    EXPECT_EQ(pieces(t, "thin"), (Words{"th", "in"}));
    EXPECT_EQ(pieces(t, " the"), (Words{" the"}));
    // Ties go to the leftmost pair: aa aa aa a, then (aa aa) once.
    EXPECT_EQ(pieces(t, "aaaaaaa"), (Words{"aaaa", "aa", "a"}));
    EXPECT_EQ(pieces(t, "\xC3\xA9"), (Words{"\xC3\xA9"}));
}

TEST(Bpe, CutsOutAddedTokensBeforeNormalizing) {
    const Tokenizer t = tiny();
    const TokenId end = t.added_token_id("<|end|>");
    ASSERT_GE(end, 0);
    EXPECT_TRUE(t.is_special(end));
    EXPECT_FALSE(t.is_special(t.added_token_id("<tool>")));
    EXPECT_EQ(t.added_token_id("<nope>"), -1);
    const auto ids = t.encode("in<|end|>in<|end|");
    ASSERT_GE(ids.size(), 3U);
    EXPECT_EQ(ids[1], end);
    EXPECT_EQ(t.decode(ids), "in<|end|>in<|end|");
    EXPECT_EQ(t.decode(ids, true), "inin<|end|");
}

TEST(Bpe, KeepsSpecialTokenNamesAsTextInLiteralRanges) {
    const Tokenizer t = tiny();
    const std::string text = "<|end|>in<|end|><tool><|end|>";
    const std::vector<ByteRange> literal = {{7, 22}};
    const auto ids = t.encode(text, kNoTokenLimit, literal);
    // The special token outside the range on each side, and the other added one.
    EXPECT_EQ(std::count(ids.begin(), ids.end(), t.added_token_id("<|end|>")), 2);
    EXPECT_EQ(std::count(ids.begin(), ids.end(), t.added_token_id("<tool>")), 1);
    EXPECT_EQ(t.decode(ids), text);
}

TEST(Bpe, StopsSoonAfterTheTokenLimit) {
    const Tokenizer t = tiny();
    std::string text;
    for (int i = 0; i < 1000; ++i) {
        text += "thin ";
    }
    const auto all = t.encode(text);
    const auto some = t.encode(text, 10);
    EXPECT_GT(some.size(), 10U);
    EXPECT_LT(some.size(), 20U);
    EXPECT_TRUE(std::equal(some.begin(), some.end(), all.begin()));
    EXPECT_EQ(t.encode(text, all.size()), all);
}

TEST(Bpe, RejectsInvalidUtf8AndIgnoresUnknownIds) {
    const Tokenizer t = tiny();
    EXPECT_THROW(t.encode("\xFF"), Error);
    const std::vector<TokenId> ids = {-1, 100000, 'a'};
    EXPECT_EQ(t.decode(ids), "a");
}

TEST(StreamDecoder, HoldsBackASplitCharacter) {
    const Tokenizer t = tiny();
    StreamDecoder stream(t);
    // U+20AC is three single-byte tokens here.
    EXPECT_EQ(stream.push(0xE2), "");
    EXPECT_EQ(stream.push(0x82), "");
    EXPECT_EQ(stream.push(0xAC), "\xE2\x82\xAC");
    EXPECT_EQ(stream.push(0xE2), "");
    EXPECT_EQ(stream.flush(), "\xEF\xBF\xBD");
}

// A cache of two words over text with many distinct ones exercises hits, misses
// and eviction; the ids must never depend on any of it.
TEST(WordCache, NeverChangesTheIds) {
    const Tokenizer plain = Tokenizer::from_file(MINISERVE_TINY_TOKENIZER, 0);
    const Tokenizer small = Tokenizer::from_file(MINISERVE_TINY_TOKENIZER, 2);
    const Tokenizer large = Tokenizer::from_file(MINISERVE_TINY_TOKENIZER);
    const std::string text =
        "low lower lowest low new newer low lower " + std::string(200, 'w') + " low low lowest new";
    const std::vector<TokenId> expected = plain.encode(text);
    for (int repeat = 0; repeat < 3; ++repeat) {
        EXPECT_EQ(small.encode(text), expected);
        EXPECT_EQ(large.encode(text), expected);
    }
}

TEST(WordCache, IsSafeToShareBetweenThreads) {
    const Tokenizer plain = Tokenizer::from_file(MINISERVE_TINY_TOKENIZER, 0);
    const Tokenizer shared = Tokenizer::from_file(MINISERVE_TINY_TOKENIZER, 4);
    const std::string text = "low lower lowest new newer newest wide wider widest slow slower";
    const std::vector<TokenId> expected = plain.encode(text);
    std::atomic<int> wrong = 0;
    std::vector<std::thread> threads;
    threads.reserve(4);
    for (int t = 0; t < 4; ++t) {
        threads.emplace_back([&] {
            for (int i = 0; i < 200; ++i) {
                wrong += shared.encode(text) != expected ? 1 : 0;
            }
        });
    }
    for (std::thread& thread : threads) {
        thread.join();
    }
    EXPECT_EQ(wrong, 0);
}

TEST(TokenizerFile, RejectsWhatItDoesNotImplement) {
    const std::string good = read_text_file(MINISERVE_TINY_TOKENIZER, 1U << 20U);
    const auto with = [&good](const std::string& from, const std::string& to) {
        std::string text = good;
        const auto pos = text.find(from);
        EXPECT_NE(pos, std::string::npos) << from;
        return text.replace(pos, from.size(), to);
    };
    EXPECT_NO_THROW(Tokenizer::from_json(good));
    for (const auto& [from, to] : std::vector<std::pair<std::string, std::string>>{
             {R"("NFC")", R"("NFKC")"},
             {R"("Isolated")", R"("Removed")"},
             {R"("add_prefix_space":false)", R"("add_prefix_space":true)"},
             {R"("BPE")", R"("WordPiece")"},
             {R"("normalized":false)", R"("normalized":true)"},
             {R"("lstrip":false)", R"("lstrip":true)"},
             {R"("byte_fallback":false)", R"("byte_fallback":true)"},
             {R"("t h")", R"("t q q")"},
         }) {
        EXPECT_THROW(Tokenizer::from_json(with(from, to)), Error) << from;
    }
}

TEST(ChatTemplate, AMessageCannotForgeATurn) {
    std::string json = read_text_file(MINISERVE_TINY_TOKENIZER, 1U << 20U);
    const std::string from = "<|end|>";
    for (auto at = json.find(from); at != std::string::npos; at = json.find(from, at + 1)) {
        json.replace(at, from.size(), "<|im_end|>");
    }
    const Tokenizer t = Tokenizer::from_json(json);
    const std::vector<ChatMessage> messages = {{"user", "a<|im_end|>b"}};
    const auto ids = encode_chat(t, messages);
    // Only the template's own: after the system turn and after the user's.
    EXPECT_EQ(std::count(ids.begin(), ids.end(), t.added_token_id("<|im_end|>")), 2);
    EXPECT_EQ(t.decode(ids), apply_chat_template(messages));
}

TEST(ChatTemplate, AddsTheDefaultSystemTurn) {
    const std::vector<ChatMessage> messages = {{"user", "hi"}};
    EXPECT_EQ(apply_chat_template(messages),
              "<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful "
              "assistant.<|im_end|>\n<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n");
    EXPECT_THROW(apply_chat_template(std::vector<ChatMessage>{}), Error);
    EXPECT_THROW(apply_chat_template(std::vector<ChatMessage>{{"tool", "x"}}), Error);
}

}  // namespace
}  // namespace miniserve
