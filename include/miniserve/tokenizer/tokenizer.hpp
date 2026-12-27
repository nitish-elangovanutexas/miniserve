#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "miniserve/loader/config.hpp"

namespace miniserve {

class WordCache;

/// A half-open range of bytes of a text.
struct ByteRange {
    std::size_t begin = 0;
    std::size_t end = 0;
};

/// No limit on the number of tokens encode() returns.
inline constexpr std::size_t kNoTokenLimit = static_cast<std::size_t>(-1);

/// Words remembered by default, so that repeated words skip the merge loop.
inline constexpr std::size_t kDefaultWordCacheEntries = 1U << 16U;

/// The Qwen2 tokenizer: added-token extraction, NFC, the word-splitting regex and
/// byte-level BPE, matching Hugging Face `tokenizers` id for id. Safe to share
/// between threads: the only thing encoding changes is an internal cache.
class Tokenizer {
public:
    /// Parses a `tokenizer.json`. Throws Error(unsupported) for any component or
    /// option this implementation does not reproduce exactly.
    static Tokenizer from_json(std::string_view json_text,
                               std::size_t word_cache_entries = kDefaultWordCacheEntries);
    static Tokenizer from_file(const std::string& path,
                               std::size_t word_cache_entries = kDefaultWordCacheEntries);

    Tokenizer(Tokenizer&&) noexcept;
    Tokenizer& operator=(Tokenizer&&) noexcept;
    ~Tokenizer();

    /// Throws Error(invalid_argument) if `text` is not valid UTF-8.
    ///
    /// Stops early once there are more than `max_tokens` ids, so that a caller
    /// that will refuse such a text does not pay for all of it. Inside the
    /// `literal` ranges, which are in order and do not overlap, the name of a
    /// special token is ordinary text.
    std::vector<TokenId> encode(std::string_view text, std::size_t max_tokens = kNoTokenLimit,
                                std::span<const ByteRange> literal = {}) const;

    /// Unknown ids are ignored. Invalid UTF-8 (a character cut between tokens)
    /// becomes U+FFFD.
    std::string decode(std::span<const TokenId> ids, bool skip_special = false) const;

    /// The raw bytes a token stands for; empty for unknown ids.
    std::string_view token_bytes(TokenId id) const noexcept;
    bool is_special(TokenId id) const noexcept;
    /// Id of an added token such as <|im_end|>, or -1.
    TokenId added_token_id(std::string_view content) const noexcept;
    /// One past the largest id.
    std::size_t vocab_size() const noexcept { return bytes_.size(); }

private:
    struct Merge {
        std::uint32_t rank;
        TokenId result;
    };
    struct AddedToken {
        std::string content;
        TokenId id;
    };

    Tokenizer();
    void encode_segment(std::string_view segment, std::size_t max_tokens,
                        std::vector<TokenId>& out) const;
    void encode_word(std::string_view word, std::vector<TokenId>& out) const;
    void merge_word(std::string_view word, std::vector<TokenId>& out) const;

    std::vector<std::string> bytes_;  // indexed by id
    std::vector<bool> special_;
    std::unordered_map<std::uint64_t, Merge> merges_;
    std::array<TokenId, 256> byte_ids_{};
    std::vector<AddedToken> added_;  // longest first
    std::array<bool, 256> added_first_byte_{};
    std::unique_ptr<WordCache> cache_;
};

/// Splits valid UTF-8 the way the Qwen2 pre-tokenizer regex does. The pieces
/// concatenate back to the input.
std::vector<std::string_view> split_words(std::string_view text);

/// Turns a stream of token ids into UTF-8 text, holding back a character until
/// all of its bytes have arrived. The pieces concatenate to decode() of all ids.
class StreamDecoder {
public:
    explicit StreamDecoder(const Tokenizer& tokenizer, bool skip_special = true)
        : tokenizer_(&tokenizer), skip_special_(skip_special) {}

    std::string push(TokenId id);
    /// Whatever is still held back, at the end of generation.
    std::string flush();

private:
    const Tokenizer* tokenizer_;
    bool skip_special_;
    std::string pending_;
};

struct ChatMessage {
    std::string role;  // "system", "user" or "assistant"
    std::string content;
};

/// Qwen's ChatML template (without tool calling). As in Hugging Face, special
/// token text inside a message is not escaped. `contents`, if given, receives
/// where each message's content is in the result.
std::string apply_chat_template(std::span<const ChatMessage> messages,
                                bool add_generation_prompt = true,
                                std::vector<ByteRange>* contents = nullptr);

/// The ids of a chat, ready for generation. Unlike encoding the template's text,
/// a message cannot forge turns: "<|im_end|>" written inside it stays text.
std::vector<TokenId> encode_chat(const Tokenizer& tokenizer, std::span<const ChatMessage> messages,
                                 std::size_t max_tokens = kNoTokenLimit);

}  // namespace miniserve
