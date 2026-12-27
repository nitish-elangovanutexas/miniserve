#include "miniserve/tokenizer/tokenizer.hpp"

#include <algorithm>
#include <functional>
#include <mutex>
#include <queue>
#include <shared_mutex>

#include "miniserve/core/error.hpp"
#include "miniserve/core/json.hpp"
#include "miniserve/core/mapped_file.hpp"
#include "miniserve/core/utf8.hpp"
#include "miniserve/tokenizer/unicode.hpp"

namespace miniserve {

// Token ids of words already merged. It is emptied when full, which bounds its
// memory and lets it recover from a run of words that never repeat.
class WordCache {
public:
    // Longer words are rare and would let one entry grow without limit.
    static constexpr std::size_t kMaxWordBytes = 64;

    explicit WordCache(std::size_t capacity) : capacity_(capacity) {}

    bool find(std::string_view word, std::vector<TokenId>& out) const {
        const std::shared_lock lock(mutex_);
        const auto it = entries_.find(word);
        if (it == entries_.end()) {
            return false;
        }
        out.insert(out.end(), it->second.begin(), it->second.end());
        return true;
    }

    void insert(std::string_view word, std::span<const TokenId> ids) {
        const std::unique_lock lock(mutex_);
        if (entries_.size() >= capacity_) {
            entries_.clear();
        }
        entries_.try_emplace(std::string(word), ids.begin(), ids.end());
    }

private:
    struct Hash {
        using is_transparent = void;
        std::size_t operator()(std::string_view text) const noexcept {
            return std::hash<std::string_view>{}(text);
        }
    };

    std::size_t capacity_;
    mutable std::shared_mutex mutex_;
    std::unordered_map<std::string, std::vector<TokenId>, Hash, std::equal_to<>> entries_;
};

namespace {

constexpr std::size_t kMaxFileBytes = 64U << 20U;
constexpr std::int64_t kMaxTokenId = 1 << 20;

constexpr std::string_view kSplitPattern =
    "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}|"
    " ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";

[[noreturn]] void invalid(const std::string& what) {
    throw Error(ErrorCode::invalid_format, "tokenizer: " + what);
}

void require(bool supported, const char* what) {
    if (!supported) {
        throw Error(ErrorCode::unsupported, std::string("tokenizer: unsupported ") + what);
    }
}

bool is_type(const json::Value& component, std::string_view type) {
    return component.is_object() && component.at("type").as_string() == type;
}

bool optional_false(const json::Value& object, std::string_view key) {
    const json::Value* v = object.find(key);
    return v == nullptr || v->is_null() || !v->as_bool();
}

bool optional_empty(const json::Value& object, std::string_view key) {
    const json::Value* v = object.find(key);
    return v == nullptr || v->is_null() || v->as_string().empty();
}

void check_pipeline(const json::Value& root) {
    require(is_type(root.at("normalizer"), "NFC"), "normalizer");

    const json::Value& pre = root.at("pre_tokenizer");
    require(is_type(pre, "Sequence"), "pre-tokenizer");
    const json::Array& steps = pre.at("pretokenizers").as_array();
    require(steps.size() == 2, "pre-tokenizer sequence");
    require(is_type(steps[0], "Split") && steps[0].at("behavior").as_string() == "Isolated" &&
                !steps[0].at("invert").as_bool() &&
                steps[0].at("pattern").at("Regex").as_string() == kSplitPattern,
            "split rule");
    require(is_type(steps[1], "ByteLevel") && !steps[1].at("add_prefix_space").as_bool() &&
                optional_false(steps[1], "use_regex"),
            "byte-level pre-tokenizer");

    require(is_type(root.at("decoder"), "ByteLevel"), "decoder");

    const json::Value& model = root.at("model");
    require(is_type(model, "BPE"), "model");
    const json::Value* dropout = model.find("dropout");
    const json::Value* unknown = model.find("unk_token");
    require(dropout == nullptr || dropout->is_null(), "BPE dropout");
    require(unknown == nullptr || unknown->is_null(), "unknown token");
    require(optional_empty(model, "continuing_subword_prefix"), "subword prefix");
    require(optional_empty(model, "end_of_word_suffix"), "word suffix");
    require(optional_false(model, "fuse_unk"), "fuse_unk");
    require(optional_false(model, "byte_fallback"), "byte_fallback");
    require(optional_false(model, "ignore_merges"), "ignore_merges");
}

// The GPT-2 convention that writes every byte as a printable character.
std::unordered_map<char32_t, char> byte_alphabet() {
    std::unordered_map<char32_t, char> map;
    char32_t next = 256;
    for (unsigned b = 0; b < 256; ++b) {
        const bool printable = (b >= '!' && b <= '~') || (b >= 0xA1 && b <= 0xAC) || (b >= 0xAE);
        map[printable ? static_cast<char32_t>(b) : next++] = static_cast<char>(b);
    }
    return map;
}

std::string to_bytes(std::string_view token, const std::unordered_map<char32_t, char>& alphabet) {
    std::string out;
    for (std::size_t pos = 0; pos < token.size();) {
        const utf8::Decoded d = utf8::decode(token, pos);
        const auto it = d.length != 0 ? alphabet.find(d.codepoint) : alphabet.end();
        if (it == alphabet.end()) {
            invalid("token outside the byte alphabet: " + std::string(token));
        }
        out.push_back(it->second);
        pos += d.length;
    }
    return out;
}

TokenId checked_id(const json::Value& value) {
    const std::int64_t id = value.as_int();
    if (id < 0 || id >= kMaxTokenId) {
        invalid("token id out of range");
    }
    return static_cast<TokenId>(id);
}

std::uint64_t pair_key(TokenId a, TokenId b) noexcept {
    return (static_cast<std::uint64_t>(a) << 32U) | static_cast<std::uint64_t>(b);
}

// A merge is written either as "a b" or as ["a", "b"].
std::pair<std::string, std::string> merge_parts(const json::Value& merge) {
    if (merge.is_array()) {
        const json::Array& parts = merge.as_array();
        if (parts.size() != 2) {
            invalid("merge must have two parts");
        }
        return {parts[0].as_string(), parts[1].as_string()};
    }
    const std::string& text = merge.as_string();
    const std::size_t space = text.find(' ');
    if (space == std::string::npos || text.find(' ', space + 1) != std::string::npos) {
        invalid("merge must have two parts");
    }
    return {text.substr(0, space), text.substr(space + 1)};
}

}  // namespace

Tokenizer::Tokenizer() = default;
Tokenizer::Tokenizer(Tokenizer&&) noexcept = default;
Tokenizer& Tokenizer::operator=(Tokenizer&&) noexcept = default;
Tokenizer::~Tokenizer() = default;

Tokenizer Tokenizer::from_file(const std::string& path, std::size_t word_cache_entries) {
    return from_json(read_text_file(path, kMaxFileBytes), word_cache_entries);
}

Tokenizer Tokenizer::from_json(std::string_view json_text, std::size_t word_cache_entries) {
    const json::Value root = json::parse(json_text);
    check_pipeline(root);
    const auto alphabet = byte_alphabet();

    Tokenizer t;
    const auto place = [&t](TokenId id, std::string bytes, bool special) {
        const auto index = static_cast<std::size_t>(id);
        if (index >= t.bytes_.size()) {
            t.bytes_.resize(index + 1);
            t.special_.resize(index + 1);
        }
        if (bytes.empty() || !t.bytes_[index].empty()) {
            invalid("empty token or duplicate id");
        }
        t.bytes_[index] = std::move(bytes);
        t.special_[index] = special;
    };

    std::unordered_map<std::string, TokenId> vocab;  // byte string -> id
    for (const json::Member& entry : root.at("model").at("vocab").as_object()) {
        const TokenId id = checked_id(entry.value);
        std::string bytes = to_bytes(entry.key, alphabet);
        if (!vocab.emplace(bytes, id).second) {
            invalid("duplicate token");
        }
        place(id, std::move(bytes), false);
    }

    for (unsigned b = 0; b < 256; ++b) {
        const auto it = vocab.find(std::string(1, static_cast<char>(b)));
        if (it == vocab.end()) {
            invalid("vocabulary lacks a single byte");
        }
        t.byte_ids_[b] = it->second;
    }

    std::uint32_t rank = 0;
    for (const json::Value& merge : root.at("model").at("merges").as_array()) {
        const auto [left, right] = merge_parts(merge);
        const std::string a = to_bytes(left, alphabet);
        const std::string b = to_bytes(right, alphabet);
        const auto ia = vocab.find(a);
        const auto ib = vocab.find(b);
        const auto joined = vocab.find(a + b);
        if (ia == vocab.end() || ib == vocab.end() || joined == vocab.end()) {
            invalid("merge refers to a token outside the vocabulary");
        }
        t.merges_[pair_key(ia->second, ib->second)] = {rank++, joined->second};
    }

    for (const json::Value& added : root.at("added_tokens").as_array()) {
        require(optional_false(added, "single_word") && optional_false(added, "lstrip") &&
                    optional_false(added, "rstrip") && optional_false(added, "normalized"),
                "added token option");
        const TokenId id = checked_id(added.at("id"));
        const std::string& content = added.at("content").as_string();
        place(id, content, added.at("special").as_bool());
        t.added_.push_back({content, id});
        t.added_first_byte_[static_cast<unsigned char>(content.front())] = true;
    }
    std::stable_sort(t.added_.begin(), t.added_.end(),
                     [](const AddedToken& x, const AddedToken& y) {
                         return x.content.size() > y.content.size();
                     });
    if (word_cache_entries > 0) {
        t.cache_ = std::make_unique<WordCache>(word_cache_entries);
    }
    return t;
}

std::vector<TokenId> Tokenizer::encode(std::string_view text, std::size_t max_tokens,
                                       std::span<const ByteRange> literal) const {
    if (!utf8::is_valid(text)) {
        throw Error(ErrorCode::invalid_argument, "tokenizer: input is not valid UTF-8");
    }
    std::vector<TokenId> out;
    std::size_t segment = 0;  // start of the text since the last added token
    std::size_t pos = 0;
    auto range = literal.begin();  // the first that does not end before pos
    while (pos < text.size() && out.size() <= max_tokens) {
        while (range != literal.end() && range->end <= pos) {
            ++range;
        }
        const bool as_text = range != literal.end() && range->begin <= pos;
        const AddedToken* found = nullptr;
        if (added_first_byte_[static_cast<unsigned char>(text[pos])]) {
            for (const AddedToken& token : added_) {  // longest first
                if (as_text && is_special(token.id)) {
                    continue;
                }
                if (text.substr(pos, token.content.size()) == token.content) {
                    found = &token;
                    break;
                }
            }
        }
        if (found == nullptr) {
            ++pos;
            continue;
        }
        encode_segment(text.substr(segment, pos - segment), max_tokens, out);
        out.push_back(found->id);
        pos += found->content.size();
        segment = pos;
    }
    encode_segment(text.substr(segment), max_tokens, out);
    return out;
}

void Tokenizer::encode_segment(std::string_view segment, std::size_t max_tokens,
                               std::vector<TokenId>& out) const {
    if (segment.empty() || out.size() > max_tokens) {
        return;
    }
    const std::string normalized = unicode::nfc(segment);
    for (const std::string_view word : split_words(normalized)) {
        encode_word(word, out);
        if (out.size() > max_tokens) {
            return;
        }
    }
}

void Tokenizer::encode_word(std::string_view word, std::vector<TokenId>& out) const {
    if (cache_ == nullptr || word.size() > WordCache::kMaxWordBytes) {
        merge_word(word, out);
        return;
    }
    if (cache_->find(word, out)) {
        return;
    }
    const std::size_t first = out.size();
    merge_word(word, out);
    cache_->insert(word, std::span<const TokenId>(out).subspan(first));
}

// Byte-level BPE: repeatedly join the adjacent pair with the lowest merge rank,
// leftmost first, using a heap over a linked list of symbols.
void Tokenizer::merge_word(std::string_view word, std::vector<TokenId>& out) const {
    constexpr std::int32_t kNone = -1;
    struct Symbol {
        TokenId id;
        std::int32_t prev;
        std::int32_t next;
    };
    struct Candidate {
        std::uint32_t rank;
        std::int32_t left;
        TokenId result;
        bool operator>(const Candidate& other) const {
            return rank != other.rank ? rank > other.rank : left > other.left;
        }
    };

    const auto n = static_cast<std::int32_t>(word.size());
    std::vector<Symbol> symbols(word.size());
    for (std::int32_t i = 0; i < n; ++i) {
        const auto byte = static_cast<unsigned char>(word[static_cast<std::size_t>(i)]);
        symbols[static_cast<std::size_t>(i)] = {byte_ids_[byte], i - 1, i + 1 < n ? i + 1 : kNone};
    }

    std::priority_queue<Candidate, std::vector<Candidate>, std::greater<>> heap;
    const auto at = [&symbols](std::int32_t i) -> Symbol& {
        return symbols[static_cast<std::size_t>(i)];
    };
    const auto consider = [&](std::int32_t left) {
        const std::int32_t right = at(left).next;
        if (right == kNone) {
            return;
        }
        const auto it = merges_.find(pair_key(at(left).id, at(right).id));
        if (it != merges_.end()) {
            heap.push({it->second.rank, left, it->second.result});
        }
    };
    for (std::int32_t i = 0; i < n; ++i) {
        consider(i);
    }

    while (!heap.empty()) {
        const Candidate best = heap.top();
        heap.pop();
        Symbol& left = at(best.left);
        // Stale entries: the symbol was absorbed, or a neighbour changed.
        if (left.id < 0 || left.next == kNone) {
            continue;
        }
        Symbol& right = at(left.next);
        const auto it = merges_.find(pair_key(left.id, right.id));
        if (it == merges_.end() || it->second.rank != best.rank) {
            continue;
        }
        left.id = best.result;
        left.next = right.next;
        right.id = kNone;
        if (left.next != kNone) {
            at(left.next).prev = best.left;
        }
        consider(best.left);
        if (left.prev != kNone) {
            consider(left.prev);
        }
    }

    for (std::int32_t i = n > 0 ? 0 : kNone; i != kNone; i = at(i).next) {
        out.push_back(at(i).id);
    }
}

std::string_view Tokenizer::token_bytes(TokenId id) const noexcept {
    if (id < 0 || static_cast<std::size_t>(id) >= bytes_.size()) {
        return {};
    }
    return bytes_[static_cast<std::size_t>(id)];
}

bool Tokenizer::is_special(TokenId id) const noexcept {
    return id >= 0 && static_cast<std::size_t>(id) < special_.size() &&
           special_[static_cast<std::size_t>(id)];
}

TokenId Tokenizer::added_token_id(std::string_view content) const noexcept {
    for (const AddedToken& token : added_) {
        if (token.content == content) {
            return token.id;
        }
    }
    return -1;
}

std::string Tokenizer::decode(std::span<const TokenId> ids, bool skip_special) const {
    std::string bytes;
    for (const TokenId id : ids) {
        if (!skip_special || !is_special(id)) {
            bytes += token_bytes(id);
        }
    }
    return utf8::to_valid(bytes);
}

std::string StreamDecoder::push(TokenId id) {
    if (!skip_special_ || !tokenizer_->is_special(id)) {
        pending_ += tokenizer_->token_bytes(id);
    }
    const std::size_t ready = utf8::complete_prefix_length(pending_);
    std::string out = utf8::to_valid(std::string_view(pending_).substr(0, ready));
    pending_.erase(0, ready);
    return out;
}

std::string StreamDecoder::flush() {
    std::string out = utf8::to_valid(pending_);
    pending_.clear();
    return out;
}

std::string apply_chat_template(std::span<const ChatMessage> messages, bool add_generation_prompt,
                                std::vector<ByteRange>* contents) {
    if (messages.empty()) {
        throw Error(ErrorCode::invalid_argument, "chat template: no messages");
    }
    std::string out;
    const auto turn = [&out](std::string_view role, std::string_view content) {
        out += "<|im_start|>";
        out += role;
        out += '\n';
        out += content;
        out += "<|im_end|>\n";
    };
    if (messages.front().role != "system") {
        turn("system", "You are Qwen, created by Alibaba Cloud. You are a helpful assistant.");
    }
    for (const ChatMessage& message : messages) {
        if (message.role != "system" && message.role != "user" && message.role != "assistant") {
            throw Error(ErrorCode::unsupported,
                        "chat template: unsupported role \"" + message.role + "\"");
        }
        turn(message.role, message.content);
        if (contents != nullptr) {
            const std::size_t end = out.size() - std::string_view("<|im_end|>\n").size();
            contents->push_back({end - message.content.size(), end});
        }
    }
    if (add_generation_prompt) {
        out += "<|im_start|>assistant\n";
    }
    return out;
}

std::vector<TokenId> encode_chat(const Tokenizer& tokenizer, std::span<const ChatMessage> messages,
                                 std::size_t max_tokens) {
    std::vector<ByteRange> contents;
    const std::string text = apply_chat_template(messages, true, &contents);
    return tokenizer.encode(text, max_tokens, contents);
}

}  // namespace miniserve
