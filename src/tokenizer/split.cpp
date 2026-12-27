// A hand-written matcher for the Qwen2 split pattern:
//
//   (?i:'s|'t|'re|'ve|'m|'ll|'d)        contraction
// | [^\r\n\p{L}\p{N}]?\p{L}+             word, with one leading non-letter
// | \p{N}                                single digit
// |  ?[^\s\p{L}\p{N}]+[\r\n]*           punctuation run
// | \s*[\r\n]+                           whitespace ending in a newline
// | \s+(?!\S)                            whitespace not followed by text
// | \s+
//
// Alternatives are tried in this order at each position, as a backtracking
// engine would. Together they match every character.

#include "miniserve/core/utf8.hpp"
#include "miniserve/tokenizer/tokenizer.hpp"
#include "miniserve/tokenizer/unicode.hpp"

namespace miniserve {
namespace {

struct Char {
    char32_t cp;
    std::size_t offset;  // byte offset in the text
};

// Case folding for the letters of the contractions. Unicode folds LATIN SMALL
// LETTER LONG S to 's', and so does the reference engine.
char32_t fold(char32_t cp) noexcept {
    if (cp >= 'A' && cp <= 'Z') {
        return cp + 32;
    }
    return cp == 0x17F ? U's' : cp;
}

bool is_newline(char32_t cp) noexcept {
    return cp == '\r' || cp == '\n';
}

bool is_other(char32_t cp) noexcept {
    return !unicode::is_space(cp) && !unicode::is_letter(cp) && !unicode::is_number(cp);
}

class Matcher {
public:
    explicit Matcher(const std::vector<Char>& text) : text_(text) {}

    // Index one past the match that starts at i.
    std::size_t match(std::size_t i) const {
        if (const std::size_t end = contraction(i); end != i) {
            return end;
        }
        const char32_t c = text_[i].cp;
        if (unicode::is_letter(c)) {
            return letters(i);
        }
        if (!is_newline(c) && !unicode::is_number(c) && letter_at(i + 1)) {
            return letters(i + 1);
        }
        if (unicode::is_number(c)) {
            return i + 1;
        }
        const std::size_t punctuation = (c == ' ' && other_at(i + 1)) ? i + 1 : i;
        if (other_at(punctuation)) {
            std::size_t end = punctuation;
            while (other_at(end)) {
                ++end;
            }
            while (end < size() && is_newline(text_[end].cp)) {
                ++end;
            }
            return end;
        }
        return whitespace(i);
    }

private:
    std::size_t size() const { return text_.size(); }
    bool letter_at(std::size_t i) const { return i < size() && unicode::is_letter(text_[i].cp); }
    bool other_at(std::size_t i) const { return i < size() && is_other(text_[i].cp); }

    std::size_t letters(std::size_t i) const {
        while (letter_at(i)) {
            ++i;
        }
        return i;
    }

    std::size_t contraction(std::size_t i) const {
        if (text_[i].cp != '\'' || i + 1 >= size()) {
            return i;
        }
        const char32_t a = fold(text_[i + 1].cp);
        if (a == 's' || a == 't') {
            return i + 2;
        }
        const char32_t b = i + 2 < size() ? fold(text_[i + 2].cp) : 0;
        if ((a == 'r' && b == 'e') || (a == 'v' && b == 'e')) {
            return i + 3;
        }
        if (a == 'm') {
            return i + 2;
        }
        if (a == 'l' && b == 'l') {
            return i + 3;
        }
        return a == 'd' ? i + 2 : i;
    }

    std::size_t whitespace(std::size_t i) const {
        std::size_t end = i;
        std::size_t after_newline = i;
        while (end < size() && unicode::is_space(text_[end].cp)) {
            if (is_newline(text_[end].cp)) {
                after_newline = end + 1;
            }
            ++end;
        }
        if (after_newline != i) {
            return after_newline;
        }
        // Leave the last space of a run to the word or punctuation that follows.
        if (end < size() && end - i >= 2) {
            return end - 1;
        }
        return end;
    }

    const std::vector<Char>& text_;
};

}  // namespace

std::vector<std::string_view> split_words(std::string_view text) {
    std::vector<Char> chars;
    chars.reserve(text.size());
    for (std::size_t pos = 0; pos < text.size();) {
        const utf8::Decoded d = utf8::decode(text, pos);
        if (d.length == 0) {
            chars.push_back({0xFFFD, pos});
            ++pos;
            continue;
        }
        chars.push_back({d.codepoint, pos});
        pos += d.length;
    }

    const Matcher matcher(chars);
    std::vector<std::string_view> words;
    for (std::size_t i = 0; i < chars.size();) {
        const std::size_t end = matcher.match(i);
        const std::size_t begin_byte = chars[i].offset;
        const std::size_t end_byte = end < chars.size() ? chars[end].offset : text.size();
        words.push_back(text.substr(begin_byte, end_byte - begin_byte));
        i = end;
    }
    return words;
}

}  // namespace miniserve
