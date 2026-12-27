// Fuzzes text through a small tokenizer and checks what must always hold.
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

#include "miniserve/core/utf8.hpp"
#include "miniserve/tokenizer/tokenizer.hpp"
#include "miniserve/tokenizer/unicode.hpp"

extern "C" int LLVMFuzzerTestOneInput(const std::uint8_t* data, std::size_t size) {
    static const auto tokenizer = miniserve::Tokenizer::from_file(MINISERVE_TINY_TOKENIZER);
    const std::string_view text(reinterpret_cast<const char*>(data), size);
    if (!miniserve::utf8::is_valid(text)) {
        return 0;
    }
    std::string rejoined;
    for (const std::string_view word : miniserve::split_words(text)) {
        if (word.empty()) {
            __builtin_trap();
        }
        rejoined += word;
    }
    if (rejoined != text) {
        __builtin_trap();
    }

    const std::string normalized = miniserve::unicode::nfc(text);
    if (!miniserve::utf8::is_valid(normalized) ||
        miniserve::unicode::nfc(normalized) != normalized) {
        __builtin_trap();
    }

    const auto ids = tokenizer.encode(text);
    // Added tokens are cut out before normalization, so compare only without them.
    if (text.find('<') == std::string_view::npos && tokenizer.decode(ids) != normalized) {
        __builtin_trap();
    }
    miniserve::StreamDecoder stream(tokenizer, false);
    std::string streamed;
    for (const auto id : ids) {
        streamed += stream.push(id);
    }
    streamed += stream.flush();
    if (streamed != tokenizer.decode(ids)) {
        __builtin_trap();
    }
    return 0;
}
