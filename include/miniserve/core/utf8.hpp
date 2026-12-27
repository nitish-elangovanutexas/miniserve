#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

namespace miniserve::utf8 {

struct Decoded {
    char32_t codepoint = 0;
    std::uint32_t length = 0;  // bytes consumed; 0 means the bytes at this position are invalid
};

/// Decodes the scalar value starting at `pos`. Rejects overlong forms, surrogates
/// and values above U+10FFFF.
Decoded decode(std::string_view text, std::size_t pos) noexcept;

bool is_valid(std::string_view text) noexcept;

/// Appends the UTF-8 encoding of a scalar value.
void append(std::string& out, char32_t cp);

/// Replaces each maximal invalid subpart with U+FFFD, matching Rust's
/// `String::from_utf8_lossy` (which the reference tokenizer uses when decoding).
std::string to_valid(std::string_view bytes);

/// Length of the prefix of `bytes` that does not end in the middle of a
/// character. Used to stream text that arrives one token at a time.
std::size_t complete_prefix_length(std::string_view bytes) noexcept;

}  // namespace miniserve::utf8
