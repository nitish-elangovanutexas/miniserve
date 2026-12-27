#pragma once

#include <string>
#include <string_view>

namespace miniserve::unicode {

bool is_letter(char32_t cp) noexcept;  // \p{L}
bool is_number(char32_t cp) noexcept;  // \p{N}
bool is_space(char32_t cp) noexcept;   // \s, i.e. the White_Space property

/// Normalization Form C of valid UTF-8 text.
std::string nfc(std::string_view text);

}  // namespace miniserve::unicode
