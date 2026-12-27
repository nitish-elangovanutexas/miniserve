#include "miniserve/core/utf8.hpp"

namespace miniserve::utf8 {
namespace {

std::uint8_t byte_at(std::string_view text, std::size_t pos) noexcept {
    return static_cast<std::uint8_t>(text[pos]);
}

bool is_continuation(std::uint8_t b) noexcept {
    return (b & 0xC0U) == 0x80U;
}

// What a lead byte promises: total length and the range allowed for the second
// byte (narrower than 80..BF where overlongs or surrogates must be excluded).
struct Lead {
    std::uint32_t length;
    std::uint8_t second_min;
    std::uint8_t second_max;
};

Lead classify(std::uint8_t b) noexcept {
    if (b < 0x80U) {
        return {1, 0, 0};
    }
    if (b >= 0xC2U && b <= 0xDFU) {
        return {2, 0x80, 0xBF};
    }
    if (b == 0xE0U) {
        return {3, 0xA0, 0xBF};
    }
    if (b == 0xEDU) {
        return {3, 0x80, 0x9F};
    }
    if (b >= 0xE1U && b <= 0xEFU) {
        return {3, 0x80, 0xBF};
    }
    if (b == 0xF0U) {
        return {4, 0x90, 0xBF};
    }
    if (b >= 0xF1U && b <= 0xF3U) {
        return {4, 0x80, 0xBF};
    }
    if (b == 0xF4U) {
        return {4, 0x80, 0x8F};
    }
    return {0, 0, 0};
}

// Number of bytes at `pos` that still form the start of a valid sequence.
std::uint32_t valid_subpart(std::string_view text, std::size_t pos, const Lead& lead) noexcept {
    std::uint32_t n = 1;
    while (n < lead.length && pos + n < text.size()) {
        const std::uint8_t b = byte_at(text, pos + n);
        const bool ok =
            n == 1 ? (b >= lead.second_min && b <= lead.second_max) : is_continuation(b);
        if (!ok) {
            break;
        }
        ++n;
    }
    return n;
}

}  // namespace

Decoded decode(std::string_view text, std::size_t pos) noexcept {
    if (pos >= text.size()) {
        return {};
    }
    const std::uint8_t first = byte_at(text, pos);
    const Lead lead = classify(first);
    if (lead.length == 0 || valid_subpart(text, pos, lead) != lead.length) {
        return {};
    }
    if (lead.length == 1) {
        return {first, 1};
    }
    char32_t cp = first & (0x7FU >> lead.length);
    for (std::uint32_t i = 1; i < lead.length; ++i) {
        cp = (cp << 6U) | (byte_at(text, pos + i) & 0x3FU);
    }
    return {cp, lead.length};
}

bool is_valid(std::string_view text) noexcept {
    for (std::size_t pos = 0; pos < text.size();) {
        const Decoded d = decode(text, pos);
        if (d.length == 0) {
            return false;
        }
        pos += d.length;
    }
    return true;
}

void append(std::string& out, char32_t cp) {
    const auto push = [&out](char32_t b) { out.push_back(static_cast<char>(b)); };
    if (cp < 0x80) {
        push(cp);
    } else if (cp < 0x800) {
        push(0xC0U | (cp >> 6U));
        push(0x80U | (cp & 0x3FU));
    } else if (cp < 0x10000) {
        push(0xE0U | (cp >> 12U));
        push(0x80U | ((cp >> 6U) & 0x3FU));
        push(0x80U | (cp & 0x3FU));
    } else {
        push(0xF0U | (cp >> 18U));
        push(0x80U | ((cp >> 12U) & 0x3FU));
        push(0x80U | ((cp >> 6U) & 0x3FU));
        push(0x80U | (cp & 0x3FU));
    }
}

std::string to_valid(std::string_view bytes) {
    std::string out;
    out.reserve(bytes.size());
    for (std::size_t pos = 0; pos < bytes.size();) {
        const Lead lead = classify(byte_at(bytes, pos));
        const std::uint32_t n = lead.length == 0 ? 1 : valid_subpart(bytes, pos, lead);
        if (n == lead.length) {
            out.append(bytes.substr(pos, n));
        } else {
            append(out, 0xFFFD);
        }
        pos += n;
    }
    return out;
}

std::size_t complete_prefix_length(std::string_view bytes) noexcept {
    // Only the last three bytes can belong to an unfinished character.
    const std::size_t size = bytes.size();
    for (std::size_t back = 1; back <= 3 && back <= size; ++back) {
        const std::size_t pos = size - back;
        const std::uint8_t b = byte_at(bytes, pos);
        if (is_continuation(b)) {
            continue;
        }
        const Lead lead = classify(b);
        if (lead.length > back && valid_subpart(bytes, pos, lead) == back) {
            return pos;
        }
        break;
    }
    return size;
}

}  // namespace miniserve::utf8
