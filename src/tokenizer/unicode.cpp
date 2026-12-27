#include "miniserve/tokenizer/unicode.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <iterator>
#include <vector>

#include "miniserve/core/utf8.hpp"

namespace miniserve::unicode {
namespace {

struct CodepointRange {
    char32_t first;
    char32_t last;
};
struct CombiningRange {
    char32_t first;
    char32_t last;
    std::uint8_t combining_class;
};
struct Decomposition {
    char32_t codepoint;
    std::uint16_t offset;
    std::uint16_t length;
};
struct Composition {
    char32_t first;
    char32_t second;
    char32_t composed;
};

#include "unicode_tables.inc"

// Hangul syllables compose and decompose arithmetically (Unicode chapter 3.12).
constexpr char32_t kSBase = 0xAC00;
constexpr char32_t kLBase = 0x1100;
constexpr char32_t kVBase = 0x1161;
constexpr char32_t kTBase = 0x11A7;
constexpr char32_t kLCount = 19;
constexpr char32_t kVCount = 21;
constexpr char32_t kTCount = 28;
constexpr char32_t kSCount = kLCount * kVCount * kTCount;

// Every character below this is unchanged by NFC in any context.
constexpr char32_t kFirstNormalizable = 0x300;

template <typename Range, std::size_t kSize>
const Range* find_range(const std::array<Range, kSize>& ranges, char32_t cp) noexcept {
    const auto* const it =
        std::upper_bound(ranges.begin(), ranges.end(), cp,
                         [](char32_t value, const Range& r) { return value < r.first; });
    if (it == ranges.begin()) {
        return nullptr;
    }
    const Range& candidate = *std::prev(it);
    return cp <= candidate.last ? &candidate : nullptr;
}

std::uint8_t combining_class(char32_t cp) noexcept {
    const CombiningRange* r = find_range(kCombiningRanges, cp);
    return r != nullptr ? r->combining_class : 0;
}

void decompose(char32_t cp, std::vector<char32_t>& out) {
    if (cp >= kSBase && cp < kSBase + kSCount) {
        const char32_t index = cp - kSBase;
        out.push_back(kLBase + index / (kVCount * kTCount));
        out.push_back(kVBase + (index % (kVCount * kTCount)) / kTCount);
        if (index % kTCount != 0) {
            out.push_back(kTBase + index % kTCount);
        }
        return;
    }
    const auto* const it = std::lower_bound(
        kDecompositions.begin(), kDecompositions.end(), cp,
        [](const Decomposition& d, char32_t value) { return d.codepoint < value; });
    if (it != kDecompositions.end() && it->codepoint == cp) {
        const auto* const first = kDecompositionPool.begin() + it->offset;
        out.insert(out.end(), first, first + it->length);
        return;
    }
    out.push_back(cp);
}

// The composed form of a pair, or 0 if the pair does not compose.
char32_t compose_pair(char32_t a, char32_t b) noexcept {
    if (a >= kLBase && a < kLBase + kLCount && b >= kVBase && b < kVBase + kVCount) {
        return kSBase + ((a - kLBase) * kVCount + (b - kVBase)) * kTCount;
    }
    if (a >= kSBase && a < kSBase + kSCount && (a - kSBase) % kTCount == 0 && b > kTBase &&
        b < kTBase + kTCount) {
        return a + (b - kTBase);
    }
    const auto* it =
        std::lower_bound(std::begin(kCompositions), std::end(kCompositions), Composition{a, b, 0},
                         [](const Composition& x, const Composition& y) {
                             return x.first != y.first ? x.first < y.first : x.second < y.second;
                         });
    if (it != kCompositions.end() && it->first == a && it->second == b) {
        return it->composed;
    }
    return 0;
}

// Sorts each run of combining marks by combining class, keeping equal ones in order.
void reorder(std::vector<char32_t>& text) {
    for (std::size_t i = 0; i < text.size();) {
        if (combining_class(text[i]) == 0) {
            ++i;
            continue;
        }
        std::size_t end = i + 1;
        while (end < text.size() && combining_class(text[end]) != 0) {
            ++end;
        }
        std::stable_sort(
            text.begin() + static_cast<std::ptrdiff_t>(i),
            text.begin() + static_cast<std::ptrdiff_t>(end),
            [](char32_t a, char32_t b) { return combining_class(a) < combining_class(b); });
        i = end;
    }
}

// Canonical composition: each mark joins the last starter unless a mark between
// them has a class at least as high.
void compose(std::vector<char32_t>& text) {
    std::size_t out = 0;
    std::size_t starter = 0;
    bool have_starter = false;
    int last_class = 0;  // class of the last character kept after the starter
    for (const char32_t cp : text) {
        const int cls = combining_class(cp);
        if (have_starter) {
            const bool adjacent = out == starter + 1;
            if (adjacent || (last_class != 0 && last_class < cls)) {
                if (const char32_t composed = compose_pair(text[starter], cp); composed != 0) {
                    text[starter] = composed;
                    continue;
                }
            }
        }
        if (cls == 0) {
            starter = out;
            have_starter = true;
        }
        last_class = cls;
        text[out++] = cp;
    }
    text.resize(out);
}

}  // namespace

bool is_letter(char32_t cp) noexcept {
    if (cp < 128) {
        return (cp | 0x20U) >= 'a' && (cp | 0x20U) <= 'z';
    }
    return find_range(kLetterRanges, cp) != nullptr;
}

bool is_number(char32_t cp) noexcept {
    if (cp < 128) {
        return cp >= '0' && cp <= '9';
    }
    return find_range(kNumberRanges, cp) != nullptr;
}

bool is_space(char32_t cp) noexcept {
    return (cp >= 0x09 && cp <= 0x0D) || cp == 0x20 || cp == 0x85 || cp == 0xA0 || cp == 0x1680 ||
           (cp >= 0x2000 && cp <= 0x200A) || cp == 0x2028 || cp == 0x2029 || cp == 0x202F ||
           cp == 0x205F || cp == 0x3000;
}

std::string nfc(std::string_view text) {
    std::vector<char32_t> codepoints;
    bool needs_work = false;
    for (std::size_t pos = 0; pos < text.size();) {
        const utf8::Decoded d = utf8::decode(text, pos);
        // Callers validate first; an invalid byte is passed through unchanged.
        if (d.length == 0) {
            return std::string(text);
        }
        needs_work = needs_work || d.codepoint >= kFirstNormalizable;
        pos += d.length;
    }
    if (!needs_work) {
        return std::string(text);
    }
    codepoints.reserve(text.size());
    for (std::size_t pos = 0; pos < text.size();) {
        const utf8::Decoded d = utf8::decode(text, pos);
        decompose(d.codepoint, codepoints);
        pos += d.length;
    }
    reorder(codepoints);
    compose(codepoints);
    std::string out;
    out.reserve(text.size());
    for (const char32_t cp : codepoints) {
        utf8::append(out, cp);
    }
    return out;
}

}  // namespace miniserve::unicode
