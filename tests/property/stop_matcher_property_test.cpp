// Stop strings against arbitrary text cut at arbitrary points.

#include <gtest/gtest.h>
#include <rapidcheck/gtest.h>

#include <algorithm>
#include <string>
#include <vector>

#include "miniserve/core/utf8.hpp"
#include "miniserve/server/stop_matcher.hpp"

namespace miniserve {
namespace {

// Few letters, so that stop strings and their beginnings occur often.
rc::Gen<std::vector<std::string>> characters(std::size_t max) {
    return rc::gen::exec([max] {
        const auto count = *rc::gen::inRange<std::size_t>(0, max + 1);
        std::vector<std::string> out;
        for (std::size_t i = 0; i < count; ++i) {
            out.push_back(*rc::gen::element<std::string>("a", "b", "é"));
        }
        return out;
    });
}

std::string joined(const std::vector<std::string>& parts) {
    std::string out;
    for (const std::string& part : parts) {
        out += part;
    }
    return out;
}

RC_GTEST_PROP(StopMatcherProperty, OutputIsTheTextUpToAStop, ()) {
    const std::vector<std::string> letters = *characters(40);
    const std::string text = joined(letters);
    std::vector<std::string> stops;
    const auto stop_count = *rc::gen::inRange<std::size_t>(1, 4);
    for (std::size_t i = 0; i < stop_count; ++i) {
        stops.push_back(*rc::gen::element<std::string>("a", "b", "é") + joined(*characters(3)));
    }

    StopMatcher matcher(stops);
    std::string out;
    std::size_t at = 0;
    while (at < letters.size()) {
        // Pieces are whole characters, as the decoder's are.
        const auto take = *rc::gen::inRange<std::size_t>(1, 5);
        std::string piece;
        for (std::size_t i = 0; i < take && at < letters.size(); ++i) {
            piece += letters[at++];
        }
        const std::string emitted = matcher.push(piece);
        RC_ASSERT(utf8::is_valid(emitted));
        out += emitted;
    }
    out += matcher.flush();

    const bool present = std::any_of(stops.begin(), stops.end(), [&](const std::string& stop) {
        return text.find(stop) != std::string::npos;
    });
    RC_ASSERT(matcher.stopped() == present);
    RC_ASSERT(text.starts_with(out));
    for (const std::string& stop : stops) {
        RC_ASSERT(out.find(stop) == std::string::npos);
    }
    if (!present) {
        RC_ASSERT(out == text);
    } else if (stops.size() == 1) {
        RC_ASSERT(out == text.substr(0, text.find(stops[0])));
    }
    RC_CLASSIFY(present, "stopped");
}

}  // namespace
}  // namespace miniserve
