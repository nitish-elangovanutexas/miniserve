#pragma once

// Cuts streamed text at the first stop string, holding back whatever could
// still turn out to be the start of one.

#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace miniserve {

class StopMatcher {
public:
    explicit StopMatcher(std::vector<std::string> stops) : stops_(std::move(stops)) {}

    /// Takes the next piece of text and returns what is safe to send. Once a
    /// stop string appears, returns the text before it and stopped() is true.
    std::string push(std::string_view piece);
    /// Whatever is still held back, when the text ends without a stop.
    std::string flush() { return std::exchange(held_, {}); }
    bool stopped() const noexcept { return stopped_; }

private:
    std::vector<std::string> stops_;
    std::string held_;
    bool stopped_ = false;
};

}  // namespace miniserve
