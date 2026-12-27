#pragma once

#include <string_view>

namespace miniserve::apps {

/// True if the first argument asks for the list of options.
inline bool wants_help(int argc, char** argv) noexcept {
    if (argc < 2) {
        return false;
    }
    const std::string_view first = argv[1];
    return first == "--help" || first == "-h";
}

}  // namespace miniserve::apps
