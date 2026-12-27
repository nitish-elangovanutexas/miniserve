#pragma once

#include <cstdlib>
#include <string>

namespace miniserve::testing {

/// An environment variable, or "" if unset.
inline std::string env(const char* name) {
    // getenv is only unsafe alongside setenv, which no test calls.
    const char* value = std::getenv(name);  // NOLINT(concurrency-mt-unsafe)
    return value != nullptr ? value : "";
}

}  // namespace miniserve::testing
