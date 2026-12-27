#pragma once

#include <cstdint>
#include <stdexcept>
#include <string>

namespace miniserve {

enum class ErrorCode : std::uint8_t {
    io,                // the operating system refused something
    invalid_format,    // input bytes do not follow their format
    unsupported,       // well formed, but not something this engine implements
    invalid_argument,  // the caller asked for something impossible
};

/// The only exception type this library throws for bad input.
class Error : public std::runtime_error {
public:
    Error(ErrorCode code, const std::string& message) : std::runtime_error(message), code_(code) {}

    ErrorCode code() const noexcept { return code_; }

private:
    ErrorCode code_;
};

}  // namespace miniserve
