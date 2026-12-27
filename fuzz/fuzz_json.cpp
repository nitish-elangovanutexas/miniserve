#include <cstddef>
#include <cstdint>
#include <string_view>

#include "miniserve/core/error.hpp"
#include "miniserve/core/json.hpp"

extern "C" int LLVMFuzzerTestOneInput(const std::uint8_t* data, std::size_t size) {
    const std::string_view text(reinterpret_cast<const char*>(data), size);
    try {
        const auto value = miniserve::json::parse(text);
        // A parsed string must survive quoting and parsing again.
        if (value.is_string()) {
            std::string quoted;
            miniserve::json::append_quoted(quoted, value.as_string());
            if (miniserve::json::parse(quoted).as_string() != value.as_string()) {
                __builtin_trap();
            }
        }
    } catch (const miniserve::Error&) {
    }
    return 0;
}
