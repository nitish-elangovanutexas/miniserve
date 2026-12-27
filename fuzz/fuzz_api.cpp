// The request body parser on arbitrary bytes. Whatever it refuses, the error it
// answers with must itself be valid JSON.

#include <cstddef>
#include <cstdint>
#include <string_view>
#include <variant>

#include "miniserve/core/json.hpp"
#include "miniserve/server/api.hpp"

extern "C" int LLVMFuzzerTestOneInput(const std::uint8_t* data, std::size_t size) {
    namespace api = miniserve::api;
    const std::string_view body(reinterpret_cast<const char*>(data), size);
    for (const bool chat : {false, true}) {
        const auto result = api::parse_generation_request(body, chat);
        if (const auto* error = std::get_if<api::Error>(&result)) {
            miniserve::json::parse(api::error_body(*error));  // throws if malformed
        }
    }
    return 0;
}
