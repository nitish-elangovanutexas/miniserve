// The HTTP request parser on arbitrary bytes. A request found complete must
// parse the same from exactly the bytes it took, and no shorter.

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <string_view>

#include "miniserve/server/http.hpp"

extern "C" int LLVMFuzzerTestOneInput(const std::uint8_t* data, std::size_t size) {
    namespace http = miniserve::http;
    const std::string_view input(reinterpret_cast<const char*>(data), size);
    const http::Limits limits{.max_header_bytes = 1024, .max_body_bytes = 1024, .max_headers = 16};
    const http::ParseResult result = http::parse_request(input, limits);
    if (result.status != http::Status::kComplete) {
        return 0;
    }
    if (result.consumed > size || result.consumed == 0) {
        std::abort();
    }
    const http::ParseResult again = http::parse_request(input.substr(0, result.consumed), limits);
    if (again.status != http::Status::kComplete || again.consumed != result.consumed ||
        again.request.body != result.request.body) {
        std::abort();
    }
    if (http::parse_request(input.substr(0, result.consumed - 1), limits).status !=
        http::Status::kIncomplete) {
        std::abort();
    }
    return 0;
}
