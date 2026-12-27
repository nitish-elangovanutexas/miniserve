#pragma once

// HTTP/1.1 request parsing, strict where leniency invites request smuggling:
// CRLF line ends only, one Content-Length, no transfer codings, no header
// folding.

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace miniserve::http {

struct Limits {
    std::size_t max_header_bytes = std::size_t{16} * 1024;  // request line and headers
    std::size_t max_body_bytes = std::size_t{4} * 1024 * 1024;
    std::size_t max_headers = 100;
};

struct Request {
    std::string method;
    std::string target;
    std::vector<std::pair<std::string, std::string>> headers;  // names lower-cased
    std::string body;
    bool http11 = true;
    bool keep_alive = true;

    /// The value of the named header (lower case), or empty.
    std::string_view header(std::string_view name) const noexcept;
};

enum class Status : std::uint8_t {
    kIncomplete,  // read more
    kComplete,
    kError,  // answer with error_status and close
};

struct ParseResult {
    Status status = Status::kIncomplete;
    int error_status = 0;
    std::size_t consumed = 0;  // bytes of input the request took
    /// The headers are in and the client awaits "100 Continue" before the body.
    bool expects_continue = false;
    Request request;
};

/// Parses the request at the start of `input`. A pure function of the input, so
/// the caller keeps appending what it reads until the answer is not kIncomplete.
ParseResult parse_request(std::string_view input, const Limits& limits = {});

/// "OK", "Not Found" and so on.
std::string_view reason_phrase(int status) noexcept;

}  // namespace miniserve::http
