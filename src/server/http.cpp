#include "miniserve/server/http.hpp"

#include <algorithm>
#include <cstdint>

namespace miniserve::http {
namespace {

bool is_token_char(char c) {
    constexpr std::string_view kMarks = "!#$%&'*+-.^_`|~";
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') ||
           kMarks.find(c) != std::string_view::npos;
}

bool is_token(std::string_view text) {
    return !text.empty() && std::all_of(text.begin(), text.end(), is_token_char);
}

std::string lower(std::string_view text) {
    std::string out(text);
    for (char& c : out) {
        if (c >= 'A' && c <= 'Z') {
            c = static_cast<char>(c - 'A' + 'a');
        }
    }
    return out;
}

std::string_view trimmed(std::string_view text) {
    while (!text.empty() && (text.front() == ' ' || text.front() == '\t')) {
        text.remove_prefix(1);
    }
    while (!text.empty() && (text.back() == ' ' || text.back() == '\t')) {
        text.remove_suffix(1);
    }
    return text;
}

ParseResult failure(int status) {
    ParseResult result;
    result.status = Status::kError;
    result.error_status = status;
    return result;
}

// Returns 0, or the status to answer with.
int parse_request_line(std::string_view line, Request& request) {
    const std::size_t first = line.find(' ');
    const std::size_t last = line.rfind(' ');
    if (first == std::string_view::npos || first == last) {
        return 400;
    }
    const std::string_view method = line.substr(0, first);
    const std::string_view target = line.substr(first + 1, last - first - 1);
    const std::string_view version = line.substr(last + 1);
    const bool visible =
        std::all_of(target.begin(), target.end(), [](char c) { return c > ' ' && c < 0x7F; });
    if (!is_token(method) || target.empty() || !visible) {
        return 400;
    }
    if (version != "HTTP/1.1" && version != "HTTP/1.0") {
        return version.starts_with("HTTP/") ? 505 : 400;
    }
    request.method = method;
    request.target = target;
    request.http11 = version == "HTTP/1.1";
    return 0;
}

int parse_header(std::string_view line, Request& request) {
    const std::size_t colon = line.find(':');
    if (colon == std::string_view::npos || !is_token(line.substr(0, colon))) {
        return 400;  // also a folded line, which starts with a space
    }
    const std::string_view value = trimmed(line.substr(colon + 1));
    const bool clean = std::all_of(value.begin(), value.end(), [](char c) {
        const auto byte = static_cast<unsigned char>(c);
        return byte == '\t' || (byte >= 0x20 && byte != 0x7F);
    });
    if (!clean) {
        return 400;
    }
    request.headers.emplace_back(lower(line.substr(0, colon)), value);
    return 0;
}

std::size_t count_of(const Request& request, std::string_view name) {
    return static_cast<std::size_t>(
        std::count_if(request.headers.begin(), request.headers.end(),
                      [&](const auto& header) { return header.first == name; }));
}

}  // namespace

std::string_view Request::header(std::string_view name) const noexcept {
    for (const auto& [key, value] : headers) {
        if (key == name) {
            return value;
        }
    }
    return {};
}

ParseResult parse_request(std::string_view input, const Limits& limits) {
    const std::size_t end = input.substr(0, limits.max_header_bytes).find("\r\n\r\n");
    if (end == std::string_view::npos) {
        return input.size() >= limits.max_header_bytes ? failure(431) : ParseResult{};
    }
    ParseResult result;
    Request& request = result.request;
    std::string_view head = input.substr(0, end + 2);  // every line ends in CRLF
    bool first = true;
    while (!head.empty()) {
        const std::size_t stop = head.find("\r\n");
        const std::string_view line = head.substr(0, stop);
        head.remove_prefix(stop + 2);
        if (line.find_first_of("\r\n") != std::string_view::npos) {
            return failure(400);  // a bare CR or LF
        }
        if (!first && request.headers.size() >= limits.max_headers) {
            return failure(431);
        }
        const int status = first ? parse_request_line(line, request) : parse_header(line, request);
        if (status != 0) {
            return failure(status);
        }
        first = false;
    }

    if (request.http11 && count_of(request, "host") != 1) {
        return failure(400);
    }
    const std::size_t lengths = count_of(request, "content-length");
    if (count_of(request, "transfer-encoding") != 0) {
        return failure(lengths != 0 ? 400 : 501);
    }
    std::size_t body_bytes = 0;
    if (lengths > 1) {
        return failure(400);
    }
    if (lengths == 1) {
        const std::string_view text = request.header("content-length");
        if (text.empty() ||
            !std::all_of(text.begin(), text.end(), [](char c) { return c >= '0' && c <= '9'; })) {
            return failure(400);
        }
        for (const char c : text) {
            body_bytes = body_bytes * 10 + static_cast<std::size_t>(c - '0');
            if (body_bytes > limits.max_body_bytes) {
                return failure(413);
            }
        }
    }

    const std::string connection = lower(request.header("connection"));
    request.keep_alive = request.http11 ? connection != "close" : connection == "keep-alive";

    const std::size_t total = end + 4 + body_bytes;
    if (input.size() < total) {
        result.expects_continue =
            request.http11 && lower(request.header("expect")) == "100-continue";
        return result;
    }
    request.body = input.substr(end + 4, body_bytes);
    result.status = Status::kComplete;
    result.consumed = total;
    return result;
}

std::string_view reason_phrase(int status) noexcept {
    switch (status) {
        case 100:
            return "Continue";
        case 200:
            return "OK";
        case 400:
            return "Bad Request";
        case 404:
            return "Not Found";
        case 405:
            return "Method Not Allowed";
        case 408:
            return "Request Timeout";
        case 413:
            return "Content Too Large";
        case 429:
            return "Too Many Requests";
        case 431:
            return "Request Header Fields Too Large";
        case 500:
            return "Internal Server Error";
        case 501:
            return "Not Implemented";
        case 503:
            return "Service Unavailable";
        case 505:
            return "HTTP Version Not Supported";
        default:
            return "Error";
    }
}

}  // namespace miniserve::http
