#pragma once

// The OpenAI-compatible wire format: parsing request bodies and writing
// response JSON. Only what this server can honour is accepted; anything else is
// refused by name, never silently ignored.

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

#include "miniserve/loader/config.hpp"
#include "miniserve/model/sampler.hpp"
#include "miniserve/tokenizer/tokenizer.hpp"

namespace miniserve::api {

// The empty initializers let GCC accept designated initializers that leave a
// member out.
// NOLINTBEGIN(readability-redundant-member-init)
struct Error {
    int status = 400;
    std::string message{};
    std::string type = "invalid_request_error";
    std::string param{};  // empty: null
    std::string code{};   // empty: null
};
// NOLINTEND(readability-redundant-member-init)

struct GenerationRequest {
    bool chat = true;
    std::string model;
    std::vector<ChatMessage> messages;  // chat
    std::string prompt;                 // completions, unless prompt_tokens
    std::vector<TokenId> prompt_tokens;
    std::optional<std::size_t> max_tokens;
    SamplingParams sampling;
    std::optional<std::uint64_t> seed;
    std::vector<std::string> stop;
    bool stream = false;
    bool include_usage = false;
    bool ignore_eos = false;  // an extension, for load tests
    std::string user;
};

inline constexpr std::size_t kMaxStopSequences = 4;
inline constexpr std::size_t kMaxStopBytes = 256;
inline constexpr std::size_t kMaxMessages = 1024;

/// Parses the body of POST /v1/chat/completions (`chat`) or /v1/completions.
std::variant<GenerationRequest, Error> parse_generation_request(std::string_view body, bool chat);

enum class FinishReason : std::uint8_t { kStop, kLength };

struct Usage {
    std::size_t prompt_tokens = 0;
    std::size_t completion_tokens = 0;
};

/// What every response about one generation carries.
struct ResponseHeader {
    std::string id;
    std::string model;
    std::int64_t created = 0;
    bool chat = true;
};

std::string error_body(const Error& error);

/// A whole, non-streamed response.
std::string response_body(const ResponseHeader& header, std::string_view text, FinishReason reason,
                          const Usage& usage);

/// One server-sent event of a stream, "data: ...\n\n". `first` adds the role to
/// a chat delta. With `include_usage` every chunk carries "usage": null.
std::string stream_chunk(const ResponseHeader& header, std::string_view text, bool first,
                         std::optional<FinishReason> reason, bool include_usage);
/// The extra chunk that carries the usage, when asked for.
std::string stream_usage_chunk(const ResponseHeader& header, const Usage& usage);
inline constexpr std::string_view kStreamDone = "data: [DONE]\n\n";

std::string models_body(std::string_view model, std::int64_t created);

}  // namespace miniserve::api
