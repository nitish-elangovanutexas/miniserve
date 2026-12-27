#include "miniserve/server/api.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

#include "miniserve/core/error.hpp"
#include "miniserve/core/json.hpp"

namespace miniserve::api {
namespace {

// Thrown inside the parser only, and caught at its boundary.
struct Refusal {
    Error error;
};

[[noreturn]] void refuse(const std::string& message, std::string param = {}) {
    throw Refusal{{.message = message, .param = std::move(param)}};
}

double number_in(const json::Value& value, const std::string& name, double low, double high) {
    if (!value.is_number()) {
        refuse("'" + name + "' must be a number", name);
    }
    const double number = value.as_number();
    if (std::isnan(number) || number < low || number > high) {
        refuse("'" + name + "' is out of range", name);
    }
    return number;
}

std::uint64_t integer_in(const json::Value& value, const std::string& name, std::int64_t low,
                         std::int64_t high) {
    if (!value.is_int() || value.as_int() < low || value.as_int() > high) {
        refuse("'" + name + "' must be an integer between " + std::to_string(low) + " and " +
                   std::to_string(high),
               name);
    }
    return static_cast<std::uint64_t>(value.as_int());
}

bool boolean(const json::Value& value, const std::string& name) {
    if (!value.is_bool()) {
        refuse("'" + name + "' must be a boolean", name);
    }
    return value.as_bool();
}

const std::string& text_of(const json::Value& value, const std::string& name) {
    if (!value.is_string()) {
        refuse("'" + name + "' must be a string", name);
    }
    return value.as_string();
}

// A message's content: a string, or a list of text parts.
std::string content_of(const json::Value& value) {
    if (value.is_string()) {
        return value.as_string();
    }
    if (!value.is_array()) {
        refuse("message content must be a string or a list of text parts", "messages");
    }
    std::string out;
    for (const json::Value& part : value.as_array()) {
        const json::Value* type = part.is_object() ? part.find("type") : nullptr;
        const json::Value* text = part.is_object() ? part.find("text") : nullptr;
        if (type == nullptr || !type->is_string() || type->as_string() != "text" ||
            text == nullptr || !text->is_string()) {
            refuse("only text content parts are supported", "messages");
        }
        out += text->as_string();
    }
    return out;
}

std::vector<ChatMessage> messages_of(const json::Value& value) {
    if (!value.is_array() || value.as_array().empty()) {
        refuse("'messages' must be a non-empty list", "messages");
    }
    if (value.as_array().size() > kMaxMessages) {
        refuse("too many messages", "messages");
    }
    std::vector<ChatMessage> out;
    for (const json::Value& entry : value.as_array()) {
        if (!entry.is_object()) {
            refuse("each message must be an object", "messages");
        }
        for (const json::Member& member : entry.as_object()) {
            if (member.key != "role" && member.key != "content" && member.key != "name") {
                refuse("unsupported message field '" + member.key + "'", "messages");
            }
        }
        const json::Value* role = entry.find("role");
        const json::Value* content = entry.find("content");
        if (role == nullptr || !role->is_string() || content == nullptr) {
            refuse("each message needs a 'role' and a 'content'", "messages");
        }
        std::string name = role->as_string();
        if (name == "developer") {
            name = "system";
        }
        if (name != "system" && name != "user" && name != "assistant") {
            refuse("unsupported role '" + name + "'", "messages");
        }
        out.push_back({std::move(name), content_of(*content)});
    }
    return out;
}

void prompt_of(const json::Value& value, GenerationRequest& out) {
    if (value.is_string()) {
        out.prompt = value.as_string();
        return;
    }
    if (value.is_array() && !value.as_array().empty()) {
        const json::Array& items = value.as_array();
        if (items.size() == 1 && items.front().is_string()) {
            out.prompt = items.front().as_string();
            return;
        }
        if (std::all_of(items.begin(), items.end(),
                        [](const json::Value& v) { return v.is_int(); })) {
            out.prompt_tokens.reserve(items.size());
            for (const json::Value& item : items) {
                out.prompt_tokens.push_back(static_cast<TokenId>(
                    integer_in(item, "prompt", 0, std::numeric_limits<TokenId>::max())));
            }
            return;
        }
    }
    refuse("'prompt' must be a string or a list of token ids; batches are not supported", "prompt");
}

std::vector<std::string> stop_of(const json::Value& value) {
    std::vector<std::string> out;
    if (value.is_string()) {
        out.push_back(value.as_string());
    } else if (value.is_array() && value.as_array().size() <= kMaxStopSequences) {
        for (const json::Value& item : value.as_array()) {
            out.push_back(text_of(item, "stop"));
        }
    } else {
        refuse("'stop' must be a string or a list of at most 4 strings", "stop");
    }
    for (const std::string& stop : out) {
        if (stop.empty() || stop.size() > kMaxStopBytes) {
            refuse("a stop string must be between 1 and 256 bytes", "stop");
        }
    }
    return out;
}

// Parameters that are only accepted at the value that changes nothing.
bool neutral(const std::string& key, const json::Value& value, bool chat) {
    if (key == "n" || key == "best_of") {
        if (!value.is_int() || value.as_int() != 1) {
            refuse("only " + key + " = 1 is supported", key);
        }
        return true;
    }
    if (key == "presence_penalty" || key == "frequency_penalty") {
        if (!value.is_number() || value.as_number() != 0) {
            refuse("'" + key + "' is not supported", key);
        }
        return true;
    }
    if (key == "logprobs") {
        if (!value.is_bool() || value.as_bool()) {
            refuse("'logprobs' is not supported", key);
        }
        return true;
    }
    if (key == "logit_bias") {
        if (!value.is_object() || !value.as_object().empty()) {
            refuse("'logit_bias' is not supported", key);
        }
        return true;
    }
    if (!chat && key == "echo") {
        if (boolean(value, key)) {
            refuse("'echo' is not supported", key);
        }
        return true;
    }
    if (chat && key == "response_format") {
        const json::Value* type = value.is_object() ? value.find("type") : nullptr;
        if (type == nullptr || !type->is_string() || type->as_string() != "text") {
            refuse("only the text response format is supported", key);
        }
        return true;
    }
    if (chat && key == "tool_choice") {
        if (!value.is_string() || value.as_string() != "none") {
            refuse("tool calling is not supported", key);
        }
        return true;
    }
    // Accepted and without effect on the output.
    return key == "user" || key == "metadata" || key == "store" || key == "parallel_tool_calls";
}

GenerationRequest parse(std::string_view body, bool chat) {
    const json::Value root = json::parse(body, {.max_depth = 16, .max_values = 200'000});
    if (!root.is_object()) {
        refuse("the request body must be a JSON object");
    }
    GenerationRequest out;
    out.chat = chat;
    bool has_model = false;
    bool has_input = false;
    std::optional<std::size_t> max_tokens;
    std::optional<std::size_t> max_completion_tokens;
    constexpr std::int64_t kMaxTokens = 1 << 30;
    for (const auto& [key, value] : root.as_object()) {
        if (value.is_null()) {
            continue;  // the same as leaving it out
        }
        if (key == "model") {
            out.model = text_of(value, key);
            has_model = true;
        } else if (chat && key == "messages") {
            out.messages = messages_of(value);
            has_input = true;
        } else if (!chat && key == "prompt") {
            prompt_of(value, out);
            has_input = true;
        } else if (key == "max_tokens") {
            max_tokens = integer_in(value, key, 1, kMaxTokens);
        } else if (chat && key == "max_completion_tokens") {
            max_completion_tokens = integer_in(value, key, 1, kMaxTokens);
        } else if (key == "temperature") {
            out.sampling.temperature = static_cast<float>(number_in(value, key, 0, 2));
        } else if (key == "top_p") {
            out.sampling.top_p = static_cast<float>(number_in(value, key, 0, 1));
            if (out.sampling.top_p == 0) {
                refuse("'top_p' must be above 0", key);
            }
        } else if (key == "top_k") {
            out.sampling.top_k = static_cast<std::uint32_t>(integer_in(value, key, 0, kMaxTokens));
        } else if (key == "repetition_penalty") {
            out.sampling.repetition_penalty = static_cast<float>(number_in(value, key, 0.01, 10));
        } else if (key == "seed") {
            if (!value.is_int()) {
                refuse("'seed' must be an integer", key);
            }
            out.seed = static_cast<std::uint64_t>(value.as_int());
        } else if (key == "stop") {
            out.stop = stop_of(value);
        } else if (key == "stream") {
            out.stream = boolean(value, key);
        } else if (key == "stream_options") {
            if (!value.is_object()) {
                refuse("'stream_options' must be an object", key);
            }
            for (const auto& [option, setting] : value.as_object()) {
                if (option != "include_usage") {
                    refuse("unsupported stream option '" + option + "'", key);
                }
                out.include_usage = boolean(setting, key);
            }
        } else if (key == "ignore_eos") {
            out.ignore_eos = boolean(value, key);
        } else if (neutral(key, value, chat)) {
            if (key == "user") {
                out.user = text_of(value, key);
            }
        } else {
            refuse("unsupported request argument '" + key + "'", key);
        }
    }
    if (!has_model) {
        refuse("you must provide a 'model'", "model");
    }
    if (!has_input) {
        refuse(chat ? "you must provide 'messages'" : "you must provide a 'prompt'",
               chat ? "messages" : "prompt");
    }
    if (max_tokens && max_completion_tokens && *max_tokens != *max_completion_tokens) {
        refuse("'max_tokens' and 'max_completion_tokens' disagree", "max_tokens");
    }
    out.max_tokens = max_completion_tokens ? max_completion_tokens : max_tokens;
    return out;
}

void append_member(std::string& out, std::string_view key, std::string_view value) {
    json::append_quoted(out, key);
    out += ':';
    json::append_quoted(out, value);
}

void append_nullable(std::string& out, std::string_view key, std::string_view value) {
    if (value.empty()) {
        json::append_quoted(out, key);
        out += ":null";
    } else {
        append_member(out, key, value);
    }
}

// {"id":..,"object":..,"created":..,"model":..,"choices":[
std::string opening(const ResponseHeader& header, std::string_view object) {
    std::string out = "{";
    append_member(out, "id", header.id);
    out += ',';
    append_member(out, "object", object);
    out += ",\"created\":" + std::to_string(header.created) + ',';
    append_member(out, "model", header.model);
    out += ",\"choices\":[";
    return out;
}

std::string usage_object(const Usage& usage) {
    return "{\"prompt_tokens\":" + std::to_string(usage.prompt_tokens) +
           ",\"completion_tokens\":" + std::to_string(usage.completion_tokens) +
           ",\"total_tokens\":" + std::to_string(usage.prompt_tokens + usage.completion_tokens) +
           "}";
}

std::string_view reason_name(FinishReason reason) {
    return reason == FinishReason::kStop ? "stop" : "length";
}

}  // namespace

std::variant<GenerationRequest, Error> parse_generation_request(std::string_view body, bool chat) {
    try {
        return parse(body, chat);
    } catch (const Refusal& refusal) {
        return refusal.error;
    } catch (const miniserve::Error& error) {
        return Error{.message = std::string("could not parse the request body: ") + error.what()};
    }
}

std::string error_body(const Error& error) {
    std::string out = "{\"error\":{";
    append_member(out, "message", error.message);
    out += ',';
    append_member(out, "type", error.type);
    out += ',';
    append_nullable(out, "param", error.param);
    out += ',';
    append_nullable(out, "code", error.code);
    out += "}}";
    return out;
}

std::string response_body(const ResponseHeader& header, std::string_view text, FinishReason reason,
                          const Usage& usage) {
    std::string out = opening(header, header.chat ? "chat.completion" : "text_completion");
    out += "{\"index\":0,";
    if (header.chat) {
        out += R"("message":{"role":"assistant",)";
        append_member(out, "content", text);
        out += "},";
    } else {
        append_member(out, "text", text);
        out += ',';
    }
    out += "\"logprobs\":null,";
    append_member(out, "finish_reason", reason_name(reason));
    out += "}],\"usage\":" + usage_object(usage) + "}";
    return out;
}

std::string stream_chunk(const ResponseHeader& header, std::string_view text, bool first,
                         std::optional<FinishReason> reason, bool include_usage) {
    std::string out =
        "data: " + opening(header, header.chat ? "chat.completion.chunk" : "text_completion");
    out += "{\"index\":0,";
    if (header.chat) {
        out += "\"delta\":{";
        if (first) {
            out += R"("role":"assistant",)";
            append_member(out, "content", text);
        } else if (!text.empty()) {
            append_member(out, "content", text);
        }
        out += "},";
    } else {
        append_member(out, "text", text);
        out += ',';
    }
    out += "\"logprobs\":null,";
    append_nullable(out, "finish_reason", reason ? reason_name(*reason) : std::string_view());
    out += "}]";
    if (include_usage) {
        out += ",\"usage\":null";
    }
    out += "}\n\n";
    return out;
}

std::string stream_usage_chunk(const ResponseHeader& header, const Usage& usage) {
    return "data: " + opening(header, header.chat ? "chat.completion.chunk" : "text_completion") +
           "],\"usage\":" + usage_object(usage) + "}\n\n";
}

std::string models_body(std::string_view model, std::int64_t created) {
    std::string out = R"({"object":"list","data":[{)";
    append_member(out, "id", model);
    out += R"(,"object":"model","created":)" + std::to_string(created) +
           R"(,"owned_by":"miniserve"}]})";
    return out;
}

}  // namespace miniserve::api
