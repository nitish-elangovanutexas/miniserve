// The parts of the server that are pure functions: HTTP parsing, the API's
// request and response JSON, stop strings and metrics.

#include <gtest/gtest.h>

#include <string>
#include <vector>

#include "miniserve/core/json.hpp"
#include "miniserve/server/api.hpp"
#include "miniserve/server/http.hpp"
#include "miniserve/server/metrics.hpp"
#include "miniserve/server/stop_matcher.hpp"

namespace miniserve {
namespace {

const std::string kPost =
    "POST /v1/completions HTTP/1.1\r\nHost: x\r\nContent-Length: 4\r\n\r\nbody";

TEST(HttpParser, ParsesARequestAndSaysWhatItTook) {
    const auto result = http::parse_request(kPost + "GET /next");
    ASSERT_EQ(result.status, http::Status::kComplete);
    EXPECT_EQ(result.consumed, kPost.size());
    EXPECT_EQ(result.request.method, "POST");
    EXPECT_EQ(result.request.target, "/v1/completions");
    EXPECT_EQ(result.request.header("host"), "x");
    EXPECT_EQ(result.request.body, "body");
    EXPECT_TRUE(result.request.keep_alive);
}

TEST(HttpParser, EveryPrefixIsIncomplete) {
    for (std::size_t n = 0; n < kPost.size(); ++n) {
        EXPECT_EQ(http::parse_request(kPost.substr(0, n)).status, http::Status::kIncomplete) << n;
    }
}

TEST(HttpParser, ConnectionReuseFollowsTheVersion) {
    const auto keep = [](const std::string& head) {
        const auto result = http::parse_request(head + "\r\n");
        EXPECT_EQ(result.status, http::Status::kComplete) << head;
        return result.request.keep_alive;
    };
    EXPECT_TRUE(keep("GET / HTTP/1.1\r\nHost: x\r\n"));
    EXPECT_FALSE(keep("GET / HTTP/1.1\r\nHost: x\r\nConnection: Close\r\n"));
    EXPECT_FALSE(keep("GET / HTTP/1.0\r\n"));
    EXPECT_TRUE(keep("GET / HTTP/1.0\r\nConnection: keep-alive\r\n"));
}

TEST(HttpParser, AsksForTheBodyWhenTheClientWaits) {
    const std::string head =
        "POST / HTTP/1.1\r\nHost: x\r\nContent-Length: 2\r\nExpect: 100-continue\r\n\r\n";
    const auto waiting = http::parse_request(head);
    EXPECT_EQ(waiting.status, http::Status::kIncomplete);
    EXPECT_TRUE(waiting.expects_continue);
    EXPECT_EQ(http::parse_request(head + "ok").status, http::Status::kComplete);
}

TEST(HttpParser, RefusesWhatCouldBeReadTwoWays) {
    const auto status_of = [](const std::string& text) {
        const auto result = http::parse_request(text);
        EXPECT_EQ(result.status, http::Status::kError) << text;
        return result.error_status;
    };
    const std::string line = "POST / HTTP/1.1\r\nHost: x\r\n";
    EXPECT_EQ(status_of(line + "Content-Length: 1\r\nContent-Length: 1\r\n\r\na"), 400);
    EXPECT_EQ(status_of(line + "Content-Length: 1\r\nContent-Length: 2\r\n\r\nab"), 400);
    EXPECT_EQ(status_of(line + "Content-Length: +1\r\n\r\na"), 400);
    EXPECT_EQ(status_of(line + "Content-Length: 1,1\r\n\r\na"), 400);
    EXPECT_EQ(status_of(line + "Content-Length: \r\n\r\n"), 400);
    EXPECT_EQ(status_of(line + "Transfer-Encoding: chunked\r\nContent-Length: 1\r\n\r\n"), 400);
    EXPECT_EQ(status_of(line + "Transfer-Encoding: chunked\r\n\r\n"), 501);
    EXPECT_EQ(status_of(line + "Content-Length : 1\r\n\r\na"), 400);
    EXPECT_EQ(status_of(line + "X: a\r\n folded\r\n\r\n"), 400);
    EXPECT_EQ(status_of(line + "X: a\nContent-Length: 1\r\n\r\n"), 400);
    EXPECT_EQ(status_of("POST / HTTP/1.1\r\n\r\n"), 400);  // no Host
    EXPECT_EQ(status_of(line + "Host: y\r\n\r\n"), 400);
    EXPECT_EQ(status_of("GET  / HTTP/1.1\r\nHost: x\r\n\r\n"), 400);
    EXPECT_EQ(status_of("GET / HTTP/2.0\r\nHost: x\r\n\r\n"), 505);
    EXPECT_EQ(status_of("GET /\r\nHost: x\r\n\r\n"), 400);
}

TEST(HttpParser, EnforcesItsLimits) {
    const http::Limits limits{.max_header_bytes = 128, .max_body_bytes = 10, .max_headers = 3};
    const std::string line = "POST / HTTP/1.1\r\nHost: x\r\n";
    EXPECT_EQ(http::parse_request(line + "Content-Length: 11\r\n\r\n", limits).error_status, 413);
    EXPECT_EQ(http::parse_request(line + "Content-Length: 99999999999999999999999\r\n\r\n", limits)
                  .error_status,
              413);
    EXPECT_EQ(http::parse_request(line + "Content-Length: 10\r\n\r\n0123456789", limits).status,
              http::Status::kComplete);
    EXPECT_EQ(http::parse_request(line + "X: " + std::string(200, 'a'), limits).error_status, 431);
    EXPECT_EQ(http::parse_request(line + "A: 1\r\nB: 1\r\nC: 1\r\n\r\n", limits).error_status, 431);
    EXPECT_EQ(http::parse_request(line + "A: 1\r\nB: 1\r\n\r\n", limits).status,
              http::Status::kComplete);
}

api::GenerationRequest accepted(const std::string& body, bool chat) {
    auto result = api::parse_generation_request(body, chat);
    if (const auto* error = std::get_if<api::Error>(&result)) {
        ADD_FAILURE() << body << ": " << error->message;
        return {};
    }
    return std::get<api::GenerationRequest>(std::move(result));
}

api::Error refused(const std::string& body, bool chat) {
    auto result = api::parse_generation_request(body, chat);
    if (const auto* error = std::get_if<api::Error>(&result)) {
        return *error;
    }
    ADD_FAILURE() << "accepted: " << body;
    return {};
}

TEST(Api, ReadsAChatRequest) {
    const auto request = accepted(
        R"({"model":"m","messages":[{"role":"developer","content":"a"},)"
        R"({"role":"user","content":[{"type":"text","text":"b"},{"type":"text","text":"c"}]}],)"
        R"("max_completion_tokens":7,"temperature":0.5,"top_p":0.9,"seed":3,"stop":["x","y"],)"
        R"("stream":true,"stream_options":{"include_usage":true},"user":"u","n":1})",
        true);
    EXPECT_EQ(request.model, "m");
    ASSERT_EQ(request.messages.size(), 2U);
    EXPECT_EQ(request.messages[0].role, "system");
    EXPECT_EQ(request.messages[1].content, "bc");
    EXPECT_EQ(request.max_tokens, 7U);
    EXPECT_FLOAT_EQ(request.sampling.temperature, 0.5F);
    EXPECT_FLOAT_EQ(request.sampling.top_p, 0.9F);
    EXPECT_EQ(request.seed, 3U);
    EXPECT_EQ(request.stop, (std::vector<std::string>{"x", "y"}));
    EXPECT_TRUE(request.stream);
    EXPECT_TRUE(request.include_usage);
    EXPECT_EQ(request.user, "u");
}

TEST(Api, DefaultsFollowTheReference) {
    const auto request = accepted(R"({"model":"m","prompt":"p","max_tokens":null})", false);
    EXPECT_FLOAT_EQ(request.sampling.temperature, 1.0F);
    EXPECT_FLOAT_EQ(request.sampling.top_p, 1.0F);
    EXPECT_FALSE(request.max_tokens);
    EXPECT_FALSE(request.stream);
    EXPECT_EQ(request.prompt, "p");
    EXPECT_EQ(accepted(R"({"model":"m","prompt":[5,6]})", false).prompt_tokens,
              (std::vector<TokenId>{5, 6}));
}

TEST(Api, NamesWhatItWillNotDo) {
    const std::string chat = R"({"model":"m","messages":[{"role":"user","content":"a"}],)";
    const std::string plain = R"({"model":"m","prompt":"a",)";
    EXPECT_EQ(refused(chat + R"("tools":[]})", true).param, "tools");
    EXPECT_EQ(refused(chat + R"("n":2})", true).param, "n");
    EXPECT_EQ(refused(chat + R"("logprobs":true})", true).param, "logprobs");
    EXPECT_EQ(refused(chat + R"("presence_penalty":0.5})", true).param, "presence_penalty");
    EXPECT_EQ(refused(chat + R"("response_format":{"type":"json_object"}})", true).param,
              "response_format");
    EXPECT_EQ(refused(chat + R"("max_tokens":0})", true).param, "max_tokens");
    EXPECT_EQ(refused(chat + R"("max_tokens":1.5})", true).param, "max_tokens");
    EXPECT_EQ(refused(chat + R"("max_tokens":2,"max_completion_tokens":3})", true).param,
              "max_tokens");
    EXPECT_EQ(refused(chat + R"("temperature":2.5})", true).param, "temperature");
    EXPECT_EQ(refused(chat + R"("top_p":0})", true).param, "top_p");
    EXPECT_EQ(refused(chat + R"("stop":""})", true).param, "stop");
    EXPECT_EQ(refused(chat + R"("stop":["1","2","3","4","5"]})", true).param, "stop");
    EXPECT_EQ(refused(chat + R"("surprise":1})", true).param, "surprise");
    EXPECT_EQ(refused(plain + R"("echo":true})", false).param, "echo");
    EXPECT_EQ(refused(plain + R"("messages":[]})", false).param, "messages");
    EXPECT_EQ(refused(R"({"model":"m","prompt":["a","b"]})", false).param, "prompt");
    EXPECT_EQ(refused(R"({"model":"m","prompt":[-1]})", false).param, "prompt");
    EXPECT_EQ(refused(R"({"prompt":"a"})", false).param, "model");
    EXPECT_EQ(refused(R"({"model":"m"})", true).param, "messages");
    EXPECT_EQ(refused(R"({"model":"m","messages":[{"role":"tool","content":"a"}]})", true).param,
              "messages");
    EXPECT_EQ(refused(R"({"model":"m","messages":[{"role":"user"}]})", true).param, "messages");
    EXPECT_EQ(refused("[1]", true).status, 400);
    EXPECT_EQ(refused("{", true).status, 400);
    EXPECT_EQ(refused(std::string(100, '['), true).status, 400);
}

TEST(Api, ResponsesAreValidJsonWithTheReferenceShapes) {
    const api::ResponseHeader header{
        .id = "chatcmpl-1", .model = "m\"q", .created = 5, .chat = true};
    const auto whole =
        json::parse(api::response_body(header, "hi\n", api::FinishReason::kLength, {3, 4}));
    EXPECT_EQ(whole.at("object").as_string(), "chat.completion");
    EXPECT_EQ(whole.at("model").as_string(), "m\"q");
    const json::Value& choice = whole.at("choices").as_array().at(0);
    EXPECT_EQ(choice.at("message").at("role").as_string(), "assistant");
    EXPECT_EQ(choice.at("message").at("content").as_string(), "hi\n");
    EXPECT_EQ(choice.at("finish_reason").as_string(), "length");
    EXPECT_EQ(whole.at("usage").at("total_tokens").as_int(), 7);

    const auto chunk_of = [](const std::string& event) {
        EXPECT_TRUE(event.starts_with("data: ")) << event;
        EXPECT_TRUE(event.ends_with("\n\n")) << event;
        return json::parse(std::string_view(event).substr(6, event.size() - 8));
    };
    const auto first = chunk_of(api::stream_chunk(header, "", true, std::nullopt, true));
    EXPECT_EQ(first.at("object").as_string(), "chat.completion.chunk");
    EXPECT_TRUE(first.at("usage").is_null());
    const json::Value& opening = first.at("choices").as_array().at(0);
    EXPECT_EQ(opening.at("delta").at("role").as_string(), "assistant");
    EXPECT_TRUE(opening.at("finish_reason").is_null());
    const auto last =
        chunk_of(api::stream_chunk(header, "", false, api::FinishReason::kStop, false));
    EXPECT_EQ(last.find("usage"), nullptr);
    EXPECT_TRUE(last.at("choices").as_array().at(0).at("delta").as_object().empty());
    EXPECT_EQ(last.at("choices").as_array().at(0).at("finish_reason").as_string(), "stop");
    const auto usage = chunk_of(api::stream_usage_chunk(header, {3, 4}));
    EXPECT_TRUE(usage.at("choices").as_array().empty());
    EXPECT_EQ(usage.at("usage").at("completion_tokens").as_int(), 4);

    const auto error = json::parse(api::error_body({.message = "no", .param = "n"}));
    EXPECT_EQ(error.at("error").at("param").as_string(), "n");
    EXPECT_TRUE(error.at("error").at("code").is_null());
}

TEST(StopMatcher, CutsAtAStopThatArrivesInPieces) {
    StopMatcher matcher({"END"});
    EXPECT_EQ(matcher.push("one E"), "one ");
    EXPECT_EQ(matcher.push("N"), "");
    EXPECT_FALSE(matcher.stopped());
    EXPECT_EQ(matcher.push("D two"), "");
    EXPECT_TRUE(matcher.stopped());
    EXPECT_EQ(matcher.push("three"), "");
    EXPECT_EQ(matcher.flush(), "");
}

TEST(StopMatcher, ReleasesAFalseStart) {
    StopMatcher matcher({"END"});
    EXPECT_EQ(matcher.push("EN"), "");
    EXPECT_EQ(matcher.push("x"), "ENx");
    EXPECT_EQ(matcher.push("E"), "");
    EXPECT_EQ(matcher.flush(), "E");
}

TEST(Metrics, HistogramBucketsAreCumulative) {
    metrics::Histogram histogram({1, 2});
    for (const double value : {0.5, 1.0, 1.5, 9.0}) {
        histogram.observe(value);
    }
    std::string text;
    histogram.write(text, "h", "help");
    EXPECT_EQ(text,
              "# HELP h help\n# TYPE h histogram\n"
              "h_bucket{le=\"1\"} 2\nh_bucket{le=\"2\"} 3\nh_bucket{le=\"+Inf\"} 4\n"
              "h_sum 12\nh_count 4\n");
}

}  // namespace
}  // namespace miniserve
