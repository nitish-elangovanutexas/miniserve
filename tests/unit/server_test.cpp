// The server end to end, over real sockets, with a fake backend: what it sends
// is checked against what the scheduler is meant to generate.

#include "miniserve/server/server.hpp"

#include <gtest/gtest.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "fake_backend.hpp"
#include "miniserve/core/json.hpp"
#include "miniserve/core/utf8.hpp"
#include "miniserve/server/engine.hpp"
#include "miniserve/tokenizer/tokenizer.hpp"

namespace miniserve::server {
namespace {

using std::chrono::steady_clock;
using testing::FakeBackend;

constexpr std::size_t kVocab = 264;  // the tiny tokenizer's

// A blocking client, with a deadline so that a broken server fails the test.
class Client {
public:
    explicit Client(std::uint16_t port, int receive_buffer = 0) {
        fd_ = ::socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
        if (receive_buffer > 0) {
            ::setsockopt(fd_, SOL_SOCKET, SO_RCVBUF, &receive_buffer, sizeof(receive_buffer));
        }
        const timeval limit{.tv_sec = 20, .tv_usec = 0};
        ::setsockopt(fd_, SOL_SOCKET, SO_RCVTIMEO, &limit, sizeof(limit));
        sockaddr_in address{};
        address.sin_family = AF_INET;
        address.sin_port = htons(port);
        address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        EXPECT_EQ(::connect(fd_, reinterpret_cast<const sockaddr*>(&address), sizeof(address)), 0);
    }
    ~Client() { close(); }
    Client(const Client&) = delete;
    Client& operator=(const Client&) = delete;

    void close() {
        if (fd_ >= 0) {
            ::close(fd_);
            fd_ = -1;
        }
    }

    void send(std::string_view data) const {
        while (!data.empty()) {
            const ssize_t n = ::send(fd_, data.data(), data.size(), MSG_NOSIGNAL);
            ASSERT_GT(n, 0);
            data.remove_prefix(static_cast<std::size_t>(n));
        }
    }

    struct Response {
        int status = 0;
        std::string headers;
        std::string body;  // chunked coding removed
    };

    Response read_response() {
        Response out;
        const std::size_t end = read_until("\r\n\r\n");
        if (end == std::string::npos) {
            ADD_FAILURE() << "no response: " << buffer_;
            return out;
        }
        out.headers = buffer_.substr(0, end + 2);
        buffer_.erase(0, end + 4);
        out.status = std::stoi(out.headers.substr(9, 3));
        const std::size_t length = out.headers.find("Content-Length: ");
        if (length != std::string::npos) {
            out.body = take(std::stoul(out.headers.substr(length + 16)));
        } else if (out.headers.find("Transfer-Encoding: chunked") != std::string::npos) {
            while (true) {
                const std::size_t line = read_until("\r\n");
                if (line == std::string::npos) {
                    ADD_FAILURE() << "stream cut short";
                    break;
                }
                const std::size_t size = std::stoul(buffer_.substr(0, line), nullptr, 16);
                buffer_.erase(0, line + 2);
                out.body += take(size);
                take(2);
                if (size == 0) {
                    break;
                }
            }
        }
        return out;
    }

    // True once the server has closed, with nothing further sent.
    bool closed() { return buffer_.empty() && !fill(); }

private:
    bool fill() {
        std::array<char, 4096> chunk{};
        const ssize_t n = ::recv(fd_, chunk.data(), chunk.size(), 0);
        if (n <= 0) {
            return false;
        }
        buffer_.append(chunk.data(), static_cast<std::size_t>(n));
        return true;
    }
    std::size_t read_until(std::string_view mark) {
        while (buffer_.find(mark) == std::string::npos) {
            if (!fill()) {
                return std::string::npos;
            }
        }
        return buffer_.find(mark);
    }
    std::string take(std::size_t n) {
        while (buffer_.size() < n) {
            if (!fill()) {
                ADD_FAILURE() << "response cut short";
                return std::exchange(buffer_, {});
            }
        }
        std::string out = buffer_.substr(0, n);
        buffer_.erase(0, n);
        return out;
    }

    int fd_ = -1;
    std::string buffer_;
};

std::string post(std::string_view target, const std::string& body) {
    return "POST " + std::string(target) +
           " HTTP/1.1\r\nHost: t\r\nContent-Type: "
           "application/json\r\nContent-Length: " +
           std::to_string(body.size()) + "\r\n\r\n" + body;
}

std::string get(std::string_view target) {
    return "GET " + std::string(target) + " HTTP/1.1\r\nHost: t\r\n\r\n";
}

// A completion of token ids, greedy, to the full length.
std::string completion(const std::vector<TokenId>& prompt, std::size_t max_tokens,
                       const std::string& extra = "") {
    std::string ids;
    for (const TokenId token : prompt) {
        ids += (ids.empty() ? "" : ",") + std::to_string(token);
    }
    return R"({"model":"m","temperature":0,"ignore_eos":true,"prompt":[)" + ids +
           R"(],"max_tokens":)" + std::to_string(max_tokens) + extra + "}";
}

struct Fixture {
    Tokenizer tokenizer = Tokenizer::from_file(MINISERVE_TINY_TOKENIZER);
    FakeBackend backend{kVocab};
    Engine engine;
    Server server;
    std::thread thread;

    explicit Fixture(const ServerOptions& options = named(),
                     const SchedulerOptions& scheduling = {})
        : engine(backend, tokenizer, scheduling),
          server(engine, options),
          thread([this] { server.run(); }) {}
    ~Fixture() {
        server.stop();
        thread.join();
    }
    Fixture(const Fixture&) = delete;
    Fixture& operator=(const Fixture&) = delete;

    static ServerOptions named() {
        ServerOptions options;
        options.port = 0;
        options.model_name = "m";
        return options;
    }

    std::uint16_t port() const { return server.port(); }

    // What the server should answer for a greedy completion.
    std::string expected_text(const std::vector<TokenId>& prompt, std::size_t max_tokens) const {
        const auto expected = testing::greedy_continuation(prompt, max_tokens, true, kVocab);
        StreamDecoder decoder(tokenizer);
        std::string text;
        for (const TokenId token : expected.tokens) {
            text += decoder.push(token);
        }
        return text + decoder.flush();
    }

    Client::Response request(const std::string& text) const {
        Client client(port());
        client.send(text);
        return client.read_response();
    }

    // The value of a metric without labels.
    std::uint64_t metric(const std::string& name) const {
        const std::string body = request(get("/metrics")).body;
        const std::size_t at = body.find("\n" + name + " ");
        EXPECT_NE(at, std::string::npos) << name;
        return at == std::string::npos ? 0 : std::stoull(body.substr(at + name.size() + 2));
    }

    bool eventually(const std::string& name, std::uint64_t value) const {
        const auto deadline = steady_clock::now() + std::chrono::seconds(20);
        while (metric(name) != value) {
            if (steady_clock::now() > deadline) {
                return false;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        return true;
    }
};

std::string text_of(const Client::Response& response) {
    const json::Value body = json::parse(response.body);
    const json::Value& choice = body.at("choices").as_array().at(0);
    return body.at("object").as_string() == "chat.completion"
               ? choice.at("message").at("content").as_string()
               : choice.at("text").as_string();
}

struct Stream {
    std::string text;
    std::string finish_reason;
    bool done = false;
    std::int64_t completion_tokens = -1;
};

Stream parse_stream(const std::string& body) {
    Stream out;
    std::size_t at = 0;
    while (at < body.size()) {
        const std::size_t end = body.find("\n\n", at);
        EXPECT_NE(end, std::string::npos);
        if (end == std::string::npos) {
            break;
        }
        const std::string_view data = std::string_view(body).substr(at + 6, end - at - 6);
        at = end + 2;
        if (data == "[DONE]") {
            out.done = true;
            continue;
        }
        const json::Value chunk = json::parse(data);
        const json::Value* usage = chunk.find("usage");
        if (usage != nullptr && !usage->is_null()) {
            out.completion_tokens = usage->at("completion_tokens").as_int();
        }
        for (const json::Value& choice : chunk.at("choices").as_array()) {
            if (const json::Value* delta = choice.find("delta")) {
                if (const json::Value* content = delta->find("content")) {
                    out.text += content->as_string();
                }
            } else {
                out.text += choice.at("text").as_string();
            }
            if (!choice.at("finish_reason").is_null()) {
                out.finish_reason = choice.at("finish_reason").as_string();
            }
        }
    }
    return out;
}

const std::vector<TokenId> kPrompt = {10, 20, 30, 40, 50};

TEST(Server, AnswersItsPlainEndpoints) {
    const Fixture f;
    EXPECT_EQ(f.request(get("/health")).status, 200);
    const auto models = json::parse(f.request(get("/v1/models")).body);
    EXPECT_EQ(models.at("data").as_array().at(0).at("id").as_string(), "m");
    EXPECT_EQ(json::parse(f.request(get("/v1/models/m")).body).at("id").as_string(), "m");
    EXPECT_EQ(f.request(get("/nothing")).status, 404);
    EXPECT_EQ(f.request(get("/v1/completions")).status, 405);
    EXPECT_EQ(f.request(post("/health", "{}")).status, 405);
    EXPECT_EQ(f.request(post("/v1/completions", "{")).status, 400);
    EXPECT_EQ(f.request("nonsense\r\n\r\n").status, 400);
    const auto wrong = f.request(post("/v1/completions", R"({"model":"x","prompt":"a"})"));
    EXPECT_EQ(wrong.status, 404);
    EXPECT_EQ(json::parse(wrong.body).at("error").at("code").as_string(), "model_not_found");
    const auto huge = f.request(post("/v1/completions", completion(kPrompt, 4096)));
    EXPECT_EQ(huge.status, 400);
    EXPECT_EQ(json::parse(huge.body).at("error").at("code").as_string(), "context_length_exceeded");
}

TEST(Server, CompletesWhatTheSchedulerGenerates) {
    const Fixture f;
    const auto response = f.request(post("/v1/completions", completion(kPrompt, 40)));
    ASSERT_EQ(response.status, 200) << response.body;
    EXPECT_EQ(text_of(response), f.expected_text(kPrompt, 40));
    const auto body = json::parse(response.body);
    EXPECT_EQ(body.at("usage").at("prompt_tokens").as_int(), 5);
    EXPECT_EQ(body.at("usage").at("completion_tokens").as_int(), 40);
    EXPECT_EQ(body.at("choices").as_array().at(0).at("finish_reason").as_string(), "length");
}

TEST(Server, StreamsTheSameText) {
    const Fixture f;
    const auto response = f.request(
        post("/v1/completions",
             completion(kPrompt, 40, R"(,"stream":true,"stream_options":{"include_usage":true})")));
    ASSERT_EQ(response.status, 200);
    EXPECT_NE(response.headers.find("text/event-stream"), std::string::npos);
    const Stream stream = parse_stream(response.body);
    EXPECT_TRUE(stream.done);
    EXPECT_EQ(stream.text, f.expected_text(kPrompt, 40));
    EXPECT_EQ(stream.finish_reason, "length");
    EXPECT_EQ(stream.completion_tokens, 40);
}

TEST(Server, ChatsOverAKeptConnection) {
    const Fixture f;
    Client client(f.port());
    const std::string body =
        R"({"model":"m","messages":[{"role":"user","content":"hello"}],"temperature":0,)"
        R"("max_tokens":20})";
    client.send(post("/v1/chat/completions", body));
    const auto first = client.read_response();
    ASSERT_EQ(first.status, 200) << first.body;
    // Two more in one write: answered in order.
    std::string streamed = body;
    streamed.insert(streamed.size() - 1, R"(,"stream":true)");
    client.send(post("/v1/chat/completions", streamed) + get("/health"));
    const Stream second = parse_stream(client.read_response().body);
    EXPECT_TRUE(second.done);
    EXPECT_EQ(second.text, text_of(first));
    EXPECT_EQ(client.read_response().body, R"({"status":"ok"})");
}

TEST(Server, ConcurrentStreamsDoNotAffectEachOther) {
    SchedulerOptions scheduling;
    scheduling.num_blocks = 40;  // little enough that requests are preempted
    scheduling.block_tokens = 4;
    scheduling.max_running = 6;
    scheduling.reserve_blocks = 2;
    const Fixture f(Fixture::named(), scheduling);
    std::vector<std::unique_ptr<Client>> clients;
    std::vector<std::vector<TokenId>> prompts;
    for (int i = 0; i < 16; ++i) {
        prompts.push_back(
            {7, 7, 7, 7, 7, 7, 7, 7, static_cast<TokenId>(i % 3), static_cast<TokenId>(i)});
        clients.push_back(std::make_unique<Client>(f.port()));
        clients.back()->send(
            post("/v1/completions", completion(prompts.back(), 60, R"(,"stream":true)")));
    }
    for (std::size_t i = 0; i < clients.size(); ++i) {
        const Stream stream = parse_stream(clients[i]->read_response().body);
        EXPECT_TRUE(stream.done);
        EXPECT_EQ(stream.text, f.expected_text(prompts[i], 60)) << i;
    }
    EXPECT_GT(f.metric("miniserve_preemptions_total"), 0U);
    EXPECT_GT(f.metric("miniserve_prefix_reused_tokens_total"), 0U);
    EXPECT_TRUE(f.eventually("miniserve_requests_running", 0));
}

TEST(Server, EndsAtAStopString) {
    const Fixture f;
    const std::string full = f.expected_text(kPrompt, 400);
    // One character from near the start, on its boundaries.
    std::size_t from = 30;
    while (utf8::decode(full, from).length == 0) {
        ++from;
    }
    const std::string stop = full.substr(from, utf8::decode(full, from).length);
    std::string quoted;
    json::append_quoted(quoted, stop);
    for (const std::string stream : {"false", "true"}) {
        std::string extra = R"(,"stop":)";
        extra += quoted;
        extra += R"(,"stream":)";
        extra += stream;
        const auto response = f.request(post("/v1/completions", completion(kPrompt, 400, extra)));
        const std::string text =
            stream == "true" ? parse_stream(response.body).text : text_of(response);
        EXPECT_EQ(text, full.substr(0, full.find(stop))) << stream;
    }
    EXPECT_TRUE(f.eventually("miniserve_requests_running", 0));
    // Generation ended there and did not run on to the limit.
    EXPECT_LT(f.metric("miniserve_generated_tokens_total"), 400U);
}

TEST(Server, ADisconnectCancelsTheRequest) {
    SchedulerOptions scheduling;
    scheduling.step_tokens = 1;
    Fixture f(Fixture::named(), scheduling);
    f.backend.set_step_delay(std::chrono::milliseconds(2));  // still running when looked at
    Client client(f.port());
    client.send(post("/v1/completions", completion(kPrompt, 500, R"(,"stream":true)")));
    EXPECT_TRUE(f.eventually("miniserve_requests_running", 1));
    client.close();
    EXPECT_TRUE(f.eventually("miniserve_requests_running", 0));
    EXPECT_LT(f.metric("miniserve_generated_tokens_total"), 500U);
    EXPECT_EQ(f.metric("miniserve_kv_blocks_in_use"), 0U);
}

TEST(Server, ASlowReaderPausesItsRequest) {
    ServerOptions options = Fixture::named();
    options.socket_send_buffer = 4096;
    options.max_buffered_bytes = 2048;
    const Fixture f(options);
    Client client(f.port(), 4096);
    client.send(post("/v1/completions", completion(kPrompt, 500, R"(,"stream":true)")));
    // Unread, generation stops well short of the end.
    std::uint64_t before = 0;
    std::uint64_t now = 0;
    const auto deadline = steady_clock::now() + std::chrono::seconds(20);
    do {
        before = now;
        std::this_thread::sleep_for(std::chrono::milliseconds(200));
        now = f.metric("miniserve_generated_tokens_total");
    } while ((now == 0 || now != before) && steady_clock::now() < deadline);
    EXPECT_GT(now, 0U);
    EXPECT_LT(now, 500U);
    // Read, it resumes and nothing is lost.
    const Stream stream = parse_stream(client.read_response().body);
    EXPECT_TRUE(stream.done);
    EXPECT_EQ(stream.text, f.expected_text(kPrompt, 500));
}

TEST(Server, RefusesWorkBeyondItsQueue) {
    SchedulerOptions scheduling;
    scheduling.max_running = 1;
    scheduling.max_waiting = 1;
    scheduling.step_tokens = 1;
    Fixture f(Fixture::named(), scheduling);
    f.backend.set_step_delay(std::chrono::milliseconds(2));
    Client running(f.port());
    running.send(post("/v1/completions", completion(kPrompt, 500)));
    EXPECT_TRUE(f.eventually("miniserve_requests_running", 1));
    Client waiting(f.port());
    waiting.send(post("/v1/completions", completion(kPrompt, 2)));
    EXPECT_TRUE(f.eventually("miniserve_requests_waiting", 1));
    const auto refused = f.request(post("/v1/completions", completion(kPrompt, 2)));
    EXPECT_EQ(refused.status, 429);
    EXPECT_NE(refused.headers.find("Retry-After"), std::string::npos);
    EXPECT_EQ(f.metric("miniserve_rejected_total"), 1U);
    EXPECT_EQ(text_of(running.read_response()), f.expected_text(kPrompt, 500));
    EXPECT_EQ(text_of(waiting.read_response()), f.expected_text(kPrompt, 2));
}

TEST(Server, TimesOutAHalfSentRequestAndAnIdleConnection) {
    ServerOptions options = Fixture::named();
    options.request_timeout_seconds = 0.3;
    options.idle_timeout_seconds = 0.6;
    const Fixture f(options);
    Client half(f.port());
    half.send("GET /health HT");
    EXPECT_EQ(half.read_response().status, 408);
    EXPECT_TRUE(half.closed());
    Client idle(f.port());
    EXPECT_TRUE(idle.closed());
}

TEST(Server, AnswersBeforeClosingOnAnOversizedBody) {
    ServerOptions options = Fixture::named();
    options.limits.max_body_bytes = 1000;
    const Fixture f(options);
    Client client(f.port());
    client.send(post("/v1/completions", std::string(100'000, ' ')).substr(0, 50'000));
    EXPECT_EQ(client.read_response().status, 413);
}

TEST(Server, LimitsItsConnections) {
    ServerOptions options = Fixture::named();
    options.max_connections = 2;
    const Fixture f(options);
    Client a(f.port());
    a.send(get("/health"));
    EXPECT_EQ(a.read_response().status, 200);
    Client b(f.port());
    b.send(get("/health"));
    EXPECT_EQ(b.read_response().status, 200);
    Client c(f.port());
    EXPECT_EQ(c.read_response().status, 503);
}

}  // namespace
}  // namespace miniserve::server
