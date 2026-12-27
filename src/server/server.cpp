#include "miniserve/server/server.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/epoll.h>
#include <sys/eventfd.h>
#include <sys/socket.h>
#include <unistd.h>

#include <array>
#include <cerrno>
#include <chrono>
#include <cstring>
#include <ctime>
#include <vector>

#include "miniserve/core/error.hpp"

namespace miniserve::server {
namespace {

double seconds_now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

[[noreturn]] void io_failure(const char* what) {
    throw Error(ErrorCode::io, std::string("server: ") + what + ": " +
                                   std::error_code(errno, std::generic_category()).message());
}

void watch(int epoll_fd, int op, int fd, std::uint32_t events) {
    epoll_event event{};
    event.events = events;
    event.data.fd = fd;
    if (::epoll_ctl(epoll_fd, op, fd, &event) != 0) {
        io_failure("epoll_ctl");
    }
}

constexpr std::string_view kJson = "application/json";
constexpr double kLingerSeconds = 2;

}  // namespace

struct Server::Connection {
    int fd = -1;
    std::string in;
    std::string out;
    std::size_t sent = 0;  // of out
    std::uint32_t interest = EPOLLIN;
    bool close_after_flush = false;
    bool draining = false;  // our side is shut; discarding until the peer's is
    bool sent_continue = false;
    double since = 0;          // of the request being read, or of going idle
    double last_progress = 0;  // of writing

    // The request being answered, if any.
    std::uint64_t key = 0;  // 0: reading
    bool stream = false;
    bool include_usage = false;
    bool keep_alive = true;
    bool http11 = true;
    bool headers_sent = false;
    bool paused = false;
    api::ResponseHeader header;
    std::string text;  // of a response that is not streamed

    std::size_t unsent() const { return out.size() - sent; }
    void append(std::string_view data) {
        if (unsent() == 0) {
            last_progress = seconds_now();  // the write timeout starts now
        }
        out += data;
    }
};

Server::Server(Engine& engine, const ServerOptions& options)
    : engine_(&engine), options_(options), started_(std::time(nullptr)) {
    listen_fd_ = ::socket(AF_INET, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
    if (listen_fd_ < 0) {
        io_failure("socket");
    }
    const int on = 1;
    ::setsockopt(listen_fd_, SOL_SOCKET, SO_REUSEADDR, &on, sizeof(on));
    sockaddr_in address{};
    address.sin_family = AF_INET;
    address.sin_port = htons(options.port);
    if (::inet_pton(AF_INET, options.host.c_str(), &address.sin_addr) != 1) {
        throw Error(ErrorCode::invalid_argument, "server: not an IPv4 address: " + options.host);
    }
    if (::bind(listen_fd_, reinterpret_cast<const sockaddr*>(&address), sizeof(address)) != 0) {
        io_failure("bind");
    }
    if (::listen(listen_fd_, 128) != 0) {
        io_failure("listen");
    }
    socklen_t length = sizeof(address);
    ::getsockname(listen_fd_, reinterpret_cast<sockaddr*>(&address), &length);
    port_ = ntohs(address.sin_port);

    epoll_fd_ = ::epoll_create1(EPOLL_CLOEXEC);
    stop_fd_ = ::eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC);
    if (epoll_fd_ < 0 || stop_fd_ < 0) {
        io_failure("epoll_create1 or eventfd");
    }
    watch(epoll_fd_, EPOLL_CTL_ADD, listen_fd_, EPOLLIN);
    watch(epoll_fd_, EPOLL_CTL_ADD, stop_fd_, EPOLLIN);
    watch(epoll_fd_, EPOLL_CTL_ADD, engine.event_fd(), EPOLLIN);
}

Server::~Server() {
    for (const auto& [fd, connection] : connections_) {
        if (connection->key != 0) {
            engine_->cancel(connection->key);
        }
        ::close(fd);
    }
    ::close(listen_fd_);
    ::close(epoll_fd_);
    ::close(stop_fd_);
}

// NOLINTNEXTLINE(readability-make-member-function-const): it changes what run() does
void Server::stop() noexcept {
    const std::uint64_t one = 1;
    [[maybe_unused]] const auto ignored = ::write(stop_fd_, &one, sizeof(one));
}

void Server::run() {
    std::array<epoll_event, 64> events{};
    double last_expiry = seconds_now();
    while (true) {
        const int count =
            ::epoll_wait(epoll_fd_, events.data(), static_cast<int>(events.size()), 250);
        if (count < 0 && errno != EINTR) {
            io_failure("epoll_wait");
        }
        for (int i = 0; i < count; ++i) {
            const int fd = events[static_cast<std::size_t>(i)].data.fd;
            const std::uint32_t ready = events[static_cast<std::size_t>(i)].events;
            if (fd == stop_fd_) {
                return;
            }
            if (fd == listen_fd_) {
                accept_clients();
                continue;
            }
            if (fd == engine_->event_fd()) {
                on_engine_events();
                continue;
            }
            auto found = connections_.find(fd);
            if (found == connections_.end()) {
                continue;  // closed earlier in this round
            }
            if ((ready & (EPOLLERR | EPOLLHUP)) != 0) {
                close_connection(fd);
                continue;
            }
            if ((ready & EPOLLOUT) != 0 && !flush(*found->second)) {
                continue;
            }
            if ((ready & EPOLLIN) != 0) {
                found = connections_.find(fd);
                if (found != connections_.end()) {
                    on_readable(*found->second);
                }
            }
        }
        const double now = seconds_now();
        if (now - last_expiry >= 0.25) {
            expire(now);
            last_expiry = now;
        }
    }
}

void Server::accept_clients() {
    while (true) {
        const int fd = ::accept4(listen_fd_, nullptr, nullptr, SOCK_NONBLOCK | SOCK_CLOEXEC);
        if (fd < 0) {
            return;  // none left, or a failed handshake
        }
        const int on = 1;
        ::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &on, sizeof(on));
        if (options_.socket_send_buffer > 0) {
            ::setsockopt(fd, SOL_SOCKET, SO_SNDBUF, &options_.socket_send_buffer,
                         sizeof(options_.socket_send_buffer));
        }
        if (connections_.size() >= 2 * options_.max_connections) {
            ::close(fd);
            continue;
        }
        auto connection = std::make_unique<Connection>();
        connection->fd = fd;
        connection->since = seconds_now();
        const bool full = connections_.size() >= options_.max_connections;
        watch(epoll_fd_, EPOLL_CTL_ADD, fd, EPOLLIN);
        Connection& c = *connections_.emplace(fd, std::move(connection)).first->second;
        if (full) {
            c.keep_alive = false;
            respond_error(
                c, {.status = 503, .message = "too many connections", .type = "server_error"});
        }
    }
}

void Server::on_readable(Connection& c) {
    std::array<char, std::size_t{16} * 1024> buffer{};
    const int fd = c.fd;
    // No single request is longer than this.
    const std::size_t most = options_.limits.max_header_bytes + options_.limits.max_body_bytes;
    // Bounded per round, so one fast sender cannot hold the thread.
    for (int reads = 0; reads < 16 && c.in.size() <= most; ++reads) {
        const ssize_t n = ::recv(fd, buffer.data(), buffer.size(), 0);
        if (n == 0 || (n < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR)) {
            close_connection(fd);  // cancels whatever it was waiting for
            return;
        }
        if (n < 0) {
            break;
        }
        if (c.close_after_flush) {
            continue;  // nothing more will be answered
        }
        if (c.in.empty() && c.key == 0) {
            c.since = seconds_now();
        }
        c.in.append(buffer.data(), static_cast<std::size_t>(n));
    }
    process_input(c);
    // What is left is waiting behind the request being answered.
    const auto found = connections_.find(fd);
    if (found != connections_.end() && found->second->in.size() > most) {
        close_connection(fd);
    }
}

void Server::process_input(Connection& c) {
    const int fd = c.fd;
    while (connections_.contains(fd) && c.key == 0 && !c.close_after_flush && !c.in.empty()) {
        http::ParseResult result = http::parse_request(c.in, options_.limits);
        if (result.status == http::Status::kIncomplete) {
            if (result.expects_continue && !c.sent_continue) {
                c.sent_continue = true;
                c.append("HTTP/1.1 100 Continue\r\n\r\n");
                flush(c);
            }
            return;
        }
        if (result.status == http::Status::kError) {
            c.keep_alive = false;
            c.in.clear();
            respond_error(c, {.status = result.error_status,
                              .message = std::string(http::reason_phrase(result.error_status))});
            return;
        }
        c.in.erase(0, result.consumed);
        c.sent_continue = false;
        c.keep_alive = result.request.keep_alive;
        c.http11 = result.request.http11;
        route(c, result.request);
    }
}

void Server::route(Connection& c, http::Request& request) {
    const std::string_view target =
        std::string_view(request.target).substr(0, request.target.find('?'));
    const bool chat = target == "/v1/chat/completions";
    const bool generation = chat || target == "/v1/completions";
    const bool readable = target == "/health" || target == "/metrics" || target == "/v1/models" ||
                          target == "/v1/models/" + options_.model_name;
    if (!generation && !readable) {
        respond_error(c, {.status = 404, .message = "no such endpoint"});
        return;
    }
    if (request.method != (generation ? "POST" : "GET")) {
        respond_error(c, {.status = 405, .message = "method not allowed"});
        return;
    }
    if (generation) {
        begin_generation(c, request, chat);
    } else if (target == "/health") {
        respond(c, 200, kJson, R"({"status":"ok"})");
    } else if (target == "/metrics") {
        std::string text = engine_->metrics();
        metrics::write_value(text, "miniserve_connections", "gauge", "Open connections.",
                             connections_.size());
        text +=
            "# HELP miniserve_http_responses_total Responses sent, by status.\n"
            "# TYPE miniserve_http_responses_total counter\n";
        for (const auto& [status, count] : responses_) {
            text += "miniserve_http_responses_total{status=\"" + std::to_string(status) + "\"} " +
                    std::to_string(count) + "\n";
        }
        respond(c, 200, "text/plain; version=0.0.4", text);
    } else {
        const std::string list = api::models_body(options_.model_name, started_);
        // A single model is the list's one element.
        const std::size_t begin = list.find('[') + 1;
        respond(c, 200, kJson,
                target == "/v1/models" ? list : list.substr(begin, list.rfind(']') - begin));
    }
}

void Server::begin_generation(Connection& c, const http::Request& request, bool chat) {
    auto parsed = api::parse_generation_request(request.body, chat);
    if (const auto* error = std::get_if<api::Error>(&parsed)) {
        respond_error(c, *error);
        return;
    }
    auto& generation = std::get<api::GenerationRequest>(parsed);
    if (generation.model != options_.model_name) {
        respond_error(c, {.status = 404,
                          .message = "the model '" + generation.model + "' does not exist",
                          .param = "model",
                          .code = "model_not_found"});
        return;
    }
    c.key = next_key_++;
    c.stream = generation.stream;
    c.include_usage = generation.include_usage;
    c.headers_sent = false;
    c.paused = false;
    c.text.clear();
    c.header = {.id = (chat ? "chatcmpl-" : "cmpl-") + std::to_string(started_) + "-" +
                      std::to_string(c.key),
                .model = options_.model_name,
                .created = std::time(nullptr),
                .chat = chat};
    generating_.emplace(c.key, c.fd);
    engine_->submit(c.key, std::move(generation));
}

void Server::on_engine_events() {
    for (EngineEvent& event : engine_->take_events()) {
        const auto found = generating_.find(event.key);
        if (found == generating_.end()) {
            continue;  // the client has gone
        }
        const auto connection = connections_.find(found->second);
        if (connection != connections_.end()) {
            on_event(*connection->second, event);
        }
    }
}

void Server::on_event(Connection& c, EngineEvent& event) {
    const int fd = c.fd;
    switch (event.kind) {
        case EngineEvent::Kind::kRejected:
            if (c.headers_sent) {
                close_connection(fd);  // too late for a status line
                return;
            }
            end_request(c);
            respond_error(c, event.error);
            break;
        case EngineEvent::Kind::kAccepted:
            if (!c.stream) {
                return;
            }
            c.headers_sent = true;
            ++responses_[200];
            // HTTP/1.0 has no chunked coding: the end of the stream is the
            // end of the connection.
            c.keep_alive = c.keep_alive && c.http11;
            c.append(
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
                "Cache-Control: no-cache\r\n");
            c.append(c.http11 ? "Transfer-Encoding: chunked\r\n" : "");
            c.append(c.keep_alive ? "\r\n" : "Connection: close\r\n\r\n");
            if (c.header.chat) {
                send_chunk(c, api::stream_chunk(c.header, "", true, std::nullopt, c.include_usage));
            }
            flush(c);
            return;
        case EngineEvent::Kind::kText:
            if (!c.stream) {
                c.text += event.text;
                return;
            }
            send_chunk(
                c, api::stream_chunk(c.header, event.text, false, std::nullopt, c.include_usage));
            flush(c);
            return;
        case EngineEvent::Kind::kDone:
            if (c.stream) {
                send_chunk(c,
                           api::stream_chunk(c.header, "", false, event.reason, c.include_usage));
                if (c.include_usage) {
                    send_chunk(c, api::stream_usage_chunk(c.header, event.usage));
                }
                send_chunk(c, api::kStreamDone);
                c.append(c.http11 ? "0\r\n\r\n" : "");
                c.close_after_flush = !c.keep_alive;
                end_request(c);
                if (!flush(c)) {
                    return;
                }
            } else {
                end_request(c);
                respond(c, 200, kJson,
                        api::response_body(c.header, c.text, event.reason, event.usage));
            }
            break;
    }
    // A request that arrived while this one was running.
    const auto again = connections_.find(fd);
    if (again != connections_.end()) {
        process_input(*again->second);
    }
}

void Server::end_request(Connection& c) {
    generating_.erase(c.key);
    c.key = 0;
    c.since = seconds_now();
}

void Server::respond(Connection& c, int status, std::string_view content_type,
                     std::string_view body) {
    ++responses_[status];
    std::string head = "HTTP/1.1 " + std::to_string(status) + " ";
    head += http::reason_phrase(status);
    head += "\r\nContent-Type: ";
    head += content_type;
    head += "\r\nContent-Length: " + std::to_string(body.size()) + "\r\n";
    if (status == 429 || status == 503) {
        head += "Retry-After: 1\r\n";
    }
    head += c.keep_alive ? "\r\n" : "Connection: close\r\n\r\n";
    c.append(head);
    c.append(body);
    c.close_after_flush = !c.keep_alive;
    flush(c);
}

void Server::respond_error(Connection& c, const api::Error& error) {
    respond(c, error.status, kJson, api::error_body(error));
}

void Server::send_chunk(Connection& c, std::string_view data) {
    if (!c.http11) {
        c.append(data);
        return;
    }
    std::array<char, 24> size{};
    const int n = std::snprintf(size.data(), size.size(), "%zx\r\n", data.size());
    c.append({size.data(), static_cast<std::size_t>(n)});
    c.append(data);
    c.append("\r\n");
}

// Writes what the socket will take. False if the connection was closed, in
// which case `c` no longer exists.
bool Server::flush(Connection& c) {
    while (c.unsent() > 0) {
        const ssize_t n = ::send(c.fd, c.out.data() + c.sent, c.unsent(), MSG_NOSIGNAL);
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            if (errno == EAGAIN || errno == EWOULDBLOCK) {
                break;
            }
            close_connection(c.fd);
            return false;
        }
        c.sent += static_cast<std::size_t>(n);
        c.last_progress = seconds_now();
    }
    if (c.unsent() == 0) {
        c.out.clear();
        c.sent = 0;
        if (c.close_after_flush && !c.draining) {
            // Closing with unread input would reset the connection and could
            // destroy the response, so shut our side and wait for the peer's.
            ::shutdown(c.fd, SHUT_WR);
            c.draining = true;
            c.since = seconds_now();
        }
    } else if (c.sent > c.out.size() / 2) {
        c.out.erase(0, c.sent);
        c.sent = 0;
    }
    // Backpressure: generate no further than the client is reading.
    if (c.key != 0) {
        const bool pause = c.paused ? c.unsent() > options_.max_buffered_bytes / 2
                                    : c.unsent() > options_.max_buffered_bytes;
        if (pause != c.paused) {
            c.paused = pause;
            engine_->set_paused(c.key, pause);
        }
    }
    update_interest(c);
    return true;
}

// NOLINTNEXTLINE(readability-make-member-function-const): it changes the epoll set
void Server::update_interest(Connection& c) {
    const std::uint32_t interest = EPOLLIN | (c.unsent() > 0 ? EPOLLOUT : 0U);
    if (interest != c.interest) {
        c.interest = interest;
        watch(epoll_fd_, EPOLL_CTL_MOD, c.fd, interest);
    }
}

void Server::close_connection(int fd) {
    const auto found = connections_.find(fd);
    if (found == connections_.end()) {
        return;
    }
    const std::uint64_t key = found->second->key;
    if (key != 0) {
        engine_->cancel(key);
        generating_.erase(key);
    }
    ::close(fd);  // also removes it from the epoll set
    connections_.erase(found);
}

void Server::expire(double now) {
    std::vector<int> expired;
    std::vector<int> late;
    for (const auto& [fd, c] : connections_) {
        if (c->draining) {
            if (now - c->since > kLingerSeconds) {
                expired.push_back(fd);
            }
        } else if (c->unsent() > 0) {
            if (now - c->last_progress > options_.write_timeout_seconds) {
                expired.push_back(fd);
            }
        } else if (c->key == 0) {
            if (!c->in.empty() && now - c->since > options_.request_timeout_seconds) {
                late.push_back(fd);
            } else if (c->in.empty() && now - c->since > options_.idle_timeout_seconds) {
                expired.push_back(fd);
            }
        }
    }
    for (const int fd : expired) {
        close_connection(fd);
    }
    for (const int fd : late) {
        const auto found = connections_.find(fd);
        if (found != connections_.end()) {
            found->second->keep_alive = false;
            found->second->in.clear();
            respond_error(*found->second, {.status = 408, .message = "request timed out"});
        }
    }
}

}  // namespace miniserve::server
