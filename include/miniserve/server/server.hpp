#pragma once

// The I/O thread: a non-blocking epoll HTTP/1.1 server in front of the engine.
// One request at a time per connection; later ones wait in its input buffer.

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <unordered_map>

#include "miniserve/server/engine.hpp"
#include "miniserve/server/http.hpp"

namespace miniserve::server {

struct ServerOptions {
    std::string host = "127.0.0.1";  // an IPv4 address
    std::uint16_t port = 8000;       // 0 picks a free one
    std::string model_name = "miniserve";
    std::size_t max_connections = 256;
    /// Unsent bytes above which a stream's generation pauses.
    std::size_t max_buffered_bytes = std::size_t{64} * 1024;
    /// SO_SNDBUF of accepted sockets; 0 keeps the system's.
    int socket_send_buffer = 0;
    double request_timeout_seconds = 30;  // to receive a whole request
    double idle_timeout_seconds = 60;     // between requests
    double write_timeout_seconds = 120;   // without the client taking a byte
    http::Limits limits;
};

class Server {
public:
    /// Binds and listens. Throws Error(io).
    Server(Engine& engine, const ServerOptions& options);
    ~Server();
    Server(const Server&) = delete;
    Server& operator=(const Server&) = delete;

    std::uint16_t port() const noexcept { return port_; }

    /// Serves until stop() is called.
    void run();
    /// Safe to call from another thread or from a signal handler.
    void stop() noexcept;

private:
    struct Connection;

    void accept_clients();
    void on_readable(Connection& c);
    void process_input(Connection& c);
    void route(Connection& c, http::Request& request);
    void begin_generation(Connection& c, const http::Request& request, bool chat);
    void on_engine_events();
    void on_event(Connection& c, EngineEvent& event);
    void respond(Connection& c, int status, std::string_view content_type, std::string_view body);
    void respond_error(Connection& c, const api::Error& error);
    static void send_chunk(Connection& c, std::string_view data);
    void end_request(Connection& c);
    bool flush(Connection& c);
    void update_interest(Connection& c);
    void close_connection(int fd);
    void expire(double now);

    Engine* engine_;
    ServerOptions options_;
    std::uint16_t port_ = 0;
    std::int64_t started_ = 0;  // Unix time
    int listen_fd_ = -1;
    int epoll_fd_ = -1;
    int stop_fd_ = -1;
    std::unordered_map<int, std::unique_ptr<Connection>> connections_;
    std::unordered_map<std::uint64_t, int> generating_;  // key to fd
    std::uint64_t next_key_ = 1;
    std::map<int, std::uint64_t> responses_;  // by status
};

}  // namespace miniserve::server
