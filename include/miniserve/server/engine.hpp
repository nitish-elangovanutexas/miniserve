#pragma once

// The engine thread: it owns the scheduler and turns API requests into text.
// The I/O thread talks to it only through the two queues here.

#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "miniserve/sched/scheduler.hpp"
#include "miniserve/server/api.hpp"
#include "miniserve/server/metrics.hpp"
#include "miniserve/server/stop_matcher.hpp"
#include "miniserve/tokenizer/tokenizer.hpp"

namespace miniserve::server {

struct EngineOptions {
    /// max_tokens when a request does not say.
    std::size_t default_chat_tokens = 256;
    std::size_t default_completion_tokens = 16;
};

// NOLINTBEGIN(readability-redundant-member-init): as in api::Error
/// What happened to the request submitted under `key`. A request gets either
/// one kRejected, or kAccepted, any number of kText and one kDone.
struct EngineEvent {
    enum class Kind : std::uint8_t { kAccepted, kText, kDone, kRejected };
    std::uint64_t key = 0;
    Kind kind = Kind::kText;
    std::string text{};
    api::FinishReason reason = api::FinishReason::kStop;
    api::Usage usage{};
    api::Error error{};
};
// NOLINTEND(readability-redundant-member-init)

class Engine {
public:
    /// Starts the thread. The backends and tokenizer must outlive the engine;
    /// `draft`, if given, makes generation speculative.
    Engine(Backend& backend, const Tokenizer& tokenizer, const SchedulerOptions& scheduling,
           const EngineOptions& options = {}, Backend* draft = nullptr);
    ~Engine();
    Engine(const Engine&) = delete;
    Engine& operator=(const Engine&) = delete;

    void submit(std::uint64_t key, api::GenerationRequest request);
    /// After this, no further events arrive for `key` except ones already queued.
    void cancel(std::uint64_t key);
    /// Stops computing for a request whose client is not keeping up.
    void set_paused(std::uint64_t key, bool paused);

    /// Readable whenever there are events to take.
    int event_fd() const noexcept { return event_fd_; }
    std::vector<EngineEvent> take_events();

    /// The engine's metrics in the Prometheus text format.
    std::string metrics() const;

private:
    struct Command {
        enum class Kind : std::uint8_t { kSubmit, kCancel, kPause, kResume };
        Kind kind;
        std::uint64_t key;
        std::optional<api::GenerationRequest> request;
    };
    struct Active {
        std::uint64_t key;
        StreamDecoder decoder;
        StopMatcher stops;
        api::Usage usage;
        double submitted;
        double last_token = 0;
    };

    void run();
    void apply(Command& command);
    void start(std::uint64_t key, const api::GenerationRequest& request);
    void handle(const Event& event);
    void finish(RequestId id, Active& active, api::FinishReason reason, double now);
    void post(EngineEvent event);
    void push(Command command);
    void publish_metrics();

    Backend* backend_;
    const Tokenizer* tokenizer_;
    EngineOptions options_;

    // Owned by the engine thread.
    Scheduler scheduler_;
    std::unordered_map<RequestId, Active> active_;
    std::unordered_map<std::uint64_t, RequestId> by_key_;
    metrics::Histogram first_token_seconds_;
    metrics::Histogram between_tokens_seconds_;
    metrics::Histogram request_seconds_;
    std::uint64_t seeds_ = 0;
    std::vector<EngineEvent> produced_;

    mutable std::mutex mutex_;
    std::condition_variable wake_;
    std::vector<Command> commands_;
    std::vector<EngineEvent> events_;
    std::string metrics_text_;
    bool stopping_ = false;

    int event_fd_ = -1;
    std::thread thread_;
};

}  // namespace miniserve::server
