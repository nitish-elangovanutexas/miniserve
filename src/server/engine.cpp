#include "miniserve/server/engine.hpp"

#include <sys/eventfd.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <exception>
#include <functional>
#include <random>

#include "miniserve/core/error.hpp"

namespace miniserve::server {
namespace {

double seconds_now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

const std::vector<double> kLatencyBuckets = {0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5,
                                             1,     2.5,  5,     10,   30,  60,   120};

}  // namespace

Engine::Engine(Backend& backend, const Tokenizer& tokenizer, const SchedulerOptions& scheduling,
               const EngineOptions& options, Backend* draft)
    : backend_(&backend),
      tokenizer_(&tokenizer),
      options_(options),
      scheduler_(backend, scheduling, draft),
      first_token_seconds_(kLatencyBuckets),
      between_tokens_seconds_(kLatencyBuckets),
      request_seconds_(kLatencyBuckets),
      // Requests without a seed differ from run to run, as sampling should.
      seeds_(std::random_device{}()),
      event_fd_(::eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC)) {
    if (event_fd_ < 0) {
        throw Error(ErrorCode::io, "engine: eventfd failed");
    }
    publish_metrics();
    thread_ = std::thread([this] { run(); });
}

Engine::~Engine() {
    {
        const std::lock_guard lock(mutex_);
        stopping_ = true;
    }
    wake_.notify_one();
    thread_.join();
    ::close(event_fd_);
}

void Engine::push(Command command) {
    {
        const std::lock_guard lock(mutex_);
        commands_.push_back(std::move(command));
    }
    wake_.notify_one();
}

void Engine::submit(std::uint64_t key, api::GenerationRequest request) {
    push({Command::Kind::kSubmit, key, std::move(request)});
}

void Engine::cancel(std::uint64_t key) {
    push({Command::Kind::kCancel, key, std::nullopt});
}

void Engine::set_paused(std::uint64_t key, bool paused) {
    push({paused ? Command::Kind::kPause : Command::Kind::kResume, key, std::nullopt});
}

std::vector<EngineEvent> Engine::take_events() {
    std::uint64_t count = 0;
    // Only clears the readiness; an empty counter is not an error.
    [[maybe_unused]] const auto ignored = ::read(event_fd_, &count, sizeof(count));
    const std::lock_guard lock(mutex_);
    return std::exchange(events_, {});
}

std::string Engine::metrics() const {
    const std::lock_guard lock(mutex_);
    return metrics_text_;
}

void Engine::run() {
    while (true) {
        std::vector<Command> commands;
        {
            std::unique_lock lock(mutex_);
            if (commands_.empty() && !stopping_ && !scheduler_.has_work()) {
                wake_.wait(lock, [this] { return stopping_ || !commands_.empty(); });
            }
            if (stopping_) {
                return;
            }
            commands.swap(commands_);
        }
        for (Command& command : commands) {
            apply(command);
        }
        try {
            for (const Event& event : scheduler_.step(seconds_now())) {
                handle(event);
            }
        } catch (const std::exception& error) {
            // Nothing that fails here should; if it does, fail every request
            // rather than leave clients waiting.
            for (auto& [id, active] : active_) {
                scheduler_.cancel(id);
                post({.key = active.key,
                      .kind = EngineEvent::Kind::kRejected,
                      .error = {.status = 500, .message = error.what(), .type = "server_error"}});
            }
            active_.clear();
            by_key_.clear();
        }
        publish_metrics();
        if (!produced_.empty()) {
            {
                const std::lock_guard lock(mutex_);
                std::move(produced_.begin(), produced_.end(), std::back_inserter(events_));
            }
            produced_.clear();
            const std::uint64_t one = 1;
            [[maybe_unused]] const auto ignored = ::write(event_fd_, &one, sizeof(one));
        }
    }
}

void Engine::post(EngineEvent event) {
    produced_.push_back(std::move(event));
}

void Engine::apply(Command& command) {
    if (command.request) {  // only a submission carries one
        try {
            start(command.key, *command.request);
        } catch (const std::exception& error) {
            post({.key = command.key,
                  .kind = EngineEvent::Kind::kRejected,
                  .error = {.message = error.what()}});
        }
        return;
    }
    const auto found = by_key_.find(command.key);
    if (found == by_key_.end()) {
        return;  // already finished
    }
    if (command.kind == Command::Kind::kCancel) {
        scheduler_.cancel(found->second);
        active_.erase(found->second);
        by_key_.erase(found);
    } else {
        scheduler_.set_paused(found->second, command.kind == Command::Kind::kPause);
    }
}

void Engine::start(std::uint64_t key, const api::GenerationRequest& request) {
    Request scheduled;
    if (request.chat) {
        scheduled.prompt = tokenizer_->encode(apply_chat_template(request.messages));
    } else if (!request.prompt_tokens.empty()) {
        scheduled.prompt = request.prompt_tokens;
    } else {
        scheduled.prompt = tokenizer_->encode(request.prompt);
    }
    scheduled.client = std::hash<std::string>{}(request.user);
    scheduled.sampling = request.sampling;
    scheduled.sampling.seed = request.seed ? *request.seed : ++seeds_;
    scheduled.ignore_eos = request.ignore_eos;

    const std::size_t length = scheduled.prompt.size();
    const std::size_t context = backend_->config().max_position_embeddings;
    const std::size_t pool =
        scheduler_.options().num_blocks * scheduler_.options().block_tokens + 1;
    if (request.max_tokens) {
        scheduled.max_new_tokens = *request.max_tokens;
    } else {
        // The default never asks for more than there is room for.
        const std::size_t limit = std::min(context, pool);
        const std::size_t room = length < limit ? limit - length : 1;
        scheduled.max_new_tokens = std::min(
            room, request.chat ? options_.default_chat_tokens : options_.default_completion_tokens);
    }

    const double now = seconds_now();
    RequestId id = 0;
    api::Error error;
    switch (scheduler_.submit(std::move(scheduled), now, id)) {
        case Admission::kAccepted:
            active_.emplace(id, Active{.key = key,
                                       .decoder = StreamDecoder(*tokenizer_),
                                       .stops = StopMatcher(request.stop),
                                       .usage = {.prompt_tokens = length},
                                       .submitted = now});
            by_key_.emplace(key, id);
            post({.key = key,
                  .kind = EngineEvent::Kind::kAccepted,
                  .usage = {.prompt_tokens = length}});
            return;
        case Admission::kQueueFull:
            error = {.status = 429,
                     .message = "the server is overloaded; try again later",
                     .type = "rate_limit_error",
                     .code = "server_overloaded"};
            break;
        case Admission::kTooLarge:
            error = {.message =
                         "the prompt and max_tokens do not fit the model's context or "
                         "this server's memory",
                     .code = "context_length_exceeded"};
            break;
        case Admission::kInvalid:
            error = {.message = "empty prompt or token id outside the vocabulary"};
            break;
    }
    post({.key = key, .kind = EngineEvent::Kind::kRejected, .error = std::move(error)});
}

void Engine::handle(const Event& event) {
    const auto found = active_.find(event.id);
    if (found == active_.end()) {
        return;
    }
    Active& active = found->second;
    const double now = seconds_now();
    std::string text;
    if (event.token) {
        if (active.usage.completion_tokens++ == 0) {
            first_token_seconds_.observe(now - active.submitted);
        } else {
            between_tokens_seconds_.observe(now - active.last_token);
        }
        active.last_token = now;
        text = active.stops.push(active.decoder.push(*event.token));
    }
    const bool done = event.finish != Finish::kNone || active.stops.stopped();
    if (done && !active.stops.stopped()) {
        text += active.stops.push(active.decoder.flush());
        text += active.stops.flush();
    }
    if (!text.empty()) {
        post({.key = active.key, .kind = EngineEvent::Kind::kText, .text = std::move(text)});
    }
    if (done) {
        const bool cut = event.finish == Finish::kLength && !active.stops.stopped();
        finish(event.id, active, cut ? api::FinishReason::kLength : api::FinishReason::kStop, now);
    }
}

void Engine::finish(RequestId id, Active& active, api::FinishReason reason, double now) {
    request_seconds_.observe(now - active.submitted);
    post({.key = active.key,
          .kind = EngineEvent::Kind::kDone,
          .reason = reason,
          .usage = active.usage});
    scheduler_.cancel(id);  // a no-op unless a stop string ended it early
    by_key_.erase(active.key);
    active_.erase(id);
}

void Engine::publish_metrics() {
    using metrics::write_value;
    const SchedulerStats stats = scheduler_.stats();
    const KvCache& cache = scheduler_.cache();
    std::string out;
    write_value(out, "miniserve_requests_waiting", "gauge", "Requests waiting for blocks.",
                stats.waiting);
    write_value(out, "miniserve_requests_running", "gauge", "Requests holding blocks.",
                stats.running);
    write_value(out, "miniserve_kv_blocks", "gauge", "Blocks in the KV pool.", cache.capacity());
    write_value(out, "miniserve_kv_blocks_in_use", "gauge", "Blocks some request is using.",
                cache.capacity() - cache.available_blocks());
    write_value(out, "miniserve_kv_blocks_cached", "gauge", "Idle blocks kept for prefix reuse.",
                cache.cached_blocks());
    write_value(out, "miniserve_prefix_lookup_tokens_total", "counter",
                "Prompt tokens of admitted requests.", stats.prefix_lookup_tokens);
    write_value(out, "miniserve_prefix_reused_tokens_total", "counter",
                "Prompt tokens served from the prefix cache.", stats.prefix_reused_tokens);
    write_value(out, "miniserve_preemptions_total", "counter", "Requests preempted.",
                stats.preemptions);
    write_value(out, "miniserve_rejected_total", "counter", "Requests refused.", stats.rejected);
    write_value(out, "miniserve_prompt_tokens_total", "counter",
                "Prompt tokens computed, recomputation included.", stats.prompt_tokens_computed);
    write_value(out, "miniserve_generated_tokens_total", "counter", "Tokens generated.",
                stats.generated_tokens);
    write_value(out, "miniserve_drafted_tokens_total", "counter",
                "Draft tokens checked by the target model.", stats.drafted_tokens);
    write_value(out, "miniserve_accepted_tokens_total", "counter", "Draft tokens kept.",
                stats.accepted_tokens);
    first_token_seconds_.write(out, "miniserve_time_to_first_token_seconds",
                               "From submission to the first token.");
    between_tokens_seconds_.write(out, "miniserve_inter_token_seconds",
                                  "Between consecutive tokens of a request.");
    request_seconds_.write(out, "miniserve_request_seconds", "From submission to the end.");
    const std::lock_guard lock(mutex_);
    metrics_text_ = std::move(out);
}

}  // namespace miniserve::server
