#pragma once

// Continuous batching over a Backend and a paged KV cache. No sockets, threads
// or clocks: one engine thread calls step(), and the caller says what time it is.
//
// A request's state is its list of known tokens (the prompt, then what has been
// generated) and how many of them have keys and values in the cache. Each step
// runs some of the uncomputed ones: for a decode that is the one newest token,
// for a prefill a chunk of the prompt. When a request has computed everything
// it knows, the logits at the last position give its next token. Preemption
// just frees the blocks and sets the computed count back to zero.
//
// With a draft model (speculative decoding), a decode drafts several tokens with
// it, batched across requests, and the target checks them all in one pass.
// Each model has its own KV cache. Greedy output is the same with and without;
// sampled output has the same distribution, and for a given seed does not
// depend on what else is running.

#include <cstddef>
#include <cstdint>
#include <deque>
#include <limits>
#include <list>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <unordered_map>
#include <vector>

#include "miniserve/kvcache/kv_cache.hpp"
#include "miniserve/model/backend.hpp"
#include "miniserve/model/sampler.hpp"

namespace miniserve {

using RequestId = std::uint64_t;

struct SchedulerOptions {
    std::size_t num_blocks = 512;
    std::size_t block_tokens = 16;
    std::size_t max_running = 32;    // requests holding blocks at once
    std::size_t step_tokens = 128;   // tokens in one forward pass
    std::size_t prefill_chunk = 64;  // of which one request's prompt may take
    std::size_t max_waiting = 128;   // beyond this, submit() refuses
    /// Blocks left free when admitting, for the running requests to grow into.
    std::size_t reserve_blocks = 16;
    /// Prompt tokens each client is credited per round of admission.
    std::size_t quantum_tokens = 256;
    /// The oldest request, once it has waited this long, is given every other
    /// admission, whoever's turn it is.
    double aging_seconds = 10.0;
    bool prefix_caching = true;
    /// Tokens drafted per decode, when there is a draft model.
    std::size_t draft_tokens = 4;
};

struct Request {
    std::uint64_t client = 0;  // requests are shared fairly between clients
    std::vector<TokenId> prompt;
    std::size_t max_new_tokens = 128;
    SamplingParams sampling;
    bool ignore_eos = false;
};

enum class Admission : std::uint8_t {
    kAccepted,
    kQueueFull,  // try again later
    kTooLarge,   // could never fit: the model's context or the KV pool is too small
    kInvalid,    // empty prompt, bad token id or bad sampling parameters
};

enum class Finish : std::uint8_t {
    kNone,
    kEndOfSequence,  // the model ended its turn; the event carries no token
    kLength,         // max_new_tokens reached
};

struct Event {
    RequestId id = 0;
    std::optional<TokenId> token;
    Finish finish = Finish::kNone;
};

struct SchedulerStats {
    std::size_t waiting = 0;
    std::size_t running = 0;
    std::uint64_t preemptions = 0;
    std::uint64_t rejected = 0;
    std::uint64_t prompt_tokens_computed = 0;  // includes recomputation
    std::uint64_t generated_tokens = 0;
    std::uint64_t prefix_lookup_tokens = 0;  // of the prompts admitted
    std::uint64_t prefix_reused_tokens = 0;  // of those, served from the cache
    std::uint64_t drafted_tokens = 0;        // put to the target for checking
    std::uint64_t accepted_tokens = 0;       // of those, kept
};

class Scheduler {
public:
    /// The backends must outlive the scheduler, which owns their KV memory.
    /// `draft`, if given, must have the same vocabulary; its pool has the same
    /// number and size of blocks.
    Scheduler(Backend& backend, const SchedulerOptions& options, Backend* draft = nullptr);

    /// The most tokens a request can ever hold, its prompt and its output
    /// together: the shorter context, or what the KV pool has room for.
    std::size_t max_request_tokens() const noexcept;

    /// On kAccepted, `id` names the request in events.
    Admission submit(Request request, double now, RequestId& id);

    /// Frees everything the request holds. False if it is not live.
    bool cancel(RequestId id);

    /// A paused request computes nothing, for a client that is not keeping up.
    /// It keeps its blocks until another request needs them; once preempted it
    /// waits until it is resumed.
    void set_paused(RequestId id, bool paused);

    /// Admits what fits, runs one forward pass and returns what it produced.
    std::vector<Event> step(double now);

    /// Whether step() would compute anything.
    bool has_work() const noexcept;

    SchedulerStats stats() const noexcept;
    const KvCache& cache() const noexcept { return cache_; }
    const SchedulerOptions& options() const noexcept { return options_; }

private:
    static constexpr SequenceId kNotRunning = std::numeric_limits<SequenceId>::max();

    struct State {
        RequestId id = 0;
        std::uint64_t client = 0;
        std::vector<TokenId> tokens;  // prompt, then generated
        std::size_t prompt_length = 0;
        std::size_t max_new_tokens = 0;
        bool ignore_eos = false;
        bool paused = false;
        bool counted = false;  // in the prefix cache figures
        double submitted = 0;
        Sampler sampler;
        SequenceId sequence = kNotRunning;
        std::size_t computed = 0;  // tokens whose KV is written
        SequenceId draft_sequence = kNotRunning;
        std::size_t draft_computed = 0;
        std::uint64_t last_step = 0;  // the last step it was part of
        Rng draft_rng{0};
        bool running() const noexcept { return sequence != kNotRunning; }
    };
    // One running request's share of the current step.
    struct Slot {
        State* state = nullptr;
        std::size_t count = 0;     // known tokens the target computes
        bool logits = false;       // and whether the last one's logits are wanted
        std::size_t drafts = 0;    // tokens to draft and check; 0 is a plain pass
        std::size_t catch_up = 0;  // known tokens the draft computes
        std::vector<TokenId> drafted;
        std::vector<std::vector<TokenProbability>> drafted_from;  // q for each
    };

    std::size_t blocks_for(std::size_t tokens) const noexcept;
    void admit(double now);
    State* next_waiting(double now);
    void take_waiting(State* state);
    bool start(State& state);
    void preempt(State& state);
    std::size_t draft_length(const State& state) const noexcept;
    Slot wanted(State& state, std::size_t budget) const;
    bool reserve(const Slot& slot);
    std::vector<Slot> plan_step();
    void draft(std::vector<Slot>& plan);
    void verify(Slot& slot, std::span<const float> logits, std::vector<Event>& events);
    bool emit(State& state, TokenId token, std::vector<Event>& events);
    void remove(State& state);

    Backend* backend_;
    SchedulerOptions options_;
    KvCache cache_;
    Backend* draft_backend_ = nullptr;
    std::unique_ptr<KvCache> draft_cache_;  // null without a draft
    std::uint64_t step_ = 0;
    std::uint64_t drafted_tokens_ = 0;
    std::uint64_t accepted_tokens_ = 0;
    RequestId next_id_ = 1;
    std::unordered_map<RequestId, std::unique_ptr<State>> requests_;
    std::vector<State*> running_;   // oldest admission first
    std::deque<State*> preempted_;  // served before any new request

    // Deficit round robin over the clients that have requests waiting.
    struct Client {
        std::deque<State*> queue;
        std::size_t deficit = 0;
    };
    std::map<std::uint64_t, Client> clients_;
    std::list<std::uint64_t> round_;   // clients with a queue; front is next
    std::size_t waiting_ = 0;          // new requests, not counting preempted
    bool picked_by_age_ = false;       // why next_waiting chose what it did
    bool last_picked_by_age_ = false;  // the same for the last one admitted

    std::uint64_t preemptions_ = 0;
    std::uint64_t rejected_ = 0;
    std::uint64_t prompt_tokens_computed_ = 0;
    std::uint64_t generated_tokens_ = 0;
    std::uint64_t prefix_lookup_tokens_ = 0;
    std::uint64_t prefix_reused_tokens_ = 0;
};

}  // namespace miniserve
