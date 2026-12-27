#include "miniserve/sched/scheduler.hpp"

#include <algorithm>
#include <cmath>

#include "miniserve/core/error.hpp"

namespace miniserve {
namespace {

bool valid_sampling(const SamplingParams& p) {
    return std::isfinite(p.temperature) && p.temperature >= 0 && p.top_p > 0 && p.top_p <= 1 &&
           std::isfinite(p.repetition_penalty) && p.repetition_penalty > 0;
}

}  // namespace

Scheduler::Scheduler(Backend& backend, const SchedulerOptions& options)
    : backend_(&backend),
      options_(options),
      cache_(backend, options.num_blocks, options.block_tokens) {
    if (options.max_running == 0 || options.step_tokens == 0 || options.prefill_chunk == 0 ||
        options.quantum_tokens == 0 || options.reserve_blocks >= options.num_blocks) {
        throw Error(ErrorCode::invalid_argument, "scheduler: invalid options");
    }
}

std::size_t Scheduler::blocks_for(std::size_t tokens) const noexcept {
    return (tokens + options_.block_tokens - 1) / options_.block_tokens;
}

Admission Scheduler::submit(Request request, double now, RequestId& id) {
    const ModelConfig& config = backend_->config();
    const bool bad_token = std::any_of(
        request.prompt.begin(), request.prompt.end(),
        [&](TokenId t) { return t < 0 || static_cast<std::size_t>(t) >= config.vocab_size; });
    if (request.prompt.empty() || request.max_new_tokens == 0 || bad_token ||
        !valid_sampling(request.sampling)) {
        ++rejected_;
        return Admission::kInvalid;
    }
    // Everything it may ever hold must fit, or it could run forever into
    // preemption. The newest token is never written to the cache.
    const std::size_t limit = config.max_position_embeddings;
    if (request.prompt.size() >= limit || request.max_new_tokens > limit - request.prompt.size() ||
        blocks_for(request.prompt.size() + request.max_new_tokens - 1) > options_.num_blocks) {
        ++rejected_;
        return Admission::kTooLarge;
    }
    if (waiting_ >= options_.max_waiting) {
        ++rejected_;
        return Admission::kQueueFull;
    }
    id = next_id_++;
    auto state = std::make_unique<State>(State{.id = id,
                                               .client = request.client,
                                               .tokens = std::move(request.prompt),
                                               .max_new_tokens = request.max_new_tokens,
                                               .ignore_eos = request.ignore_eos,
                                               .submitted = now,
                                               .sampler = Sampler(request.sampling)});
    state->prompt_length = state->tokens.size();
    state->sampler.observe(state->tokens);
    Client& client = clients_[state->client];
    if (client.queue.empty()) {
        round_.push_back(state->client);
    }
    client.queue.push_back(state.get());
    ++waiting_;
    requests_.emplace(id, std::move(state));
    return Admission::kAccepted;
}

// Whose turn it is. Calling it again without take_waiting gives the same answer,
// so a request that does not fit yet keeps its place.
Scheduler::State* Scheduler::next_waiting(double now) {
    for (State* state : preempted_) {
        if (!state->paused) {
            return state;
        }
    }
    if (round_.empty()) {
        return nullptr;
    }
    State* oldest = clients_.at(round_.front()).queue.front();
    for (const std::uint64_t id : round_) {
        State* head = clients_.at(id).queue.front();
        if (head->id < oldest->id) {
            oldest = head;
        }
    }
    if (now - oldest->submitted >= options_.aging_seconds) {
        return oldest;
    }
    while (true) {
        Client& client = clients_.at(round_.front());
        if (client.deficit >= client.queue.front()->prompt_length) {
            return client.queue.front();
        }
        client.deficit += options_.quantum_tokens;
        round_.splice(round_.end(), round_, round_.begin());
    }
}

void Scheduler::take_waiting(State* state) {
    if (std::erase(preempted_, state) != 0) {
        return;
    }
    Client& client = clients_.at(state->client);
    client.queue.pop_front();
    client.deficit -= std::min(client.deficit, state->prompt_length);
    --waiting_;
    if (client.queue.empty()) {
        // An idle client keeps no credit.
        round_.remove(state->client);
        clients_.erase(state->client);
    }
}

// Gives the request a sequence, if its prompt fits beside the running ones.
bool Scheduler::start(State& state) {
    const SequenceId sequence = cache_.create();
    std::size_t reused = 0;
    if (options_.prefix_caching) {
        reused = cache_.reuse_prefix(sequence, state.tokens);
    }
    const std::size_t needed = blocks_for(state.tokens.size()) - cache_.blocks(sequence).size();
    const std::size_t reserve = running_.empty() ? 0 : options_.reserve_blocks;
    if (needed + reserve > cache_.available_blocks()) {
        cache_.release(sequence);
        return false;
    }
    state.sequence = sequence;
    state.computed = reused;
    prefix_lookup_tokens_ += state.tokens.size();
    prefix_reused_tokens_ += reused;
    return true;
}

void Scheduler::admit(double now) {
    while (running_.size() < options_.max_running) {
        State* state = next_waiting(now);
        if (state == nullptr) {
            return;
        }
        if (start(*state)) {
            take_waiting(state);
            running_.push_back(state);
            continue;
        }
        // Blocks held by a request nobody is reading are taken back first.
        const auto paused = std::find_if(running_.rbegin(), running_.rend(),
                                         [](const State* s) { return s->paused; });
        if (paused == running_.rend()) {
            // In order: letting a smaller request past one that does not fit
            // would starve the large one.
            return;
        }
        preempt(**paused);
    }
}

void Scheduler::preempt(State& state) {
    cache_.release(state.sequence);
    state.sequence = kNotRunning;
    state.computed = 0;
    std::erase(running_, &state);
    // Older requests first.
    const auto place = std::find_if(preempted_.begin(), preempted_.end(),
                                    [&](const State* other) { return other->id > state.id; });
    preempted_.insert(place, &state);
    ++preemptions_;
}

// Chooses the tokens of this step and reserves their place in the cache:
// decodes first, so that prompts never stall the requests already generating,
// then prompt chunks in admission order within what is left of the budget.
std::vector<Scheduler::Slot> Scheduler::plan_step() {
    std::vector<Slot> plan;
    std::size_t budget = options_.step_tokens;
    for (const bool decodes : {true, false}) {
        // A copy: preemption changes running_.
        const std::vector<State*> candidates = running_;
        for (State* state : candidates) {
            if (budget == 0) {
                break;
            }
            const std::size_t pending = state->tokens.size() - state->computed;
            const bool is_decode = state->computed >= state->prompt_length && pending == 1;
            if (!state->running() || state->paused || is_decode != decodes) {
                continue;
            }
            const std::size_t count = std::min({pending, options_.prefill_chunk, budget});
            const std::span<const TokenId> tokens =
                std::span(state->tokens).subspan(state->computed, count);
            // Out of blocks: take them from paused requests, then from the
            // youngest, which may be this one.
            while (state->running() && !cache_.append(state->sequence, tokens)) {
                const auto paused =
                    std::find_if(running_.rbegin(), running_.rend(),
                                 [&](const State* s) { return s->paused && s != state; });
                State* victim = paused != running_.rend() ? *paused : running_.back();
                std::erase_if(plan, [&](const Slot& slot) {
                    if (slot.state != victim) {
                        return false;
                    }
                    budget += slot.count;
                    return true;
                });
                preempt(*victim);
            }
            if (!state->running()) {
                continue;
            }
            plan.push_back({state, count, state->computed + count == state->tokens.size()});
            budget -= count;
        }
    }
    return plan;
}

std::vector<Event> Scheduler::step(double now) {
    admit(now);
    const std::vector<Slot> plan = plan_step();
    if (plan.empty()) {
        return {};
    }
    std::vector<SequenceBatch> batch;
    batch.reserve(plan.size());
    std::size_t logit_rows = 0;
    for (const Slot& slot : plan) {
        const State& state = *slot.state;
        batch.push_back({cache_.blocks(state.sequence), state.computed,
                         std::span(state.tokens).subspan(state.computed, slot.count),
                         slot.logits ? std::size_t{1} : std::size_t{0}});
        logit_rows += slot.logits ? 1U : 0U;
    }
    const std::size_t vocab = backend_->config().vocab_size;
    std::vector<float> logits(logit_rows * vocab);
    backend_->forward(batch, logits);

    std::vector<Event> events;
    std::size_t row = 0;
    for (const Slot& slot : plan) {
        State& state = *slot.state;
        if (state.computed < state.prompt_length) {
            prompt_tokens_computed_ += slot.count;
        }
        state.computed += slot.count;
        if (options_.prefix_caching) {
            cache_.publish(state.sequence);
        }
        if (!slot.logits) {
            continue;
        }
        const TokenId token = state.sampler.sample(std::span(logits).subspan(row * vocab, vocab));
        ++row;
        const auto& eos = backend_->config().eos_token_ids;
        if (!state.ignore_eos && std::find(eos.begin(), eos.end(), token) != eos.end()) {
            events.push_back({state.id, std::nullopt, Finish::kEndOfSequence});
            remove(state);
            continue;
        }
        state.tokens.push_back(token);
        ++generated_tokens_;
        const bool done = state.tokens.size() - state.prompt_length >= state.max_new_tokens;
        events.push_back({state.id, token, done ? Finish::kLength : Finish::kNone});
        if (done) {
            remove(state);
        }
    }
    return events;
}

// A finished or cancelled request that is running or preempted.
void Scheduler::remove(State& state) {
    if (state.running()) {
        cache_.release(state.sequence);
    }
    std::erase(running_, &state);
    std::erase(preempted_, &state);
    requests_.erase(state.id);
}

bool Scheduler::cancel(RequestId id) {
    const auto found = requests_.find(id);
    if (found == requests_.end()) {
        return false;
    }
    State& state = *found->second;
    const auto client = clients_.find(state.client);
    if (client != clients_.end() && std::erase(client->second.queue, &state) != 0) {
        --waiting_;
        if (client->second.queue.empty()) {
            round_.remove(state.client);
            clients_.erase(client);
        }
    }
    remove(state);
    return true;
}

void Scheduler::set_paused(RequestId id, bool paused) {
    const auto found = requests_.find(id);
    if (found != requests_.end()) {
        found->second->paused = paused;
    }
}

bool Scheduler::has_work() const noexcept {
    const auto ready = [](const State* s) { return !s->paused; };
    if (std::any_of(running_.begin(), running_.end(), ready)) {
        return true;
    }
    return running_.size() < options_.max_running &&
           (waiting_ != 0 || std::any_of(preempted_.begin(), preempted_.end(), ready));
}

SchedulerStats Scheduler::stats() const noexcept {
    return {.waiting = waiting_ + preempted_.size(),
            .running = running_.size(),
            .preemptions = preemptions_,
            .rejected = rejected_,
            .prompt_tokens_computed = prompt_tokens_computed_,
            .generated_tokens = generated_tokens_,
            .prefix_lookup_tokens = prefix_lookup_tokens_,
            .prefix_reused_tokens = prefix_reused_tokens_};
}

}  // namespace miniserve
