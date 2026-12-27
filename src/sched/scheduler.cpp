#include "miniserve/sched/scheduler.hpp"

#include <algorithm>
#include <cmath>

#include "miniserve/core/error.hpp"
#include "miniserve/spec/speculative.hpp"

namespace miniserve {
namespace {

bool valid_sampling(const SamplingParams& p) {
    return std::isfinite(p.temperature) && p.temperature >= 0 && p.top_p > 0 && p.top_p <= 1 &&
           std::isfinite(p.repetition_penalty) && p.repetition_penalty > 0;
}

}  // namespace

Scheduler::Scheduler(Backend& backend, const SchedulerOptions& options, Backend* draft)
    : backend_(&backend),
      options_(options),
      cache_(backend, options.num_blocks, options.block_tokens),
      draft_backend_(draft) {
    if (options.max_running == 0 || options.step_tokens == 0 || options.prefill_chunk == 0 ||
        options.quantum_tokens == 0 || options.reserve_blocks >= options.num_blocks) {
        throw Error(ErrorCode::invalid_argument, "scheduler: invalid options");
    }
    if (draft != nullptr) {
        // A decode must fit a step whole.
        if (options.draft_tokens == 0 || options.draft_tokens >= options.step_tokens) {
            throw Error(ErrorCode::invalid_argument, "scheduler: invalid draft length");
        }
        if (draft->config().vocab_size != backend.config().vocab_size) {
            throw Error(ErrorCode::invalid_argument,
                        "scheduler: the draft model has another vocabulary");
        }
        draft_cache_ = std::make_unique<KvCache>(*draft, options.num_blocks, options.block_tokens);
    }
}

std::size_t Scheduler::blocks_for(std::size_t tokens) const noexcept {
    return (tokens + options_.block_tokens - 1) / options_.block_tokens;
}

std::size_t Scheduler::max_request_tokens() const noexcept {
    std::size_t limit = backend_->config().max_position_embeddings;
    if (draft_backend_ != nullptr) {
        limit = std::min(limit, draft_backend_->config().max_position_embeddings);
    }
    // The newest token is never written to the cache.
    return std::min(limit, options_.num_blocks * options_.block_tokens + 1);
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
    // preemption.
    const std::size_t limit = max_request_tokens();
    if (request.prompt.size() >= limit || request.max_new_tokens > limit - request.prompt.size()) {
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
    state->draft_rng = Rng(request.sampling.seed ^ 0x9E3779B97F4A7C15ULL);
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
    // Every other admission, so that turns go on being taken when the queue is
    // so long that everything in it is old.
    picked_by_age_ = !last_picked_by_age_ && now - oldest->submitted >= options_.aging_seconds;
    if (picked_by_age_) {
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
    last_picked_by_age_ = picked_by_age_;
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
    const std::size_t reserve = running_.empty() ? 0 : options_.reserve_blocks;
    const auto open = [&](KvCache& cache, SequenceId& sequence, std::size_t& reused) {
        sequence = cache.create();
        reused = options_.prefix_caching ? cache.reuse_prefix(sequence, state.tokens) : 0;
        const std::size_t needed = blocks_for(state.tokens.size()) - cache.blocks(sequence).size();
        return needed + reserve <= cache.available_blocks();
    };
    SequenceId sequence = 0;
    std::size_t reused = 0;
    if (!open(cache_, sequence, reused)) {
        cache_.release(sequence);
        return false;
    }
    if (draft_cache_) {
        SequenceId drafting = 0;
        std::size_t draft_reused = 0;
        if (!open(*draft_cache_, drafting, draft_reused)) {
            draft_cache_->release(drafting);
            cache_.release(sequence);
            return false;
        }
        state.draft_sequence = drafting;
        state.draft_computed = draft_reused;
    }
    state.sequence = sequence;
    state.computed = reused;
    // Once per request: coming back after a preemption is not a new prompt.
    if (!state.counted) {
        state.counted = true;
        prefix_lookup_tokens_ += state.prompt_length;
        prefix_reused_tokens_ += reused;
    }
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
    if (draft_cache_) {
        draft_cache_->release(state.draft_sequence);
        state.draft_computed = 0;
    }
    state.sequence = kNotRunning;
    state.computed = 0;
    std::erase(running_, &state);
    // Older requests first.
    const auto place = std::find_if(preempted_.begin(), preempted_.end(),
                                    [&](const State* other) { return other->id > state.id; });
    preempted_.insert(place, &state);
    ++preemptions_;
}

// How many tokens the next decode drafts. It depends on the request alone, so
// that what is drawn does not depend on what runs beside it.
std::size_t Scheduler::draft_length(const State& state) const noexcept {
    const std::size_t generated = state.tokens.size() - state.prompt_length;
    if (!draft_cache_ || generated == 0 || generated + 1 >= state.max_new_tokens) {
        return 0;  // the first token comes from the prompt; the last needs no draft
    }
    return std::min(options_.draft_tokens, state.max_new_tokens - generated - 1);
}

// What a running request would do in this step.
Scheduler::Slot Scheduler::wanted(State& state, std::size_t budget) const {
    Slot slot;
    slot.state = &state;
    const std::size_t length = state.tokens.size();
    const std::size_t drafts = draft_length(state);
    if (drafts > 0 && state.computed + 1 == length) {
        if (length - state.draft_computed > 2) {
            // The draft is behind, after a preemption or a smaller cached prefix.
            slot.catch_up = std::min(length - 1 - state.draft_computed, options_.prefill_chunk);
        } else {
            slot.count = 1;
            slot.drafts = drafts;
        }
        return slot;
    }
    // A decode that will draft needs exactly one token left over, so that a
    // recomputed request goes on as an uninterrupted one does.
    const std::size_t end = drafts > 0 ? length - 1 : length;
    slot.count = std::min({end - state.computed, options_.prefill_chunk, budget});
    slot.logits = state.computed + slot.count == length;
    if (draft_cache_) {
        const std::size_t reach = std::min(length - 1, state.computed + slot.count);
        if (reach > state.draft_computed) {
            slot.catch_up = std::min(reach - state.draft_computed, options_.prefill_chunk);
        }
    }
    return slot;
}

// Takes the blocks the step will write, in both caches or neither. Positions for
// drafted tokens hold a placeholder until the tokens are known.
bool Scheduler::reserve(const Slot& slot) {
    const State& state = *slot.state;
    const auto first = state.tokens.begin() + static_cast<std::ptrdiff_t>(state.computed);
    std::vector<TokenId> ids(first, first + static_cast<std::ptrdiff_t>(slot.count));
    ids.insert(ids.end(), slot.drafts, state.tokens.back());
    if (!cache_.append(state.sequence, ids)) {
        return false;
    }
    if (!draft_cache_) {
        return true;
    }
    const auto next = state.tokens.begin() + static_cast<std::ptrdiff_t>(state.draft_computed);
    if (slot.drafts > 0) {
        ids.assign(next, state.tokens.end());
        ids.insert(ids.end(), slot.drafts - 1, state.tokens.back());
    } else {
        ids.assign(next, next + static_cast<std::ptrdiff_t>(slot.catch_up));
    }
    if (!draft_cache_->append(state.draft_sequence, ids)) {
        cache_.truncate(state.sequence, state.computed);
        return false;
    }
    return true;
}

// Chooses the tokens of this step and reserves their place in the caches:
// decodes first, so that prompts never stall the requests already generating,
// then prompt chunks in admission order within what is left of the budget.
std::vector<Scheduler::Slot> Scheduler::plan_step() {
    std::vector<Slot> plan;
    const auto decoding = [](const State& s) {
        return s.computed >= s.prompt_length && s.tokens.size() - s.computed == 1;
    };
    // With a draft model a decode costs several tokens, and enough of them would
    // leave a new prompt almost nothing. So while prompts wait, decodes leave
    // them up to a quarter of the step, but always room for one decode.
    std::size_t share = 0;
    if (draft_cache_) {
        for (const State* s : running_) {
            if (!s->paused && !decoding(*s)) {
                share += std::min(s->tokens.size() - s->computed, options_.prefill_chunk);
            }
        }
        share = std::min(
            {share, options_.step_tokens / 4, options_.step_tokens - (1 + options_.draft_tokens)});
    }
    std::size_t budget = options_.step_tokens - share;
    for (const bool decodes : {true, false}) {
        if (!decodes) {
            budget += share;
        }
        // A copy: preemption changes running_.
        std::vector<State*> candidates = running_;
        if (draft_cache_) {
            // A decode takes several tokens of the budget, so whoever was
            // passed over goes first next time.
            std::stable_sort(
                candidates.begin(), candidates.end(),
                [](const State* a, const State* b) { return a->last_step < b->last_step; });
        }
        for (State* state : candidates) {
            if (budget == 0) {
                break;
            }
            if (!state->running() || state->paused || decoding(*state) != decodes) {
                continue;
            }
            Slot slot = wanted(*state, budget);
            if (slot.count + slot.drafts > budget) {
                continue;
            }
            // Out of blocks: take them from paused requests, then from the
            // youngest, which may be this one.
            while (state->running() && !reserve(slot)) {
                const auto paused =
                    std::find_if(running_.rbegin(), running_.rend(),
                                 [&](const State* s) { return s->paused && s != state; });
                State* victim = paused != running_.rend() ? *paused : running_.back();
                std::erase_if(plan, [&](const Slot& other) {
                    if (other.state != victim) {
                        return false;
                    }
                    budget += other.count + other.drafts;
                    return true;
                });
                preempt(*victim);
            }
            if (!state->running()) {
                continue;
            }
            state->last_step = step_;
            budget -= slot.count + slot.drafts;
            plan.push_back(std::move(slot));
        }
    }
    return plan;
}

// Runs the draft model: first over whatever known tokens it has yet to compute,
// then token by token, all requests together.
void Scheduler::draft(std::vector<Slot>& plan) {
    const std::size_t vocab = backend_->config().vocab_size;
    std::vector<Sampler> trials;  // what each sampler would become
    trials.reserve(plan.size());
    for (const Slot& slot : plan) {
        trials.push_back(slot.state->sampler);
    }
    for (std::size_t round = 0;; ++round) {
        std::vector<SequenceBatch> batch;
        std::vector<std::size_t> drafting;  // plan index of each logit row
        for (std::size_t i = 0; i < plan.size(); ++i) {
            Slot& slot = plan[i];
            const State& state = *slot.state;
            if (slot.drafts > round) {
                const std::size_t start =
                    round == 0 ? state.draft_computed : state.tokens.size() + round - 1;
                const std::span<const TokenId> tokens =
                    round == 0 ? std::span(state.tokens).subspan(state.draft_computed)
                               : std::span<const TokenId>(&slot.drafted[round - 1], 1);
                batch.push_back({draft_cache_->blocks(state.draft_sequence), start, tokens, 1});
                drafting.push_back(i);
            } else if (round == 0 && slot.catch_up > 0) {
                batch.push_back(
                    {draft_cache_->blocks(state.draft_sequence), state.draft_computed,
                     std::span(state.tokens).subspan(state.draft_computed, slot.catch_up), 0});
            }
        }
        if (batch.empty()) {
            return;
        }
        std::vector<float> logits(drafting.size() * vocab);
        draft_backend_->forward(batch, logits);
        for (std::size_t row = 0; row < drafting.size(); ++row) {
            Slot& slot = plan[drafting[row]];
            Sampler& trial = trials[drafting[row]];
            auto q = trial.distribution(std::span(logits).subspan(row * vocab, vocab));
            const TokenId token = draw(q, slot.state->draft_rng.uniform());
            trial.observe(token);
            slot.drafted.push_back(token);
            slot.drafted_from.push_back(std::move(q));
        }
    }
}

// Records a generated token. True if that ended the request, which is then gone.
bool Scheduler::emit(State& state, TokenId token, std::vector<Event>& events) {
    const auto& eos = backend_->config().eos_token_ids;
    if (!state.ignore_eos && std::find(eos.begin(), eos.end(), token) != eos.end()) {
        events.push_back({state.id, std::nullopt, Finish::kEndOfSequence});
        remove(state);
        return true;
    }
    state.tokens.push_back(token);
    ++generated_tokens_;
    const bool done = state.tokens.size() - state.prompt_length >= state.max_new_tokens;
    events.push_back({state.id, token, done ? Finish::kLength : Finish::kNone});
    if (done) {
        remove(state);
    }
    return done;
}

// Keeps the drafted tokens the target agrees with, then adds the target's own
// next one, and rolls both caches back to what was kept.
void Scheduler::verify(Slot& slot, std::span<const float> logits, std::vector<Event>& events) {
    State& state = *slot.state;
    const std::size_t vocab = backend_->config().vocab_size;
    const std::size_t length = state.tokens.size();
    // The ids are not published, and the blocks hold these tokens' keys.
    cache_.set_tokens(state.sequence, length, slot.drafted);
    draft_cache_->set_tokens(state.draft_sequence, length,
                             std::span(slot.drafted).first(slot.drafts - 1));
    drafted_tokens_ += slot.drafts;

    std::vector<TokenId> chosen;
    std::size_t accepted = 0;
    bool rejected = false;
    for (std::size_t i = 0; i < slot.drafts && !rejected; ++i) {
        const auto p = state.sampler.distribution(logits.subspan(i * vocab, vocab));
        const std::optional<TokenId> other =
            spec::verify(p, slot.drafted_from[i], slot.drafted[i], state.sampler.rng());
        rejected = other.has_value();
        chosen.push_back(other.value_or(slot.drafted[i]));
        accepted += rejected ? 0U : 1U;
        state.sampler.observe(chosen.back());
    }
    if (!rejected) {
        chosen.push_back(state.sampler.sample(logits.subspan(slot.drafts * vocab, vocab)));
    }
    accepted_tokens_ += accepted;

    // Before the tokens are emitted: that may end the request, and what it
    // computed is worth keeping for the next one.
    state.computed = length + accepted;
    cache_.truncate(state.sequence, state.computed);
    state.draft_computed = length + std::min(accepted, slot.drafts - 1);
    draft_cache_->truncate(state.draft_sequence, state.draft_computed);
    if (options_.prefix_caching) {
        cache_.publish(state.sequence);
        draft_cache_->publish(state.draft_sequence);
    }
    for (const TokenId token : chosen) {
        if (emit(state, token, events)) {
            return;
        }
    }
}

std::vector<Event> Scheduler::step(double now) {
    admit(now);
    ++step_;
    std::vector<Slot> plan = plan_step();
    if (plan.empty()) {
        return {};
    }
    if (draft_cache_) {
        draft(plan);
    }
    std::vector<SequenceBatch> batch;
    std::vector<std::vector<TokenId>> verified;  // input of each drafting slot
    batch.reserve(plan.size());
    verified.reserve(plan.size());
    std::size_t logit_rows = 0;
    for (const Slot& slot : plan) {
        const State& state = *slot.state;
        if (slot.drafts > 0) {
            std::vector<TokenId>& input = verified.emplace_back();
            input.push_back(state.tokens.back());
            input.insert(input.end(), slot.drafted.begin(), slot.drafted.end());
            batch.push_back(
                {cache_.blocks(state.sequence), state.computed, input, slot.drafts + 1});
            logit_rows += slot.drafts + 1;
        } else if (slot.count > 0) {
            batch.push_back({cache_.blocks(state.sequence), state.computed,
                             std::span(state.tokens).subspan(state.computed, slot.count),
                             slot.logits ? std::size_t{1} : std::size_t{0}});
            logit_rows += slot.logits ? 1U : 0U;
        }
    }
    const std::size_t vocab = backend_->config().vocab_size;
    std::vector<float> logits(logit_rows * vocab);
    if (!batch.empty()) {
        backend_->forward(batch, logits);
    }

    std::vector<Event> events;
    std::size_t row = 0;
    for (Slot& slot : plan) {
        State& state = *slot.state;
        if (slot.drafts > 0) {
            const auto rows = std::span(logits).subspan(row * vocab, (slot.drafts + 1) * vocab);
            row += slot.drafts + 1;
            verify(slot, rows, events);  // may end and free the request
            continue;
        }
        if (state.computed < state.prompt_length) {
            prompt_tokens_computed_ += slot.count;
        }
        state.computed += slot.count;
        state.draft_computed += slot.catch_up;
        if (options_.prefix_caching) {
            cache_.publish(state.sequence);
            if (draft_cache_) {
                draft_cache_->publish(state.draft_sequence);
            }
        }
        if (!slot.logits) {
            continue;
        }
        const TokenId token = state.sampler.sample(std::span(logits).subspan(row * vocab, vocab));
        ++row;
        emit(state, token, events);
    }
    return events;
}

// A finished or cancelled request that is running or preempted.
void Scheduler::remove(State& state) {
    if (state.running()) {
        cache_.release(state.sequence);
        if (draft_cache_) {
            draft_cache_->release(state.draft_sequence);
        }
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
            .prefix_reused_tokens = prefix_reused_tokens_,
            .drafted_tokens = drafted_tokens_,
            .accepted_tokens = accepted_tokens_};
}

}  // namespace miniserve
