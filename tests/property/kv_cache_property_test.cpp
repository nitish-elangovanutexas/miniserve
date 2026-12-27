// State-machine tests of the KV cache against a model that only knows each
// sequence's tokens. The backend here stores, per block slot, the token whose
// keys and values would be there, so any block that is shared wrongly, reused
// wrongly or overwritten shows up as a wrong token.
//
// A failure prints a `reproduce=` string; rerun with RC_PARAMS set to it.

#include <gtest/gtest.h>
#include <rapidcheck.h>
#include <rapidcheck/gtest.h>  // needs gtest.h first
#include <rapidcheck/state.h>

#include <algorithm>
#include <map>
#include <memory>
#include <vector>

#include "miniserve/kvcache/kv_cache.hpp"

namespace miniserve {
namespace {

class ContentBackend final : public Backend {
public:
    const ModelConfig& config() const noexcept override { return config_; }
    void reset_kv(std::size_t num_blocks, std::size_t block_tokens) override {
        blocks_.assign(num_blocks, std::vector<TokenId>(block_tokens, -1));
    }
    std::size_t block_tokens() const noexcept override { return blocks_.front().size(); }
    void copy_block(BlockId from, BlockId to) override { blocks_.at(to) = blocks_.at(from); }
    void forward(std::span<const SequenceBatch> /*batch*/, std::span<float> /*logits*/) override {}

    TokenId at(BlockId block, std::size_t slot) const { return blocks_.at(block).at(slot); }
    void write(BlockId block, std::size_t slot, TokenId token) {
        blocks_.at(block).at(slot) = token;
    }

private:
    ModelConfig config_;
    std::vector<std::vector<TokenId>> blocks_;
};

struct Model {
    std::size_t capacity = 0;
    std::size_t block_tokens = 0;
    std::vector<std::vector<TokenId>> live;  // one token list per live sequence
};

struct System {
    System(std::size_t capacity, std::size_t block_tokens)
        : cache(backend, capacity, block_tokens) {}
    ContentBackend backend;
    KvCache cache;
    std::vector<SequenceId> ids;  // parallel to Model::live
};

// Stands in for a forward pass: fills the slots of the tokens just appended.
void compute(System& system, SequenceId id, std::size_t from) {
    const auto tokens = system.cache.tokens(id);
    const auto blocks = system.cache.blocks(id);
    const std::size_t size = system.cache.block_tokens();
    for (std::size_t i = from; i < tokens.size(); ++i) {
        const BlockId block = blocks[i / size];
        // A block that another sequence can see must never be written.
        RC_ASSERT(system.cache.references(block) == 1U);
        RC_ASSERT(!system.cache.published(block));
        system.backend.write(block, i % size, tokens[i]);
    }
}

void check_invariants(const Model& model, const System& system) {
    const KvCache& cache = system.cache;
    const std::size_t size = model.block_tokens;
    std::map<BlockId, std::size_t> holders;
    RC_ASSERT(model.live.size() == system.ids.size());
    for (std::size_t s = 0; s < model.live.size(); ++s) {
        const std::vector<TokenId>& want = model.live[s];
        const auto tokens = cache.tokens(system.ids[s]);
        const auto blocks = cache.blocks(system.ids[s]);
        RC_ASSERT(std::ranges::equal(tokens, want));
        RC_ASSERT(blocks.size() == (want.size() + size - 1) / size);
        for (std::size_t i = 0; i < want.size(); ++i) {
            RC_ASSERT(system.backend.at(blocks[i / size], i % size) == want[i]);
        }
        for (const BlockId block : blocks) {
            ++holders[block];
        }
    }
    // Reference counts equal the number of holders, and every block is exactly
    // one of: in use, cached for reuse, or free.
    std::size_t used = 0;
    for (BlockId block = 0; block < model.capacity; ++block) {
        const std::size_t expected = holders.contains(block) ? holders.at(block) : 0;
        RC_ASSERT(cache.references(block) == expected);
        used += expected > 0 ? 1 : 0;
    }
    RC_ASSERT(used + cache.cached_blocks() + cache.free_blocks() == model.capacity);
}

using Command = rc::state::Command<Model, System>;

// A small alphabet and few distinct lengths, so that prompts often share
// prefixes and whole blocks.
rc::Gen<std::vector<TokenId>> token_run() {
    return rc::gen::mapcat(rc::gen::inRange<std::size_t>(1, 20), [](std::size_t n) {
        return rc::gen::container<std::vector<TokenId>>(
            n, rc::gen::weightedOneOf<TokenId>(
                   {{8, rc::gen::just<TokenId>(1)}, {1, rc::gen::inRange<TokenId>(2, 4)}}));
    });
}

// Start a sequence: reuse what is cached, compute the rest, offer it for reuse.
struct Start : Command {
    std::vector<TokenId> prompt = *token_run();
    bool publish = *rc::gen::arbitrary<bool>();

    void apply(Model& model) const override { model.live.push_back(prompt); }
    void run(const Model& model, System& system) const override {
        const SequenceId id = system.cache.create();
        const std::size_t reused = system.cache.reuse_prefix(id, prompt);
        RC_ASSERT(reused < prompt.size());
        RC_ASSERT(reused % model.block_tokens == 0U);
        const auto rest = std::span<const TokenId>(prompt).subspan(reused);
        // The pool is sized so that this always succeeds: see checkPreconditions.
        RC_ASSERT(system.cache.append(id, rest));
        compute(system, id, reused);
        if (publish) {
            system.cache.publish(id);
        }
        system.ids.push_back(id);
        check_invariants(nextState(model), system);
    }
    void checkPreconditions(const Model& model) const override {
        RC_PRE(worst_case_blocks(model, prompt.size()) <= model.capacity);
    }
    static std::size_t worst_case_blocks(const Model& model, std::size_t extra) {
        std::size_t blocks = (extra + model.block_tokens - 1) / model.block_tokens;
        for (const auto& tokens : model.live) {
            blocks += (tokens.size() + model.block_tokens - 1) / model.block_tokens;
        }
        return blocks;
    }
    void show(std::ostream& os) const override {
        os << "Start(" << rc::toString(prompt) << ", publish=" << publish << ")";
    }
};

struct OnSequence : Command {
    std::size_t pick = *rc::gen::inRange<std::size_t>(0, 64);
    void checkPreconditions(const Model& model) const override { RC_PRE(!model.live.empty()); }
    std::size_t index(const Model& model) const { return pick % model.live.size(); }
};

struct Append : OnSequence {
    std::vector<TokenId> more = *token_run();
    bool publish = *rc::gen::arbitrary<bool>();

    void apply(Model& model) const override {
        auto& tokens = model.live[index(model)];
        tokens.insert(tokens.end(), more.begin(), more.end());
    }
    void checkPreconditions(const Model& model) const override {
        OnSequence::checkPreconditions(model);
        // One spare block, for a copy-on-write.
        RC_PRE(Start::worst_case_blocks(model, more.size() + model.block_tokens) + 1 <=
               model.capacity);
    }
    void run(const Model& model, System& system) const override {
        const SequenceId id = system.ids[index(model)];
        const std::size_t before = system.cache.tokens(id).size();
        RC_ASSERT(system.cache.append(id, more));
        compute(system, id, before);
        if (publish) {
            system.cache.publish(id);
        }
        check_invariants(nextState(model), system);
    }
    void show(std::ostream& os) const override {
        os << "Append(" << pick << ", " << rc::toString(more) << ", publish=" << publish << ")";
    }
};

// An append that may not fit must either succeed or change nothing.
struct AppendUnderPressure : OnSequence {
    std::vector<TokenId> more = *token_run();

    void run(const Model& model, System& system) const override {
        const std::size_t s = index(model);
        const SequenceId id = system.ids[s];
        const std::size_t before = system.cache.tokens(id).size();
        const std::size_t available = system.cache.available_blocks();
        const std::size_t held = system.cache.blocks(id).size();
        const std::size_t size = model.block_tokens;
        const std::size_t wanted = (before + more.size() + size - 1) / size;
        if (!system.cache.append(id, more)) {
            // It may only refuse if the new blocks, plus one copy, did not fit.
            RC_ASSERT(wanted - held + 1 > available);
            check_invariants(model, system);
            return;
        }
        compute(system, id, before);
        system.cache.truncate(id, before);  // back to what the model knows
        check_invariants(model, system);
    }
    void show(std::ostream& os) const override {
        os << "AppendUnderPressure(" << pick << ", " << rc::toString(more) << ")";
    }
};

struct Publish : OnSequence {
    void run(const Model& model, System& system) const override {
        system.cache.publish(system.ids[index(model)]);
        check_invariants(model, system);
    }
    void show(std::ostream& os) const override { os << "Publish(" << pick << ")"; }
};

struct Fork : OnSequence {
    void apply(Model& model) const override {
        const std::vector<TokenId> copy = model.live[index(model)];
        model.live.push_back(copy);
    }
    void checkPreconditions(const Model& model) const override {
        OnSequence::checkPreconditions(model);
        RC_PRE(model.live.size() < 8);
    }
    void run(const Model& model, System& system) const override {
        system.ids.push_back(system.cache.fork(system.ids[index(model)]));
        check_invariants(nextState(model), system);
    }
    void show(std::ostream& os) const override { os << "Fork(" << pick << ")"; }
};

struct Truncate : OnSequence {
    std::size_t length = *rc::gen::inRange<std::size_t>(0, 64);

    void apply(Model& model) const override {
        auto& tokens = model.live[index(model)];
        tokens.resize(length % (tokens.size() + 1));
    }
    void run(const Model& model, System& system) const override {
        const std::size_t s = index(model);
        system.cache.truncate(system.ids[s], length % (model.live[s].size() + 1));
        check_invariants(nextState(model), system);
    }
    void show(std::ostream& os) const override {
        os << "Truncate(" << pick << ", " << length << ")";
    }
};

struct Release : OnSequence {
    void apply(Model& model) const override {
        model.live.erase(model.live.begin() + static_cast<std::ptrdiff_t>(index(model)));
    }
    void run(const Model& model, System& system) const override {
        const std::size_t s = index(model);
        system.cache.release(system.ids[s]);
        system.ids.erase(system.ids.begin() + static_cast<std::ptrdiff_t>(s));
        check_invariants(nextState(model), system);
    }
    void show(std::ostream& os) const override { os << "Release(" << pick << ")"; }
};

RC_GTEST_PROP(KvCacheProperty, MatchesTheModelUnderRandomOperations, ()) {
    Model model;
    model.capacity = *rc::gen::inRange<std::size_t>(4, 40);
    model.block_tokens = *rc::gen::inRange<std::size_t>(1, 6);
    System system(model.capacity, model.block_tokens);
    rc::state::check(
        model, system,
        rc::state::gen::execOneOfWithArgs<Start, Start, Append, AppendUnderPressure, Publish, Fork,
                                          Truncate, Release, Release>());
    // How often the interesting paths were taken; printed after the run.
    RC_CLASSIFY(system.cache.reused_tokens() > 0, "reused a cached prefix");
    RC_CLASSIFY(system.cache.evictions() > 0, "evicted a cached block");
    RC_CLASSIFY(system.cache.copies() > 0, "copied a block on write");
}

}  // namespace
}  // namespace miniserve
