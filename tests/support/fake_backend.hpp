#pragma once

// A backend without a model. The logits at a position pick one token from a
// hash of every token up to it, read back out of the KV blocks, so any block
// that is wrong, shared when it should not be or not recomputed changes the
// output.

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <span>
#include <thread>
#include <vector>

#include "miniserve/model/backend.hpp"

namespace miniserve::testing {

class FakeBackend final : public Backend {
public:
    static constexpr std::size_t kVocab = 64;

    explicit FakeBackend(std::size_t vocab = kVocab) {
        config_.vocab_size = vocab;
        config_.max_position_embeddings = 512;
        config_.eos_token_ids = {0};
    }

    /// Spreads probability over the whole vocabulary, differently for every
    /// history, instead of putting it on one token. `salt` other than 0 gives a
    /// model that is near this one but not it, for drafting.
    void set_soft(std::uint64_t salt = 0) {
        soft_ = true;
        salt_ = salt;
    }
    /// Disagrees with a plain FakeBackend on about one history in `n`.
    void set_wrong_one_in(std::uint64_t n) { wrong_one_in_ = n; }

    const ModelConfig& config() const noexcept override { return config_; }
    void reset_kv(std::size_t num_blocks, std::size_t block_tokens) override {
        block_tokens_ = block_tokens;
        blocks_.assign(num_blocks, std::vector<TokenId>(block_tokens, -1));
    }
    std::size_t block_tokens() const noexcept override { return block_tokens_; }
    void copy_block(BlockId from, BlockId to) override { blocks_.at(to) = blocks_.at(from); }

    /// Makes each forward pass take at least this long, for tests that must
    /// catch a request while it runs. Set before the first pass.
    void set_step_delay(std::chrono::microseconds delay) { delay_ = delay; }

    void forward(std::span<const SequenceBatch> batch, std::span<float> logits) override {
        std::this_thread::sleep_for(delay_);
        std::size_t row = 0;
        std::size_t tokens = 0;
        for (const SequenceBatch& s : batch) {
            tokens += s.tokens.size();
            for (std::size_t i = 0; i < s.tokens.size(); ++i) {
                const std::size_t p = s.start + i;
                blocks_.at(s.blocks[p / block_tokens_]).at(p % block_tokens_) = s.tokens[i];
            }
            const std::size_t end = s.start + s.tokens.size();
            for (std::size_t p = end - s.logit_rows; p < end; ++p, ++row) {
                const std::size_t vocab = config_.vocab_size;
                const std::span<float> out = logits.subspan(row * vocab, vocab);
                std::uint64_t hash = kSeed;
                for (std::size_t q = 0; q <= p; ++q) {
                    hash = mix(hash, blocks_.at(s.blocks[q / block_tokens_]).at(q % block_tokens_));
                }
                fill(out, hash);
            }
        }
        step_tokens_.push_back(tokens);
    }

    /// The token greedy decoding produces after `history`.
    static TokenId next(std::span<const TokenId> history, std::size_t vocab = kVocab) {
        std::uint64_t hash = kSeed;
        for (const TokenId token : history) {
            hash = mix(hash, token);
        }
        return static_cast<TokenId>(hash % vocab);
    }

    /// Tokens in each forward pass so far.
    const std::vector<std::size_t>& step_tokens() const { return step_tokens_; }

private:
    void fill(std::span<float> out, std::uint64_t hash) const {
        if (soft_) {
            for (std::size_t i = 0; i < out.size(); ++i) {
                const auto token = static_cast<TokenId>(i);
                auto value = static_cast<float>(mix(mix(hash, token), token) % 1000) / 500.0F;
                if (salt_ != 0) {
                    value +=
                        static_cast<float>(mix(mix(hash ^ salt_, token), token) % 1000) / 700.0F;
                }
                out[i] = value;
            }
            return;
        }
        std::fill(out.begin(), out.end(), 0.0F);
        const bool wrong = wrong_one_in_ != 0 && (hash >> 7U) % wrong_one_in_ == 0;
        out[(hash + (wrong ? 1 : 0)) % out.size()] = 1.0F;
    }

    static constexpr std::uint64_t kSeed = 0xcbf29ce484222325ULL;
    static std::uint64_t mix(std::uint64_t hash, TokenId token) {
        hash = (hash ^ static_cast<std::uint32_t>(token)) * 0x100000001b3ULL;
        return hash ^ (hash >> 29U);
    }

    ModelConfig config_;
    bool soft_ = false;
    std::uint64_t salt_ = 0;
    std::uint64_t wrong_one_in_ = 0;
    std::chrono::microseconds delay_{0};
    std::size_t block_tokens_ = 1;
    std::vector<std::vector<TokenId>> blocks_;
    std::vector<std::size_t> step_tokens_;
};

/// What the scheduler should generate for a prompt under greedy decoding.
struct Expected {
    std::vector<TokenId> tokens;
    bool ends_with_eos = false;
};

inline Expected greedy_continuation(std::vector<TokenId> history, std::size_t max_new,
                                    bool ignore_eos, std::size_t vocab = FakeBackend::kVocab) {
    Expected out;
    while (out.tokens.size() < max_new) {
        const TokenId token = FakeBackend::next(history, vocab);
        if (!ignore_eos && token == 0) {
            out.ends_with_eos = true;
            break;
        }
        out.tokens.push_back(token);
        history.push_back(token);
    }
    return out;
}

}  // namespace miniserve::testing
