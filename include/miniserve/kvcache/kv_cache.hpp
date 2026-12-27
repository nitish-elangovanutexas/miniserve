#pragma once

#include <cstddef>
#include <cstdint>
#include <list>
#include <span>
#include <unordered_map>
#include <vector>

#include "miniserve/model/backend.hpp"

namespace miniserve {

using SequenceId = std::uint32_t;

/// Hands out the backend's KV blocks to sequences.
///
/// A block holds a fixed number of consecutive positions. Sequences that start
/// with the same tokens share the blocks for them: a full block is published
/// under the hash of its parent block and its own tokens, and stays cached
/// after its last user releases it until the space is needed (least recently
/// used first). A block that is shared or published is never written again; a
/// sequence that has to write into one gets a copy (copy-on-write).
///
/// Not thread-safe: one engine thread owns it.
class KvCache {
public:
    /// Calls backend.reset_kv. The backend must outlive the cache.
    KvCache(Backend& backend, std::size_t num_blocks, std::size_t block_tokens);

    SequenceId create();
    /// A new sequence with the same tokens, sharing all of `source`'s blocks.
    SequenceId fork(SequenceId source);
    void release(SequenceId sequence);

    /// For an empty sequence: adopts cached blocks for the longest prefix of
    /// `prompt` made of whole blocks, always leaving at least the last token to
    /// be computed. Returns the number of tokens that need no computation.
    std::size_t reuse_prefix(SequenceId sequence, std::span<const TokenId> prompt);

    /// Appends tokens whose keys and values the next forward pass will write.
    /// Returns false, changing nothing, if there are not enough blocks.
    bool append(SequenceId sequence, std::span<const TokenId> tokens);

    /// Call after the forward pass has written every appended token: offers the
    /// sequence's full blocks for reuse. If an identical block is already
    /// published, the sequence switches to it and its own copy is freed.
    void publish(SequenceId sequence);

    /// Replaces the ids recorded from position `from` on, for tokens appended
    /// before they were known. The positions must not have been published.
    void set_tokens(SequenceId sequence, std::size_t from, std::span<const TokenId> tokens);

    /// Drops all but the first `length` tokens, to roll back speculation.
    void truncate(SequenceId sequence, std::size_t length);

    /// Blocks in token order, as Backend::forward wants them.
    std::span<const BlockId> blocks(SequenceId sequence) const;
    std::span<const TokenId> tokens(SequenceId sequence) const;

    std::size_t block_tokens() const noexcept { return block_tokens_; }
    std::size_t capacity() const noexcept { return info_.size(); }
    /// Blocks in no use and holding nothing worth keeping.
    std::size_t free_blocks() const noexcept { return free_.size(); }
    /// Published blocks that no sequence uses: reusable, and evictable.
    std::size_t cached_blocks() const noexcept { return idle_.size(); }
    /// Blocks an append could obtain right now.
    std::size_t available_blocks() const noexcept { return free_.size() + idle_.size(); }
    /// Number of sequences using a block.
    std::size_t references(BlockId block) const { return info_.at(block).references; }
    /// Whether a block is listed for reuse and therefore immutable.
    bool published(BlockId block) const { return info_.at(block).published; }

    /// Tokens served from the cache, and prompt tokens seen by reuse_prefix.
    std::uint64_t reused_tokens() const noexcept { return reused_tokens_; }
    std::uint64_t looked_up_tokens() const noexcept { return looked_up_tokens_; }
    /// Published blocks given up to make room, and blocks copied on write.
    std::uint64_t evictions() const noexcept { return evictions_; }
    std::uint64_t copies() const noexcept { return copies_; }

private:
    // Identifies a published block's whole history: it and all its ancestors.
    using ChainId = std::uint64_t;
    static constexpr ChainId kRoot = 0;

    struct Block {
        std::size_t references = 0;
        bool published = false;
        ChainId chain = kRoot;
        ChainId parent = kRoot;
        std::uint64_t hash = 0;
        std::vector<TokenId> tokens;        // of a published block
        std::list<BlockId>::iterator idle;  // position in idle_ when unused
    };
    struct Sequence {
        bool live = false;
        std::vector<BlockId> blocks;
        std::vector<TokenId> tokens;
        std::vector<ChainId> chains;  // of the leading published blocks
    };

    Sequence& at(SequenceId sequence);
    const Sequence& at(SequenceId sequence) const;
    static std::uint64_t hash(ChainId parent, std::span<const TokenId> tokens) noexcept;
    bool find(ChainId parent, std::span<const TokenId> tokens, BlockId& out) const;
    BlockId allocate();
    void share(BlockId block);
    void drop(BlockId block);
    void unpublish(BlockId block);

    Backend* backend_;
    std::size_t block_tokens_;
    std::vector<Block> info_;
    std::vector<BlockId> free_;
    std::list<BlockId> idle_;  // published and unused; front is evicted first
    std::unordered_multimap<std::uint64_t, BlockId> index_;
    std::vector<Sequence> sequences_;
    std::vector<SequenceId> free_sequences_;
    ChainId next_chain_ = kRoot + 1;
    std::uint64_t reused_tokens_ = 0;
    std::uint64_t looked_up_tokens_ = 0;
    std::uint64_t evictions_ = 0;
    std::uint64_t copies_ = 0;
};

}  // namespace miniserve
