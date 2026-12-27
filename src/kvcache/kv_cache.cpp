#include "miniserve/kvcache/kv_cache.hpp"

#include <algorithm>
#include <ranges>

#include "miniserve/core/error.hpp"

namespace miniserve {
namespace {

[[noreturn]] void bad_argument(const char* what) {
    throw Error(ErrorCode::invalid_argument, std::string("kv cache: ") + what);
}

}  // namespace

KvCache::KvCache(Backend& backend, std::size_t num_blocks, std::size_t block_tokens)
    : backend_(&backend), block_tokens_(block_tokens) {
    backend.reset_kv(num_blocks, block_tokens);  // validates the sizes
    info_.resize(num_blocks);
    free_.reserve(num_blocks);
    for (std::size_t i = num_blocks; i > 0; --i) {
        free_.push_back(static_cast<BlockId>(i - 1));
    }
}

KvCache::Sequence& KvCache::at(SequenceId sequence) {
    if (sequence >= sequences_.size() || !sequences_[sequence].live) {
        bad_argument("no such sequence");
    }
    return sequences_[sequence];
}

const KvCache::Sequence& KvCache::at(SequenceId sequence) const {
    if (sequence >= sequences_.size() || !sequences_[sequence].live) {
        bad_argument("no such sequence");
    }
    return sequences_[sequence];
}

SequenceId KvCache::create() {
    SequenceId id = 0;
    if (free_sequences_.empty()) {
        id = static_cast<SequenceId>(sequences_.size());
        sequences_.emplace_back();
    } else {
        id = free_sequences_.back();
        free_sequences_.pop_back();
    }
    sequences_[id].live = true;
    return id;
}

SequenceId KvCache::fork(SequenceId source) {
    at(source);
    const SequenceId id = create();  // may move sequences_
    const Sequence& from = sequences_[source];
    Sequence& to = sequences_[id];
    to.blocks = from.blocks;
    to.tokens = from.tokens;
    to.chains = from.chains;
    for (const BlockId block : to.blocks) {
        share(block);
    }
    return id;
}

void KvCache::release(SequenceId sequence) {
    Sequence& s = at(sequence);
    // Last block first: a parent then always becomes idle after its children,
    // so it is evicted after them and they do not become unreachable.
    for (const BlockId block : std::views::reverse(s.blocks)) {
        drop(block);
    }
    s = Sequence{};
    free_sequences_.push_back(sequence);
}

std::uint64_t KvCache::hash(ChainId parent, std::span<const TokenId> tokens) noexcept {
    // FNV-1a over the parent's chain id and the tokens.
    std::uint64_t h = 0xcbf29ce484222325ULL;
    const auto mix = [&h](std::uint64_t value) {
        h ^= value;
        h *= 0x100000001b3ULL;
    };
    mix(parent);
    for (const TokenId token : tokens) {
        mix(static_cast<std::uint64_t>(static_cast<std::uint32_t>(token)));
    }
    return h;
}

bool KvCache::find(ChainId parent, std::span<const TokenId> tokens, BlockId& out) const {
    const auto [first, last] = index_.equal_range(hash(parent, tokens));
    for (auto it = first; it != last; ++it) {
        const Block& block = info_[it->second];
        // The hash only narrows the search: a collision must not share blocks.
        if (block.parent == parent && std::ranges::equal(block.tokens, tokens)) {
            out = it->second;
            return true;
        }
    }
    return false;
}

void KvCache::share(BlockId block) {
    Block& b = info_[block];
    if (b.references == 0 && b.published) {
        idle_.erase(b.idle);
    }
    ++b.references;
}

void KvCache::drop(BlockId block) {
    Block& b = info_[block];
    if (--b.references > 0) {
        return;
    }
    if (b.published) {
        b.idle = idle_.insert(idle_.end(), block);
    } else {
        free_.push_back(block);
    }
}

void KvCache::unpublish(BlockId block) {
    Block& b = info_[block];
    const auto [first, last] = index_.equal_range(b.hash);
    for (auto it = first; it != last; ++it) {
        if (it->second == block) {
            index_.erase(it);
            break;
        }
    }
    b.published = false;
    b.tokens.clear();
}

// The caller has checked that a block is available.
BlockId KvCache::allocate() {
    BlockId block = 0;
    if (!free_.empty()) {
        block = free_.back();
        free_.pop_back();
    } else {
        block = idle_.front();
        idle_.pop_front();
        unpublish(block);
        ++evictions_;
    }
    info_[block].references = 1;
    return block;
}

std::size_t KvCache::reuse_prefix(SequenceId sequence, std::span<const TokenId> prompt) {
    Sequence& s = at(sequence);
    if (!s.tokens.empty()) {
        bad_argument("prefix reuse needs an empty sequence");
    }
    looked_up_tokens_ += prompt.size();
    ChainId parent = kRoot;
    std::size_t length = 0;
    BlockId block = 0;
    // Strictly less: the last token must be computed to get its logits.
    while (length + block_tokens_ < prompt.size() &&
           find(parent, prompt.subspan(length, block_tokens_), block)) {
        share(block);
        s.blocks.push_back(block);
        parent = info_[block].chain;
        s.chains.push_back(parent);
        length += block_tokens_;
    }
    s.tokens.assign(prompt.begin(), prompt.begin() + static_cast<std::ptrdiff_t>(length));
    reused_tokens_ += length;
    return length;
}

bool KvCache::append(SequenceId sequence, std::span<const TokenId> tokens) {
    Sequence& s = at(sequence);
    if (tokens.empty()) {
        return true;
    }
    const std::size_t length = s.tokens.size();
    const std::size_t needed = (length + tokens.size() + block_tokens_ - 1) / block_tokens_;
    // The block the next position falls in already exists if it is partly
    // filled, or after a truncation. If anyone else can see it, write to a copy.
    const std::size_t first_written = length / block_tokens_;
    bool copy = false;
    if (first_written < s.blocks.size()) {
        const Block& b = info_[s.blocks[first_written]];
        copy = b.references > 1 || b.published;
    }
    const std::size_t fresh = needed - std::min(needed, s.blocks.size());
    if (fresh + (copy ? 1 : 0) > available_blocks()) {
        return false;
    }
    if (copy) {
        const BlockId from = s.blocks[first_written];
        const BlockId to = allocate();
        backend_->copy_block(from, to);
        ++copies_;
        drop(from);
        s.blocks[first_written] = to;
    }
    while (s.blocks.size() < needed) {
        s.blocks.push_back(allocate());
    }
    s.tokens.insert(s.tokens.end(), tokens.begin(), tokens.end());
    return true;
}

void KvCache::publish(SequenceId sequence) {
    Sequence& s = at(sequence);
    const std::size_t full = s.tokens.size() / block_tokens_;
    while (s.chains.size() < full) {
        const std::size_t i = s.chains.size();
        const ChainId parent = i == 0 ? kRoot : s.chains[i - 1];
        const std::span<const TokenId> content =
            std::span<const TokenId>(s.tokens).subspan(i * block_tokens_, block_tokens_);
        const BlockId own = s.blocks[i];
        BlockId twin = 0;
        if (find(parent, content, twin)) {
            if (twin != own) {
                share(twin);
                drop(own);
                s.blocks[i] = twin;
            }
        } else if (info_[own].published) {
            // Already listed under another history. Not expected, and listing
            // it twice would corrupt the index, so the rest stays private.
            break;
        } else {
            Block& b = info_[own];
            b.published = true;
            b.chain = next_chain_++;
            b.parent = parent;
            b.tokens.assign(content.begin(), content.end());
            b.hash = hash(parent, content);
            index_.emplace(b.hash, own);
        }
        s.chains.push_back(info_[s.blocks[i]].chain);
    }
}

void KvCache::set_tokens(SequenceId sequence, std::size_t from, std::span<const TokenId> tokens) {
    Sequence& s = at(sequence);
    if (from < s.chains.size() * block_tokens_ || from > s.tokens.size() ||
        tokens.size() > s.tokens.size() - from) {
        bad_argument("cannot rewrite published or absent positions");
    }
    std::ranges::copy(tokens, s.tokens.begin() + static_cast<std::ptrdiff_t>(from));
}

void KvCache::truncate(SequenceId sequence, std::size_t length) {
    Sequence& s = at(sequence);
    if (length > s.tokens.size()) {
        bad_argument("cannot truncate to more than the sequence holds");
    }
    s.tokens.resize(length);
    const std::size_t needed = (length + block_tokens_ - 1) / block_tokens_;
    while (s.blocks.size() > needed) {
        drop(s.blocks.back());
        s.blocks.pop_back();
    }
    s.chains.resize(std::min(s.chains.size(), length / block_tokens_));
}

std::span<const BlockId> KvCache::blocks(SequenceId sequence) const {
    return at(sequence).blocks;
}

std::span<const TokenId> KvCache::tokens(SequenceId sequence) const {
    return at(sequence).tokens;
}

}  // namespace miniserve
