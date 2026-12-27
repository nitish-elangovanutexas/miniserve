#pragma once

// The acceptance rule of speculative sampling (Leviathan, Kalman and Matias,
// "Fast Inference from Transformers via Speculative Decoding", 2023): a token
// drawn from a cheap draft distribution q is kept with probability
// min(1, p/q), and a rejected one is replaced by a draw from the part of p that
// q does not cover. The token that comes out is distributed exactly as p.
//
// Greedy decoding is the case where p and q each put everything on one token.

#include <optional>
#include <span>

#include "miniserve/model/sampler.hpp"

namespace miniserve::spec {

/// `token` was drawn from `draft`. Returns nothing if it stands, else the token
/// that takes its place.
std::optional<TokenId> verify(std::span<const TokenProbability> target,
                              std::span<const TokenProbability> draft, TokenId token, Rng& rng);

}  // namespace miniserve::spec
