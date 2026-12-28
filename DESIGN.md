# Design

miniserve runs one model for many users on one machine. This document records
the decisions that shape it, what each one costs, and the bugs that taught the
most. Measured numbers live in `bench/results/`, written by scripts.

## Layers

```
HTTP and SSE (I/O thread)          src/server
        | two queues and an eventfd
Engine thread: text in, text out   src/server/engine.cpp
        |
Scheduler: who computes what       src/sched, src/spec
        |                 \
KV cache: which blocks     Backend: the forward pass
src/kvcache                src/model + src/kernels (CPU), src/cuda (GPU)
```

Two interfaces carry the design:

- **`Backend`** takes a batch of (KV blocks, start position, new token ids, how
  many logit rows) and returns logits. It owns the block memory; it does not
  know whose blocks they are.
- **`KvCache`** decides which sequence uses which block. It never touches a
  key or a value.

So one scheduler serves the CPU backend, the CUDA backend and a fake one. The
fake's logits are a hash of the whole token history, which makes scheduler
tests fast and makes any mix-up of blocks or positions change the output.

## Determinism

On one backend and instruction set, a sequence's logits are **bit-identical**
whatever the batch size, thread count, prefill chunking, block placement,
prefix reuse or preemption history.

This is stricter than "greedy output matches", and much easier to test: a
difference in the last bit is a failure, not a judgement call. It constrains
the kernels. Each output element is accumulated in an order that depends only
on its own inputs, so work is split between threads by output, never by
splitting one sum, and edge cases use the same operations as the main loops.

Across instruction sets, devices and against Hugging Face Transformers,
results differ in rounding and stated tolerances apply.

## Kernels

- The matrix multiply is packed and blocked in the BLIS style. Each depth block
  of 128 is summed on its own. That is a speed choice and an accuracy one: with
  one float chain per output the real model missed the parity tolerance.
- The scalar kernels are the reference and are written for clarity. They sum in
  double, because a float sum drifted eight times further from Transformers
  than Transformers drifts from itself.
- AVX2 is chosen at run time from CPUID. There is no AVX-512 code: the
  development CPU cannot run it, and untested kernels are worse than none.
- The thread pool keeps its workers, spins briefly before sleeping (the forward
  pass issues loops back to back) and hands out chunks dynamically, because the
  cores are of two speeds.

## Quantization

Weights are int8 or int4 in blocks of 32 with one half-precision scale per
block, the sizes of llama.cpp's Q8_0 and Q4_0 so that the two can be compared.
Activations are quantized to int8 per block at run time.

- Scales are searched for the least squared error per block, against the
  simpler scale that just fits the largest value.
- AVX2 multiplies bytes with `vpmaddubsw`, which saturates. Both operands are
  clamped so that a pair of products cannot reach the limit. AVX-VNNI uses
  `vpdpbusd` and gives the same bytes and bits as AVX2 and the scalar oracle.
- A tied embedding and output layer is one matrix. In int4 it stays int8: the
  output layer decides every token.

## KV cache

Keys and values live in blocks of a fixed number of positions.

- A full block is published under a chain id (its parent's id and its tokens),
  so equal prefixes are found block by block and two prompts share only
  identical histories.
- A published or shared block is never written again. A sequence that has to
  write into one gets a copy.
- Unused published blocks stay cached and are evicted least recently used.
- Preemption frees a request's blocks and recomputes later from its token list.
  The alternative, copying blocks out to host memory, needs more machinery and
  only pays when recomputation is slower than copying.

## Scheduling

One engine thread calls `step()`. A step holds the decodes of running requests
first and then prompt chunks, within a token budget, so a long prompt cannot
stall others' tokens.

- Admission needs free blocks above a reserve; the waiting queue is bounded and
  answers 429 when full.
- Clients are served by deficit round robin weighted by prompt tokens. The
  oldest request, once it has waited too long, is given every other admission.
- When blocks run out, the youngest request is preempted, so the oldest always
  finishes.
- With a draft model a decode costs several tokens of the budget, so while
  prompts wait, decodes leave them up to a quarter of the step.
- The scheduler has no clock, socket or thread of its own; the caller passes
  the time. That is what makes it testable with random arrivals and
  cancellations.

## Speculative decoding

A small draft model proposes k tokens, the target checks them all in one pass,
and the rejected positions are truncated from both KV caches.

- Greedy output is identical to the plain path.
- Sampled output follows the rejection rule of Leviathan et al. (2023), so its
  distribution is the target's; a statistical test checks that, and checks the
  joint distribution of several steps.
- The draft model draws from its own generator, so what a request samples does
  not depend on what else is running.

It only helps when the target is much slower than the draft and the drafts are
usually accepted. On a CPU both models share the memory bandwidth, so a
slowdown is possible and is reported as measured.

## Server

A single I/O thread runs non-blocking epoll; the engine thread does all the
computing.

- A client that reads slowly pauses its own generation once enough bytes are
  queued for it, and a disconnect cancels it.
- In a chat message, the name of a special token such as `<|im_end|>` is
  ordinary text, so a user cannot forge a system turn. Hugging Face would read
  it as the token; this is the one place the ids deliberately differ. A raw
  `/v1/completions` prompt is encoded as Hugging Face does it.
- A prompt is tokenized only up to the length that could be accepted.
- The HTTP parser and the request JSON are fuzzed, and both have hard limits.
- There is no runtime third-party code: the JSON parser is needed for model
  files anyway, and the HTTP subset needed is small. The cost is that the
  server is HTTP/1.1 over plain TCP, for use behind a proxy, and binds
  localhost unless told otherwise.

## CUDA backend

Weights and the KV cache are FP16, residual streams and sums FP32. Matrix
multiplication exists three times, naive, tiled and on tensor cores, so that
each step can be measured. Naive and tiled add in the same order and must agree
to the bit.

## Testing

- Parity with Transformers layer by layer on a tiny random model (in CI) and on
  the real models.
- Property tests for the KV cache (against a simple model), the scheduler and
  stop strings.
- The CUDA backend computes in FP16, so its yardstick is Transformers in FP16:
  each traced tensor may be twice as far from the FP32 reference (relative L2)
  as Transformers' is, **or one FP16 step at its largest value, if that is
  more**. The second rule exists for tensors that are nearly all one number.
  After layer 3 of the 0.5B, one activation of 1588 holds 97% of a layer
  output's squared norm, so the tensor's relative error is that number's
  rounding error. FP16 steps by 1.0 there: the engine was off by about 0.82, the
  limit came to about 0.78, and Transformers had merely rounded closer. Twice a
  lucky rounding is not a bound any FP16 computation can promise. The test
  prints every tensor that passes only by this rule. For a tensor without such
  an outlier the step is small against the norm and the first rule is the one
  that binds. What the rule gives up: an error of under one step in a dominant
  value goes unnoticed in that tensor.
- Planted bugs for the CUDA kernels (`tests/mutants/cuda/`) run in the GPU job,
  since CI has no GPU: rounding toward zero, a residual added 0.1% too large
  (about 1.6 on that activation) and ReLU in place of SiLU. Each has to fail the
  comparison.
- ASan with UBSan, and TSan, in CI. Fuzzers for every parser.
- **Planted bugs** (`tests/mutants/`): each patch breaks one thing, and a test
  must fail. A surviving patch is a missing test, unless it changes nothing
  observable, in which case it is replaced.

## Hardest bugs

**A kernel that passed every unit test and failed the model.** The packed
matrix multiply summed each output in a single float chain. Unit tests compare
with the scalar kernels within a bound and passed; real-model parity failed in
CI at 4.8e-5 against 3e-5. Depth blocking fixed it. The lesson: run real-model
parity before pushing any change to the forward pass, since tiny models do not
accumulate enough error to show it.

**Benchmarks that measured denormals.** The rotary embedding benchmark rotated
one buffer in place, call after call, with values that were not rotations, so
it decayed into subnormal numbers; the attention benchmark reused the buffer.
One was 50 times and the other 15 times too slow, and the figures looked like a
real kernel problem. The clue was AVX2 attention running five times slower than
scalar.

**A security check that passed by failing.** The repository hygiene check used
grep over the staged diff. One NUL byte made grep print "binary file matches"
and no lines, so anything after it counted as clean.

**Work thrown away at the finish line.** In speculative decoding, the blocks
filled by the pass that ended a request were released before being published,
so the next request with the same start recomputed them. Nothing was wrong in
any output; a test that counted reusable tokens found 36 where 44 were due.

**A dropped request without a reply.** The server checked its input buffer cap
before parsing, so an oversized request closed the connection instead of
getting 413.

**A comparison against nothing.** On the first GPU run, Transformers' FP16
activations for the 1.5B model were all NaN: its eager attention multiplies
queries by keys before scaling, which overflows. Two of the test's checks
passed against them, because `std::max` ignores a NaN and no count of
disagreements exceeds twice a total one. The reference now uses SDPA where
eager overflows, and both the dumper and the test refuse values that are not
finite.

**A guard that switched the policy off.** A request that had waited ten
seconds went next, whoever's turn it was. Under load every waiting request is
that old, so admission was plain arrival order exactly when fairness mattered.
The tests aged one request among young ones and passed. The load report showed
it: a light client waited as long with round robin as without. Age now takes
every other admission, and a test ages the whole queue.

**A clock that ran fast.** A comparison came out with llama.cpp at 0.0
tokens/s in some of its runs. `llama-bench` times with the wall clock, which
this WSL2 machine's time service was stepping back two seconds every half
minute. The reason it stepped was worse: `CLOCK_MONOTONIC`, which every timer
here used, was running about 6% fast, so every speed measured on it that day
was low. Checked against a stopwatch on the Windows side, only
`CLOCK_MONOTONIC_RAW` was right. Everything is timed with it now, `llama-bench`
through a preloaded `bench/raw_wall_clock.c`, each report says how far off the
other clock was, and the affected reports were measured again.

**Policies with no test that could fail.** Preempting the oldest request
instead of the youngest, and scheduling prompts before decodes, both left every
test green: all outputs were still correct. Planting the bugs found the gap.
