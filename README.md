# miniserve

A from-scratch LLM inference engine in C++20 that serves many users from one
machine: its own model loader, tokenizer, SIMD kernels, quantization, paged KV
cache, continuous-batching scheduler, speculative decoding and
OpenAI-compatible HTTP server. It runs Qwen2.5-Instruct models and uses no
third-party libraries at run time.

## Quick start

Linux on x86-64. On Ubuntu 24.04:

```sh
sudo apt install g++ cmake ninja-build python3 python3-venv git ca-certificates curl

cmake --preset release -DMINISERVE_BUILD_TESTS=OFF
cmake --build --preset release

# About 1 GB, pinned by revision and SHA-256, into ~/models/miniserve.
python3 tools/download_model.py qwen2.5-0.5b-instruct

build/release/apps/miniserve-cli \
  --model ~/models/miniserve/qwen2.5-0.5b-instruct \
  --prompt "Explain in two sentences why the sky is blue."
```

Serve it, and talk to it with any OpenAI client:

```sh
build/release/apps/miniserve-server --model ~/models/miniserve/qwen2.5-0.5b-instruct

curl http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "qwen2.5-0.5b-instruct",
  "messages": [{"role": "user", "content": "Name three primes."}],
  "stream": true
}'
```

The server offers `/v1/chat/completions`, `/v1/completions`, `/v1/models`,
`/health` and `/metrics` (Prometheus). Run a program without arguments to
list its options.

Quantize, or decode speculatively with the 0.5B drafting for the 1.5B:

```sh
build/release/apps/miniserve-quantize --model ~/models/miniserve/qwen2.5-0.5b-instruct \
  --out ~/models/miniserve/quantized/0.5b-int8 --format int8

python3 tools/download_model.py qwen2.5-1.5b-instruct
build/release/apps/miniserve-server \
  --model ~/models/miniserve/qwen2.5-1.5b-instruct \
  --draft-model ~/models/miniserve/qwen2.5-0.5b-instruct
```

## Architecture

```mermaid
flowchart TD
    client[OpenAI clients] <-->|HTTP and SSE| io[I/O thread: epoll server]
    io <-->|queues and eventfd| engine[Engine thread: tokenizer, detokenizer, stop strings]
    engine --> sched[Scheduler: continuous batching, fairness, preemption, speculation]
    sched --> cache[KV cache: paged blocks, shared prefixes]
    sched --> backend{{Backend: the forward pass}}
    backend --> cpu[CPU: scalar, AVX2, AVX-VNNI; FP32, int8, int4]
    backend --> cuda[CUDA: FP16]
    loader[safetensors loader] --> backend
```

[DESIGN.md](DESIGN.md) explains the choices, their costs and the hardest bugs.

## What is checked

- **Against Hugging Face Transformers:** every layer's output, the logits and 64
  greedy tokens, on tiny random models and on both real ones. Tokenizer ids
  match the reference `tokenizers` library on 287 MB of text
  ([m1.md](bench/results/m1.md)).
- **Determinism:** on one backend and instruction set the logits of a request
  are bit-identical whatever else shares the batch, the thread count, how its
  prompt is chunked, whether it reused a cached prefix or was preempted.
- ASan, UBSan and TSan in CI, fuzzers for every parser, property tests for the
  cache and the scheduler, and planted bugs that the tests must catch.

```sh
python3 -m venv .venv && .venv/bin/pip install -r tools/requirements.txt
.venv/bin/python tools/dump_reference.py --tiny tests/data/generated
cmake --preset release -DMINISERVE_BUILD_TESTS=ON && cmake --build --preset release \
  && ctest --preset release
```

## Results

<!-- results: written by tools/readme_tables.py -->

Measured on a laptop (Intel Core 7 150U, 15 GiB, Linux under WSL2) by the scripts in `bench/`.

### From the scalar reference to SIMD and threads

Qwen2.5-0.5B-Instruct in FP32, tokens/s. Each column adds one optimization; all but the last use one thread. Spreads and per-kernel figures: [m2.md](bench/results/m2.md). **Preliminary:** the machine was busy with other work during these timings.

|  | scalar | AVX2 dot | packed GEMM | cache blocking | 8 threads |
|-|-|-|-|-|-|
| Reading a 64-token prompt | 3.4 | 16.1 | 48.2 | 58.9 | 136.8 |
| Generating, 1 request | 2.4 | 10.1 | 11.1 | 9.3 | 13.0 |
| Generating, 8 requests | 2.6 | 8.1 | 27.8 | 27.9 | 60.3 |

### Quantization

Speeds in tokens/s. Perplexity is on WikiText-2 test text, used raw, so compare rows rather than the absolute values; the last column is how often the most likely next token is the same as FP32's. Peak memory includes the model file's pages mapped while loading. Details: [m3.md](bench/results/m3.md). **Preliminary:** the machine was busy with other work during these timings.

| Model | Format | Weights, MB | Peak memory, GiB | Reading a 64-token prompt | Generating, 1 request | Generating, 8 requests | Perplexity | Same next token |
|-|-|-|-|-|-|-|-|-|
| 0.5B | FP32 | 988 | 4.31 | 111.7 | 10.2 | 54.0 | 19.61 | - |
| 0.5B | int8 | 525 | 1.14 | 169.2 | 19.7 | 75.8 | 19.69 | 97.0% |
| 0.5B | int4 | 346 | 0.80 | 196.3 | 21.5 | 80.1 | 22.71 | 78.5% |
| 1.5B | FP32 | 3087 | 9.93 | 37.4 | 4.4 | 20.4 | 13.20 | - |
| 1.5B | int8 | 1640 | 3.33 | 57.2 | 8.8 | 35.9 | 13.25 | 97.1% |
| 1.5B | int4 | 985 | 2.10 | 86.8 | 24.2 | 46.3 | 14.53 | 83.1% |

### Not yet measured

- Serving under load: stalls, fairness, prefix caching, concurrency
- Speculative decoding
- Comparison with llama.cpp
- The CUDA backend, and comparison with vLLM

<!-- end of results -->

## Limits

- int4 loses a lot of quality on models this small; int8 does not (see the
  quantization table).
- Only Qwen2 models, only the two tested sizes; no other architectures or
  checkpoint formats.
- One machine, one model (plus its draft) per server. No multi-GPU.
- The server speaks plain HTTP/1.1 with no authentication or TLS. It binds
  localhost unless told otherwise; put a proxy in front of it.
- No tool calling, `n > 1` or log probabilities; such requests get a 400.
- x86-64 with AVX2 is what has been optimized. Without AVX2 the scalar
  reference kernels run, far more slowly. There is no AVX-512 path.
- The CUDA backend does not support quantized models. CI has no GPU, so its
  tests are run by hand.
