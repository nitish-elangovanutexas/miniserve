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
`/health` and `/metrics` (Prometheus). Each program lists its options
with `--help`.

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
- **The CUDA backend** against Transformers in FP16, on a Kaggle T4, with its
  own planted bugs; the limits are explained in [DESIGN.md](DESIGN.md).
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

Qwen2.5-0.5B-Instruct in FP32, tokens/s. Each column adds one optimization; all but the last use one thread. Spreads and per-kernel figures: [m2.md](bench/results/m2.md).

|  | scalar | AVX2 dot | packed GEMM | cache blocking | 7 threads |
|-|-|-|-|-|-|
| Reading a 64-token prompt | 5.2 | 25.8 | 72.0 | 114.4 | 238.6 |
| Generating, 1 request | 3.6 | 14.3 | 16.5 | 15.0 | 23.9 |
| Generating, 8 requests | 3.7 | 16.0 | 41.8 | 41.3 | 102.8 |

### Quantization

Speeds in tokens/s. Perplexity is on WikiText-2 test text, used raw, so compare rows rather than the absolute values; the last column is how often the most likely next token is the same as FP32's. Peak memory includes the model file's pages mapped while loading. Details: [m3.md](bench/results/m3.md).

| Model | Format | Weights, MB | Peak memory, GiB | Reading a 64-token prompt | Generating, 1 request | Generating, 8 requests | Perplexity | Same next token |
|-|-|-|-|-|-|-|-|-|
| 0.5B | FP32 | 988 | 4.31 | 226.9 | 22.9 | 97.4 | 19.61 | - |
| 0.5B | int8 | 525 | 1.14 | 325.6 | 75.4 | 223.6 | 19.69 | 97.0% |
| 0.5B | int4 | 346 | 0.80 | 519.1 | 103.3 | 255.5 | 22.71 | 78.5% |
| 1.5B | FP32 | 3087 | 9.93 | 69.3 | 7.4 | 33.3 | 13.20 | - |
| 1.5B | int8 | 1640 | 3.33 | 109.8 | 26.7 | 76.2 | 13.25 | 97.1% |
| 1.5B | int4 | 985 | 2.10 | 156.8 | 39.1 | 105.2 | 14.53 | 83.1% |

### Serving under load

`miniserve-server` with the 0.5B in FP32. Details: [m4.md](bench/results/m4.md).

Three long prompts arrive while four requests are generating; gaps are between pieces of text on the four:

|  | chunks of 64 | chunks of 16 | whole prompts |
|-|-|-|-|
| Gap p50, ms | 50 | 110 | 52 |
| Gap p99, ms | 492 | 181 | 2936 |
| Longest gap, ms | 493 | 181 | 2940 |
| Long prompt's first token, s | 4.12 | 8.40 | 2.96 |

One client sends 16 long prompts at once, then another sends 8 short ones:

|  | round robin with aging | aging from 5 s | arrival order |
|-|-|-|-|
| Light client's first token p50, s | 7.76 | 17.02 | 33.88 |
| Heavy client's first token p50, s | 21.28 | 19.40 | 18.49 |
| All finished, s | 37.2 | 37.3 | 37.0 |

Requests sharing their first 384 tokens:

|  | prefix cache | no prefix cache |
|-|-|-|
| First request's first token, s | 1.18 | 1.63 |
| Later requests' first token, s | 0.16 | 1.69 |

Requests at once (64-token prompts, 64 output tokens):

| Requests | 1 | 2 | 4 | 8 | 16 |
|-|-|-|-|-|-|
| Output tokens/s | 24.9 | 43.5 | 65.4 | 83.1 | 91.5 |
| First token p50, s | 0.18 | 0.27 | 0.46 | 0.92 | 1.79 |

### Speculative decoding

The 0.5B drafting k tokens at a time for the 1.5B; k = 0 is without a draft. A ratio below 1 is a slowdown. Every k and the sampled runs: [m5a.md](bench/results/m5a.md).

| Format | k | 1 request, tok/s | ratio | 8 requests, tok/s | ratio | Accepted |
|-|-|-|-|-|-|-|
| FP32 | 0 | 7.3 | 1.00 | 25.9 | 1.00 | - |
| FP32 | 1 | 9.5 | 1.31 | 23.5 | 0.91 | 86% |
| FP32 | 2 | 10.1 | 1.39 | 22.1 | 0.85 | 76% |
| FP32 | 4 | 9.7 | 1.33 | 20.0 | 0.77 | 64% |
| FP32 | 8 | 8.0 | 1.10 | 15.4 | 0.60 | 47% |
| int8 | 0 | 24.4 | 1.00 | 53.9 | 1.00 | - |
| int8 | 1 | 28.7 | 1.17 | 41.9 | 0.78 | 85% |
| int8 | 2 | 29.0 | 1.19 | 39.5 | 0.73 | 74% |
| int8 | 4 | 25.1 | 1.03 | 34.6 | 0.64 | 60% |
| int8 | 8 | 19.6 | 0.80 | 27.6 | 0.51 | 45% |
| int4 | 0 | 35.5 | 1.00 | 73.5 | 1.00 | - |
| int4 | 1 | 34.3 | 0.97 | 54.9 | 0.75 | 74% |
| int4 | 2 | 34.1 | 0.96 | 49.8 | 0.68 | 64% |
| int4 | 4 | 27.8 | 0.78 | 41.3 | 0.56 | 49% |
| int4 | 8 | 20.1 | 0.57 | 29.6 | 0.40 | 33% |

### Against llama.cpp

Same machine, model, precision and thread count; medians. Ranges, tail latencies and the exact commands: [m5b.md](bench/results/m5b.md).

One sequence, tokens/s:

| Model | Format | Prefill, miniserve | Prefill, llama.cpp | Decode, miniserve | Decode, llama.cpp |
|-|-|-|-|-|-|
| 0.5B | FP32 | 244.4 | 421.1 | 24.4 | 26.6 |
| 0.5B | int8 | 336.2 | 267.7 | 78.0 | 86.1 |
| 0.5B | int4 | 823.2 | 530.6 | 102.9 | 122.3 |
| 1.5B | FP32 | 68.0 | 70.1 | 7.2 | 7.4 |
| 1.5B | int8 | 113.8 | 52.6 | 27.7 | 19.9 |
| 1.5B | int4 | 163.6 | 142.0 | 37.7 | 32.3 |

Serving, requests arriving at random:

| Model | Requests/s | Format | Output tok/s, miniserve | llama.cpp | First token p50 s, miniserve | llama.cpp | Peak GiB, miniserve | llama.cpp |
|-|-|-|-|-|-|-|-|-|
| 0.5B | 0.25 | FP32 | 17.3 | 17.3 | 0.55 | 0.48 | 4.31 | 2.35 |
| 0.5B | 0.25 | int8 | 17.7 | 17.5 | 0.31 | 0.63 | 1.14 | 1.00 |
| 0.5B | 0.25 | int4 | 17.7 | 17.6 | 0.22 | 0.31 | 0.80 | 1.01 |
| 0.5B | 1 | FP32 | 54.7 | 53.8 | 1.86 | 1.93 | 4.31 | 2.37 |
| 0.5B | 1 | int8 | 67.6 | 42.1 | 0.50 | 4.35 | 1.14 | 1.02 |
| 0.5B | 1 | int4 | 68.8 | 62.4 | 0.29 | 0.61 | 0.80 | 1.03 |
| 0.5B | 4 | FP32 | 57.4 | 55.5 | 5.64 | 7.11 | 4.31 | 2.37 |
| 0.5B | 4 | int8 | 93.4 | 42.9 | 2.83 | 10.25 | 1.14 | 1.02 |
| 0.5B | 4 | int4 | 123.1 | 66.0 | 1.60 | 4.46 | 0.80 | 1.04 |
| 1.5B | 1 | FP32 | 17.6 | 17.7 | 20.02 | 25.79 | 8.94 | 6.81 |
| 1.5B | 1 | int8 | 30.8 | 14.5 | 9.90 | 31.52 | 3.33 | 2.59 |
| 1.5B | 1 | int4 | 41.2 | 22.7 | 5.76 | 17.83 | 2.10 | 2.66 |

### CUDA on a Tesla T4

Weights and KV cache in FP16. Kernel timings and latency tails: [m5c.md](bench/results/m5c.md).

Forward pass, tokens/s, by matrix-multiply kernel:

| Model | Matmul | Reading a 64-token prompt | Generating, 1 request | Generating, 8 requests |
|-|-|-|-|-|
| 0.5B | naive | 69.1 | 3.1 | 24.3 |
| 0.5B | tiled | 443.3 | 21.0 | 163.8 |
| 0.5B | tensor | 2342.9 | 83.2 | 604.8 |
| 1.5B | naive | 18.1 | 1.0 | 8.1 |
| 1.5B | tiled | 134.7 | 7.3 | 57.6 |
| 1.5B | tensor | 698.1 | 31.8 | 240.2 |

Serving (prefix caching off, at most 32 requests at once). vLLM here runs Qwen2 through its Transformers modeling backend, on its own kernels:

| Model | Requests/s | Server | Output tok/s | First token p50, ms | Per token p50, ms |
|-|-|-|-|-|-|
| 0.5B | 1 | miniserve | 66 | 97 | 13.8 |
| 0.5B | 1 | vLLM | 66 | 31 | 5.9 |
| 0.5B | 8 | miniserve | 414 | 244 | 34.9 |
| 0.5B | 8 | vLLM | 508 | 35 | 6.4 |
| 0.5B | 32 | miniserve | 469 | 2243 | 52.5 |
| 0.5B | 32 | vLLM | 1639 | 59 | 11.2 |
| 1.5B | 1 | miniserve | 64 | 367 | 41.4 |
| 1.5B | 1 | vLLM | 66 | 69 | 16.4 |
| 1.5B | 8 | miniserve | 164 | 6116 | 152.1 |
| 1.5B | 8 | vLLM | 451 | 84 | 21.2 |
| 1.5B | 32 | miniserve | 163 | 8577 | 150.5 |
| 1.5B | 32 | vLLM | 801 | 704 | 34.9 |

Compared with Transformers in FP16:

- 0.5B: passed
  - 1 of 375 tensors pass only by the FP16-step floor
  - top-1 differs from FP32 at 0 of 187 positions (Transformers FP16: 0); worst logit error 0.113 (Transformers FP16: 0.4)
  - worst relative L2 0.00624 (p1.layers.22.attn), worst logit error 0.113
  - an FP16 greedy run parts from FP32 at the first near tie; top-1 agreement is checked instead
- 1.5B: passed
  - 0 of 435 tensors pass only by the FP16-step floor
  - top-1 differs from FP32 at 0 of 187 positions (Transformers FP16: 0); worst logit error 0.382 (Transformers FP16: 0.797)
  - worst relative L2 0.0192 (p3.layers.6.mlp), worst logit error 0.382
  - an FP16 greedy run parts from FP32 at the first near tie; top-1 agreement is checked instead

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
- llama.cpp is ahead in places, going by the medians
  ([m5b.md](bench/results/m5b.md)). It generates a single sequence faster with
  the 0.5B in every format, and by a little with the 1.5B in FP32. It reads
  prompts much faster with the 0.5B in FP32, and a little faster with the 1.5B.
  It needs less memory in FP32 and int8. Serving in FP32, it has the shorter
  first token for the 0.5B at 0.25 requests/s, the shorter time per token for
  the 0.5B at 4 requests/s and for the 1.5B, and barely more throughput with
  the 1.5B.
- x86-64 with AVX2 is what has been optimized. Without AVX2 the scalar
  reference kernels run, far more slowly. There is no AVX-512 path.
- The CUDA backend is well behind vLLM under load, mostly in latency and, past
  a few requests a second, in throughput (see the CUDA tables). Its matrix
  multiply uses tensor cores but its attention is plain FP32 loops, which with
  long histories take longer than the multiplies.
- The CUDA backend does not support quantized models. CI has no GPU, so its
  tests are run by hand.

## License

MIT ([LICENSE](LICENSE)). The Unicode tables are under the Unicode License
([THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)).
