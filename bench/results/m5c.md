# Milestone 5c: CUDA

Written by `bench/m5c_report.py` from what `kaggle/run.py` measured; do not edit by hand.

- Code: `be04fc5`
- GPUs (name, driver, memory): Tesla T4, 580.178.04, 15360 MiB; Tesla T4, 580.178.04, 15360 MiB. Everything runs on the first.
- CUDA the driver supports: 13.0; compiler: Build cuda_13.0.r13.0/compiler.36424714_0
- vLLM: 0.36.0
- vllm model code for qwen2.5-0.5b-instruct: Transformers modeling backend
- vllm model code for qwen2.5-1.5b-instruct: Transformers modeling backend

This vLLM serves Qwen2 with the Transformers modeling backend by design, not after an error: upstream is retiring its own Qwen2 code (vllm-project/vllm issue 67003). Attention and the linear layers are still vLLM's kernels. A T4 cannot use FlashAttention 2.

## Against Transformers in FP16

A tensor may be twice as far from FP32 as Transformers' own FP16 run is, or one FP16 step at its largest value if that is more (see DESIGN.md). Tensors that pass only by the second rule are listed.

- qwen2.5-0.5b-instruct: passed
  - on the floor: p1.layers.4.layer, relative L2 0.000507; twice Transformers 0.000481, floor 0.00062
  - 1 of 375 tensors pass only by the FP16-step floor
  - top-1 differs from FP32 at 0 of 187 positions (Transformers FP16: 0); worst logit error 0.113 (Transformers FP16: 0.4)
  - worst relative L2 0.00624 (p1.layers.22.attn), worst logit error 0.113
  - an FP16 greedy run parts from FP32 at the first near tie; top-1 agreement is checked instead
- qwen2.5-1.5b-instruct: passed
  - 0 of 435 tensors pass only by the FP16-step floor
  - top-1 differs from FP32 at 0 of 187 positions (Transformers FP16: 0); worst logit error 0.382 (Transformers FP16: 0.797)
  - worst relative L2 0.0192 (p3.layers.6.mlp), worst logit error 0.382
  - an FP16 greedy run parts from FP32 at the first near tie; top-1 agreement is checked instead

## Planted bugs

Each patch in `tests/mutants/cuda/` breaks the CUDA kernels in one way; the comparison with the 0.5B has to fail.

| Patch | Comparison | Tensors over their limit |
|-|-|-|
| fp16-truncates | failed, as it should | 17 |
| residual-adds-too-much | failed, as it should | 15 |
| silu-is-relu | failed, as it should | 365 |

## Matrix multiply, GFLOP/s

| Shape | naive | tiled | tensor |
|-|-|-|-|
| q_896_rows16 | 55 | 330 | 904 |
| q_896_rows256 | 60 | 400 | 3468 |
| gate_4864_rows16 | 58 | 381 | 2372 |
| gate_4864_rows256 | 60 | 411 | 2655 |
| gate_8960_rows16 | 57 | 409 | 2183 |
| gate_8960_rows256 | 55 | 407 | 2098 |
| lm_head_896_rows16 | 49 | 407 | 2141 |
| lm_head_1536_rows16 | 45 | 402 | 2053 |

## Other kernels

One layer's work at the 0.5B's shapes; the attention ones with 512 tokens of history.

| Kernel and rows | Time per call, us | Billion values/s |
|-|-|-|
| embed_896_rows16 | 8.3 | 1.73 |
| rms_norm_896_rows16 | 9.5 | 1.51 |
| add_896_rows16 | 8.3 | 1.73 |
| swiglu_4864_rows16 | 10.0 | 7.76 |
| rope_queries_14x64_rows16 | 9.2 | 1.56 |
| rope_store_2x64_rows16 | 9.4 | 0.22 |
| attention_scores_512_rows16 | 265.2 | 0.43 |
| attention_softmax_values_512_rows16 | 113.2 | 0.13 |
| embed_896_rows256 | 9.7 | 23.61 |
| rms_norm_896_rows256 | 12.8 | 17.98 |
| add_896_rows256 | 10.1 | 22.67 |
| swiglu_4864_rows256 | 58.6 | 21.24 |
| rope_queries_14x64_rows256 | 13.4 | 17.15 |
| rope_store_2x64_rows256 | 8.8 | 3.74 |
| attention_scores_512_rows256 | 3862.6 | 0.48 |
| attention_softmax_values_512_rows256 | 1513.1 | 0.15 |

## Forward pass, tokens/s

| Model | Matmul | Prefill (64) | Decode, 1 sequence | Decode, 8 sequences |
|-|-|-|-|-|
| qwen2.5-0.5b-instruct | naive | 69.1 | 3.1 | 24.3 |
| qwen2.5-0.5b-instruct | tiled | 443.3 | 21.0 | 163.8 |
| qwen2.5-0.5b-instruct | tensor | 2342.9 | 83.2 | 604.8 |
| qwen2.5-1.5b-instruct | naive | 18.1 | 1.0 | 8.1 |
| qwen2.5-1.5b-instruct | tiled | 134.7 | 7.3 | 57.6 |
| qwen2.5-1.5b-instruct | tensor | 698.1 | 31.8 | 240.2 |

## Serving: miniserve against vLLM

Both in FP16 on one T4, prefix caching off, at most 32 requests at once. 64 requests with Poisson arrivals, prompts of 16 to 255 random tokens, 64 output tokens each. Median of the runs of each cell, with the lowest and highest.

| Model | Requests/s | Server | Output tokens/s | TTFT p50, ms | TTFT p99, ms | Per token p50, ms | Per token p99, ms |
|-|-|-|-|-|-|-|-|
| qwen2.5-0.5b-instruct | 1 | miniserve | 66 (66–66) | 97 (92–99) | 238 (230–255) | 13.8 (13.4–14.0) | 18.8 (18.1–19.1) |
| qwen2.5-0.5b-instruct | 1 | vllm | 66 (66–66) | 31 (31–31) | 53 (52–368) | 5.9 (5.9–5.9) | 6.9 (6.8–6.9) |
| qwen2.5-0.5b-instruct | 8 | miniserve | 414 (413–416) | 244 (243–278) | 797 (776–809) | 34.9 (33.3–35.5) | 42.9 (41.4–43.5) |
| qwen2.5-0.5b-instruct | 8 | vllm | 508 (508–508) | 35 (33–35) | 63 (62–64) | 6.4 (6.4–6.5) | 9.1 (8.9–9.2) |
| qwen2.5-0.5b-instruct | 32 | miniserve | 469 (469–470) | 2243 (2194–2310) | 5181 (5130–5186) | 52.5 (52.2–53.1) | 61.1 (60.0–61.2) |
| qwen2.5-0.5b-instruct | 32 | vllm | 1639 (1635–1639) | 59 (59–60) | 88 (84–129) | 11.2 (11.2–11.3) | 12.6 (12.5–12.9) |
| qwen2.5-1.5b-instruct | 1 | miniserve | 64 (64–64) | 367 (367–391) | 3013 (2977–3062) | 41.4 (41.2–41.6) | 86.0 (84.5–86.8) |
| qwen2.5-1.5b-instruct | 1 | vllm | 66 (66–66) | 69 (66–70) | 509 (497–1080) | 16.4 (16.3–16.6) | 18.7 (18.7–19.0) |
| qwen2.5-1.5b-instruct | 8 | miniserve | 164 (158–167) | 6116 (5732–6259) | 15014 (14537–15847) | 152.1 (148.0–155.6) | 177.4 (176.3–187.4) |
| qwen2.5-1.5b-instruct | 8 | vllm | 451 (449–452) | 84 (81–87) | 867 (860–895) | 21.2 (20.7–21.9) | 29.6 (29.2–30.6) |
| qwen2.5-1.5b-instruct | 32 | miniserve | 163 (163–165) | 8577 (8529–8681) | 20484 (20282–20488) | 150.5 (150.3–151.9) | 179.0 (178.3–180.9) |
| qwen2.5-1.5b-instruct | 32 | vllm | 801 (791–805) | 704 (691–783) | 2258 (2243–2305) | 34.9 (33.6–35.0) | 38.1 (37.9–38.7) |
