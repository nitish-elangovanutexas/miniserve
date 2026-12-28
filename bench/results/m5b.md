# miniserve and llama.cpp

Written by `bench/m5b_report.py`; do not edit by hand.

- Date: 2026-12-27
- Code: `c26da2a`
- CPU: Intel(R) Core(TM) 7 150U, 12 logical CPUs, Linux 6.18.58.1-microsoft-standard-WSL2
- Compiler: c++ (Ubuntu 13.3.0-6ubuntu2~24.04.2) 13.3.0
- Power plan: Balanced; power mode on AC: Best performance
- Timed with: CLOCK_MONOTONIC_RAW (CLOCK_MONOTONIC ran +6.3% against it when this was written)
- llama.cpp: `7b923e60af99`

Machine quiet around these timings (at most 3% of CPUs busy).

Both use 7 threads and an FP32 KV cache. Each figure is the median of 5 alternating runs, with the range in brackets. int8 is compared with Q8_0 and int4 with Q4_0; both keep the tied embedding in int8 in the int4 case.

## One sequence

Tokens per second: a 64-token prompt, and decoding one token at a time.

| Model | Format | miniserve prefill | llama.cpp prefill | miniserve decode | llama.cpp decode |
|-|-|-|-|-|-|
| qwen2.5-0.5b-instruct | FP32 | 244.4 (219.3–345.1) | 421.1 (385.5–439.4) | 24.4 (20.4–28.1) | 26.6 (18.9–28.1) |
| qwen2.5-0.5b-instruct | int8 | 336.2 (331.7–362.5) | 267.7 (257.7–272.2) | 78.0 (74.2–79.2) | 86.1 (84.4–89.5) |
| qwen2.5-0.5b-instruct | int4 | 823.2 (652.1–839.9) | 530.6 (511.4–542.2) | 102.9 (102.3–106.2) | 122.3 (120.7–130.7) |
| qwen2.5-1.5b-instruct | FP32 | 68.0 (67.3–71.4) | 70.1 (66.6–73.2) | 7.2 (7.2–7.5) | 7.4 (6.7–7.5) |
| qwen2.5-1.5b-instruct | int8 | 113.8 (106.8–116.3) | 52.6 (46.5–57.4) | 27.7 (27.3–28.5) | 19.9 (17.4–20.6) |
| qwen2.5-1.5b-instruct | int4 | 163.6 (156.6–170.4) | 142.0 (121.6–144.0) | 37.7 (36.9–39.3) | 32.3 (29.2–33.1) |

## Serving

24 requests with prompts of 16 to 255 random tokens and 64 output tokens each, arriving at random (Poisson) at the given rate, up to 16 at once. Prompt caching is off on both.

### qwen2.5-0.5b-instruct, 0.25 requests/s

| Format | System | output tok/s | TTFT p50, s | TTFT p99, s | s/token p50 | s/token p99 | latency p99, s | peak RSS, GiB |
|-|-|-|-|-|-|-|-|-|
| FP32 | miniserve | 17.3 (17.3–17.3) | 0.55 (0.54–0.56) | 1.31 (1.27–2.10) | 0.044 (0.044–0.045) | 0.094 (0.089–0.110) | 6.8 (6.2–7.8) | 4.31 (4.31–4.31) |
| FP32 | llama.cpp | 17.3 (17.2–17.3) | 0.48 (0.46–0.49) | 1.13 (1.11–1.28) | 0.053 (0.052–0.054) | 0.105 (0.102–0.108) | 7.1 (7.0–7.4) | 2.35 (2.35–2.35) |
| int8 | miniserve | 17.7 (17.6–17.7) | 0.31 (0.30–0.31) | 0.76 (0.74–0.85) | 0.011 (0.011–0.011) | 0.036 (0.031–0.039) | 3.0 (2.5–3.2) | 1.14 (1.14–1.14) |
| int8 | llama.cpp | 17.5 (17.5–17.5) | 0.63 (0.62–0.69) | 1.16 (1.10–2.11) | 0.024 (0.022–0.025) | 0.075 (0.071–0.101) | 5.5 (5.3–7.3) | 1.00 (1.00–1.00) |
| int4 | miniserve | 17.7 (17.7–17.7) | 0.22 (0.22–0.23) | 0.46 (0.34–0.54) | 0.008 (0.008–0.008) | 0.015 (0.012–0.019) | 1.3 (1.1–1.7) | 0.80 (0.80–0.80) |
| int4 | llama.cpp | 17.6 (17.6–17.6) | 0.31 (0.30–0.32) | 0.52 (0.51–0.83) | 0.012 (0.012–0.013) | 0.022 (0.021–0.054) | 1.9 (1.8–4.2) | 1.01 (1.01–1.01) |

### qwen2.5-0.5b-instruct, 1.0 requests/s

| Format | System | output tok/s | TTFT p50, s | TTFT p99, s | s/token p50 | s/token p99 | latency p99, s | peak RSS, GiB |
|-|-|-|-|-|-|-|-|-|
| FP32 | miniserve | 54.7 (54.3–56.0) | 1.86 (1.66–3.25) | 3.91 (3.62–5.42) | 0.213 (0.207–0.223) | 0.227 (0.224–0.242) | 16.9 (16.5–18.6) | 4.31 (4.24–4.31) |
| FP32 | llama.cpp | 53.8 (52.1–54.0) | 1.93 (1.66–2.22) | 4.86 (4.65–5.64) | 0.236 (0.232–0.240) | 0.264 (0.261–0.273) | 18.1 (17.9–18.8) | 2.37 (2.37–2.37) |
| int8 | miniserve | 67.6 (67.4–67.7) | 0.50 (0.49–0.53) | 1.16 (1.09–1.31) | 0.032 (0.030–0.037) | 0.067 (0.065–0.092) | 4.6 (4.5–6.2) | 1.14 (1.14–1.14) |
| int8 | llama.cpp | 42.1 (41.3–43.7) | 4.35 (2.81–4.55) | 12.67 (10.68–13.50) | 0.306 (0.303–0.311) | 0.341 (0.340–0.349) | 25.4 (24.1–26.2) | 1.02 (1.02–1.02) |
| int4 | miniserve | 68.8 (68.7–68.9) | 0.29 (0.25–0.30) | 0.56 (0.53–0.79) | 0.017 (0.013–0.021) | 0.030 (0.025–0.054) | 2.4 (1.9–3.7) | 0.80 (0.80–0.80) |
| int4 | llama.cpp | 62.4 (58.1–64.3) | 0.61 (0.52–0.93) | 1.67 (1.25–2.60) | 0.138 (0.072–0.198) | 0.171 (0.117–0.230) | 11.2 (8.0–15.8) | 1.03 (1.03–1.03) |

### qwen2.5-0.5b-instruct, 4.0 requests/s

| Format | System | output tok/s | TTFT p50, s | TTFT p99, s | s/token p50 | s/token p99 | latency p99, s | peak RSS, GiB |
|-|-|-|-|-|-|-|-|-|
| FP32 | miniserve | 57.4 (56.4–57.6) | 5.64 (5.59–6.22) | 16.93 (16.68–17.43) | 0.217 (0.215–0.218) | 0.227 (0.225–0.231) | 22.8 (22.8–23.3) | 4.31 (4.31–4.31) |
| FP32 | llama.cpp | 55.5 (54.6–55.9) | 7.11 (7.06–7.25) | 17.95 (17.76–18.42) | 0.190 (0.188–0.195) | 0.255 (0.252–0.261) | 24.2 (24.0–24.6) | 2.37 (2.37–2.37) |
| int8 | miniserve | 93.4 (93.0–96.4) | 2.83 (2.64–2.90) | 9.06 (8.58–9.10) | 0.140 (0.136–0.141) | 0.147 (0.141–0.147) | 12.8 (12.3–12.9) | 1.14 (1.14–1.14) |
| int8 | llama.cpp | 42.9 (42.4–44.1) | 10.25 (9.93–10.33) | 25.34 (24.61–25.87) | 0.261 (0.256–0.268) | 0.321 (0.313–0.329) | 32.3 (31.4–32.8) | 1.02 (1.02–1.02) |
| int4 | miniserve | 123.1 (116.0–126.9) | 1.60 (1.37–2.26) | 5.61 (5.35–6.37) | 0.105 (0.104–0.108) | 0.110 (0.109–0.114) | 8.9 (8.5–9.7) | 0.80 (0.80–0.80) |
| int4 | llama.cpp | 66.0 (65.8–67.6) | 4.46 (4.22–4.53) | 14.42 (13.97–14.55) | 0.180 (0.178–0.182) | 0.211 (0.206–0.213) | 19.8 (19.3–19.9) | 1.04 (1.04–1.04) |

### qwen2.5-1.5b-instruct, 1.0 requests/s

| Format | System | output tok/s | TTFT p50, s | TTFT p99, s | s/token p50 | s/token p99 | latency p99, s | peak RSS, GiB |
|-|-|-|-|-|-|-|-|-|
| FP32 | miniserve | 17.6 (17.1–17.9) | 20.02 (18.65–22.45) | 51.98 (50.84–55.02) | 0.672 (0.653–0.678) | 0.705 (0.685–0.706) | 71.9 (70.4–74.6) | 8.94 (8.73–9.53) |
| FP32 | llama.cpp | 17.7 (13.1–18.1) | 25.79 (24.45–49.17) | 54.70 (52.61–86.87) | 0.546 (0.519–0.688) | 0.780 (0.752–1.218) | 73.2 (70.9–103.5) | 6.81 (6.81–6.81) |
| int8 | miniserve | 30.8 (30.3–31.3) | 9.90 (9.62–10.43) | 24.34 (23.74–25.17) | 0.402 (0.397–0.405) | 0.428 (0.420–0.435) | 36.1 (35.6–37.0) | 3.33 (3.33–3.33) |
| int8 | llama.cpp | 14.5 (14.4–14.8) | 31.52 (30.41–31.73) | 77.25 (75.00–77.43) | 0.719 (0.706–0.722) | 0.959 (0.940–0.962) | 92.7 (90.0–93.0) | 2.59 (2.59–2.59) |
| int4 | miniserve | 41.2 (40.4–42.1) | 5.76 (5.65–6.70) | 13.67 (12.94–14.27) | 0.298 (0.295–0.315) | 0.319 (0.317–0.327) | 26.2 (25.5–26.8) | 2.10 (2.10–2.10) |
| int4 | llama.cpp | 22.7 (22.6–22.9) | 17.83 (15.34–18.28) | 38.91 (38.29–39.23) | 0.451 (0.443–0.476) | 0.608 (0.597–0.612) | 54.0 (53.5–54.3) | 2.66 (2.66–2.66) |

## GGUF tensor types

| File | Tensors by type |
|-|-|
| qwen2.5-0.5b-instruct FP32 | F32 290 |
| qwen2.5-0.5b-instruct int8 | F32 121, Q8_0 169 |
| qwen2.5-0.5b-instruct int4 | F32 121, Q4_0 168, Q8_0 1 |
| qwen2.5-1.5b-instruct FP32 | F32 338 |
| qwen2.5-1.5b-instruct int8 | F32 141, Q8_0 197 |
| qwen2.5-1.5b-instruct int4 | F32 141, Q4_0 196, Q8_0 1 |

## Commands

```
python $LLAMA/convert_hf_to_gguf.py $MODELS/qwen2.5-0.5b-instruct --outtype f32 --outfile $MODELS/gguf/qwen2.5-0.5b-instruct-f32.gguf
$LLAMA/build/bin/llama-quantize $MODELS/gguf/qwen2.5-0.5b-instruct-f32.gguf $MODELS/gguf/qwen2.5-0.5b-instruct-q8_0.gguf Q8_0
$LLAMA/build/bin/llama-quantize --token-embedding-type q8_0 $MODELS/gguf/qwen2.5-0.5b-instruct-f32.gguf $MODELS/gguf/qwen2.5-0.5b-instruct-q4_0.gguf Q4_0
python $LLAMA/convert_hf_to_gguf.py $MODELS/qwen2.5-1.5b-instruct --outtype f32 --outfile $MODELS/gguf/qwen2.5-1.5b-instruct-f32.gguf
$LLAMA/build/bin/llama-quantize $MODELS/gguf/qwen2.5-1.5b-instruct-f32.gguf $MODELS/gguf/qwen2.5-1.5b-instruct-q8_0.gguf Q8_0
$LLAMA/build/bin/llama-quantize --token-embedding-type q8_0 $MODELS/gguf/qwen2.5-1.5b-instruct-f32.gguf $MODELS/gguf/qwen2.5-1.5b-instruct-q4_0.gguf Q4_0
LD_PRELOAD=raw_wall_clock.so llama-bench -m FILE.gguf -t 7 -p 64 -n 32 -ctk f32 -ctv f32
llama-server -m FILE.gguf -t 7 -tb 7 -np 16 -c 16384 --kv-unified -ctk f32 -ctv f32 --no-cache-prompt --cache-ram 0
miniserve-server --model DIR --threads 7 --max-running 16 --kv-blocks 1024 --no-prefix-cache
```
