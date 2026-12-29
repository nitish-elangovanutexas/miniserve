# Speculative decoding

Written by `bench/m5a_report.py`; do not edit by hand.

- Date: 2026-12-27
- Code: `01114fc`
- CPU: Intel(R) Core(TM) 7 150U, 12 logical CPUs, Linux 6.18.58.1-microsoft-standard-WSL2
- Compiler: c++ (Ubuntu 13.3.0-6ubuntu2~24.04.2) 13.3.0
- Power plan: Balanced; power mode on AC: Best performance
- Timed with: CLOCK_MONOTONIC_RAW (CLOCK_MONOTONIC ran +6.4% against it when this was written)

Machine quiet around these timings (at most 1% of CPUs busy).

qwen2.5-1.5b-instruct with qwen2.5-0.5b-instruct drafting, both in the format of the column, 7 threads. Chat prompts, up to 64 tokens each, greedy. Each figure is the median of 3 alternating rounds, a fresh server each time. k = 0 is the same server without a draft model. Speed is output tokens per second of request time; a ratio below 1 is a slowdown. Acceptance is the share of drafted tokens the target kept.

## One request at a time

| k | FP32 tok/s | FP32 ratio | FP32 accepted | int8 tok/s | int8 ratio | int8 accepted | int4 tok/s | int4 ratio | int4 accepted |
|-|-|-|-|-|-|-|-|-|-|
| 0 | 7.3 | 1.00 | - | 24.4 | 1.00 | - | 35.5 | 1.00 | - |
| 1 | 9.5 | 1.31 | 87% | 28.7 | 1.17 | 86% | 34.3 | 0.97 | 71% |
| 2 | 10.1 | 1.39 | 78% | 29.0 | 1.19 | 74% | 34.1 | 0.96 | 62% |
| 3 | 9.7 | 1.33 | 72% | 26.0 | 1.06 | 70% | 30.0 | 0.85 | 53% |
| 4 | 9.7 | 1.33 | 65% | 25.1 | 1.03 | 61% | 27.8 | 0.78 | 45% |
| 5 | 9.1 | 1.26 | 58% | 23.9 | 0.98 | 57% | 26.6 | 0.75 | 42% |
| 6 | 7.9 | 1.09 | 50% | 20.9 | 0.86 | 50% | 23.2 | 0.65 | 38% |
| 7 | 8.3 | 1.14 | 52% | 20.9 | 0.86 | 50% | 21.3 | 0.60 | 33% |
| 8 | 8.0 | 1.10 | 48% | 19.6 | 0.80 | 46% | 20.1 | 0.57 | 30% |

## Eight requests at once

| k | FP32 tok/s | FP32 ratio | FP32 accepted | int8 tok/s | int8 ratio | int8 accepted | int4 tok/s | int4 ratio | int4 accepted |
|-|-|-|-|-|-|-|-|-|-|
| 0 | 25.9 | 1.00 | - | 53.9 | 1.00 | - | 73.5 | 1.00 | - |
| 1 | 23.5 | 0.91 | 86% | 41.9 | 0.78 | 84% | 54.9 | 0.75 | 75% |
| 2 | 22.1 | 0.85 | 75% | 39.5 | 0.73 | 74% | 49.8 | 0.68 | 65% |
| 3 | 20.7 | 0.80 | 70% | 37.4 | 0.69 | 68% | 44.9 | 0.61 | 57% |
| 4 | 20.0 | 0.77 | 63% | 34.6 | 0.64 | 59% | 41.3 | 0.56 | 51% |
| 5 | 18.4 | 0.71 | 57% | 32.9 | 0.61 | 56% | 38.5 | 0.52 | 46% |
| 6 | 16.6 | 0.64 | 50% | 30.2 | 0.56 | 49% | 34.9 | 0.47 | 42% |
| 7 | 16.5 | 0.64 | 50% | 29.3 | 0.54 | 48% | 32.2 | 0.44 | 37% |
| 8 | 15.4 | 0.60 | 46% | 27.6 | 0.51 | 44% | 29.6 | 0.40 | 34% |

## Greedy output

- FP32, one at a time: identical at every k.
- FP32, eight at once: identical at every k.
- int8, one at a time: identical at every k.
- int8, eight at once: identical at every k.
- int4, one at a time: identical at every k.
- int4, eight at once: identical at every k.

## Sampled, FP32, temperature 0.8

| k | one at a time, tok/s | eight at once, tok/s | accepted |
|-|-|-|-|
| 0 | 6.8 | 20.8 | - |
| 4 | 6.6 | 13.8 | 59% |
