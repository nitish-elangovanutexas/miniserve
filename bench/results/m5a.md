# Speculative decoding

Written by `bench/m5a_report.py`; do not edit by hand.

- Date: 2026-12-27
- Code: `ec8299d`
- CPU: Intel(R) Core(TM) 7 150U, 12 logical CPUs, Linux 6.18.58.1-microsoft-standard-WSL2
- Compiler: c++ (Ubuntu 13.3.0-6ubuntu2~24.04.2) 13.3.0
- Power plan: Balanced; power mode on AC: Best performance

Machine quiet around these timings (at most 2% of CPUs busy).

qwen2.5-1.5b-instruct with qwen2.5-0.5b-instruct drafting, both in the format of the column, 7 threads. Chat prompts, up to 64 tokens each, greedy. Each figure is the median of 3 alternating rounds, a fresh server each time. k = 0 is the same server without a draft model. Speed is output tokens per second of request time; a ratio below 1 is a slowdown. Acceptance is the share of drafted tokens the target kept.

## One request at a time

| k | FP32 tok/s | FP32 ratio | FP32 accepted | int8 tok/s | int8 ratio | int8 accepted | int4 tok/s | int4 ratio | int4 accepted |
|-|-|-|-|-|-|-|-|-|-|
| 0 | 6.2 | 1.00 | - | 21.5 | 1.00 | - | 29.5 | 1.00 | - |
| 1 | 7.8 | 1.27 | 87% | 24.7 | 1.15 | 86% | 28.8 | 0.98 | 71% |
| 2 | 8.7 | 1.40 | 78% | 24.8 | 1.16 | 74% | 29.0 | 0.98 | 62% |
| 3 | 8.2 | 1.33 | 72% | 22.4 | 1.04 | 70% | 25.3 | 0.86 | 53% |
| 4 | 8.1 | 1.31 | 65% | 21.0 | 0.98 | 61% | 23.5 | 0.80 | 45% |
| 5 | 7.8 | 1.26 | 58% | 20.2 | 0.94 | 57% | 22.4 | 0.76 | 42% |
| 6 | 6.8 | 1.09 | 50% | 17.8 | 0.83 | 50% | 19.6 | 0.66 | 38% |
| 7 | 7.1 | 1.15 | 52% | 17.9 | 0.84 | 50% | 18.1 | 0.62 | 33% |
| 8 | 6.7 | 1.09 | 48% | 16.7 | 0.78 | 46% | 17.0 | 0.58 | 30% |

## Eight requests at once

| k | FP32 tok/s | FP32 ratio | FP32 accepted | int8 tok/s | int8 ratio | int8 accepted | int4 tok/s | int4 ratio | int4 accepted |
|-|-|-|-|-|-|-|-|-|-|
| 0 | 22.3 | 1.00 | - | 44.8 | 1.00 | - | 62.1 | 1.00 | - |
| 1 | 20.1 | 0.90 | 86% | 36.3 | 0.81 | 84% | 47.9 | 0.77 | 75% |
| 2 | 18.9 | 0.85 | 75% | 34.5 | 0.77 | 74% | 43.3 | 0.70 | 65% |
| 3 | 17.8 | 0.80 | 70% | 32.2 | 0.72 | 68% | 38.3 | 0.62 | 57% |
| 4 | 17.2 | 0.77 | 63% | 28.8 | 0.64 | 59% | 35.2 | 0.57 | 51% |
| 5 | 15.5 | 0.69 | 57% | 28.1 | 0.63 | 56% | 32.8 | 0.53 | 46% |
| 6 | 14.0 | 0.63 | 50% | 25.8 | 0.58 | 49% | 29.9 | 0.48 | 42% |
| 7 | 13.6 | 0.61 | 50% | 24.9 | 0.56 | 48% | 27.3 | 0.44 | 37% |
| 8 | 13.3 | 0.59 | 46% | 23.7 | 0.53 | 44% | 25.2 | 0.41 | 34% |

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
| 0 | 5.7 | 18.0 | - |
| 4 | 5.9 | 12.1 | 59% |
