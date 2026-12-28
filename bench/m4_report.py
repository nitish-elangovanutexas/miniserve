#!/usr/bin/env python3
"""Measure what the Milestone 4 scheduler does under load, over HTTP.

Run after `cmake --preset release && cmake --build --preset release`. Writes
bench/results/m4.md and m4.json. Takes the benchmark lock while timing.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import statistics
from collections.abc import Callable
from pathlib import Path

import common
import load

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "bench" / "results"
SERVER = ROOT / "build" / "release" / "apps" / "miniserve-server"
MODELS = Path(os.environ.get("MINISERVE_MODEL_DIR", Path.home() / "models" / "miniserve"))

# Ordinary token ids of the Qwen2.5 vocabulary (below the special tokens).
VOCABULARY = 150_000


def prompt(length: int, seed: int) -> list[int]:
    rng = random.Random(seed)
    return [rng.randrange(100, VOCABULARY) for _ in range(length)]


def checked(results: list[load.Result]) -> list[load.Result]:
    failed = [r.error for r in results if r.error]
    if failed:
        raise RuntimeError(f"{len(failed)} requests failed, first: {failed[0]}")
    return results


def stall(server: load.Server) -> dict:
    """Four requests generating while long prompts arrive."""
    specs = [load.Spec(0, prompt(16, i), 160, "steady") for i in range(4)]
    specs += [load.Spec(4 + 3 * i, prompt(768, 100 + i), 2, "long") for i in range(3)]
    results = checked(load.run(server.url, "m", specs))
    steady = [r for r in results if r.spec.client == "steady"]
    gaps = [g for r in steady for g in r.gaps]
    return {
        "gap_p50": load.percentile(gaps, 50),
        "gap_p99": load.percentile(gaps, 99),
        "gap_max": max(gaps),
        "long_ttft": statistics.median(r.ttft for r in results if r.spec.client == "long"),
    }


def fairness(server: load.Server) -> dict:
    """One client floods the server with long prompts, then another asks little."""
    specs = [load.Spec(0, prompt(512, 200 + i), 16, "flood") for i in range(16)]
    specs += [load.Spec(1 + 0.1 * i, prompt(32, 300 + i), 16, "short") for i in range(8)]
    results = checked(load.run(server.url, "m", specs))
    out = {}
    for client in ("short", "flood"):
        mine = [r for r in results if r.spec.client == client]
        out[f"{client}_ttft_p50"] = load.percentile([r.ttft for r in mine], 50)
        out[f"{client}_ttft_max"] = max(r.ttft for r in mine)
    out["all_done"] = max(r.last for r in results) - min(r.sent for r in results)
    return out


def shared_prefix(server: load.Server) -> dict:
    """Requests that begin with the same 384 tokens, one after another."""
    system = prompt(384, 400)
    specs = [load.Spec(0, system + prompt(32, 401), 4)]
    first = checked(load.run(server.url, "m", specs))[0]
    later = []
    for i in range(5):
        spec = load.Spec(0, system + prompt(32, 402 + i), 4)
        later.append(checked(load.run(server.url, "m", [spec]))[0].ttft)
    return {
        "first_ttft": first.ttft,
        "later_ttft": statistics.median(later),
        "reused_tokens": server.metric("miniserve_prefix_reused_tokens_total"),
    }


def concurrency(count: int) -> Callable[[load.Server], dict]:
    def workload(server: load.Server) -> dict:
        specs = [load.Spec(0, prompt(64, 500 + i), 64) for i in range(count)]
        results = checked(load.run(server.url, "m", specs))
        span = max(r.last for r in results) - min(r.sent for r in results)
        return {
            "tokens_per_second": sum(r.tokens for r in results) / span,
            "ttft_p50": load.percentile([r.ttft for r in results], 50),
            "per_token_p50": load.percentile([r.per_token for r in results], 50),
            "peak_rss_bytes": server.peak_rss_bytes(),
        }

    return workload


def measure(
    model: Path,
    base: list[str],
    workload: Callable[[load.Server], dict],
    variants: dict[str, list[str]],
    rounds: int,
    session: common.Session,
) -> dict[str, dict]:
    """The median over alternating rounds of each variant's figures."""
    samples: dict[str, list[dict]] = {name: [] for name in variants}
    for number in range(rounds):
        for name, arguments in variants.items():
            print(f"{name}: round {number + 1} of {rounds}", flush=True)
            with load.miniserve(SERVER, model, base + arguments) as server:
                samples[name].append(workload(server))
        session.check()
    return {
        name: {key: statistics.median(s[key] for s in all_) for key in all_[0]}
        for name, all_ in samples.items()
    }


def table(results: dict[str, dict], rows: list[tuple[str, str, float, str]]) -> list[str]:
    names = list(results)
    lines = ["| | " + " | ".join(names) + " |", "|---" * (len(names) + 1) + "|"]
    for key, label, scale, form in rows:
        cells = " | ".join(format(results[n][key] * scale, form) for n in names)
        lines.append(f"| {label} | {cells} |")
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--model", type=Path, default=MODELS / "qwen2.5-0.5b-instruct")
    args = parser.parse_args()
    m2 = RESULTS / "m2.json"
    threads = str(json.loads(m2.read_text())["best_threads"]) if m2.exists() else "0"
    base = ["--kv-blocks", "2048"] + (["--threads", threads] if threads != "0" else [])
    step = ["--step-tokens", "128", "--prefill-chunk", "64"]
    with common.timing_session() as session:

        def run(workload: Callable, variants: dict[str, list[str]]) -> dict[str, dict]:
            return measure(args.model, base, workload, variants, args.rounds, session)

        stalls = run(
            stall,
            {
                "chunks of 64": step,
                "chunks of 16": ["--step-tokens", "32", "--prefill-chunk", "16"],
                "whole prompts": ["--step-tokens", "4096", "--prefill-chunk", "4096"],
            },
        )
        fair = run(
            fairness,
            {
                "round robin with aging": ["--max-running", "4"],
                "aging from 5 s": ["--max-running", "4", "--aging-seconds", "5"],
                "arrival order": [
                    "--max-running", "4",
                    "--quantum-tokens", "1000000000",
                    "--aging-seconds", "1000000000",
                ],
            },
        )  # fmt: skip
        prefix = run(shared_prefix, {"prefix cache": [], "no prefix cache": ["--no-prefix-cache"]})
        levels = {}
        for count in (1, 2, 4, 8, 16):
            levels[str(count)] = run(concurrency(count), {str(count): []})[str(count)]

    lines = [
        "# Milestone 4 measurements",
        "",
        "Written by `bench/m4_report.py`; do not edit by hand.",
        "",
        *common.environment(),
        "",
        session.note(),
        "",
        f"Qwen2.5-0.5B-Instruct in FP32 behind `miniserve-server`, {threads} threads. "
        f"Each figure is the median of {args.rounds} alternating rounds, a fresh server "
        "each time. Prompts are random token ids; output length is fixed.",
        "",
        "## Long prompts arriving while others generate",
        "",
        "Four requests are generating when three 768-token prompts arrive, 3 s apart. "
        "Gaps are between consecutive pieces of text on the four running streams.",
        "",
        *table(
            stalls,
            [
                ("gap_p50", "gap p50, ms", 1000, ".0f"),
                ("gap_p99", "gap p99, ms", 1000, ".0f"),
                ("gap_max", "longest gap, ms", 1000, ".0f"),
                ("long_ttft", "long prompt TTFT, s", 1, ".2f"),
            ],
        ),
        "",
        "## Fairness between clients",
        "",
        "One client sends 16 requests with 512-token prompts at once; a second sends 8 "
        "with 32-token prompts from 1 s on. Four run at a time.",
        "",
        "A request that has waited 10 s (the default) makes the oldest one take every "
        "other free slot. The first slots here come free at about that age, so the "
        "light client's figures depend on the machine's speed; the middle column shows "
        "what starting to age sooner does.",
        "",
        *table(
            fair,
            [
                ("short_ttft_p50", "light client TTFT p50, s", 1, ".2f"),
                ("short_ttft_max", "light client TTFT worst, s", 1, ".2f"),
                ("flood_ttft_p50", "heavy client TTFT p50, s", 1, ".2f"),
                ("flood_ttft_max", "heavy client TTFT worst, s", 1, ".2f"),
                ("all_done", "all finished, s", 1, ".1f"),
            ],
        ),
        "",
        "## Prefix caching",
        "",
        "Requests sharing their first 384 tokens, one after another.",
        "",
        *table(
            prefix,
            [
                ("first_ttft", "first request TTFT, s", 1, ".2f"),
                ("later_ttft", "later requests TTFT, s", 1, ".2f"),
                ("reused_tokens", "prompt tokens reused", 1, ".0f"),
            ],
        ),
        "",
        "## Concurrency",
        "",
        "Requests with 64-token prompts and 64 output tokens, all at once.",
        "",
        *table(
            levels,
            [
                ("tokens_per_second", "output tokens/s, total", 1, ".1f"),
                ("ttft_p50", "TTFT p50, s", 1, ".2f"),
                ("per_token_p50", "time per token p50, ms", 1000, ".0f"),
                ("peak_rss_bytes", "peak RSS, GiB", 2**-30, ".2f"),
            ],
        ),
    ]
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "m4.md").write_text("\n".join(lines) + "\n")
    (RESULTS / "m4.json").write_text(
        json.dumps(
            {
                "preliminary": session.preliminary,
                "stall": stalls,
                "fairness": fair,
                "prefix": prefix,
                "concurrency": levels,
            },
            indent=1,
        )
        + "\n"
    )
    print("wrote bench/results/m4.md")


if __name__ == "__main__":
    main()
