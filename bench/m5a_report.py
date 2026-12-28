#!/usr/bin/env python3
"""Measure speculative decoding: Qwen2.5-0.5B drafting for Qwen2.5-1.5B.

Run after `cmake --preset release && cmake --build --preset release` and
bench/m3_report.py, which makes the quantized models. Writes bench/results/m5a.md
and m5a.json. Takes the benchmark lock while timing. Finished server runs are
kept in build/release/m5a-state.json, so a run that is stopped carries on.
"""

from __future__ import annotations

import argparse
import functools
import json
import os
import statistics
from pathlib import Path

import common
import load
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "bench" / "results"
SERVER = ROOT / "build" / "release" / "apps" / "miniserve-server"
MODELS = Path(os.environ.get("MINISERVE_MODEL_DIR", Path.home() / "models" / "miniserve"))
STATE = ROOT / "build" / "release" / "m5a-state.json"
TARGET = "qwen2.5-1.5b-instruct"
DRAFT = "qwen2.5-0.5b-instruct"
FORMATS = ["FP32", "int8", "int4"]
DRAFT_TOKENS = [0, 1, 2, 3, 4, 5, 6, 7, 8]  # 0: no draft
MAX_TOKENS = 64

QUESTIONS = [
    "Explain how a hash table handles collisions.",
    "Write a Python function that reverses the words of a sentence.",
    "What causes the seasons on Earth?",
    "Summarize the plot of a story about a lighthouse keeper in three sentences.",
    "List five things to check before a long car journey.",
    "How does a vaccine train the immune system?",
    "Translate 'The library opens at nine' into French and German.",
    "Give a recipe for a simple tomato soup.",
]


def directory(model: str, form: str) -> Path:
    if form == "FP32":
        return MODELS / model
    return MODELS / "quantized" / f"{model}-{form}-search"


def prompts() -> list[list[int]]:
    tokenizer = AutoTokenizer.from_pretrained(MODELS / TARGET)
    out = []
    for question in QUESTIONS:
        text = tokenizer.apply_chat_template(
            [{"role": "user", "content": question}], tokenize=False, add_generation_prompt=True
        )
        out.append(tokenizer(text, add_special_tokens=False)["input_ids"])
    return out


def specs(ids: list[list[int]], temperature: float = 0.0) -> list[load.Spec]:
    return [load.Spec(0, p, MAX_TOKENS, ignore_eos=False, temperature=temperature) for p in ids]


def checked(results: list[load.Result]) -> list[load.Result]:
    failed = [r.error for r in results if r.error]
    if failed:
        raise RuntimeError(f"{len(failed)} requests failed, first: {failed[0]}")
    return results


def figures(results: list[load.Result], seconds: float, drafted: float, kept: float) -> dict:
    tokens = sum(r.tokens for r in results)
    return {
        "tokens_per_second": tokens / seconds,
        "ttft": statistics.median(r.ttft for r in results),
        "drafted": drafted,
        "kept": kept,
        "tokens": tokens,
        "text": [r.text for r in sorted(results, key=lambda r: str(r.spec.prompt))],
    }


def measure(server: load.Server, ids: list[list[int]], temperature: float) -> dict:
    """One request at a time, then all eight at once."""

    def counts() -> tuple[float, float]:
        return (
            server.metric("miniserve_drafted_tokens_total"),
            server.metric("miniserve_accepted_tokens_total"),
        )

    out = {}
    before = counts()
    alone: list[load.Result] = []
    busy = 0.0
    for spec in specs(ids[:4], temperature):
        result = checked(load.run(server.url, "m", [spec]))[0]
        alone.append(result)
        busy += result.latency
    after = counts()
    out["one at a time"] = figures(alone, busy, after[0] - before[0], after[1] - before[1])
    together = checked(load.run(server.url, "m", specs(ids, temperature)))
    seconds = max(r.last for r in together) - min(r.sent for r in together)
    last = counts()
    out["eight at once"] = figures(together, seconds, last[0] - after[0], last[1] - after[1])
    return out


def run_server(form: str, k: int, ids: list, threads: list[str], temperature: float) -> dict:
    # No prefix cache: the second batch repeats prompts of the first.
    arguments = ["--no-prefix-cache", "--kv-blocks", "1024", *threads]
    if k > 0:
        arguments += ["--draft-model", str(directory(DRAFT, form)), "--draft-tokens", str(k)]
    with load.miniserve(SERVER, directory(TARGET, form), arguments) as server:
        return measure(server, ids, temperature)


def combine(rounds: list[dict]) -> dict:
    out = {}
    for mode in rounds[0]:
        entry = dict(rounds[0][mode])
        for key in ("tokens_per_second", "ttft"):
            values = [r[mode][key] for r in rounds]
            entry[key] = statistics.median(values)
            entry[f"{key}_range"] = [min(values), max(values)]
        out[mode] = entry
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--formats", nargs="+", default=FORMATS)
    parser.add_argument("--draft-tokens", nargs="+", type=int, default=DRAFT_TOKENS)
    args = parser.parse_args()
    m2 = RESULTS / "m2.json"
    best = json.loads(m2.read_text())["best_threads"] if m2.exists() else None
    threads = ["--threads", str(best)] if best else []
    ids = prompts()
    results: dict = {}
    sampled: dict = {}
    state = common.Checkpoint(
        STATE, {"server": common.digest(SERVER), "threads": threads, "max_tokens": MAX_TOKENS}
    )
    with common.timing_session() as session:
        for form in args.formats:
            rounds: dict = {k: [] for k in args.draft_tokens}
            for number in range(args.rounds):
                for k in args.draft_tokens:
                    print(f"{form}, k {k}: round {number + 1} of {args.rounds}", flush=True)
                    run = functools.partial(run_server, form, k, ids, threads, 0.0)
                    rounds[k].append(state.timed(session, f"{form} k{k} {number}", run))
            results[form] = {k: combine(v) for k, v in rounds.items()}
        for k in (0, 4):
            run = functools.partial(run_server, "FP32", k, ids, threads, 0.8)
            sampled[k] = combine([state.timed(session, f"sampled k{k}", run)])

    lines = [
        "# Speculative decoding",
        "",
        "Written by `bench/m5a_report.py`; do not edit by hand.",
        "",
        *common.environment(),
        "",
        session.note(),
        "",
        f"{TARGET} with {DRAFT} drafting, both in the format of the column, "
        f"{best or 'default'} threads. Chat prompts, up to {MAX_TOKENS} tokens each, greedy. "
        f"Each figure is the median of {args.rounds} alternating rounds, a fresh server each "
        "time. k = 0 is the same server without a draft model. Speed is output tokens per "
        "second of request time; a ratio below 1 is a slowdown. Acceptance is the share of "
        "drafted tokens the target kept.",
    ]
    for mode, title in (
        ("one at a time", "One request at a time"),
        ("eight at once", "Eight requests at once"),
    ):
        lines += ["", f"## {title}", ""]
        header = ["k"]
        for form in args.formats:
            header += [f"{form} tok/s", f"{form} ratio", f"{form} accepted"]
        lines += ["| " + " | ".join(header) + " |", "|-" * len(header) + "|"]
        for k in args.draft_tokens:
            row = [str(k)]
            for form in args.formats:
                entry = results[form][k][mode]
                base = results[form][args.draft_tokens[0]][mode]["tokens_per_second"]
                rate = entry["kept"] / entry["drafted"] if entry["drafted"] else None
                row += [
                    f"{entry['tokens_per_second']:.1f}",
                    f"{entry['tokens_per_second'] / base:.2f}",
                    "-" if rate is None else f"{rate:.0%}",
                ]
            lines.append("| " + " | ".join(row) + " |")

    lines += ["", "## Greedy output", ""]
    for form in args.formats:
        for mode in ("one at a time", "eight at once"):
            plain = results[form][args.draft_tokens[0]][mode]["text"]
            same = all(results[form][k][mode]["text"] == plain for k in args.draft_tokens)
            lines.append(f"- {form}, {mode}: {'identical' if same else '**differs**'} at every k.")
    lines += [
        "",
        "## Sampled, FP32, temperature 0.8",
        "",
        "| k | one at a time, tok/s | eight at once, tok/s | accepted |",
        "|-|-|-|-|",
    ]
    for k, entry in sampled.items():
        one = entry["one at a time"]
        eight = entry["eight at once"]
        drafted = one["drafted"] + eight["drafted"]
        rate = f"{(one['kept'] + eight['kept']) / drafted:.0%}" if drafted else "-"
        lines.append(
            f"| {k} | {one['tokens_per_second']:.1f} | {eight['tokens_per_second']:.1f} | {rate} |"
        )
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "m5a.md").write_text("\n".join(lines) + "\n")
    (RESULTS / "m5a.json").write_text(
        json.dumps(
            {"preliminary": session.preliminary, "results": results, "sampled": sampled}, indent=1
        )
        + "\n"
    )
    state.finish()
    print("wrote bench/results/m5a.md")


if __name__ == "__main__":
    main()
