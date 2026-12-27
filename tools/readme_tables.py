#!/usr/bin/env python3
"""Writes the results section of README.md from bench/results/*.json, so that the
README never quotes a number that no report measured.

    tools/readme_tables.py           rewrite the section
    tools/readme_tables.py --check   fail if README.md is out of date
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "bench" / "results"
README = ROOT / "README.md"
BEGIN = "<!-- results: written by tools/readme_tables.py -->"
END = "<!-- end of results -->"
MODELS = {"qwen2.5-0.5b-instruct": "0.5B", "qwen2.5-1.5b-instruct": "1.5B"}
RUNS = [
    ("prefill_64", "Reading a 64-token prompt"),
    ("decode_batch1", "Generating, 1 request"),
    ("decode_batch8", "Generating, 8 requests"),
]
# Reports with no tables here yet: their result file, and what they measure.
OTHERS = [
    ("m4", "Serving under load: stalls, fairness, prefix caching, concurrency"),
    ("m5a", "Speculative decoding"),
    ("m5b", "Comparison with llama.cpp"),
    ("m5c", "The CUDA backend, and comparison with vLLM"),
]


def load(name: str) -> dict | None:
    path = RESULTS / f"{name}.json"
    return json.loads(path.read_text()) if path.exists() else None


def rate(record: dict) -> float:
    return record["units"] / record["seconds"]


def table(header: list[str], rows: list[list[str]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + "-|" * len(header)]
    return lines + ["| " + " | ".join(row) + " |" for row in rows]


def preliminary(report: dict) -> str:
    if not report["preliminary"]:
        return ""
    return " **Preliminary:** the machine was busy with other work during these timings."


def steps(m2: dict) -> list[str]:
    columns = [label for label, _, _ in m2["steps"]] + [f"{m2['best_threads']} threads"]
    records = m2["step_results"]["model"]
    rows = [[title, *(f"{rate(column[name]):.1f}" for column in records)] for name, title in RUNS]
    return [
        "### From the scalar reference to SIMD and threads",
        "",
        "Qwen2.5-0.5B-Instruct in FP32, tokens/s. Each column adds one optimization; all but "
        "the last use one thread. Spreads and per-kernel figures: "
        "[m2.md](bench/results/m2.md)." + preliminary(m2),
        "",
        *table(["", *columns], rows),
    ]


def speed(rounds: list[dict], name: str) -> str:
    """The median round's rate."""
    seconds = sorted(r[name]["seconds"] for r in rounds)
    return f"{rounds[0][name]['units'] / seconds[len(seconds) // 2]:.1f}"


def quantization(m3: dict) -> list[str]:
    rows = []
    for model, short in MODELS.items():
        entry = m3["models"][model]
        for form in ("FP32", "int8", "int4"):
            quality = entry["quality"].get(form)
            rows.append(
                [
                    short,
                    form,
                    f"{entry['weight_bytes'][form] / 1e6:.0f}",
                    f"{entry['peak_gib'][form]:.2f}",
                    *(speed(entry["speed"][form], name) for name, _ in RUNS),
                    f"{quality['perplexity']:.2f}"
                    if quality
                    else f"{entry['quality']['int8']['reference_perplexity']:.2f}",
                    f"{quality['top1_agreement']:.1%}" if quality else "-",
                ]
            )
    return [
        "### Quantization",
        "",
        "Speeds in tokens/s. Perplexity is on WikiText-2 test text, used raw, so compare rows "
        "rather than the absolute values; the last column is how often the most likely next "
        "token is the same as FP32's. Peak memory includes the model file's pages mapped while "
        "loading. Details: [m3.md](bench/results/m3.md)."
        + preliminary(m3),
        "",
        *table(
            [
                "Model",
                "Format",
                "Weights, MB",
                "Peak memory, GiB",
                *(title for _, title in RUNS),
                "Perplexity",
                "Same next token",
            ],
            rows,
        ),
    ]


def section() -> str:
    lines = [
        BEGIN,
        "",
        "Measured on a laptop (Intel Core 7 150U, 15 GiB, Linux under WSL2) by the scripts in "
        "`bench/`.",
    ]
    for report, render in (("m2", steps), ("m3", quantization)):
        data = load(report)
        if data:
            lines += ["", *render(data)]
    measured = [(name, title) for name, title in OTHERS if load(name)]
    missing = [title for name, title in OTHERS if not load(name)]
    if measured:
        lines += ["", "### Other reports", ""]
        lines += [f"- [{title}](bench/results/{name}.md)" for name, title in measured]
    if missing:
        lines += ["", "### Not yet measured", ""]
        lines += [f"- {title}" for title in missing]
    return "\n".join([*lines, "", END])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    text = README.read_text()
    before, found, rest = text.partition(BEGIN)
    _, ended, after = rest.partition(END)
    if not found or not ended:
        raise SystemExit("README.md has no results markers")
    updated = before + section() + after
    if args.check:
        if updated != text:
            raise SystemExit("README.md is out of date: run tools/readme_tables.py")
    else:
        README.write_text(updated)


if __name__ == "__main__":
    main()
