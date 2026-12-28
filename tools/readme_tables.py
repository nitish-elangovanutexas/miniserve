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
    return " **Preliminary:** the machine was busy or on battery during these timings."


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


def median(values: list[float]) -> float:
    ordered = sorted(values)
    middle = len(ordered) // 2
    return ordered[middle] if len(ordered) % 2 else (ordered[middle - 1] + ordered[middle]) / 2


def figures(results: dict, rows: list[tuple[str, str, float, str]]) -> list[str]:
    """A table with one column per variant and one row per figure."""
    return table(
        ["", *results],
        [
            [title, *(format(results[name][key] * scale, form) for name in results)]
            for key, title, scale, form in rows
        ],
    )


def serving(m4: dict) -> list[str]:
    levels = m4["concurrency"]
    return [
        "### Serving under load",
        "",
        "`miniserve-server` with the 0.5B in FP32. Details: [m4.md](bench/results/m4.md)."
        + preliminary(m4),
        "",
        "Three long prompts arrive while four requests are generating; gaps are between "
        "pieces of text on the four:",
        "",
        *figures(
            m4["stall"],
            [
                ("gap_p50", "Gap p50, ms", 1000, ".0f"),
                ("gap_p99", "Gap p99, ms", 1000, ".0f"),
                ("gap_max", "Longest gap, ms", 1000, ".0f"),
                ("long_ttft", "Long prompt's first token, s", 1, ".2f"),
            ],
        ),
        "",
        "One client sends 16 long prompts at once, then another sends 8 short ones:",
        "",
        *figures(
            m4["fairness"],
            [
                ("short_ttft_p50", "Light client's first token p50, s", 1, ".2f"),
                ("flood_ttft_p50", "Heavy client's first token p50, s", 1, ".2f"),
                ("all_done", "All finished, s", 1, ".1f"),
            ],
        ),
        "",
        "Requests sharing their first 384 tokens:",
        "",
        *figures(
            m4["prefix"],
            [
                ("first_ttft", "First request's first token, s", 1, ".2f"),
                ("later_ttft", "Later requests' first token, s", 1, ".2f"),
            ],
        ),
        "",
        "Requests at once (64-token prompts, 64 output tokens):",
        "",
        *table(
            ["Requests", *levels],
            [
                ["Output tokens/s", *(f"{v['tokens_per_second']:.1f}" for v in levels.values())],
                ["First token p50, s", *(f"{v['ttft_p50']:.2f}" for v in levels.values())],
            ],
        ),
    ]


def speculative(m5a: dict) -> list[str]:
    rows = []
    for form, by_k in m5a["results"].items():
        for k in ("0", "1", "2", "4", "8"):
            if k not in by_k:
                continue
            cells = [form, k]
            for mode in ("one at a time", "eight at once"):
                speed_now = by_k[k][mode]["tokens_per_second"]
                plain = by_k["0"][mode]["tokens_per_second"]
                cells += [f"{speed_now:.1f}", f"{speed_now / plain:.2f}"]
            drafted = sum(entry["drafted"] for entry in by_k[k].values())
            kept = sum(entry["kept"] for entry in by_k[k].values())
            rows.append([*cells, f"{kept / drafted:.0%}" if drafted else "-"])
    return [
        "### Speculative decoding",
        "",
        "The 0.5B drafting k tokens at a time for the 1.5B; k = 0 is without a draft. A ratio "
        "below 1 is a slowdown. Every k and the sampled runs: [m5a.md](bench/results/m5a.md)."
        + preliminary(m5a),
        "",
        *table(
            ["Format", "k", "1 request, tok/s", "ratio", "8 requests, tok/s", "ratio", "Accepted"],
            rows,
        ),
    ]


def against_llama(m5b: dict) -> list[str]:
    systems = ("miniserve", "llama.cpp")
    kernel = []
    for model, short in MODELS.items():
        for form in ("FP32", "int8", "int4"):
            cells = [short, form]
            for name in ("prefill_64", "decode_batch1"):
                for system in systems:
                    runs = m5b["kernel"][f"{model} | {form} | {system}"]
                    cells.append(f"{median([r[name] for r in runs]):.1f}")
            kernel.append(cells)
    cases: dict = {}
    for key, runs in m5b["served"].items():
        model, form, per_second, system = key.split(" | ")
        cases.setdefault((MODELS[model], float(per_second), form), {})[system] = runs
    served = []
    order = {"FP32": 0, "int8": 1, "int4": 2}
    for (short, per_second, form), by_system in sorted(
        cases.items(), key=lambda case: (case[0][0], case[0][1], order[case[0][2]])
    ):
        cells = [short, f"{per_second:g}", form]
        fields = (("tokens_per_second", ".1f"), ("ttft_p50", ".2f"), ("peak_gib", ".2f"))
        for field, shown in fields:
            cells += [format(median([r[field] for r in by_system[s]]), shown) for s in systems]
        served.append(cells)
    return [
        "### Against llama.cpp",
        "",
        "Same machine, model, precision and thread count; medians. Ranges, tail latencies and "
        "the exact commands: [m5b.md](bench/results/m5b.md)." + preliminary(m5b),
        "",
        "One sequence, tokens/s:",
        "",
        *table(
            ["Model", "Format", "Prefill, miniserve", "Prefill, llama.cpp", "Decode, miniserve",
             "Decode, llama.cpp"],
            kernel,
        ),
        "",
        "Serving, requests arriving at random:",
        "",
        *table(
            ["Model", "Requests/s", "Format", "Output tok/s, miniserve", "llama.cpp",
             "First token p50 s, miniserve", "llama.cpp", "Peak GiB, miniserve", "llama.cpp"],
            served,
        ),
    ]


def vllm_code(m5c: dict) -> str:
    """Which model code vLLM served Qwen2 with, as the run recorded it."""
    used = {v for k, v in m5c["machine"].items() if k.startswith("vllm model code")}
    if used == {"Transformers modeling backend"}:
        return "vLLM here runs Qwen2 through its Transformers modeling backend, on its own kernels"
    return f"Model code vLLM used for Qwen2: {', '.join(sorted(used)) or 'not recorded'}"


def cuda(m5c: dict) -> list[str]:
    results = m5c["results"]
    forward = []
    for model, short in MODELS.items():
        for matmul in ("naive", "tiled", "tensor"):
            records = results.get(f"model {model} {matmul}")
            if records:
                forward.append([short, matmul, *(f"{rate(records[n]):.1f}" for n, _ in RUNS)])
    served = []
    for name, runs in results.items():
        if name.startswith("serve "):
            _, system, model, per_second = name.split()
            served.append(
                [
                    MODELS[model],
                    f"{float(per_second):g}",
                    {"vllm": "vLLM"}.get(system, system),
                    f"{median([r['tokens_per_second'] for r in runs]):.0f}",
                    f"{median([r['ttft_p50'] for r in runs]) * 1000:.0f}",
                    f"{median([r['per_token_p50'] for r in runs]) * 1000:.1f}",
                ]
            )
    served.sort(key=lambda row: (row[0], float(row[1]), row[2]))
    parity = [
        f"- {short}: {'passed' if m5c['steps'].get(f'parity {model}') == 'ok' else '**failed**'}"
        + "".join(
            f"\n  - {line.strip()}"
            for line in results.get(f"parity {model}", [])
            if not line.startswith("on the floor:")  # listed in m5c.md
        )
        for model, short in MODELS.items()
    ]
    failed = [
        f"- {name}" for name, text in m5c["steps"].items()
        if text != "ok" and not name.startswith("parity ")
    ]
    return [
        "### CUDA on a Tesla T4",
        "",
        "Weights and KV cache in FP16. Kernel timings and latency tails: "
        "[m5c.md](bench/results/m5c.md).",
        "",
        "Forward pass, tokens/s, by matrix-multiply kernel:",
        "",
        *table(["Model", "Matmul", *(title for _, title in RUNS)], forward),
        "",
        "Serving (prefix caching off, at most 32 requests at once). " + vllm_code(m5c) + ":",
        "",
        *table(
            ["Model", "Requests/s", "Server", "Output tok/s", "First token p50, ms",
             "Per token p50, ms"],
            served,
        ),
        "",
        "Compared with Transformers in FP16:",
        "",
        *parity,
        *(["", "Steps that failed:", "", *failed] if failed else []),
    ]


# Each report's result file, what renders it, and what it measures.
REPORTS = [
    ("m2", steps, "Optimization steps"),
    ("m3", quantization, "Quantization"),
    ("m4", serving, "Serving under load: stalls, fairness, prefix caching, concurrency"),
    ("m5a", speculative, "Speculative decoding"),
    ("m5b", against_llama, "Comparison with llama.cpp"),
    ("m5c", cuda, "The CUDA backend, and comparison with vLLM"),
]


def section() -> str:
    lines = [
        BEGIN,
        "",
        "Measured on a laptop (Intel Core 7 150U, 15 GiB, Linux under WSL2) by the scripts in "
        "`bench/`.",
    ]
    missing = []
    for name, render, title in REPORTS:
        data = load(name)
        if data:
            lines += ["", *render(data)]
        else:
            missing.append(title)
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
