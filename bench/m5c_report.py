#!/usr/bin/env python3
"""Milestone 5c: the CUDA backend on a Kaggle T4, and against vLLM there.
Turns what kaggle/run.py measured into bench/results/m5c.md and m5c.json.

Run from the repository root after tools/kaggle_job.py.
"""

import argparse
import json
import pathlib
import statistics

ROOT = pathlib.Path(__file__).resolve().parent.parent
MODELS = ["qwen2.5-0.5b-instruct", "qwen2.5-1.5b-instruct"]
MATMULS = ["naive", "tiled", "tensor"]
RUNS = ["prefill_64", "decode_batch1", "decode_batch8"]
BACKEND = "Transformers modeling backend"


def rate(record: dict) -> float:
    return record["units"] / record["seconds"]


def table(header: list, rows: list) -> list:
    lines = ["| " + " | ".join(header) + " |", "|" + "-|" * len(header)]
    return lines + ["| " + " | ".join(row) + " |" for row in rows]


def matmul_rows(records: dict) -> list:
    shapes = dict.fromkeys(
        name.rsplit("_", 1)[0] for name in records if name.rsplit("_", 1)[1] in MATMULS)
    return [[shape, *(f"{rate(records[f'{shape}_{m}']) / 1e9:.0f}"
                      if f"{shape}_{m}" in records else "-" for m in MATMULS)]
            for shape in shapes]


def other_rows(records: dict) -> list:
    """The kernels that are not the matrix multiply."""
    return [[name, f"{record['seconds'] * 1e6:.1f}", f"{rate(record) / 1e9:.2f}"]
            for name, record in records.items() if name.rsplit("_", 1)[1] not in MATMULS]


def model_rows(results: dict) -> list:
    rows = []
    for model in MODELS:
        for matmul in MATMULS:
            records = results.get(f"model {model} {matmul}")
            if records:
                rows.append([model, matmul,
                             *(f"{rate(records[name]):.1f}" for name in RUNS)])
    return rows


def spread(runs: list, field: str, scale: float, digits: int) -> str:
    """Median of the runs, with the lowest and highest."""
    values = [run[field] * scale for run in runs]
    return (f"{statistics.median(values):.{digits}f} "
            f"({min(values):.{digits}f}–{max(values):.{digits}f})")


def serve_rows(results: dict) -> list:
    rows = []
    for name, runs in results.items():
        if not name.startswith("serve "):
            continue
        _, system, model, per_second = name.split()
        rows.append([
            model, f"{float(per_second):g}", system, spread(runs, "tokens_per_second", 1, 0),
            spread(runs, "ttft_p50", 1000, 0), spread(runs, "ttft_p99", 1000, 0),
            spread(runs, "per_token_p50", 1000, 1), spread(runs, "per_token_p99", 1000, 1)])
    return sorted(rows, key=lambda r: (r[0], float(r[1]), r[2]))


def relabel(report: dict) -> dict:
    """The run of 2026-12-27 called vLLM's Transformers modeling backend a
    fallback. It is not one."""
    for key, value in report["machine"].items():
        if key.startswith("vllm model code") and value == "Transformers fallback":
            report["machine"][key] = BACKEND
    return report


def recount(report: dict, logs: pathlib.Path) -> dict:
    """Takes each planted bug's count from its log beside the report, where that
    is there. The run of 2026-12-27 left the logits comparisons out of its own
    count: they printed their limit differently."""
    for outcome in report["results"].get("planted bugs", []):
        log = logs / f"mutant-{outcome['patch']}.log"
        if log.exists():
            outcome["tensors_over"] = sum(
                line.startswith("Expected: (error) <= (")
                for line in log.read_text().splitlines())
    return report


def render(report: dict) -> str:
    results = report["results"]
    machine = report["machine"]
    lines = ["# Milestone 5c: CUDA", "",
             "Written by `bench/m5c_report.py` from what `kaggle/run.py` measured; "
             "do not edit by hand.", "",
             f"- Code: `{report['commit'][:7]}`",
             "- GPUs (name, driver, memory): " + "; ".join(machine["gpu"].splitlines())
             + ". Everything runs on the first.",
             f"- CUDA the driver supports: {machine['cuda_driver']}; compiler: {machine['nvcc']}",
             f"- vLLM: {machine.get('vllm', 'not installed')}",
             *(f"- {key}: {value}" for key, value in machine.items()
               if key.startswith("vllm model code")),
             ""]
    if any(value == BACKEND for key, value in machine.items() if key.startswith("vllm model code")):
        lines += ["This vLLM serves Qwen2 with the Transformers modeling backend by design, not "
                  "after an error: upstream is retiring its own Qwen2 code (vllm-project/vllm "
                  "issue 67003). Attention and the linear layers are still vLLM's kernels. A T4 "
                  "cannot use FlashAttention 2.", ""]

    failed = {name: text for name, text in report["steps"].items() if text != "ok"}
    if failed:
        lines += ["## Steps that failed", ""]
        lines += [f"- {name}: `{text.strip().splitlines()[-1]}`" for name, text in failed.items()]
        lines.append("")

    lines += ["## Against Transformers in FP16", "",
              "A tensor may be twice as far from FP32 as Transformers' own FP16 run is, or one "
              "FP16 step at its largest value if that is more (see DESIGN.md). Tensors that "
              "pass only by the second rule are listed.", ""]
    for model in MODELS:
        passed = report["steps"].get(f"parity {model}") == "ok"
        lines.append(f"- {model}: {'passed' if passed else 'FAILED or not run'}")
        lines += [f"  - {line.strip()}" for line in results.get(f"parity {model}", [])]

    if "planted bugs" in results:
        lines += ["", "## Planted bugs", "",
                  "Each patch in `tests/mutants/cuda/` breaks the CUDA kernels in one way; the "
                  "comparison with the 0.5B has to fail.", ""]
        lines += table(["Patch", "Comparison", "Tensors over their limit"], [
            [o["patch"], "failed, as it should" if o["caught"] else "**passed: not caught**",
             str(o["tensors_over"])] for o in results["planted bugs"]])

    if "matmul" in results:
        lines += ["", "## Matrix multiply, GFLOP/s", ""]
        lines += table(["Shape", *MATMULS], matmul_rows(results["matmul"]))
        lines += ["", "## Other kernels", "",
                  "One layer's work at the 0.5B's shapes; the attention ones with 512 tokens of "
                  "history.", ""]
        lines += table(["Kernel and rows", "Time per call, us", "Billion values/s"],
                       other_rows(results["matmul"]))
    lines += ["", "## Forward pass, tokens/s", ""]
    lines += table(["Model", "Matmul", "Prefill (64)", "Decode, 1 sequence",
                    "Decode, 8 sequences"], model_rows(results))
    lines += ["", "## Serving: miniserve against vLLM", "",
              "Both in FP16 on one T4, prefix caching off, at most 32 requests at once. "
              "64 requests with Poisson arrivals, prompts of 16 to 255 random tokens, "
              "64 output tokens each. Median of the runs of each cell, with the lowest and "
              "highest.", ""]
    lines += table(["Model", "Requests/s", "Server", "Output tokens/s", "TTFT p50, ms",
                    "TTFT p99, ms", "Per token p50, ms", "Per token p99, ms"], serve_rows(results))
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=pathlib.Path,
                        default=ROOT / "build" / "kaggle" / "report.json")
    parser.add_argument("--out", type=pathlib.Path, default=ROOT / "bench" / "results")
    args = parser.parse_args()
    report = relabel(json.loads(args.report.read_text()))
    report = recount(report, args.report.parent)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "m5c.md").write_text(render(report))
    (args.out / "m5c.json").write_text(json.dumps(report, indent=1) + "\n")
    print(f"wrote {args.out / 'm5c.md'}")


if __name__ == "__main__":
    main()
