#!/usr/bin/env python3
"""Milestone 3 measurements: FP32 against int8 and int4 for both models, by
size, memory, speed and quality. Writes bench/results/m3.md and m3.json.

Run from the repository root after `cmake --preset release && cmake --build
--preset release`, tools/download_model.py (both models) and
tools/download_eval_text.py. Finished steps are kept in
build/release/m3-state.json, so a run that is stopped carries on from there as
long as the programs and arguments are the same.
"""

import argparse
import functools
import json
import os
import pathlib
import subprocess
import time

import common

ROOT = pathlib.Path(__file__).resolve().parent.parent
RESULTS = ROOT / "bench" / "results"
BUILD = ROOT / "build" / "release"
MODEL_ROOT = pathlib.Path(os.environ.get(
    "MINISERVE_MODEL_DIR", pathlib.Path.home() / "models" / "miniserve"))
TEXT = MODEL_ROOT / "eval" / "wikitext2-test.txt"
MODELS = ["qwen2.5-0.5b-instruct", "qwen2.5-1.5b-instruct"]
# (label, format, how scales are chosen)
QUANTIZATIONS = [("int8", "int8", "search"), ("int4", "int4", "search"),
                 ("int8, max-abs scales", "int8", "max-abs"),
                 ("int4, max-abs scales", "int4", "max-abs")]
RUN_PROMPT = "Explain in two sentences why the sky is blue."


def run(command: list) -> str:
    print("+", " ".join(command), flush=True)
    result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise SystemExit(f"{command[0]} failed:\n{result.stderr[-4000:]}")
    return result.stdout


def directory_of(model: str, kind: str, scale: str) -> pathlib.Path:
    return MODEL_ROOT / "quantized" / f"{model}-{kind}-{scale}"


def quantize(model: str) -> dict:
    """Writes every quantized copy; returns the seconds each took."""
    seconds = {}
    for label, kind, scale in QUANTIZATIONS:
        start = time.monotonic()
        run([str(BUILD / "apps" / "miniserve-quantize"), "--model", str(MODEL_ROOT / model),
             "--out", str(directory_of(model, kind, scale)), "--format", kind, "--scale", scale])
        seconds[label] = time.monotonic() - start
    return seconds


def peak_memory(directory: pathlib.Path) -> float:
    """Peak resident GiB of one short generation, loading included."""
    command = [str(BUILD / "apps" / "miniserve-cli"), "--model", str(directory),
               "--prompt", RUN_PROMPT, "--max-tokens", "16"]
    print("+", " ".join(command), flush=True)
    with subprocess.Popen(command, cwd=ROOT, stdout=subprocess.DEVNULL,
                          stderr=subprocess.DEVNULL) as process:
        _, status, usage = os.wait4(process.pid, 0)
    if status != 0:
        raise SystemExit(f"miniserve-cli failed on {directory}")
    return usage.ru_maxrss / 2**20


def bench(mode: str, arguments: list) -> dict:
    output = run([str(BUILD / "bench" / "miniserve-bench"), mode, *arguments])
    return {record["name"]: record for record in map(json.loads, output.splitlines())}


def evaluate(model: str, directory: pathlib.Path, args: argparse.Namespace,
             dequantize: bool) -> dict:
    output = run([str(BUILD / "apps" / "miniserve-eval"),
                  "--reference", str(MODEL_ROOT / model), "--model", str(directory),
                  "--text", str(TEXT), "--max-tokens", str(args.tokens),
                  "--dequantize", "1" if dequantize else "0"])
    print(output, flush=True)
    return json.loads(output)


def peak_memories(variants: dict) -> dict:
    return {label: peak_memory(path) for label, path in variants.items()}


def median(rounds: list, name: str) -> tuple:
    """(median rate, half the range relative to the median seconds)."""
    seconds = sorted(r[name]["seconds"] for r in rounds)
    middle = seconds[len(seconds) // 2]
    spread = (max(r[name]["max"] for r in rounds) - min(r[name]["min"] for r in rounds)) / middle
    return rounds[0][name]["units"] / middle, spread / 2


def best_threads() -> int:
    """The thread count the Milestone 2 sweep chose, if it has run."""
    path = RESULTS / "m2.json"
    if path.exists():
        return int(json.loads(path.read_text())["best_threads"])
    return os.cpu_count() or 1


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--tokens", type=int, default=4096, help="text tokens scored")
    parser.add_argument("--models", nargs="+", default=MODELS)
    args = parser.parse_args()
    threads = best_threads()
    results: dict = {}
    binaries = [BUILD / "apps" / name
                for name in ("miniserve-quantize", "miniserve-cli", "miniserve-eval")]
    state = common.Checkpoint(BUILD / "m3-state.json", {
        "programs": common.digest(*binaries, BUILD / "bench" / "miniserve-bench"),
        "rounds": args.rounds, "tokens": args.tokens, "models": args.models,
        "threads": threads})

    for model in args.models:
        entry: dict = {"quantize_seconds": state.step(f"quantize {model}",
                                                      functools.partial(quantize, model))}
        variants = {"FP32": MODEL_ROOT / model,
                    "int8": directory_of(model, "int8", "search"),
                    "int4": directory_of(model, "int4", "search")}
        entry["weight_bytes"] = {label: (path / "model.safetensors").stat().st_size
                                 for label, path in variants.items()}
        entry["peak_gib"] = state.step(f"memory {model}",
                                       functools.partial(peak_memories, variants))
        results[model] = entry

    def time_everything() -> dict:
        """Speeds, with the variants taking turns within each round."""
        timed: dict = {"speed": {}, "kernels": {}}
        with common.timing_session() as session:
            for model in args.models:
                rounds: dict = {"FP32": [], "int8": [], "int4": []}
                paths = {"FP32": MODEL_ROOT / model,
                         "int8": directory_of(model, "int8", "search"),
                         "int4": directory_of(model, "int4", "search")}
                for _ in range(args.rounds):
                    for label, path in paths.items():
                        rounds[label].append(
                            bench("model", ["--model", str(path), "--threads", str(threads)]))
                    session.check()
                timed["speed"][model] = rounds
            for name in ("scalar", "avx2", "vnni"):
                timed["kernels"][name] = [
                    bench("kernels", ["--kernels", name, "--filter", "linear_"])
                    for _ in range(args.rounds if name != "scalar" else 1)]
                session.check()
        return timed | {"preliminary": session.preliminary, "note": session.note()}

    timed = state.step("timings", time_everything)
    kernels = timed["kernels"]
    for model in args.models:
        results[model]["speed"] = timed["speed"][model]

    # Quality does not depend on timing, so it runs outside the lock.
    for model in args.models:
        quality = {}
        for label, kind, scale in QUANTIZATIONS:
            quality[label] = state.step(
                f"quality {model} {label}", functools.partial(
                    evaluate, model, directory_of(model, kind, scale), args, False))
        for kind in ("int8", "int4"):
            label = f"{kind} weights, FP32 arithmetic"
            quality[label] = state.step(
                f"quality {model} {label}", functools.partial(
                    evaluate, model, directory_of(model, kind, "search"), args, True))
        results[model]["quality"] = quality

    lines = ["# Milestone 3 measurements", "",
             "Written by `bench/m3_report.py`; do not edit by hand.", "",
             *common.environment(), "", timed["note"], "",
             f"Timings use {threads} threads and are the median of {args.rounds} alternating "
             "rounds. FP32 is the BF16 checkpoint widened. In int4 mode the tied embedding and "
             "output matrix stays int8.", "",
             "## Size and memory", "",
             "| Model | Format | Weight file, MB | Peak resident, GiB |", "|-|-|-|-|"]
    for model in args.models:
        for label in ("FP32", "int8", "int4"):
            size = results[model]["weight_bytes"][label] / 1e6
            lines.append(f"| {model} | {label}{' (BF16 file)' if label == 'FP32' else ''} | "
                         f"{size:.0f} | {results[model]['peak_gib'][label]:.2f} |")
    lines += ["", "Peak memory includes the file pages mapped while loading.", "",
              "## Speed, tokens/s", "",
              "| Model | Format | Prefill (64) | Decode, 1 sequence | Decode, 8 sequences |",
              "|-|-|-|-|-|"]
    for model in args.models:
        for label, rounds in results[model]["speed"].items():
            cells = []
            for name in ("prefill_64", "decode_batch1", "decode_batch8"):
                speed, spread = median(rounds, name)
                cells.append(f"{speed:.1f} ±{spread:.0%}")
            lines.append(f"| {model} | {label} | " + " | ".join(cells) + " |")

    lines += ["", "## Quality against FP32", "",
              f"{args.tokens} tokens of the WikiText-2 test split in windows of 512; 16 greedy "
              "continuations of 64 tokens from 64-token prompts. KL is KL(FP32 || quantized) "
              "in nats per token.", ""]
    for model in args.models:
        quality = results[model]["quality"]
        reference = next(iter(quality.values()))["reference_perplexity"]
        lines += [f"### {model} (FP32 perplexity {reference:.3f})", "",
                  "| Variant | Perplexity | KL | Top-1 agreement | Identical continuations | "
                  "Tokens before divergence |", "|-|-|-|-|-|-|"]
        for label, q in quality.items():
            lines.append(
                f"| {label} | {q['perplexity']:.3f} | {q['mean_kl']:.4f} | "
                f"{q['top1_agreement']:.1%} | "
                f"{q['identical_continuations']} of {q['continuations']} | "
                f"{q['mean_tokens_before_divergence']:.1f} |")
        lines.append("")

    lines += ["## Where int4 is poor", ""]
    for model in args.models:
        quality = results[model]["quality"]
        q = quality["int4"]
        weights_only = quality["int4 weights, FP32 arithmetic"]
        max_abs = quality["int4, max-abs scales"]
        lines.append(
            f"- {model}: the next token differs from FP32's at "
            f"{1 - q['top1_agreement']:.1%} of positions, perplexity rises from "
            f"{q['reference_perplexity']:.2f} to {q['perplexity']:.2f}, and "
            f"{q['identical_continuations']} of {q['continuations']} greedy continuations stay "
            f"identical. Top-1 agreement is {q['top1_agreement']:.1%} with integer arithmetic, "
            f"{weights_only['top1_agreement']:.1%} with the same weights in FP32 arithmetic, and "
            f"{max_abs['top1_agreement']:.1%} with max-abs instead of searched scales.")
    lines.append("")

    lines += ["## Matrix multiply, GFLOP/s, one thread", "",
              "The shapes of the 0.5B model; `int8` and `int4` multiply quantized weights, "
              "activation quantization included.", "",
              "| Shape | scalar | avx2 | vnni |", "|-|-|-|-|"]
    for name in kernels["avx2"][0]:
        cells = [f"{median(kernels[k], name)[0] / 1e9:.1f}" for k in ("scalar", "avx2", "vnni")]
        lines.append(f"| {name.removeprefix('linear_')} | " + " | ".join(cells) + " |")

    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "m3.md").write_text("\n".join(lines) + "\n")
    (RESULTS / "m3.json").write_text(json.dumps(
        {"threads": threads, "preliminary": timed["preliminary"], "models": results,
         "kernels": kernels}, indent=1) + "\n")
    print("wrote bench/results/m3.md")


if __name__ == "__main__":
    main()
