#!/usr/bin/env python3
"""Milestone 2 measurements: every optimization step's commit is built and timed
with the same harness, in alternating rounds so that drift in the machine's
speed affects all steps alike. Then the final build's tuning knobs are swept.
Writes bench/results/m2.md and m2.json.

Run from the repository root after tools/download_model.py qwen2.5-0.5b-instruct.
"""

import argparse
import json
import os
import pathlib
import shutil
import subprocess
import tempfile

import common

ROOT = pathlib.Path(__file__).resolve().parent.parent
RESULTS = ROOT / "bench" / "results"
MODEL = pathlib.Path(os.environ.get(
    "MINISERVE_MODEL_DIR", pathlib.Path.home() / "models" / "miniserve")) / "qwen2.5-0.5b-instruct"

# (column, commit, environment) for each single-threaded step, oldest first. The
# last commit is also the one that is run with several threads and swept.
STEPS: list = [
    ("scalar", "3b11240", {}),
    ("AVX2 dot", "8d300d3", {"MINISERVE_KERNELS": "avx2"}),
    ("packed GEMM", "8b21fd0", {}),
    ("cache blocking", "7441510", {}),
]
FINAL = "7441510"

THREADS = range(1, (os.cpu_count() or 1) + 1)
BLOCK_TOKENS = [4, 8, 16, 32, 64, 128]
DEPTH_BLOCKS = [32, 64, 128, 256, 512, 1 << 30]


# The older commits' harness fed its rope and attention cases with values that
# had decayed to denormals. This is the same correction bench/bench.cpp has.
HARNESS_FIX = [
    ("""    const auto cos = random_floats(kHead / 2, 6, 1.0F);
    const auto sin = random_floats(kHead / 2, 7, 1.0F);
""", """    const auto angles = random_floats(kHead / 2, 6, 3.14159265F);
    AlignedVector<float> cos(kHead / 2);
    AlignedVector<float> sin(kHead / 2);
    for (std::size_t i = 0; i < kHead / 2; ++i) {
        cos[i] = std::cos(angles[i]);
        sin[i] = std::sin(angles[i]);
    }
    const auto query = random_floats(kHead, 9, 1.0F);
"""),
    ("kContext, kHead, head.data(), 0.125F", "kContext, kHead, query.data(), 0.125F"),
]


def fix_harness(source: pathlib.Path) -> None:
    text = source.read_text()
    if "std::cos(angles[i])" in text:
        return
    for old, new in HARNESS_FIX:
        if text.count(old) != 1:
            raise RuntimeError(f"cannot correct the harness in {source}")
        text = text.replace(old, new)
    source.write_text("#include <cmath>\n" + text)


def build(commit: str, directory: pathlib.Path) -> pathlib.Path:
    subprocess.run(["git", "worktree", "add", "-q", "--detach", str(directory), commit],
                   cwd=ROOT, check=True)
    fix_harness(directory / "bench" / "bench.cpp")
    for command in (["cmake", "--preset", "release", "-DMINISERVE_BUILD_TESTS=OFF"],
                    ["cmake", "--build", "--preset", "release", "--target", "miniserve-bench"]):
        subprocess.run(command, cwd=directory, check=True, capture_output=True)
    return directory / "build" / "release" / "bench" / "miniserve-bench"


def measure(binary: pathlib.Path, mode: str, arguments: list, environment: dict) -> dict:
    command = [str(binary), mode, *arguments]
    if mode == "model":
        command += ["--model", str(MODEL)]
    result = subprocess.run(command, capture_output=True, text=True, check=True,
                            env={**os.environ, **environment})
    return {record["name"]: record for record in map(json.loads, result.stdout.splitlines())}


def combine(rounds: list) -> dict:
    """The median over rounds of each benchmark's median, and the overall range."""
    out = {}
    for name in rounds[0]:
        samples = sorted(r[name]["seconds"] for r in rounds)
        out[name] = {
            "seconds": samples[len(samples) // 2],
            "min": min(r[name]["min"] for r in rounds),
            "max": max(r[name]["max"] for r in rounds),
            "units": rounds[0][name]["units"],
            "unit": rounds[0][name]["unit"],
        }
    return out


def alternate(rounds: int, variants: list, session: common.Session, what: str) -> list:
    """Runs each (binary, mode, arguments, environment) once per round, so drift
    hits all of them alike, and combines the rounds per variant."""
    collected: list = [[] for _ in variants]
    for number in range(rounds):
        print(f"{what}: round {number + 1} of {rounds}", flush=True)
        for index, variant in enumerate(variants):
            collected[index].append(measure(*variant))
        session.check()
    return [combine(c) for c in collected]


def rate(record: dict) -> float:
    return record["units"] / record["seconds"]


def cell(record: dict | None) -> str:
    if record is None:
        return "-"
    spread = (record["max"] - record["min"]) / record["seconds"]
    if record["unit"] == "flop" and record["units"] > 10_000:
        value = f"{rate(record) / 1e9:.1f} GFLOP/s"
    elif record["unit"] == "token":
        value = f"{rate(record):.1f} tok/s"
    elif record["seconds"] < 1e-6:
        value = f"{record['seconds'] * 1e9:.0f} ns"
    else:
        value = f"{record['seconds'] * 1e6:.2f} us"
    return f"{value} ±{spread / 2:.0%}"


def table(columns: list, results: list, first: str = "Benchmark") -> list:
    names: list = []
    for result in results:
        names += [n for n in result if n not in names]
    lines = [f"| {first} | " + " | ".join(columns) + " |", "|-" * (len(columns) + 1) + "|"]
    for name in names:
        lines.append(f"| {name} | " + " | ".join(cell(r.get(name)) for r in results) + " |")
    return lines


def score(result: dict) -> float:
    """Geometric mean of the rates, to choose one thread count for all shapes."""
    product = 1.0
    for record in result.values():
        product *= rate(record)
    return product ** (1.0 / len(result))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=3)
    args = parser.parse_args()
    work = pathlib.Path(tempfile.mkdtemp(prefix="miniserve-m2-"))
    commits = [commit for _, commit, _ in STEPS] + [FINAL]
    try:
        binaries = {commit: build(commit, work / commit) for commit in dict.fromkeys(commits)}
        final = binaries[FINAL]
        with common.timing_session() as session:
            # Thread count and schedule first: the best count is used below.
            sweep = [(n, s) for s in (0, 1) for n in THREADS]
            threaded = alternate(args.rounds, [
                (final, "model", ["--threads", str(n), "--static", str(s)], {})
                for n, s in sweep], session, "threads")
            dynamic = threaded[:len(THREADS)]
            static = threaded[len(THREADS):]
            best = max(THREADS, key=lambda n: score(dynamic[n - 1]))
            columns = [label for label, _, _ in STEPS] + [f"{best} threads"]
            steps = {}
            for mode in ("kernels", "model"):
                variants: list = [(binaries[commit], mode, [], environment)
                            for _, commit, environment in STEPS]
                variants.append((final, mode, ["--threads", str(best)], {}))
                steps[mode] = alternate(args.rounds, variants, session, mode)
            depth = alternate(args.rounds, [
                (final, "kernels",
                 ["--filter", "linear", "--kc", str(kc), "--pack-a", str(pack)], {})
                for pack in (0, 1) for kc in DEPTH_BLOCKS], session, "depth blocks")
            blocks = alternate(args.rounds, [
                (final, "model", ["--threads", str(best), "--block-tokens", str(n)], {})
                for n in BLOCK_TOKENS], session, "KV block sizes")

        depth_names = ["all" if kc == 1 << 30 else str(kc) for kc in DEPTH_BLOCKS]
        lines = [
            "# Milestone 2 measurements", "",
            "Written by `bench/m2_report.py`; do not edit by hand.", "",
            *common.environment(), "", session.note(), "",
            f"Median of {args.rounds} alternating rounds of 5 samples each; ± is half the "
            "full range relative to the median. The model is Qwen2.5-0.5B-Instruct.",
            "Steps and their commits: "
            + ", ".join(f"{label} `{commit}`" for label, commit, _ in STEPS)
            + f", {best} threads `{FINAL}`.",
            "", "## Each step: kernels", "",
            "One thread except in the last column.", "",
            *table(columns, steps["kernels"]),
            "", "## Each step: whole forward pass", "",
            "`prefill_64` processes a 64-token prompt; `decode_batch1` one token for one "
            "sequence; `decode_batch8` one token for each of 8 sequences.", "",
            *table(columns, steps["model"]),
            "", "## Threads", "",
            f"Workers claim chunks as they finish (dynamic). {best} threads had the best "
            "geometric mean and is used above.", "",
            *table([str(n) for n in THREADS], dynamic, "Dynamic, threads"),
            "", "The same with one fixed share of the work per thread:", "",
            *table([str(n) for n in THREADS], static, "Static, threads"),
            "", "## GEMM depth block, one thread", "",
            "Columns are the number of inputs multiplied before moving on (`all`: no blocking).",
            "", *table(depth_names, depth[:len(DEPTH_BLOCKS)], "Activations in place"),
            "", "With activations first copied into the micro-kernel's order:", "",
            *table(depth_names, depth[len(DEPTH_BLOCKS):], "Activations packed"),
            "", f"## KV block size, {best} threads", "",
            *table([str(n) for n in BLOCK_TOKENS], blocks, "Tokens per block"),
        ]
        RESULTS.mkdir(parents=True, exist_ok=True)
        (RESULTS / "m2.md").write_text("\n".join(lines) + "\n")
        (RESULTS / "m2.json").write_text(json.dumps({
            "steps": STEPS, "final": FINAL, "preliminary": session.preliminary,
            "best_threads": best, "step_results": steps, "dynamic": dynamic, "static": static,
            "depth": depth, "kv_blocks": blocks}, indent=1) + "\n")
        print("wrote bench/results/m2.md")
    finally:
        for commit in dict.fromkeys(commits):
            subprocess.run(["git", "worktree", "remove", "--force", str(work / commit)],
                           cwd=ROOT, check=False, capture_output=True)
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
