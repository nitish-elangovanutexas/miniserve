#!/usr/bin/env python3
"""Compare miniserve with llama.cpp: same machine, models, precision and threads.

Run after `cmake --preset release && cmake --build --preset release` and
bench/m3_report.py. llama.cpp is built outside the repository, from the commit
named below; --llama names its checkout. Writes bench/results/m5b.md and the raw
figures of every run to m5b.json. Refuses to start on a loaded machine.
"""

from __future__ import annotations

import argparse
import collections
import functools
import json
import os
import random
import statistics
import subprocess
import sys
from pathlib import Path

import common
import load

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "bench" / "results"
SERVER = ROOT / "build" / "release" / "apps" / "miniserve-server"
BENCH = ROOT / "build" / "release" / "bench" / "miniserve-bench"
MODELS = Path(os.environ.get("MINISERVE_MODEL_DIR", Path.home() / "models" / "miniserve"))
# Finished measurements, so that a run that is stopped carries on.
STATE = ROOT / "build" / "release" / "m5b-state.json"
LLAMA_COMMIT = "7b923e6"  # llama.cpp v1.2.0
SMALL = "qwen2.5-0.5b-instruct"
LARGE = "qwen2.5-1.5b-instruct"

# Format name -> what llama.cpp calls it. miniserve's int4 keeps the tied
# embedding in int8, so llama.cpp is told to do the same.
FORMATS = {"FP32": "f32", "int8": "q8_0", "int4": "q4_0"}
RATES = {SMALL: [0.25, 1.0, 4.0], LARGE: [1.0]}  # requests per second
REQUESTS = 24
NEW_TOKENS = 64
SLOTS = 16
CONTEXT = 16384  # tokens of KV cache, on both sides


def miniserve_model(model: str, form: str) -> Path:
    if form == "FP32":
        return MODELS / model
    return MODELS / "quantized" / f"{model}-{form}-search"


def gguf_path(model: str, form: str) -> Path:
    return MODELS / "gguf" / f"{model}-{FORMATS[form]}.gguf"


def convert(llama: Path, model: str) -> list[str]:
    """Makes the GGUF files that are missing; returns the commands used."""
    full = gguf_path(model, "FP32")
    full.parent.mkdir(parents=True, exist_ok=True)
    converter = llama / "convert_hf_to_gguf.py"
    quantize = llama / "build" / "bin" / "llama-quantize"
    commands = {
        "FP32": [
            sys.executable,
            str(converter),
            str(MODELS / model),
            "--outtype",
            "f32",
            "--outfile",
            str(full),
        ],
        "int8": [str(quantize), str(full), str(gguf_path(model, "int8")), "Q8_0"],
        "int4": [
            str(quantize),
            "--token-embedding-type",
            "q8_0",
            str(full),
            str(gguf_path(model, "int4")),
            "Q4_0",
        ],
    }
    shown = []
    for form, command in commands.items():
        if not gguf_path(model, form).exists():
            subprocess.run(command, check=True, capture_output=True)
        text = " ".join(command).replace(str(MODELS), "$MODELS").replace(str(llama), "$LLAMA")
        shown.append(text.replace(sys.executable, "python"))
    return shown


def tensor_types(llama: Path, model: str, form: str) -> dict[str, int]:
    sys.path.insert(0, str(llama / "gguf-py"))
    from gguf import GGUFReader  # from the llama.cpp checkout

    reader = GGUFReader(gguf_path(model, form))
    return dict(collections.Counter(t.tensor_type.name for t in reader.tensors))


def raw_wall_clock() -> Path:
    """Builds bench/raw_wall_clock.c, which llama-bench is run with."""
    library = ROOT / "build" / "raw_wall_clock.so"
    library.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["cc", "-O2", "-Wall", "-Werror", "-shared", "-fPIC", "-o", str(library),
                    str(ROOT / "bench" / "raw_wall_clock.c"), "-ldl"], check=True)
    return library


def llama_bench(llama: Path, model: str, form: str, threads: int) -> dict:
    """Prompt processing of 64 tokens and single-token decoding, tokens/s."""
    output = subprocess.run(
        [str(llama / "build" / "bin" / "llama-bench"), "-m", str(gguf_path(model, form)),
         "-t", str(threads), "-p", "64", "-n", "32", "-ctk", "f32", "-ctv", "f32",
         "-r", "1", "-o", "json"],
        check=True, capture_output=True, text=True,
        env={**os.environ, "LD_PRELOAD": str(raw_wall_clock())},
    ).stdout  # fmt: skip
    records = json.loads(output)
    if any(r["avg_ts"] <= 0 for r in records):
        raise SystemExit(f"llama-bench measured nothing: {records}")
    return {("prefill_64" if r["n_prompt"] else "decode_batch1"): r["avg_ts"] for r in records}


def miniserve_bench(model: str, form: str, threads: int) -> dict:
    output = subprocess.run(
        [str(BENCH), "model", "--model", str(miniserve_model(model, form)),
         "--threads", str(threads)],
        check=True, capture_output=True, text=True,
    ).stdout  # fmt: skip
    records = {r["name"]: r for r in map(json.loads, output.splitlines())}
    return {
        name: records[name]["units"] / records[name]["seconds"]
        for name in ("prefill_64", "decode_batch1")
    }


def workload(rate: float) -> list[load.Spec]:
    rng = random.Random(1234)
    times = load.poisson_times(REQUESTS, rate, seed=99)
    return [
        load.Spec(at, [rng.randrange(100, 150_000) for _ in range(rng.randrange(16, 256))],
                  NEW_TOKENS)
        for at in times
    ]  # fmt: skip


def serve(llama: Path, system: str, model: str, form: str, rate: float, threads: int) -> dict:
    if system == "miniserve":
        context = load.miniserve(
            SERVER,
            miniserve_model(model, form),
            ["--threads", str(threads), "--max-running", str(SLOTS),
             "--kv-blocks", str(CONTEXT // 16), "--no-prefix-cache"],
        )  # fmt: skip
    else:
        context = load.llama(
            llama / "build" / "bin" / "llama-server",
            gguf_path(model, form),
            8391,
            ["-t", str(threads), "-tb", str(threads), "-np", str(SLOTS), "-c", str(CONTEXT),
             "--kv-unified", "-ctk", "f32", "-ctv", "f32", "--no-cache-prompt", "--cache-ram", "0"],
        )  # fmt: skip
    with context as server:
        results = load.run(server.url, "m", workload(rate))
        peak = server.peak_rss_bytes()
    failed = [r.error for r in results if r.error]
    if failed:
        raise RuntimeError(f"{system}: {len(failed)} requests failed: {failed[0]}")
    wrong = [r.tokens for r in results if r.tokens != NEW_TOKENS]
    if wrong:
        raise RuntimeError(f"{system}: asked for {NEW_TOKENS} tokens, got {wrong[:3]}")
    span = max(r.last for r in results) - min(r.sent for r in results)
    return {
        "tokens_per_second": sum(r.tokens for r in results) / span,
        "ttft_p50": load.percentile([r.ttft for r in results], 50),
        "ttft_p99": load.percentile([r.ttft for r in results], 99),
        "per_token_p50": load.percentile([r.per_token for r in results], 50),
        "per_token_p99": load.percentile([r.per_token for r in results], 99),
        "latency_p50": load.percentile([r.latency for r in results], 50),
        "latency_p99": load.percentile([r.latency for r in results], 99),
        "peak_gib": peak / 2**30,
        "requests": [
            {"prompt_tokens": len(r.spec.prompt), "ttft": r.ttft, "latency": r.latency}
            for r in results
        ],
    }


def spread(values: list[float], form: str = ".1f") -> str:
    return f"{statistics.median(values):{form}} ({min(values):{form}}–{max(values):{form}})"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--llama", type=Path, default=Path.home() / "src" / "llama.cpp")
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--allow-busy", action="store_true", help="run anyway, as preliminary")
    args = parser.parse_args()
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=args.llama, check=True, capture_output=True, text=True
    ).stdout
    if not commit.startswith(LLAMA_COMMIT):
        raise SystemExit(f"llama.cpp is at {commit.strip()}, expected {LLAMA_COMMIT}")
    threads = json.loads((RESULTS / "m2.json").read_text())["best_threads"]
    commands = [c for model in (SMALL, LARGE) for c in convert(args.llama, model)]
    types = {
        f"{model} {form}": tensor_types(args.llama, model, form)
        for model in (SMALL, LARGE)
        for form in FORMATS
    }

    state = common.Checkpoint(
        STATE,
        {
            "programs": common.digest(SERVER, BENCH, args.llama / "build" / "bin" / "llama-bench",
                                      args.llama / "build" / "bin" / "llama-server"),
            "llama": commit.strip(), "threads": threads, "requests": REQUESTS,
            "new_tokens": NEW_TOKENS, "slots": SLOTS, "context": CONTEXT,
        },
    )  # fmt: skip
    kernel: dict = collections.defaultdict(list)
    served: dict = collections.defaultdict(list)
    with common.timing_session() as session:
        if session.preliminary and not args.allow_busy:
            raise SystemExit("the machine is busy or on battery; fix that or pass --allow-busy")
        for number in range(args.rounds):
            print(f"round {number + 1} of {args.rounds}", flush=True)
            # The two systems alternate, and swap who goes first each round.
            order = ["miniserve", "llama.cpp"][:: 1 if number % 2 == 0 else -1]
            for model in (SMALL, LARGE):
                for form in FORMATS:
                    for system in order:
                        bench = (
                            functools.partial(miniserve_bench, model, form, threads)
                            if system == "miniserve"
                            else functools.partial(llama_bench, args.llama, model, form, threads)
                        )
                        kernel[model, form, system].append(state.timed(
                            session, f"kernel {model} {form} {system} {number}", bench))
                    for rate in RATES[model]:
                        for system in order:
                            run = functools.partial(
                                serve, args.llama, system, model, form, rate, threads)
                            served[model, form, rate, system].append(state.timed(
                                session, f"serve {model} {form} {rate} {system} {number}", run))
            session.check()

    lines = [
        "# miniserve and llama.cpp",
        "",
        "Written by `bench/m5b_report.py`; do not edit by hand.",
        "",
        *common.environment(),
        f"- llama.cpp: `{commit.strip()[:12]}`",
        "",
        session.note(),
        "",
        f"Both use {threads} threads and an FP32 KV cache. Each figure is the median of "
        f"{args.rounds} alternating runs, with the range in brackets. int8 is compared with "
        "Q8_0 and int4 with Q4_0; both keep the tied embedding in int8 in the int4 case.",
        "",
        "## One sequence",
        "",
        "Tokens per second: a 64-token prompt, and decoding one token at a time.",
        "",
        "| Model | Format | miniserve prefill | llama.cpp prefill | miniserve decode "
        "| llama.cpp decode |",
        "|-|-|-|-|-|-|",
    ]
    for model in (SMALL, LARGE):
        for form in FORMATS:
            cells = [
                spread([r[name] for r in kernel[model, form, system]])
                for name in ("prefill_64", "decode_batch1")
                for system in ("miniserve", "llama.cpp")
            ]
            lines.append(f"| {model} | {form} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "## Serving",
        "",
        f"{REQUESTS} requests with prompts of 16 to 255 random tokens and {NEW_TOKENS} output "
        f"tokens each, arriving at random (Poisson) at the given rate, up to {SLOTS} at once. "
        "Prompt caching is off on both.",
    ]
    columns = [
        ("tokens_per_second", "output tok/s", ".1f"),
        ("ttft_p50", "TTFT p50, s", ".2f"),
        ("ttft_p99", "TTFT p99, s", ".2f"),
        ("per_token_p50", "s/token p50", ".3f"),
        ("per_token_p99", "s/token p99", ".3f"),
        ("latency_p99", "latency p99, s", ".1f"),
        ("peak_gib", "peak RSS, GiB", ".2f"),
    ]
    for model in (SMALL, LARGE):
        for rate in RATES[model]:
            lines += [
                "",
                f"### {model}, {rate} requests/s",
                "",
                "| Format | System | " + " | ".join(c[1] for c in columns) + " |",
                "|-" * (len(columns) + 2) + "|",
            ]
            for form in FORMATS:
                for system in ("miniserve", "llama.cpp"):
                    runs = served[model, form, rate, system]
                    cells = [spread([r[key] for r in runs], f) for key, _, f in columns]
                    lines.append(f"| {form} | {system} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "## GGUF tensor types",
        "",
        "| File | Tensors by type |",
        "|-|-|",
        *[
            f"| {name} | " + ", ".join(f"{k} {v}" for k, v in sorted(t.items())) + " |"
            for name, t in types.items()
        ],
        "",
        "## Commands",
        "",
        "```",
        *commands,
        f"LD_PRELOAD=raw_wall_clock.so llama-bench -m FILE.gguf -t {threads} -p 64 -n 32 "
        "-ctk f32 -ctv f32",
        f"llama-server -m FILE.gguf -t {threads} -tb {threads} -np {SLOTS} -c {CONTEXT} "
        "--kv-unified -ctk f32 -ctv f32 --no-cache-prompt --cache-ram 0",
        f"miniserve-server --model DIR --threads {threads} --max-running {SLOTS} "
        f"--kv-blocks {CONTEXT // 16} --no-prefix-cache",
        "```",
    ]
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "m5b.md").write_text("\n".join(lines) + "\n")
    raw = {
        "preliminary": session.preliminary,
        "llama_commit": commit.strip(),
        "threads": threads,
        "kernel": {" | ".join(map(str, k)): v for k, v in kernel.items()},
        "served": {" | ".join(map(str, k)): v for k, v in served.items()},
    }
    (RESULTS / "m5b.json").write_text(json.dumps(raw, indent=1) + "\n")
    state.finish()
    print("wrote bench/results/m5b.md")


if __name__ == "__main__":
    main()
