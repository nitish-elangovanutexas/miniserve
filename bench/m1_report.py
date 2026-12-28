#!/usr/bin/env python3
"""Reruns every Milestone 1 measurement and writes bench/results/m1.md.

Run from the repository root with the venv, after
  tools/download_model.py qwen2.5-0.5b-instruct
  tools/download_corpus.py
  cmake --preset release && cmake --build --preset release
Takes about three hours with the default fuzzing time and all the planted bugs.
Finished sections are kept in build/release/m1-state.json, so a run that is
stopped carries on from there as long as the commit is the same.
"""

import argparse
import functools
import json
import os
import pathlib
import re
import subprocess
import sys

import common

ROOT = pathlib.Path(__file__).resolve().parent.parent
RESULTS = ROOT / "bench" / "results"
OUTPUT = RESULTS / "m1.md"
MODELS = pathlib.Path(os.environ.get("MINISERVE_MODEL_DIR",
                                     pathlib.Path.home() / "models" / "miniserve"))
MODEL = MODELS / "qwen2.5-0.5b-instruct"
CORPUS_SOURCES = pathlib.Path(os.environ.get("MINISERVE_CORPUS_DIR", MODELS / "corpus"))
CORPUS = ROOT / "build" / "corpus-full"
PYTHON = sys.executable
CLI_PROMPT = "Explain in two sentences why the sky is blue."


class Failed(Exception):
    pass


def run(command: list, env: dict | None = None) -> str:
    """Runs a command from the repository root and returns its combined output."""
    print("+", " ".join(command), flush=True)
    result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True,
                            env={**os.environ, **(env or {})}, check=False)
    output = result.stdout + result.stderr
    if result.returncode != 0:
        print(output[-4000:])
        raise Failed(" ".join(command))
    return output


def first_match(pattern: str, text: str) -> re.Match:
    match = re.search(pattern, text)
    if match is None:
        raise Failed(f"expected output matching {pattern!r}")
    return match


def tests() -> list:
    rows = ["| Preset | Compiler and checks | Result |", "|-|-|-|"]
    for preset, what in [("release", "GCC, -O3"), ("asan-ubsan", "clang, ASan + UBSan"),
                         ("tsan", "clang, TSan")]:
        run(["cmake", "--preset", preset])
        run(["cmake", "--build", "--preset", preset])
        output = run(["ctest", "--preset", preset], {"MINISERVE_REQUIRE_FIXTURES": "1"})
        passed = first_match(r"(\d+)% tests passed, (\d+) tests failed out of (\d+)", output)
        rows.append(f"| {preset} | {what} | {passed.group(3)} tests, {passed.group(2)} failed |")
    return rows


def parity_line(output: str) -> re.Match:
    return first_match(r"worst relative L2 (\S+) \((\S+)\), worst logit error (\S+)", output)


def parity() -> list:
    run([PYTHON, "tools/dump_reference.py", "--model", str(MODEL)])
    spread_text = run([PYTHON, "tools/measure_reference_spread.py", "--model", str(MODEL)])
    # The JSON object is printed after any progress bars.
    spread = json.loads(first_match(r"(?ms)^\{$.*?^\}$", spread_text).group(0))
    (RESULTS / "m1_reference_spread.json").write_text(json.dumps(spread, indent=2) + "\n")

    rows = ["| Compared with Transformers (FP32, eager) | Worst relative L2 (where) "
            "| Worst logit error |", "|-|-|-|"]
    for label, name in [("Transformers itself, SDPA attention", "sdpa"),
                        ("Transformers itself, one thread", "one_thread")]:
        s = spread[name]
        rows.append(f"| {label} | {s['worst_relative_l2']:.2g} ({s['worst_tensor']}) "
                    f"| {s['worst_logit_error']:.2g} |")
    for label, directory in [("miniserve, tiny model", "tests/data/generated/tiny"),
                             ("miniserve, tiny model, untied", "tests/data/generated/tiny-untied"),
                             ("miniserve, Qwen2.5-0.5B-Instruct", str(MODEL))]:
        output = run(["build/release/tests/model_parity_tests"],
                     {"MINISERVE_PARITY_MODEL": directory, "MINISERVE_REQUIRE_FIXTURES": "1"})
        m = parity_line(output)
        for test in ("ActivationsAndLogitsAgree", "GreedyContinuationMatches"):
            first_match(rf"\[       OK \] ModelParity\.{test} ", output)  # ran, not skipped
        rows.append(f"| {label} | {m.group(1)} ({m.group(2)}) | {m.group(3)} |")

    source = (ROOT / "tests" / "parity" / "model_parity_test.cpp").read_text()
    limits = [first_match(rf"{name} = (\S+);", source).group(1)
              for name in ("kMaxRelativeL2", "kMaxLogitError")]
    rows += ["", f"Enforced tolerances: relative L2 <= {limits[0]} for every traced tensor, "
             f"logit error <= {limits[1]}, and identical greedy tokens for 64 steps."]
    return rows


def tokenizer() -> list:
    run([PYTHON, "tools/tokenizer_corpus.py", "--model", str(MODEL), "--out", str(CORPUS),
         "--wikipedia", str(CORPUS_SOURCES)])
    files = sorted(str(p) for p in CORPUS.iterdir() if p.suffix in {".bin", ".decode"})
    program = "build/release/tests/tokenizer_parity"
    vocabulary = str(MODEL / "tokenizer.json")
    output = run([program, vocabulary, *files])
    texts = first_match(r"(\d+) texts, ([\d.]+) MB, (\d+) tokens, (\d+) id mismatches, "
                        r"(\d+) stream mismatches", output)
    decoded = first_match(r"(\d+) id sequences decoded, (\d+) mismatches", output)
    lines = [
        f"- Texts encoded: {int(texts.group(1)):,} ({texts.group(2)} MB, "
        f"{int(texts.group(3)):,} tokens); id mismatches: **{texts.group(4)}**; "
        f"streaming mismatches: **{texts.group(5)}**",
        f"- Random id sequences decoded: {int(decoded.group(1)):,}; mismatches: "
        f"**{decoded.group(2)}**",
        "",
        "Encode speed on the Wikipedia text alone (natural language; one thread):",
        "",
        "| Word cache | MB/s | M tokens/s |",
        "|-|-|-|",
    ]
    wikipedia = str(CORPUS / "wikipedia.bin")
    with common.timing_session() as session:
        for label, flags in [("off", ["--no-word-cache"]), ("on", [])]:
            output = run([program, *flags, vocabulary, wikipedia])
            speed = first_match(r"encode: ([\d.]+) MB/s, ([\d.]+) M tokens/s", output)
            lines.append(f"| {label} | {speed.group(1)} | {speed.group(2)} |")
    return [*lines, "", session.note()]


def run_cli() -> tuple:
    command = ["build/release/apps/miniserve-cli", "--model", str(MODEL),
               "--prompt", CLI_PROMPT, "--max-tokens", "48"]
    print("+", " ".join(command), flush=True)
    start = common.now()
    with subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          text=True) as process:
        assert process.stdout is not None and process.stderr is not None
        text, log = process.stdout.read(), process.stderr.read()
        _, status, usage = os.wait4(process.pid, 0)
    if status != 0:
        raise Failed("miniserve-cli failed: " + log)
    return text, log, usage.ru_maxrss / 2**20, common.now() - start


def generation() -> list:
    speeds, firsts, memory = [], [], 0.0
    with common.timing_session() as session:
        for _ in range(3):
            text, log, peak, _ = run_cli()
            speeds.append(float(first_match(r"([\d.]+) tokens/s", log).group(1)))
            first = first_match(r"prompt (\d+) tokens, first token after ([\d.]+) s", log)
            firsts.append(float(first.group(2)))
            memory = max(memory, peak)
    return [
        f"Prompt: \"{CLI_PROMPT}\" ({first.group(1)} tokens with the chat template), greedy, "
        "48 tokens.",
        "",
        "> " + " ".join(text.split()),
        "",
        "| Over 3 runs | Median | Range |",
        "|-|-|-|",
        f"| Decode, tokens/s | {sorted(speeds)[1]:.2f} | {min(speeds):.2f} to "
        f"{max(speeds):.2f} |",
        f"| Time to first token, s | {sorted(firsts)[1]:.1f} | {min(firsts):.1f} to "
        f"{max(firsts):.1f} |",
        "",
        f"Peak resident memory: {memory:.2f} GiB. These are the scalar reference kernels on one "
        "thread: the baseline for Milestone 2.",
        "",
        session.note(),
    ]


def fuzzing(seconds: int) -> list:
    output = run(["fuzz/run.sh", str(seconds)])
    rows = ["| Target | Seconds | Inputs run | Edges covered | Failures |", "|-|-|-|-|-|"]
    for m in re.finditer(r"(fuzz_\w+) ok: (\d+)s, (\d+) inputs, (\d+) edges", output):
        rows.append(f"| {m.group(1)} | {m.group(2)} | {int(m.group(3)):,} | {m.group(4)} | 0 |")
    targets = len(list((ROOT / "fuzz").glob("fuzz_*.cpp")))
    if len(rows) != 2 + targets:
        raise Failed(f"expected results from {targets} fuzz targets")
    return rows


def mutants() -> list:
    output = run(["tests/mutants/run.sh"])
    total = first_match(r"mutants: (\d+) of (\d+) killed", output)
    names = re.findall(r"^killed\s+(\S+)", output, re.M)
    return [f"{total.group(1)} of {total.group(2)} planted bugs were caught by the tests: "
            + ", ".join(f"`{n}`" for n in names) + "."]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fuzz-seconds", type=int, default=600, help="per target")
    args = parser.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)

    lines = ["# Milestone 1 measurements", "",
             "Written by `bench/m1_report.py`; do not edit by hand.", "", *common.environment()]
    sections = [
        ("Tests", tests),
        ("Forward pass parity", parity),
        ("Tokenizer parity with Hugging Face `tokenizers`", tokenizer),
        ("Generation with the real model", generation),
        ("Fuzzing (libFuzzer with ASan and UBSan)",
         functools.partial(fuzzing, args.fuzz_seconds)),
        ("Planted bugs", mutants),
    ]
    # The tests need the reference fixtures, so a fresh checkout makes them first.
    run([PYTHON, "tools/dump_reference.py", "--tiny", "tests/data/generated"])
    run(["cmake", "--preset", "release"])
    run(["cmake", "--build", "--preset", "release"])
    head = run(["git", "rev-parse", "HEAD"]).strip()
    state = common.Checkpoint(ROOT / "build" / "release" / "m1-state.json",
                              {"commit": head, "uncommitted": common.uncommitted(),
                               "fuzz_seconds": args.fuzz_seconds})

    def take(title: str, section) -> list:
        # Milestone 1 is about the scalar reference kernels, whatever else is
        # built. The tests and planted bugs choose their own.
        os.environ.pop("MINISERVE_KERNELS", None)
        if section in (parity, tokenizer, generation):
            os.environ["MINISERVE_KERNELS"] = "scalar"
        return state.step(title, section)

    # Timed sections run first, before the long ones heat the machine up.
    titles = {section: title for title, section in sections}
    results = {section: take(titles[section], section) for section in (generation, tokenizer)}
    for title, section in sections:
        body = results[section] if section in results else take(title, section)
        lines += ["", f"## {title}", "", *body]
    OUTPUT.write_text("\n".join(lines) + "\n")
    state.finish()
    print(f"wrote {OUTPUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
