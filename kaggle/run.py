#!/usr/bin/env python3
"""Runs on a Kaggle GPU machine; pushed there by tools/kaggle_job.py.

Builds the CUDA backend from the source dataset, checks it against Transformers,
times its kernels and compares the server with vLLM on the same GPU. Everything
it finds goes to /kaggle/working. A step that fails is recorded and the rest
still run.
"""

from __future__ import annotations

import contextlib
import itertools
import json
import os
import random
import re
import shutil
import signal
import subprocess
import sys
import tarfile
import time
import traceback
import urllib.request
from pathlib import Path

WORK = Path("/kaggle/working")
SOURCE = Path("/tmp/miniserve")
MODELS = Path("/tmp/models")
NAMES = ["qwen2.5-0.5b-instruct", "qwen2.5-1.5b-instruct"]
# The load generator's client, at the version tools/requirements.txt locks.
OPENAI = "openai==3.76.1"
# vLLM from 0.33 needs a driver that supports CUDA 13.
VLLM_FOR_OLD_DRIVERS = "vllm==0.32.0"
REPEATS = 3  # of each serving workload

report: dict = {"steps": {}, "results": {}}


def save() -> None:
    (WORK / "report.json").write_text(json.dumps(report, indent=1) + "\n")


def run(command: list[str], name: str, env: dict | None = None, check: bool = True) -> str:
    """Runs a command, keeps its output in a log file and returns it."""
    print("$", " ".join(command), flush=True)
    done = subprocess.run(
        command, capture_output=True, text=True, env={**os.environ, **(env or {})}, cwd=SOURCE
    )
    (WORK / f"{name}.log").write_text(done.stdout + done.stderr)
    if check and done.returncode != 0:
        raise RuntimeError(f"{name} failed: {(done.stdout + done.stderr)[-3000:]}")
    return done.stdout


def step(name: str, action) -> bool:
    started = time.monotonic()
    try:
        action()
        report["steps"][name] = "ok"
    except Exception:  # record it and carry on with the other steps
        report["steps"][name] = traceback.format_exc()[-4000:]
        print(report["steps"][name], file=sys.stderr, flush=True)
    print(f"{name}: {time.monotonic() - started:.0f} s", flush=True)
    save()
    return report["steps"][name] == "ok"


def unpack() -> None:
    inputs = Path("/kaggle/input")
    report["commit"] = next(inputs.rglob("commit.txt")).read_text().strip()
    archives = list(inputs.rglob("source.tar.gz"))
    if archives:
        with tarfile.open(archives[0]) as tar:
            tar.extractall(SOURCE, filter="data")
    else:  # Kaggle unpacked it for us
        root = next(p.parent for p in inputs.rglob("CMakeLists.txt") if (p.parent / "src").is_dir())
        shutil.copytree(root, SOURCE, dirs_exist_ok=True)


def describe_machine() -> None:
    query = "name,driver_version,memory.total"
    driver = re.search(r"CUDA Version: ([\d.]+)", run(["nvidia-smi"], "smi"))
    if not driver:
        raise RuntimeError("nvidia-smi does not say which CUDA the driver supports")
    report["machine"] = {
        "gpu": run(["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader"], "gpu").strip(),
        "cuda_driver": driver.group(1),
        "nvcc": run(["nvcc", "--version"], "nvcc").strip().splitlines()[-1],
    }


def models() -> None:
    env = {"MINISERVE_MODEL_DIR": str(MODELS)}
    for name in NAMES:
        run([sys.executable, "tools/download_model.py", name], f"download-{name}", env)


def load_generator() -> None:
    run([sys.executable, "-m", "pip", "install", "-q", OPENAI], "pip-openai")


def build() -> None:
    run(
        ["cmake", "--preset", "release", "-DMINISERVE_CUDA=ON"],
        "configure",
        {"MINISERVE_MODEL_DIR": str(MODELS)},
    )
    run(["cmake", "--build", "--preset", "release", "-j", "4"], "build")


def cuda_tests() -> None:
    run(["build/release/tests/cuda_tests"], "cuda-tests")


def parity(name: str) -> None:
    model = str(MODELS / name)
    for dtype in ("float32", "float16"):
        run(
            [sys.executable, "tools/dump_reference.py", "--model", model, "--dtype", dtype],
            f"reference-{dtype}-{name}",
        )
    # Not checked here: what a failed comparison printed belongs in the report.
    output = run(
        ["build/release/tests/model_parity_tests"],
        f"parity-{name}",
        {"MINISERVE_PARITY_MODEL": model, "MINISERVE_PARITY_BACKEND": "cuda"},
        check=False,
    )
    lines = output.splitlines()
    marks = ("top-1", "worst relative", "FP16-step floor", "on the floor")
    summary = [line for line in lines if any(mark in line for mark in marks)]
    over = [
        f"{key}: {line.split('actual: ')[1].replace(' vs ', ' against a limit of ')}"
        for line, key in itertools.pairwise(lines)
        if line.startswith("Expected: (error) <= (allowed)")
    ]
    if over:
        summary.append(f"{len(over)} tensors over their limit (relative L2), first: {over[0]}")
    report["results"][f"parity {name}"] = summary
    if "[  FAILED  ]" in output or "[  PASSED  ]" not in output:
        raise RuntimeError(f"parity-{name} failed")


def planted_bugs() -> None:
    """Every patch in tests/mutants/cuda must make the parity comparison fail.
    They run here because nothing else has a GPU."""
    if report["steps"].get(f"parity {NAMES[0]}") != "ok":
        # A comparison that fails unpatched would "catch" every patch.
        raise RuntimeError(f"not run: parity-{NAMES[0]} did not pass without a patch")
    model = str(MODELS / NAMES[0])
    outcomes: list[dict] = []
    for patch in sorted((SOURCE / "tests" / "mutants" / "cuda").glob("*.patch")):
        run(["git", "apply", str(patch)], f"apply-{patch.stem}")
        try:
            build_parity = ["cmake", "--build", "--preset", "release", "-j", "4"]
            run([*build_parity, "--target", "model_parity_tests"], f"build-{patch.stem}")
            output = run(
                ["build/release/tests/model_parity_tests"],
                f"mutant-{patch.stem}",
                {"MINISERVE_PARITY_MODEL": model, "MINISERVE_PARITY_BACKEND": "cuda"},
                check=False,
            )
            caught = "[  FAILED  ] ModelParity.ActivationsAndLogitsAgree" in output
            over = output.count("Expected: (error) <= (allowed)")
            outcomes.append({"patch": patch.stem, "caught": caught, "tensors_over": over})
        finally:
            run(["git", "apply", "-R", str(patch)], f"revert-{patch.stem}")
    report["results"]["planted bugs"] = outcomes
    survived = [o["patch"] for o in outcomes if not o["caught"]]
    if survived or not outcomes:
        raise RuntimeError(f"planted bugs not caught: {', '.join(survived) or 'none were run'}")


def records(output: str) -> dict:
    return {r["name"]: r for r in map(json.loads, output.splitlines())}


def kernels() -> None:
    bench = run(["build/release/bench/miniserve-cuda-bench"], "bench")
    report["results"]["matmul"] = records(bench)
    for name in NAMES:
        for matmul in ("naive", "tiled", "tensor"):
            output = run(
                [
                    "build/release/bench/miniserve-bench",
                    "model",
                    "--model",
                    str(MODELS / name),
                    "--backend",
                    "cuda",
                    "--matmul",
                    matmul,
                ],
                f"model-{name}-{matmul}",
            )
            report["results"][f"model {name} {matmul}"] = records(output)


def install_vllm() -> None:
    major = int(report["machine"]["cuda_driver"].split(".")[0])
    package = "vllm" if major >= 13 else VLLM_FOR_OLD_DRIVERS
    # Kaggle's Python cannot bootstrap pip into a new environment (ensurepip
    # fails there), so this one's pip installs into it from outside.
    run([sys.executable, "-m", "venv", "--without-pip", "/tmp/vllm"], "venv")
    run(
        [sys.executable, "-m", "pip", "--python", "/tmp/vllm/bin/python", "install", "-q", package],
        "pip-vllm",
    )
    report["machine"]["vllm"] = run(
        ["/tmp/vllm/bin/python", "-c", "import vllm; print(vllm.__version__)"], "vllm-version"
    ).strip()


def wait_healthy(url: str, process: subprocess.Popen) -> None:
    deadline = time.monotonic() + 900
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"server exited with {process.returncode}")
        try:
            with urllib.request.urlopen(f"{url}/health") as response:
                if response.status == 200:
                    return
        except OSError:
            pass
        time.sleep(1)
    raise RuntimeError("server was not ready in time")


def summary(results: list) -> dict:
    """The figures of one run of the workload; a failed request fails the step."""
    import load

    failed = [r.error for r in results if r.error]
    if failed:
        raise RuntimeError(f"{len(failed)} requests failed: {failed[0]}")
    span = max(r.last for r in results) - min(r.sent for r in results)
    return {
        "output_tokens": sum(r.tokens for r in results),
        "tokens_per_second": sum(r.tokens for r in results) / span,
        "ttft_p50": load.percentile([r.ttft for r in results], 50),
        "ttft_p99": load.percentile([r.ttft for r in results], 99),
        "per_token_p50": load.percentile([r.per_token for r in results], 50),
        "per_token_p99": load.percentile([r.per_token for r in results], 99),
    }


def stop(process: subprocess.Popen) -> None:
    """Ends a server and whatever it started, so that none keeps the port."""
    process.terminate()
    with contextlib.suppress(subprocess.TimeoutExpired):
        process.wait(timeout=120)
    with contextlib.suppress(ProcessLookupError):  # nothing of it is left
        os.killpg(process.pid, signal.SIGKILL)
    process.wait()


def serving_directory(name: str) -> Path:
    """The model's files without the parity references beside them: vLLM loads
    every .safetensors file in the directory it is given."""
    directory = MODELS / "serving" / name
    directory.mkdir(parents=True, exist_ok=True)
    for file in (MODELS / name).iterdir():
        if not file.name.startswith("reference") and not (directory / file.name).exists():
            (directory / file.name).symlink_to(file)
    return directory


def serve(system: str, name: str, rate: float) -> None:
    """One Poisson workload against one server, both on the first GPU."""
    sys.path.insert(0, str(SOURCE / "bench"))
    import load

    port = 8000
    model = str(serving_directory(name))
    command = {
        "miniserve": [
            "build/release/apps/miniserve-server",
            "--backend",
            "cuda",
            "--model",
            model,
            "--port",
            str(port),
            "--model-name",
            "m",
            "--max-running",
            "32",
            "--kv-blocks",
            "2048",
            "--no-prefix-cache",
        ],
        "vllm": [
            "/tmp/vllm/bin/vllm",
            "serve",
            model,
            "--served-model-name",
            "m",
            "--port",
            str(port),
            "--dtype",
            "float16",
            "--max-model-len",
            "4096",
            "--max-num-seqs",
            "32",
            "--no-enable-prefix-caching",
        ],
    }[system]
    rng = random.Random(1234)
    specs = [
        load.Spec(at, [rng.randrange(100, 150_000) for _ in range(rng.randrange(16, 256))], 64)
        for at in load.poisson_times(64, rate, seed=99)
    ]
    url = f"http://127.0.0.1:{port}"
    runs = []
    with (WORK / f"server-{system}-{name}-{rate}.log").open("w") as log:
        process = subprocess.Popen(
            command,
            stdout=log,
            stderr=log,
            cwd=SOURCE,
            env={**os.environ, "CUDA_VISIBLE_DEVICES": "0"},
            start_new_session=True,  # vLLM starts processes of its own
        )
        try:
            wait_healthy(url, process)
            if system == "vllm":  # it has two ways to run a model; say which it took
                started = (WORK / f"server-{system}-{name}-{rate}.log").read_text()
                report["machine"][f"vllm model code for {name}"] = (
                    "Transformers modeling backend"
                    if "TransformersForCausalLM" in started
                    else "vLLM's own"
                )
            for _ in range(REPEATS):
                runs.append(summary(load.run(url, "m", specs)))
        finally:
            stop(process)
    report["results"][f"serve {system} {name} {rate}"] = runs


def main() -> None:
    if not step("unpack", unpack) or not step("machine", describe_machine):
        return
    if not step("build", build) or not step("models", models):
        return
    step("cuda tests", cuda_tests)
    for name in NAMES:
        step(f"parity {name}", lambda name=name: parity(name))
    step("kernels", kernels)
    step("load generator", load_generator)
    vllm = step("install vllm", install_vllm)
    for name in NAMES:
        for rate in (1.0, 8.0, 32.0):
            for system in ["miniserve", "vllm"] if vllm else ["miniserve"]:
                step(
                    f"serve {system} {name} {rate}",
                    lambda s=system, n=name, r=rate: serve(s, n, r),
                )
    step("planted bugs", planted_bugs)  # last: it rebuilds with broken sources


if __name__ == "__main__":
    main()
