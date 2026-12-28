#!/usr/bin/env python3
"""Sends the committed source to Kaggle, runs kaggle/run.py on a T4 and fetches
what it wrote.

    tools/kaggle_job.py [--out DIR]            send, wait and fetch
    tools/kaggle_job.py [--out DIR] --no-wait  send only
    tools/kaggle_job.py [--out DIR] --fetch    fetch what was sent earlier

Needs the Kaggle CLI and a token in ~/.kaggle (never read or printed here), and
a phone-verified account: without one Kaggle silently gives no GPU and no
network. The source goes into a private dataset, the script into a private
kernel.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATASET = "miniserve-source"
KERNEL = "miniserve-cuda"


def kaggle(*arguments: str, check: bool = True) -> str:
    done = subprocess.run(["kaggle", *arguments], capture_output=True, text=True)
    if check and done.returncode != 0:
        raise SystemExit(f"kaggle {' '.join(arguments[:2])}: {done.stdout}{done.stderr}")
    return done.stdout + done.stderr


def account() -> str:
    match = re.search(r"username: (\S+)", kaggle("config", "view"))
    if not match or match.group(1) == "None":
        # With a token file the name is only known after a first request.
        listed = kaggle("kernels", "list", "-m", "--page-size", "1", "-v").splitlines()
        if len(listed) < 2:
            raise SystemExit("cannot tell the account's name; run `kaggle config view`")
        return listed[1].split("/")[0]
    return match.group(1)


def upload_source(user: str, work: Path) -> str:
    """Uploads HEAD and returns its commit id."""
    folder = work / "dataset"
    folder.mkdir()
    subprocess.run(
        ["git", "archive", "--format=tar.gz", "-o", str(folder / "source.tar.gz"), "HEAD"],
        cwd=ROOT,
        check=True,
    )
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, check=True, capture_output=True, text=True
    )
    (folder / "commit.txt").write_text(commit.stdout)
    metadata = {
        "title": "miniserve source",
        "id": f"{user}/{DATASET}",
        "licenses": [{"name": "other"}],
    }
    (folder / "dataset-metadata.json").write_text(json.dumps(metadata))
    exists = "ready" in kaggle("datasets", "status", f"{user}/{DATASET}", check=False)
    if exists:
        kaggle("datasets", "version", "-p", str(folder), "-m", "new source", "-d")
    else:
        kaggle("datasets", "create", "-p", str(folder))  # private unless asked otherwise
    for _ in range(60):
        time.sleep(10)
        if "ready" in kaggle("datasets", "status", f"{user}/{DATASET}", check=False):
            return commit.stdout.strip()
    raise SystemExit("the dataset did not become ready")


def push_kernel(user: str, work: Path) -> None:
    folder = work / "kernel"
    folder.mkdir()
    shutil.copy(ROOT / "kaggle" / "run.py", folder / "run.py")
    metadata = {
        "id": f"{user}/{KERNEL}",
        "title": "miniserve cuda",
        "code_file": "run.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": "true",
        "enable_gpu": "true",
        "enable_internet": "true",
        "machine_shape": "NvidiaTeslaT4",
        "dataset_sources": [f"{user}/{DATASET}"],
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [],
    }
    (folder / "kernel-metadata.json").write_text(json.dumps(metadata))
    kaggle("kernels", "push", "-p", str(folder), "--accelerator", "NvidiaTeslaT4")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "build" / "kaggle")
    phase = parser.add_mutually_exclusive_group()
    phase.add_argument("--no-wait", action="store_true")
    phase.add_argument("--fetch", action="store_true")
    args = parser.parse_args()
    sent = args.out / "sent.txt"  # the commit the latest job was given
    user = account()
    if args.fetch:
        if not sent.exists():
            raise SystemExit("nothing was sent")
        commit = sent.read_text().strip()
    else:
        if subprocess.run(["git", "diff", "--quiet", "HEAD"], cwd=ROOT).returncode != 0:
            raise SystemExit("commit first: the job runs the committed source")
        with tempfile.TemporaryDirectory() as work:
            commit = upload_source(user, Path(work))
            push_kernel(user, Path(work))
        args.out.mkdir(parents=True, exist_ok=True)
        sent.write_text(commit + "\n")
        (args.out / "report.json").unlink(missing_ok=True)
        if args.no_wait:
            print(f"sent {commit}")
            return
        time.sleep(60)  # at once, the status may still be the previous job's
    while True:
        status = kaggle("kernels", "status", f"{user}/{KERNEL}")
        print(status.strip().replace(user, "<user>"), flush=True)
        if not re.search(r"RUNNING|QUEUED", status):
            break
        if args.fetch:
            raise SystemExit("not finished yet")
        time.sleep(60)
    args.out.mkdir(parents=True, exist_ok=True)
    kaggle("kernels", "output", f"{user}/{KERNEL}", "-p", str(args.out), "-o")
    print(f"wrote {args.out}")
    print(kaggle("quota"))
    # "ready" may still describe the previous upload, so see what was built.
    report = args.out / "report.json"
    built = json.loads(report.read_text()).get("commit") if report.exists() else None
    if built != commit:
        raise SystemExit(f"the job built {built}, not {commit}: run it again")


if __name__ == "__main__":
    main()
