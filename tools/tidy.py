#!/usr/bin/env python3
"""Run clang-tidy on the given files, skipping those that cannot have changed.

A file that passed is not analyzed again while everything its result depends on
is the same: its preprocessed source with comments and macro definitions (so
every header it includes), its compile command, the .clang-tidy files and the
clang-tidy version. The record of passes lives in BUILD/tidy-cache.

    tools/tidy.py -p BUILD --clang-tidy NAME FILE...
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def preprocessor_command(command: list[str], compiler: str) -> list[str]:
    """The compile command turned into one that prints the preprocessed source."""
    out = [compiler]
    skip = False
    for argument in command[1:]:
        if skip:
            skip = False
        elif argument in ("-o", "-MT", "-MF"):
            skip = True
        elif argument not in ("-c", "-MD"):
            out.append(argument)
    return [*out, "-E", "-C", "-dD"]


def fingerprint(entry: dict, compiler: str, common: bytes) -> str | None:
    """What the file's result depends on, or None if it cannot be worked out."""
    command = entry.get("arguments") or shlex.split(entry["command"])
    done = subprocess.run(
        preprocessor_command(command, compiler),
        cwd=entry["directory"],
        capture_output=True,
    )
    if done.returncode != 0:
        return None
    digest = hashlib.sha256(common)
    digest.update("\0".join(command).encode())
    digest.update(done.stdout)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-p", dest="build", type=Path, required=True)
    parser.add_argument("--clang-tidy", default="clang-tidy")
    parser.add_argument("files", nargs="+")
    args = parser.parse_args()

    database = json.loads((args.build / "compile_commands.json").read_text())
    entries = {Path(e["file"]).resolve(): e for e in database}
    # clang++-18 beside clang-tidy-18: the preprocessor must see what tidy sees.
    compiler = args.clang_tidy.replace("clang-tidy", "clang++")
    version = subprocess.run([args.clang_tidy, "--version"], check=True, capture_output=True).stdout
    configs = sorted(p for p in ROOT.rglob(".clang-tidy") if "build" not in p.parts)
    common = version + b"".join(p.read_bytes() for p in configs)
    cache = args.build / "tidy-cache"
    cache.mkdir(exist_ok=True)

    def check(name: str) -> tuple[str | None, bool, str]:
        entry = entries.get(Path(name).resolve())
        key = fingerprint(entry, compiler, common) if entry else None
        if key is not None and (cache / key).exists():
            return key, False, ""
        done = subprocess.run(
            [args.clang_tidy, "-p", str(args.build), "--quiet", "--warnings-as-errors=*", name],
            capture_output=True,
            text=True,
        )
        if done.returncode != 0:
            return None, True, done.stdout + done.stderr
        if key is not None:
            (cache / key).touch()
        return key, True, ""

    with concurrent.futures.ThreadPoolExecutor(os.cpu_count()) as pool:
        results = list(pool.map(check, args.files))
    failures = [output for _, _, output in results if output]
    for output in failures:
        print(output, end="")
    analyzed = sum(ran for _, ran, _ in results)
    print(f"clang-tidy: {analyzed} of {len(results)} files analyzed, {len(failures)} failed")
    if failures:
        return 1
    # Forget passes that no file has any more, so the cache stays small.
    live = {key for key, _, _ in results}
    for stamp in cache.iterdir():
        if stamp.name not in live:
            stamp.unlink()
    return 0


if __name__ == "__main__":
    sys.exit(main())
