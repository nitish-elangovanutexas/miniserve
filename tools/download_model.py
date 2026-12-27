#!/usr/bin/env python3
"""Downloads the pinned models into MINISERVE_MODEL_DIR (default ~/models/miniserve).

Standard library only. Resumes partial downloads and verifies SHA-256.
"""

import argparse
import hashlib
import os
import pathlib
import sys
import time
import urllib.error
import urllib.request

# Files that are identical in both repositories.
GENERATION_CONFIG_SHA256 = "e558847a8b4402616f1273797b015104dc266fe4b520056fca88823ba8f8ebe6"
TOKENIZER_CONFIG_SHA256 = "5b5d4f65d0acd3b2d56a35b56d374a36cbc1c8fa5cf3b3febbbfabf22f359583"

# name -> (repository, pinned revision, {file: sha256})
MODELS = {
    "qwen2.5-0.5b-instruct": (
        "Qwen/Qwen2.5-0.5B-Instruct",
        "7ae557604adf67be50417f59c2c2f167def9a775",
        {
            "config.json": "18e18afcaccafade98daf13a54092927904649e1dd4eba8299ab717d5d94ff45",
            "generation_config.json": GENERATION_CONFIG_SHA256,
            "tokenizer_config.json": TOKENIZER_CONFIG_SHA256,
            "tokenizer.json": "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539",
            "model.safetensors": "fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe",
        },
    ),
    "qwen2.5-1.5b-instruct": (
        "Qwen/Qwen2.5-1.5B-Instruct",
        "989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
        {
            "config.json": "98d2ff8cc47488d08a2b0b3acf4eb99ef210779b42bd48605f6b8e36acdbf670",
            "generation_config.json": GENERATION_CONFIG_SHA256,
            "tokenizer_config.json": TOKENIZER_CONFIG_SHA256,
            "tokenizer.json": "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539",
            "model.safetensors": "dd924a11b4c220f385b51ffa522daea7c9f3d850e31b162bb5661df483c6d3ee",
        },
    ),
}


def model_root() -> pathlib.Path:
    configured = os.environ.get("MINISERVE_MODEL_DIR")
    return pathlib.Path(configured) if configured else pathlib.Path.home() / "models" / "miniserve"


def sha256_of(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def fetch(url: str, part: pathlib.Path) -> None:
    """Appends to `part` until the server reports the file is complete."""
    have = part.stat().st_size if part.exists() else 0
    request = urllib.request.Request(url, headers={"User-Agent": "miniserve-download"})
    if have:
        request.add_header("Range", f"bytes={have}-")
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            mode = "ab" if response.status == 206 else "wb"
            expected = response.headers.get("Content-Length")
            written = 0
            with part.open(mode) as out:
                while chunk := response.read(1 << 20):
                    out.write(chunk)
                    written += len(chunk)
            if expected is not None and written < int(expected):
                raise ConnectionError("connection closed early")
    except urllib.error.HTTPError as error:
        if error.code != 416:  # 416: the part file is already complete
            raise


def download(url: str, target: pathlib.Path, checksum: str, attempts: int = 100) -> None:
    if target.exists() and sha256_of(target) == checksum:
        print(f"ok       {target.name}")
        return
    part = target.with_name(target.name + ".part")
    for attempt in range(1, attempts + 1):
        try:
            fetch(url, part)
            break
        except (OSError, urllib.error.URLError) as error:
            if attempt == attempts:
                raise
            size = part.stat().st_size if part.exists() else 0
            print(f"retry    {target.name} at {size} bytes: {error}", flush=True)
            time.sleep(5)
    actual = sha256_of(part)
    if actual != checksum:
        part.unlink()
        sys.exit(f"checksum mismatch for {target.name}: got {actual}")
    part.replace(target)
    print(f"fetched  {target.name}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="*", default=["qwen2.5-0.5b-instruct"],
                        choices=[*MODELS, []], help="default: the 0.5B")
    parser.add_argument("--tokenizer-only", action="store_true",
                        help="skip the weights (enough for tokenizer tests)")
    args = parser.parse_args()
    for name in args.models or ["qwen2.5-0.5b-instruct"]:
        repository, revision, files = MODELS[name]
        directory = model_root() / name
        directory.mkdir(parents=True, exist_ok=True)
        for filename, checksum in files.items():
            if args.tokenizer_only and filename == "model.safetensors":
                continue
            url = f"https://huggingface.co/{repository}/resolve/{revision}/{filename}"
            download(url, directory / filename, checksum)


if __name__ == "__main__":
    main()
