#!/usr/bin/env python3
"""Follows README.md, and nothing else, on a clean Ubuntu 24.04 with a fresh clone.

    tools/fresh_clone_test.py [--cpus 0-5] [--script-only]

Clones the committed state of this repository, turns the README's shell blocks
into one script and runs it in a Docker container. Needs Docker and about 8 GB
of downloads. The only changes to the commands: the container is root, so no
sudo; a server is started in the background, waited for and stopped after its
block; and curl fails on an HTTP error.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SERVER = "build/release/apps/miniserve-server"

PRELUDE = """\
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive
cp -r /clone /root/miniserve
cd /root/miniserve

start_server() {
    "$@" >/tmp/server.log 2>&1 &
    SERVER=$!
}
wait_server() {
    for _ in $(seq 900); do
        kill -0 "$SERVER" || { cat /tmp/server.log; exit 1; }
        if bash -c 'exec 3<>/dev/tcp/127.0.0.1/8000' 2>/dev/null; then return; fi
        sleep 1
    done
    cat /tmp/server.log
    exit 1
}
stop_server() {
    if [ -n "${SERVER:-}" ]; then
        kill "$SERVER"
        wait "$SERVER" || true
        SERVER=
    fi
}
curl() { command curl --fail-with-body "$@"; echo; }

apt-get update -qq
"""


def blocks(readme: str) -> list[str]:
    return re.findall(r"^```sh\n(.*?)^```$", readme, re.MULTILINE | re.DOTALL)


def translate(block: str) -> str:
    out, in_server = [], False
    for line in block.splitlines():
        if line.startswith("sudo apt install "):
            line = "apt-get install -y -qq " + line.removeprefix("sudo apt install ")
        if line.startswith(SERVER):
            line, in_server = "start_server " + line, True
        out.append(line)
        if in_server and not line.endswith("\\"):
            out.append("wait_server")
            in_server = False
    return "\n".join([*out, "stop_server", ""])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpus", default="0-5", help="CPUs the container may use")
    parser.add_argument("--script-only", action="store_true", help="print the script and stop")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as work:
        clone = Path(work) / "clone"
        subprocess.run(["git", "clone", "--quiet", str(ROOT), str(clone)], check=True)
        steps = blocks((clone / "README.md").read_text())
        if not steps:
            raise SystemExit("README.md has no shell blocks")
        script = PRELUDE
        for number, block in enumerate(steps, 1):
            script += f"\necho '=== README block {number} of {len(steps)}'\nset -x\n"
            script += translate(block) + "set +x\n"
        script += "\necho '=== every README block ran'\n"
        if args.script_only:
            print(script)
            return
        (Path(work) / "run.sh").write_text(script)
        done = subprocess.run(
            ["docker", "run", "--rm", "--name", "miniserve-fresh-clone",
             "--cpuset-cpus", args.cpus,
             "-v", f"{clone}:/clone:ro", "-v", f"{work}/run.sh:/run.sh:ro",
             "ubuntu:24.04", "bash", "/run.sh"],
            check=False,
        )  # fmt: skip
        raise SystemExit(done.returncode)


if __name__ == "__main__":
    main()
