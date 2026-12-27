#!/usr/bin/env python3
"""Run a command once the machine has been quiet for a while.

    bench/when_quiet.py [--max-wait SECONDS] -- COMMAND...

After --max-wait it runs the command anyway; the reports then say for
themselves that the machine was busy.
"""

from __future__ import annotations

import argparse
import os
import time

import common


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-wait", type=float, default=3 * 3600)
    parser.add_argument("command", nargs="+")
    args = parser.parse_args()
    started = time.monotonic()
    quiet = 0
    # Three half-minutes in a row, so that a pause between bursts does not count.
    while quiet < 3 and time.monotonic() - started < args.max_wait:
        busy = common.cpu_busy(30)
        quiet = quiet + 1 if busy <= common.MAX_BUSY else 0
    waited = time.monotonic() - started
    state = "quiet" if quiet >= 3 else "still busy"
    print(f"machine {state} after waiting {waited:.0f} s", flush=True)
    os.execvp(args.command[0], args.command)


if __name__ == "__main__":
    main()
