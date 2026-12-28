"""Shared by the benchmark scripts: the machine-wide lock, and a record of the
machine's state so that a disturbed measurement is never reported as clean."""

import contextlib
import fcntl
import hashlib
import json
import os
import pathlib
import platform
import shutil
import subprocess
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
# Other projects on the same machine take this lock around their own benchmarks.
LOCK_PATH = pathlib.Path(os.environ.get(
    "MINISERVE_BENCH_LOCK", pathlib.Path.home() / "projects" / ".benchmark.lock"))
# Above this share of all CPUs in use before or after a measurement, something
# else was running and the numbers are preliminary.
MAX_BUSY = 0.10


def now() -> float:
    """Seconds on the monotonic clock that nothing adjusts, which everything
    timed here uses. time.monotonic is slewed by the time service: on the WSL2
    machine measured it ran 6% fast."""
    return time.clock_gettime(time.CLOCK_MONOTONIC_RAW)


def clock_note(seconds: float = 2.0) -> str:
    """How far time.monotonic is from that clock, for the record."""
    before = (time.monotonic(), now())
    time.sleep(seconds)
    rate = (time.monotonic() - before[0]) / (now() - before[1]) - 1
    return (f"CLOCK_MONOTONIC_RAW (CLOCK_MONOTONIC ran {rate:+.1%} against it "
            "when this was written)")


def cpu_busy(seconds: float = 3.0) -> float:
    """Share of all CPU time spent working over the next `seconds`."""
    def sample() -> tuple:
        fields = [int(x) for x in pathlib.Path("/proc/stat").read_text().split("\n")[0].split()[1:]]
        return fields[3] + fields[4], sum(fields[:8])  # idle + iowait, total

    idle_before, total_before = sample()
    time.sleep(seconds)
    idle_after, total_after = sample()
    return 1.0 - (idle_after - idle_before) / max(1, total_after - total_before)


# The Windows 11 "power mode" setting, which sits on top of the power plan and
# which powercfg does not show.
POWER_MODES = {
    "00000000-0000-0000-0000-000000000000": "Balanced",
    "961cc777-2547-4f9d-8174-7d86181b8a7a": "Best power efficiency",
    "ded574b5-45a0-4f42-8737-46345c09c238": "Best performance",
}


def on_battery(supplies: pathlib.Path = pathlib.Path("/sys/class/power_supply")) -> bool:
    """True if the machine says its mains supply is unplugged (WSL2 passes it
    through). False where there is nothing to ask."""
    mains = [supply / "online" for supply in supplies.glob("*")
             if (supply / "type").read_text().strip() == "Mains"]
    return bool(mains) and all(online.read_text().strip() == "0" for online in mains)


def power_plan() -> str:
    """The Windows power plan and, on AC, power mode when running under WSL."""
    def output(program: str, *arguments: str) -> str:
        path = shutil.which(program)
        if path is None:
            return ""
        return subprocess.run([path, *arguments], capture_output=True, text=True,
                              check=False).stdout.strip()

    text = output("powercfg.exe", "/getactivescheme")
    plan = text[text.rfind("(") + 1:text.rfind(")")] if "(" in text else "unknown"
    overlay = output("reg.exe", "query",
                     r"HKLM\SYSTEM\CurrentControlSet\Control\Power\User\PowerSchemes",
                     "/v", "ActiveOverlayAcPowerScheme").split()
    if overlay and "ActiveOverlayAcPowerScheme" in overlay:
        plan = f"{plan}; power mode on AC: {POWER_MODES.get(overlay[-1], overlay[-1])}"
    return f"{plan}; ON BATTERY" if on_battery() else plan


def environment() -> list:
    """Markdown bullet points describing the machine and the code measured."""
    cpu = next((line.split(":", 1)[1].strip()
                for line in pathlib.Path("/proc/cpuinfo").read_text().splitlines()
                if line.startswith("model name")), platform.processor())

    def output(*command: str) -> str:
        return subprocess.run(command, capture_output=True, text=True, check=True).stdout.strip()

    # Result files of earlier reports do not change what is measured.
    changes = output("git", "status", "--porcelain", "--", ".", ":(exclude)bench/results")
    dirty = " (with uncommitted changes)" if changes else ""
    return [
        f"- Date: {time.strftime('%Y-%m-%d')}",
        f"- Code: `{output('git', 'rev-parse', '--short', 'HEAD')}`{dirty}",
        f"- CPU: {cpu}, {os.cpu_count()} logical CPUs, {platform.system()} {platform.release()}",
        f"- Compiler: {output('c++', '--version').splitlines()[0]}",
        f"- Power plan: {power_plan()}",
        f"- Timed with: {clock_note()}",
    ]


class Session:
    """Collects how busy the machine was around the measurements taken, and
    whether it ran on its battery, which slows it."""

    def __init__(self) -> None:
        self.busy: list = []
        self.battery = False

    def check(self) -> float:
        self.busy.append(cpu_busy())
        self.battery = self.battery or on_battery()
        return self.busy[-1]

    @property
    def preliminary(self) -> bool:
        return self.battery or any(b > MAX_BUSY for b in self.busy)

    def note(self) -> str:
        worst = max(self.busy, default=0.0)
        if self.battery:
            return "**Preliminary:** the machine ran on its battery during these timings."
        if self.preliminary:
            return (f"**Preliminary:** the machine was busy around these timings "
                    f"(up to {worst:.0%} of all CPUs in use by other work).")
        return f"Machine quiet around these timings (at most {worst:.0%} of CPUs busy)."


class Checkpoint:
    """The finished steps of a long report, so that one that is stopped part way
    carries on. Steps are dropped when `key` changes: it must cover everything
    that could change a result. finish() ends the run: without it, running a
    finished report again would repeat its old figures under a new date."""

    def __init__(self, path: pathlib.Path, key: dict) -> None:
        self.path = path
        self.key = key
        saved = json.loads(path.read_text()) if path.exists() else {}
        self.steps: dict = saved.get("steps", {}) if saved.get("key") == key else {}

    def finish(self) -> None:
        """Call once the report is written, so that the next run measures again."""
        self.path.unlink(missing_ok=True)

    def step(self, name: str, compute):
        """The saved result of step `name`, computing and saving it if needed.
        The result must survive JSON."""
        if name in self.steps:
            print(f"= {name}: from {self.path.name}", flush=True)
        else:
            self.steps[name] = compute()
            partial = self.path.with_suffix(".partial")
            partial.write_text(json.dumps({"key": self.key, "steps": self.steps}))
            partial.replace(self.path)
        return self.steps[name]

    def timed(self, session: "Session", name: str, compute):
        """As step(), for a measurement: how busy the machine was just after it
        is kept with the result and counted in this session."""
        saved = self.step(name, lambda: {
            "result": compute(), "busy": cpu_busy(), "battery": on_battery()})
        session.busy.append(saved["busy"])
        session.battery = session.battery or saved.get("battery", False)
        return saved["result"]


def uncommitted() -> str:
    """SHA-256 of what differs from HEAD, apart from the reports being written,
    for a checkpoint key that a commit alone would not cover."""
    def git(*arguments: str) -> bytes:
        return subprocess.run(["git", *arguments], cwd=ROOT, check=True,
                              capture_output=True).stdout

    total = hashlib.sha256(git("diff", "HEAD", "--", ".", ":(exclude)bench/results"))
    for name in git("ls-files", "-z", "--others", "--exclude-standard").split(b"\0"):
        if name:
            total.update(name + b"\0" + (ROOT / os.fsdecode(name)).read_bytes())
    return total.hexdigest()


def digest(*paths: pathlib.Path) -> str:
    """SHA-256 over the files' contents, for a checkpoint key."""
    total = hashlib.sha256()
    for path in paths:
        with path.open("rb") as file:
            total.update(hashlib.file_digest(file, "sha256").digest())
    return total.hexdigest()


@contextlib.contextmanager
def timing_session():
    """Holds the benchmark lock for the duration of a block of measurements."""
    LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
    with LOCK_PATH.open("a") as lock:
        print(f"waiting for {LOCK_PATH.name}", flush=True)
        fcntl.flock(lock, fcntl.LOCK_EX)
        session = Session()
        session.check()
        try:
            yield session
        finally:
            session.check()
