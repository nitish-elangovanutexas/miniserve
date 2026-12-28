"""An open-loop load generator for OpenAI-compatible completion servers.

Requests are sent at fixed times whether or not earlier ones have finished,
with prompts given as token ids so that every server computes the same thing.
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import os
import random
import re
import subprocess
import time
import urllib.request
from collections.abc import Iterator
from pathlib import Path

import openai
from common import now


@dataclasses.dataclass(frozen=True)
class Spec:
    at: float  # seconds after the start at which to send it
    prompt: list[int]
    max_tokens: int
    client: str = "load"
    ignore_eos: bool = True  # run to max_tokens whatever the model says
    temperature: float = 0.0


@dataclasses.dataclass
class Result:
    spec: Spec
    sent: float = 0.0
    first: float = 0.0  # when the first text arrived
    last: float = 0.0
    tokens: int = 0
    text: str = ""
    gaps: list[float] = dataclasses.field(default_factory=list)  # between pieces of text
    error: str = ""

    @property
    def ttft(self) -> float:
        return self.first - self.sent

    @property
    def latency(self) -> float:
        return self.last - self.sent

    @property
    def per_token(self) -> float:
        """Mean time between output tokens."""
        return (self.last - self.first) / max(1, self.tokens - 1)


async def _one(client: openai.AsyncOpenAI, model: str, spec: Spec, start: float) -> Result:
    result = Result(spec)
    while (wait := start + spec.at - now()) > 0:  # the loop sleeps by another clock
        await asyncio.sleep(wait)
    result.sent = now()
    try:
        stream = await client.completions.create(
            model=model,
            prompt=spec.prompt,
            max_tokens=spec.max_tokens,
            temperature=spec.temperature,
            seed=0,
            stream=True,
            stream_options={"include_usage": True},
            user=spec.client,
            extra_body={"ignore_eos": spec.ignore_eos},
        )
        async for chunk in stream:
            arrived = now()
            if chunk.usage is not None:
                result.tokens = chunk.usage.completion_tokens
            for choice in chunk.choices:
                if not choice.text:
                    continue
                if result.first:
                    result.gaps.append(arrived - result.last)
                else:
                    result.first = arrived
                result.last = arrived
                result.text += choice.text
    except openai.APIError as error:
        result.error = f"{type(error).__name__}: {error}"
    if not result.first:
        result.first = result.last = now()
    return result


def run(url: str, model: str, specs: list[Spec]) -> list[Result]:
    """Sends every request at its time and returns once all have ended."""

    async def main() -> list[Result]:
        async with openai.AsyncOpenAI(
            base_url=f"{url}/v1", api_key="unused", max_retries=0, timeout=3600
        ) as client:
            start = now() + 0.05
            return await asyncio.gather(*(_one(client, model, s, start) for s in specs))

    return asyncio.run(main())


def poisson_times(count: int, per_second: float, seed: int) -> list[float]:
    rng = random.Random(seed)
    at, out = 0.0, []
    for _ in range(count):
        out.append(at)
        at += rng.expovariate(per_second)
    return out


def percentile(values: list[float], q: float) -> float:
    """Linear interpolation between the closest ranks; q in [0, 100]."""
    ordered = sorted(values)
    if not ordered:
        return float("nan")
    at = (len(ordered) - 1) * q / 100
    low = int(at)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (at - low)


class Server:
    """A running server process and what it used."""

    def __init__(self, url: str, process: subprocess.Popen[str]) -> None:
        self.url = url
        self.process = process

    def peak_rss_bytes(self) -> int:
        status = Path(f"/proc/{self.process.pid}/status").read_text()
        match = re.search(r"VmHWM:\s+(\d+) kB", status)
        assert match
        return int(match.group(1)) * 1024

    def metric(self, name: str) -> float:
        with urllib.request.urlopen(f"{self.url}/metrics") as response:
            text = response.read().decode()
        match = re.search(rf"^{name} (\S+)$", text, re.MULTILINE)
        assert match, name
        return float(match.group(1))


@contextlib.contextmanager
def miniserve(binary: Path, model: Path, arguments: list[str]) -> Iterator[Server]:
    """Starts miniserve-server on a free port, with the model named "m"."""
    log = Path(os.environ.get("MINISERVE_SERVER_LOG", os.devnull))
    process = subprocess.Popen(
        [str(binary), "--model", str(model), "--port", "0", "--model-name", "m", *arguments],
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        assert process.stderr is not None
        line = process.stderr.readline()
        match = re.search(r"listening on (http://[\d.]+:\d+)", line)
        if not match:
            log.write_text(line + process.stderr.read())
            raise RuntimeError(f"server did not start: {line}")
        yield Server(match.group(1), process)
    finally:
        process.terminate()
        process.wait(timeout=60)


@contextlib.contextmanager
def llama(binary: Path, gguf: Path, port: int, arguments: list[str]) -> Iterator[Server]:
    """Starts llama-server, with the model named "m", and waits until it is ready."""
    log = Path(os.environ.get("MINISERVE_SERVER_LOG", os.devnull))
    url = f"http://127.0.0.1:{port}"
    with log.open("w") as sink:
        process = subprocess.Popen(
            [
                str(binary),
                "-m",
                str(gguf),
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
                "--alias",
                "m",
                *arguments,
            ],
            stdout=sink,
            stderr=sink,
            text=True,
        )
        try:
            deadline = now() + 600
            while True:
                if process.poll() is not None:
                    raise RuntimeError(f"llama-server exited with {process.returncode}")
                try:
                    with urllib.request.urlopen(f"{url}/health") as response:
                        if response.status == 200:
                            break
                except OSError:  # not listening yet, or still loading (503)
                    pass
                if now() > deadline:
                    raise RuntimeError("llama-server was not ready after 600 s")
                time.sleep(0.2)
            yield Server(url, process)
        finally:
            process.terminate()
            process.wait(timeout=60)
