#!/usr/bin/env python3
"""Drive miniserve-server with the official `openai` client.

With no --model, a small random-weight Qwen2 is written with transformers
beside the test tokenizer, so this runs without downloads. With --draft-model
the server decodes speculatively, and its greedy replies are compared with
those of a server that does not.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import re
import shutil
import subprocess
import tempfile
import time
import urllib.request
import warnings
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import openai

REPO = Path(__file__).resolve().parents[2]


def make_tiny_model(directory: Path) -> None:
    import torch
    from transformers import Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(1)
    config = Qwen2Config(
        vocab_size=264,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=2048,
        eos_token_id=256,
        tie_word_embeddings=True,
    )
    Qwen2ForCausalLM(config).to(torch.float32).save_pretrained(directory)
    shutil.copy(REPO / "tests" / "data" / "tiny_tokenizer.json", directory / "tokenizer.json")


@contextmanager
def server(binary: Path, model: Path, *extra: str) -> Iterator[str]:
    """Runs the server on a free port and yields its base URL."""
    process = subprocess.Popen(
        [str(binary), "--model", str(model), "--port", "0", "--model-name", "m", *extra],
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        assert process.stderr is not None
        line = process.stderr.readline()
        match = re.search(r"listening on (http://[\d.]+:\d+)", line)
        assert match, f"server did not start: {line}{process.stderr.read()}"
        yield match.group(1)
    finally:
        process.terminate()
        assert process.wait(timeout=30) == 0, "server did not stop cleanly"


def ask(client: openai.OpenAI, text: str, **options: object) -> tuple[str, str, int]:
    reply = client.chat.completions.create(
        model="m",
        messages=[{"role": "user", "content": text}],
        temperature=0,
        max_tokens=24,
        **options,  # type: ignore[call-overload]
    )
    assert reply.usage is not None
    return (
        reply.choices[0].message.content or "",
        reply.choices[0].finish_reason,
        reply.usage.completion_tokens,
    )


def ask_streaming(client: openai.OpenAI, text: str) -> tuple[str, str, int]:
    stream = client.chat.completions.create(
        model="m",
        messages=[{"role": "user", "content": text}],
        temperature=0,
        max_tokens=24,
        stream=True,
        stream_options={"include_usage": True},
    )
    content, reason, tokens = "", "", -1
    for chunk in stream:
        if chunk.usage is not None:
            tokens = chunk.usage.completion_tokens
        for choice in chunk.choices:
            content += choice.delta.content or ""
            reason = choice.finish_reason or reason
    return content, reason, tokens


PROMPTS = [f"request number {i}: tell me something" for i in range(8)]


def check(url: str) -> list[tuple[str, str, int]]:
    """Runs every check and returns the replies to PROMPTS."""
    client = openai.OpenAI(base_url=f"{url}/v1", api_key="unused", max_retries=0, timeout=120)
    assert [model.id for model in client.models.list()] == ["m"]
    assert client.models.retrieve("m").id == "m"

    prompts = PROMPTS
    alone = [ask(client, prompt) for prompt in prompts]
    assert any(text for text, _, _ in alone), "every reply was empty"
    for prompt, expected in zip(prompts, alone, strict=True):
        assert ask_streaming(client, prompt) == expected, "streaming differs"
    with concurrent.futures.ThreadPoolExecutor(len(prompts)) as pool:
        together = list(pool.map(lambda p: ask(client, p), prompts))
    assert together == alone, "replies depend on what else is running"
    print(f"chat: {len(prompts)} prompts agree alone, streamed and concurrent")

    completion = client.completions.create(
        model="m", prompt="once upon", temperature=0, max_tokens=12
    )
    pieces = client.completions.create(
        model="m", prompt="once upon", temperature=0, max_tokens=12, stream=True
    )
    assert "".join(c.choices[0].text for c in pieces) == completion.choices[0].text
    seeded = [
        client.completions.create(model="m", prompt="x", seed=5, max_tokens=12).choices[0].text
        for _ in range(2)
    ]
    assert seeded[0] == seeded[1], "a seed does not reproduce"
    print("completions: streamed, seeded")

    full = completion.choices[0].text
    if len(full) > 2:
        stop = full[len(full) // 2]
        cut = client.completions.create(
            model="m", prompt="once upon", temperature=0, max_tokens=12, stop=[stop]
        )
        assert cut.choices[0].text == full[: full.index(stop)]
        assert cut.choices[0].finish_reason == "stop"
        print("stop strings")

    for expected_error, options in (
        (openai.BadRequestError, {"n": 2}),
        (openai.BadRequestError, {"tools": []}),
        (openai.BadRequestError, {"max_tokens": 100_000}),
    ):
        try:
            client.chat.completions.create(
                model="m", messages=[{"role": "user", "content": "a"}], **options
            )
        except expected_error as error:
            assert error.body is not None
        else:
            raise AssertionError(f"accepted {options}")
    try:
        client.completions.create(model="other", prompt="a")
    except openai.NotFoundError:
        pass
    else:
        raise AssertionError("accepted an unknown model")
    print("errors")

    # A stream abandoned part way must be cancelled.
    stream = client.completions.create(
        model="m", prompt="abandoned", max_tokens=1500, stream=True, extra_body={"ignore_eos": True}
    )
    next(iter(stream))
    stream.close()
    deadline = time.monotonic() + 30
    while True:
        with urllib.request.urlopen(f"{url}/metrics") as response:
            metrics = response.read().decode()
        if "\nminiserve_requests_running 0\n" in metrics:
            break
        assert time.monotonic() < deadline, "the abandoned request is still running"
        time.sleep(0.05)
    print("disconnect cancels")
    return alone


def main() -> None:
    # The completions endpoint is old in OpenAI's service, and current here.
    warnings.filterwarnings("ignore", message="deprecated", category=DeprecationWarning)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", type=Path, default=REPO / "build/release/apps/miniserve-server")
    parser.add_argument("--model", type=Path, help="a model directory (default: a tiny one)")
    parser.add_argument("--draft-model", type=Path, help="decode speculatively with this one")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as temporary:
        model = args.model
        if model is None:
            model = Path(temporary)
            make_tiny_model(model)
        draft = [] if args.draft_model is None else ["--draft-model", str(args.draft_model)]
        with server(args.server, model, *draft) as url:
            replies = check(url)
            if draft:
                with urllib.request.urlopen(f"{url}/metrics") as response:
                    metrics = response.read().decode()
                counts = dict(re.findall(r"^miniserve_(\w+_tokens)_total (\d+)$", metrics, re.M))
                print(f"drafted {counts['drafted_tokens']}, kept {counts['accepted_tokens']}")
        if draft:
            with server(args.server, model) as url:
                client = openai.OpenAI(base_url=f"{url}/v1", api_key="unused", timeout=600)
                assert [ask(client, p) for p in PROMPTS] == replies, "the draft changed a reply"
            print("speculative replies equal the plain ones")
    print("openai client: ok")


if __name__ == "__main__":
    main()
