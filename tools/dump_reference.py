#!/usr/bin/env python3
"""Records what Hugging Face Transformers computes, for the C++ parity tests.

Writes reference.safetensors next to a model: per-layer activations, logits and
a greedy continuation for fixed prompts.

  dump_reference.py --tiny tests/data/generated     # small random models
  dump_reference.py --model ~/models/miniserve/qwen2.5-0.5b-instruct

With --dtype float16 (on a GPU) it writes reference_fp16.safetensors instead:
what Transformers itself computes in FP16, the yardstick for the CUDA backend.
Eager attention forms query-key products before scaling them, which overflows
FP16 for some models; SDPA, Transformers' default, is used for those.
"""

import argparse
import pathlib

import torch
from safetensors.torch import save_file
from transformers import (
    AutoTokenizer,
    Qwen2Config,
    Qwen2ForCausalLM,
)
from transformers.generation.logits_process import (
    RepetitionPenaltyLogitsProcessor,
    TemperatureLogitsWarper,
    TopKLogitsWarper,
    TopPLogitsWarper,
)

GREEDY_STEPS = 64

PROMPTS = [
    "The capital of France is",
    "Explain, step by step, why the sum of the first n odd numbers is a perfect square. "
    "Start with small cases, then give a proof by induction and a picture in words.",
    "Übersetze ins Englische: „Das Wetter ist heute schön.“ 日本語でもお願いします。 🌦️",
    "<|im_start|>system\nYou are terse.<|im_end|>\n<|im_start|>user\nName three primes."
    "<|im_end|>\n<|im_start|>assistant\n",
    "def fibonacci(n):\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n    a, b = 0, 1\n" * 4,
]


def capture(model, ids: torch.Tensor) -> dict:
    """One forward pass, collecting the activations the C++ backend can trace."""
    out = {}
    hooks = []

    def keep(name):
        def hook(_module, _inputs, output):
            value = output[0] if isinstance(output, tuple) else output
            out[name] = value[0].detach().float().cpu().contiguous().clone()

        return hook

    hooks.append(model.model.embed_tokens.register_forward_hook(keep("embed")))
    for index, layer in enumerate(model.model.layers):
        hooks.append(layer.self_attn.register_forward_hook(keep(f"layers.{index}.attn")))
        hooks.append(layer.mlp.register_forward_hook(keep(f"layers.{index}.mlp")))
        hooks.append(layer.register_forward_hook(keep(f"layers.{index}.layer")))
    hooks.append(model.model.norm.register_forward_hook(keep("norm")))
    with torch.no_grad():
        logits = model(ids, use_cache=False).logits[0]
        out["logits"] = logits.float().cpu().contiguous().clone()
    for hook in hooks:
        hook.remove()
    return out


def greedy(model, ids: torch.Tensor, eos: list) -> list:
    produced, past, current = [], None, ids
    with torch.no_grad():
        for _ in range(GREEDY_STEPS):
            result = model(current, cache=past, use_cache=True)
            past = result.past_key_values
            token = int(result.logits[0, -1].argmax())
            if token in eos:
                break
            produced.append(token)
            current = torch.tensor([[token]], device=ids.device)
    return produced


def dump(model, prompts: list, eos: list, path: pathlib.Path) -> None:
    tensors = {}
    for index, ids in enumerate(prompts):
        batch = torch.tensor([ids], device=next(model.parameters()).device)
        prefix = f"p{index}."
        tensors[prefix + "tokens"] = batch[0].cpu().to(torch.int32).contiguous()
        for name, value in capture(model, batch).items():
            if not torch.isfinite(value).all():
                raise SystemExit(f"{prefix}{name} is not finite: no use as a reference")
            tensors[prefix + name] = value
        tensors[prefix + "greedy"] = torch.tensor(greedy(model, batch, eos), dtype=torch.int32)
    save_file(tensors, str(path))
    print(f"wrote {path} ({len(prompts)} prompts)")


def dump_tiny(root: pathlib.Path, name: str, tied: bool) -> None:
    torch.manual_seed(1234)
    config = Qwen2Config(
        vocab_size=320,
        hidden_size=96,
        intermediate_size=224,
        num_hidden_layers=3,
        num_attention_heads=6,
        num_key_value_heads=2,
        tie_word_embeddings=tied,
        eos_token_id=0,
        # Larger than the default so that activations are not all near zero.
        initializer_range=0.15,
    )
    directory = root / name
    directory.mkdir(parents=True, exist_ok=True)
    model = Qwen2ForCausalLM(config)
    with torch.no_grad():
        for parameter in model.parameters():
            if parameter.dim() == 1:  # biases start at zero; make them matter
                parameter.add_(torch.randn_like(parameter) * 0.05)
    # Stored as BF16 like the real checkpoints; both sides then widen to FP32.
    model.to(torch.bfloat16).save_pretrained(directory)
    model = Qwen2ForCausalLM.from_pretrained(
        directory, dtype=torch.float32, attn_implementation="eager"
    ).eval()
    generator = torch.Generator().manual_seed(99)
    prompts = [torch.randint(1, 320, (n,), generator=generator).tolist() for n in (1, 7, 40, 150)]
    dump(model, prompts, [0], directory / "reference.safetensors")


def dump_sampler(path: pathlib.Path) -> None:
    """Filtered distributions from the Transformers logits processors."""
    cases = [
        # temperature, top_k, top_p, repetition_penalty, mean logit
        (1.0, 0, 1.0, 1.0, 0.0),
        (0.7, 20, 0.8, 1.1, 0.0),
        (1.5, 0, 0.95, 1.0, 0.0),
        (0.3, 5, 1.0, 1.3, 0.0),
        (1.0, 50, 0.5, 1.0, 0.0),
        (2.0, 1, 1.0, 1.0, 0.0),
        # The penalty divides positive logits but multiplies negative ones.
        (1.0, 0, 1.0, 1.5, -10.0),
        (1.0, 30, 0.9, 1.5, -10.0),
    ]
    generator = torch.Generator().manual_seed(5)
    tensors = {}
    for index, (temperature, top_k, top_p, penalty, mean) in enumerate(cases):
        logits = torch.randn(1, 500, generator=generator) * 4 + mean
        seen = torch.randint(0, 500, (1, 60), generator=generator)
        scores = logits.clone()
        if penalty != 1.0:
            scores = RepetitionPenaltyLogitsProcessor(penalty)(seen, scores)
        scores = TemperatureLogitsWarper(temperature)(seen, scores)
        if top_k:
            scores = TopKLogitsWarper(top_k)(seen, scores)
        if top_p < 1.0:
            scores = TopPLogitsWarper(top_p)(seen, scores)
        prefix = f"c{index}."
        tensors[prefix + "params"] = torch.tensor([temperature, top_k, top_p, penalty])
        tensors[prefix + "logits"] = logits[0].contiguous()
        tensors[prefix + "seen"] = seen[0].to(torch.int32).contiguous()
        tensors[prefix + "probs"] = torch.softmax(scores, dim=-1)[0].contiguous()
    save_file(tensors, str(path))
    print(f"wrote {path} ({len(cases)} sampler cases)")


def dump_real(directory: pathlib.Path, dtype: str) -> None:
    tokenizer = AutoTokenizer.from_pretrained(directory)
    prompts = [tokenizer(text, add_special_tokens=False).input_ids for text in PROMPTS]

    def load(attention: str):
        model = Qwen2ForCausalLM.from_pretrained(
            directory, dtype=getattr(torch, dtype), attn_implementation=attention
        ).eval()
        return model.to("cuda") if dtype == "float16" else model

    model = load("eager")
    if dtype == "float16" and not all(
        torch.isfinite(capture(model, torch.tensor([ids], device="cuda"))["logits"]).all()
        for ids in prompts
    ):
        print("eager attention overflows in float16; the reference uses sdpa")
        del model
        model = load("sdpa")
    eos = model.generation_config.eos_token_id
    eos = eos if isinstance(eos, list) else [eos]
    name = "reference.safetensors" if dtype == "float32" else "reference_fp16.safetensors"
    dump(model, prompts, eos, directory / name)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--tiny", type=pathlib.Path, help="directory for the small random models")
    group.add_argument("--model", type=pathlib.Path, help="directory of a real model")
    parser.add_argument("--dtype", choices=["float32", "float16"], default="float32")
    args = parser.parse_args()
    if args.tiny:
        dump_tiny(args.tiny, "tiny", tied=True)
        dump_tiny(args.tiny, "tiny-untied", tied=False)
        dump_sampler(args.tiny / "sampler.safetensors")
    else:
        dump_real(args.model, args.dtype)


if __name__ == "__main__":
    main()
