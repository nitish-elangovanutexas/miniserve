#!/usr/bin/env python3
"""Measures how much Transformers disagrees with itself on the same FP32 weights.

Parity tolerances only mean something against this: the same model, prompts and
precision, run with a different attention implementation or thread count.
Prints a JSON summary.

  measure_reference_spread.py --model ~/models/miniserve/qwen2.5-0.5b-instruct
"""

import argparse
import json
import pathlib

import torch
from dump_reference import PROMPTS, capture
from transformers import AutoTokenizer, Qwen2ForCausalLM


def run(directory: pathlib.Path, prompts: list, attention: str, threads: int) -> list:
    torch.set_num_threads(threads)
    model = Qwen2ForCausalLM.from_pretrained(
        directory, dtype=torch.float32, attn_implementation=attention
    ).eval()
    return [capture(model, torch.tensor([ids])) for ids in prompts]


def relative_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.double() - b.double()).norm() / b.double().norm())


def compare(a: list, b: list) -> dict:
    worst_tensor, worst_relative, worst_logit = "", 0.0, 0.0
    for index, (left, right) in enumerate(zip(a, b, strict=True)):
        for name in left:
            error = relative_l2(left[name], right[name])
            if error > worst_relative:
                worst_tensor, worst_relative = f"p{index}.{name}", error
        worst_logit = max(worst_logit, float((left["logits"] - right["logits"]).abs().max()))
    return {
        "worst_relative_l2": worst_relative,
        "worst_tensor": worst_tensor,
        "worst_logit_error": worst_logit,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=pathlib.Path, required=True)
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    prompts = [tokenizer(text, add_special_tokens=False).input_ids for text in PROMPTS]
    threads = torch.get_num_threads()

    reference = run(args.model, prompts, "eager", threads)
    result = {
        "model": args.model.name,
        "torch": torch.__version__,
        "prompt_tokens": [len(p) for p in prompts],
        "reference": f"eager attention, {threads} threads",
        "sdpa": compare(run(args.model, prompts, "sdpa", threads), reference),
        "one_thread": compare(run(args.model, prompts, "eager", 1), reference),
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
