#!/usr/bin/env python3
"""Writes tests/data/tokenizer_cases.json: hand-picked inputs with the ids, decoded
text and chat-template output of the reference libraries. The file is committed,
so these cases run without Python.

  tokenizer_cases.py --model ~/models/miniserve/qwen2.5-0.5b-instruct
"""

import argparse
import json
import pathlib

from tokenizers import Tokenizer
from transformers import AutoTokenizer

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUTPUT = ROOT / "tests" / "data" / "tokenizer_cases.json"

TEXTS = [
    "",
    "Hello, world!",
    "The quick brown fox jumps over the lazy dog.",
    "I'm sure you'll see it's what they've said we'd do; aren't you?",
    "I'M SURE YOU'LL SEE IT'S",
    "a'\u017f b'\u017f",
    "3.14159 and 1,000,000 or 2\u2075",
    "    def f(x):\n        return x**2  # square\n\n\n",
    "trailing spaces   ",
    "a  b   c \n d \r\n\r\n e\t\tf",
    "\u00a0non\u00a0breaking\u3000ideographic\u2028line\x85next\x1cfs\u200bzwsp",
    "caf\u00e9 cafe\u0301 \u212b \u2126 \u0958 \u1100\u1161\u11a8 \uac00\u11a8",
    "\U000105d2\u0307 \U00011935\U00011930 \U00011347\U0001133e a\u0897\u0316",
    "\u4f60\u597d\uff0c\u4e16\u754c\uff01 \u3053\u3093\u306b\u3061\u306f \uc548\ub155",
    "\u041f\u0440\u0438\u0432\u0435\u0442 \u0645\u0631\u062d\u0628\u0627 \u05e9\u05dc\u05d5\u05dd",
    "\U0001f600\U0001f468\u200d\U0001f469\u200d\U0001f467 "
    "\U0001f1fa\U0001f1f8 \U0001f44d\U0001f3fd",
    "\U000323b0 \U00031350 \U00013460 \ue000 \U000e0001 \uffff",
    "<|im_start|>user\nhi<|im_end|>\n<|endoftext|><tool_call></tool_call><|not_a_token|>",
    "<<|im_end|>>|<|fim_pad|<|fim_pad|>",
    "https://example.com/a_b?c=d&e=%20#f",
    "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
]

CONVERSATIONS = [
    [{"role": "user", "content": "What is 2+2?"}],
    [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hi"},
     {"role": "assistant", "content": "Hello."}, {"role": "user", "content": "Bye \U0001f44b"}],
    [{"role": "user", "content": ""}, {"role": "system", "content": "late system turn"}],
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=pathlib.Path, required=True)
    args = parser.parse_args()

    raw = Tokenizer.from_file(str(args.model / "tokenizer.json"))
    wrapped = AutoTokenizer.from_pretrained(args.model)

    cases = []
    for text in TEXTS:
        ids = raw.encode(text).ids
        # What applications call must agree with the library the corpus uses.
        assert wrapped(text, add_special_tokens=False).input_ids == ids, repr(text)
        decoded = raw.decode(ids, skip_special_tokens=False)
        cases.append({"text": text, "ids": ids, "decoded": decoded})

    chats = []
    for messages in CONVERSATIONS:
        for generation in (True, False):
            chats.append({
                "messages": messages,
                "add_generation_prompt": generation,
                "text": wrapped.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=generation),
            })

    OUTPUT.write_text(json.dumps({"encode": cases, "chat": chats}, indent=1) + "\n")
    print(f"wrote {OUTPUT.name}: {len(cases)} texts, {len(chats)} conversations")


if __name__ == "__main__":
    main()
