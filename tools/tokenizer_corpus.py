#!/usr/bin/env python3
"""Builds the tokenizer parity corpus and records the reference token ids.

The reference is Hugging Face `tokenizers` running the model's tokenizer.json.
Nothing generated here is committed. Usage:

  tokenizer_corpus.py --model ~/models/miniserve/qwen2.5-0.5b-instruct --out DIR
  build/release/tests/tokenizer_parity MODEL/tokenizer.json DIR/*.bin DIR/*.decode

`--quick` builds a few megabytes for CI; the full corpus is several hundred.
"""

import argparse
import gettext
import pathlib
import random
import struct
import sysconfig

from tokenizers import Tokenizer

BATCH = 2000


def codepoints(stride: int):
    """Every scalar value, alone and in contexts that exercise the split rules."""
    for cp in range(0, 0x110000, stride):
        if 0xD800 <= cp <= 0xDFFF:
            continue
        c = chr(cp)
        yield c
        yield f"a{c}b"
        yield f" {c}{c} x"
        yield f"'{c}1{c}\n{c}"
        yield f"{c}\u0301{c}\u0327"  # followed by combining marks, for NFC


# Characters that interact: case folding, contractions, every kind of space,
# combining marks of several classes, Hangul jamo, composition exclusions.
POOLS = [
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ",
    "0123456789\u00bd\u00b2\u2167\u0663\u4e00",
    " \t\n\r\x0b\x0c\x1c\x85\u00a0\u1680\u2000\u2009\u2028\u202f\u205f\u3000\u200b\ufeff",
    "'\"`.,;:!?-_()[]{}<>|/\\@#$%^&*+=~",
    "'s't're've'm'll'd'S'T'RE\u017f\u212a",
    "\u0300\u0301\u0302\u0308\u030a\u0323\u0327\u0328\u0334\u0338\u0345\u05b0\u0e38\u0f71\u0f72",
    "\u1100\u1161\u11a8\u11a7\u1161\uac00\uac01\u3099\u309a\u304b\u30cf",
    "\u00c0\u00e9\u00f1\u212b\u2126\u0958\u09a1\u09bc\u0b47\u0b3e\u0bc6\u0bbe\u1025\u102e",
    "\U0001d15e\U0001d157\U0001d165\U00011347\U0001133e\U000105d2\U00011935\U00011930\U0001e944",
    "\u4f60\u597d\u4e16\u754c\u043f\u0440\u0438\u0432\u03b1\u03b2\u05d0\u0627\u0905\u0e01",
    "\U0001f600\U0001f468\u200d\U0001f469\U0001f1fa\U0001f1f8\ufe0f",
]
ADDED = ["<|im_start|>", "<|im_end|>", "<|endoftext|>", "<tool_call>", "</tool_call>",
         "<|fim_pad|>", "<|", "|>", "<|im_", "im_end|>"]


def random_texts(count: int, seed: int):
    rng = random.Random(seed)
    for _ in range(count):
        parts = []
        for _ in range(rng.randint(1, 30)):
            kind = rng.random()
            if kind < 0.03:
                parts.append(rng.choice(ADDED))
            elif kind < 0.08:
                cp = rng.randrange(0x110000)
                parts.append(chr(cp) if not 0xD800 <= cp <= 0xDFFF else "\ufffd")
            else:
                pool = rng.choice(POOLS)
                parts.append("".join(rng.choice(pool) for _ in range(rng.randint(1, 4))))
        yield "".join(parts)


def chunks(text: str, rng: random.Random):
    """Cuts a document at arbitrary points, so boundaries fall everywhere."""
    pos = 0
    while pos < len(text):
        size = rng.choice((20, 200, 2000))
        yield text[pos : pos + size]
        pos += size


def translations():
    """Message catalogs installed with the system: prose in many languages."""
    for path in sorted(pathlib.Path("/usr/share").glob("locale*/**/*.mo")):
        try:
            with path.open("rb") as f:
                # The catalog dictionary has no public accessor.
                catalog = getattr(gettext.GNUTranslations(f), "_catalog", {})
        except Exception:  # a damaged or unusual catalog is just skipped
            continue
        text = "\n".join(v for v in catalog.values() if isinstance(v, str))
        if text:
            yield text


def source_code():
    roots = [pathlib.Path(sysconfig.get_paths()["stdlib"]), pathlib.Path("/usr/include")]
    for root in roots:
        for path in sorted(root.rglob("*")):
            if path.suffix in {".py", ".h", ".hpp", ".txt", ".md", ".rst"} and path.is_file():
                try:
                    yield path.read_text(encoding="utf-8")
                except (UnicodeDecodeError, OSError):
                    continue


def wikipedia(directory: pathlib.Path):
    """Article text from any Wikipedia parquet shards placed in `directory`."""
    import pyarrow.parquet

    for path in sorted(directory.glob("*.parquet")):
        for batch in pyarrow.parquet.ParquetFile(path).iter_batches(columns=["text"]):
            yield from batch.column("text").to_pylist()


def transcripts(documents: list, count: int, seed: int):
    rng = random.Random(seed)
    for _ in range(count):
        turns = []
        for turn in range(rng.randint(1, 6)):
            document = rng.choice(documents)
            start = rng.randrange(max(1, len(document) - 300))
            role = "user" if turn % 2 == 0 else "assistant"
            turns.append(f"<|im_start|>{role}\n{document[start:start + 300]}<|im_end|>\n")
        yield "".join(turns)


def write_decode_cases(tokenizer: Tokenizer, path: pathlib.Path, count: int, seed: int) -> None:
    """Random id sequences and the text the reference decodes them to. Random
    ids cut multi-byte characters apart, which exercises the lossy UTF-8 path.
    Records: u32 id_count, i32 ids, u32 text_bytes, text."""
    rng = random.Random(seed)
    size = tokenizer.get_vocab_size()
    # Tokens that are not valid UTF-8 by themselves decode to U+FFFD.
    partial = [i for i in range(size) if "\ufffd" in tokenizer.decode([i])]
    with path.open("wb") as f:
        for _ in range(count):
            ids = [rng.choice(partial) if rng.random() < 0.5 else rng.randrange(size)
                   for _ in range(rng.randint(1, 24))]
            data = tokenizer.decode(ids, skip_special_tokens=False).encode("utf-8")
            f.write(struct.pack(f"<I{len(ids)}i", len(ids), *ids))
            f.write(struct.pack("<I", len(data)) + data)
    print(f"decode: {count} id sequences", flush=True)


class Writer:
    def __init__(self, tokenizer: Tokenizer, out: pathlib.Path):
        self.tokenizer = tokenizer
        self.out = out
        self.total = 0

    def write(self, name: str, texts, limit_bytes: float = float("inf")) -> None:
        path = self.out / f"{name}.bin"
        written = 0
        with path.open("wb") as f:
            batch: list[str] = []

            def flush():
                encodings = self.tokenizer.encode_batch(batch)
                for text, encoding in zip(batch, encodings, strict=True):
                    data = text.encode("utf-8")
                    ids = encoding.ids
                    f.write(struct.pack("<I", len(data)) + data)
                    f.write(struct.pack(f"<I{len(ids)}i", len(ids), *ids))
                batch.clear()

            for text in texts:
                batch.append(text)
                written += len(text.encode("utf-8"))
                if len(batch) >= BATCH:
                    flush()
                if written >= limit_bytes:
                    break
            flush()
        self.total += written
        print(f"{name}: {written / 1e6:.1f} MB of text", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=pathlib.Path, required=True)
    parser.add_argument("--out", type=pathlib.Path, required=True)
    parser.add_argument("--wikipedia", type=pathlib.Path, help="directory of parquet shards")
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    writer = Writer(Tokenizer.from_file(str(args.model / "tokenizer.json")), args.out)
    rng = random.Random(0)
    scale = 0.02 if args.quick else 1.0

    writer.write("codepoints", codepoints(stride=37 if args.quick else 1))
    writer.write("random", random_texts(int(600_000 * scale), seed=1))

    def pieces(documents, seen: list):
        for document in documents:
            if len(seen) < 3000:
                seen.append(document[:5000])
            yield from chunks(document, rng)

    samples: list = []
    writer.write("translations", pieces(translations(), samples), 40e6 * scale)
    writer.write("code", pieces(source_code(), samples), 40e6 * scale)
    if args.wikipedia:
        writer.write("wikipedia", pieces(wikipedia(args.wikipedia), samples), 100e6 * scale)
    writer.write("transcripts", transcripts(samples, int(20_000 * scale), seed=2))
    write_decode_cases(writer.tokenizer, args.out / "ids.decode",
                       int(200_000 * scale), seed=3)
    print(f"total: {writer.total / 1e6:.1f} MB of text")


if __name__ == "__main__":
    main()
