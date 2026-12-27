#!/usr/bin/env python3
"""Downloads the held-out text used to judge quantization quality: the test split
of WikiText-2 (CC BY-SA), at a pinned revision, as one UTF-8 file at
MINISERVE_MODEL_DIR/eval/wikitext2-test.txt. Needs pyarrow (see requirements).
"""

import pyarrow.parquet
from download_model import download, model_root

URL = ("https://huggingface.co/datasets/Salesforce/wikitext/resolve/"
       "b08601e04326c79dfdd32d625aee71d232d685c3/"
       "wikitext-2-raw-v1/test-00000-of-00001.parquet")
SHA256 = "5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91"


def main() -> None:
    directory = model_root() / "eval"
    directory.mkdir(parents=True, exist_ok=True)
    table_path = directory / "wikitext2-test.parquet"
    download(URL, table_path, SHA256)
    table = pyarrow.parquet.read_table(table_path)
    text = "".join(table.column("text").to_pylist())
    target = directory / "wikitext2-test.txt"
    target.write_text(text, encoding="utf-8")
    print(f"wrote    {target.name}: {len(text.encode())} bytes")


if __name__ == "__main__":
    main()
