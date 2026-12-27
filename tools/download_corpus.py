#!/usr/bin/env python3
"""Downloads pinned Wikipedia shards for the tokenizer parity corpus.

About 500 MB into MINISERVE_CORPUS_DIR (default ~/models/miniserve/corpus).
The text is CC BY-SA and is used only as test input; it is not redistributed.
"""

import os
import pathlib

from download_model import download

REVISION = "b04c8d1ceb2f5cd4588862100d08de323dccfbaa"

# (language, path in the dataset, sha256)
SHARDS = [
    ("simple", "20231101.simple/train-00000-of-00001.parquet",
     "31bded16768a47c286becd292079122f5d7d4397a17b87d4250a00ccd581e6f0"),
    ("hi", "20231101.hi/train-00001-of-00002.parquet",
     "6ea66949ce2be6be06059370816f778d97f31b263f8b235d805a445dc0584d20"),
    ("th", "20231101.th/train-00002-of-00003.parquet",
     "ab3e7511b888f3829331546fdec2f399d47f1538ce72462bc945328857a3e685"),
    ("ko", "20231101.ko/train-00002-of-00003.parquet",
     "5e16f59e25871042fcd2bb1ca8540085e02a4a88177df95447aefe9420e2be64"),
]


def main() -> None:
    configured = os.environ.get("MINISERVE_CORPUS_DIR")
    directory = (pathlib.Path(configured) if configured
                 else pathlib.Path.home() / "models" / "miniserve" / "corpus")
    directory.mkdir(parents=True, exist_ok=True)
    for language, path, checksum in SHARDS:
        url = ("https://huggingface.co/datasets/wikimedia/wikipedia/resolve/"
               f"{REVISION}/{path}")
        download(url, directory / f"{language}.parquet", checksum)


if __name__ == "__main__":
    main()
