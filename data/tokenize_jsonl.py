"""Convert a text JSONL file into a uint16 pretraining binary and metadata."""
import argparse
import gzip
import json
import os
from pathlib import Path
import tempfile

import numpy as np

from data.fingerprints import file_digest
from data.output_paths import require_new_output
from model.checkpoint import tokenizer_digest
from training.common import load_tokenizer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--tokenizer", default="tokenizer/tokenizer.json")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    output = Path(args.out)
    metadata = Path(str(output) + ".meta.json")
    if output.suffix != ".bin":
        parser.error("--out must end with .bin")
    require_new_output(output, metadata)
    tokenizer = load_tokenizer(args.tokenizer)
    eos = tokenizer.token_to_id("<|eos|>")
    if eos is None:
        parser.error("tokenizer must contain <|eos|>")
    if max(tokenizer.get_vocab().values(), default=0) >= 65536:
        parser.error("tokenizer IDs exceed uint16")
    opener = gzip.open if args.data.endswith(".gz") else open
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = None
    total = 0
    try:
        with opener(args.data, "rt", encoding="utf-8") as source:
            with tempfile.NamedTemporaryFile(dir=output.parent, delete=False) as stream:
                temp = Path(stream.name)
                for line in source:
                    row = json.loads(line)
                    if row.get("split", "train") != "train":
                        raise ValueError("refusing to tokenize held-out training data")
                    ids = tokenizer.encode(row.get("text", "")).ids + [eos]
                    np.asarray(ids, dtype="<u2").tofile(stream)
                    total += len(ids)
        digest = file_digest(temp)
        os.replace(temp, output)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)
    metadata.write_text(json.dumps({"sha256": digest,
                                    "tokenizer_sha256": tokenizer_digest(args.tokenizer),
                                    "tokens": total}, indent=2), encoding="utf-8")
    print(f"wrote {output}: {total:,} tokens")


if __name__ == "__main__":
    main()
