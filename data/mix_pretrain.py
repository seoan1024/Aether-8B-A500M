"""Prepare balanced Korean/English data with restartable uint16 output shards."""
import argparse
import gzip
import hashlib
from itertools import islice
import json
import os
from pathlib import Path
import time

from datasets import load_dataset
from huggingface_hub import HfApi
import numpy as np
from tqdm import tqdm

from data.filtering import filter_record
from data.output_paths import require_new_output
from training.batch import positive
from training.common import load_tokenizer

SOURCES = {"ko": ["HuggingFaceFW/fineweb-2", "kor_Hang"], "en": ["HuggingFaceFW/fineweb", "default"]}


def encoded_rows(source, skip, tok):
    # Replay the pinned shuffle, skipping raw rows without re-tokenizing them.
    source = iter(source)
    if sum(1 for _ in islice(source, skip)) != skip:
        raise RuntimeError("source ended before the saved position")
    numbered = enumerate(source, start=skip + 1)
    while raw := list(islice(numbered, 64)):
        rows = [(i, row) for i, doc in raw if (row := filter_record(doc)) is not None]
        if rows:
            encoded = tok.encode_batch([row["text"] for _, row in rows])
            for (i, row), enc in zip(rows, encoded):
                ids = enc.ids
                if ids:
                    yield i, row, ids


def publish(path, manifest):
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tokenizer", default="tokenizer/tokenizer.json")
    p.add_argument("--tokens-per-language", type=positive, default=49_128_000_001)
    p.add_argument("--out", type=Path, default=Path("work/pretrain-mix.bin"))
    p.add_argument("--seed", type=int, default=20261227)
    p.add_argument("--shard-tokens", type=positive, help="approximate tokens per binary shard")
    p.add_argument("--resume", action="store_true", help="reuse published binary shards")
    a = p.parse_args()
    binary = a.out.suffix == ".bin"
    if (a.shard_tokens and not binary) or (a.resume and not a.shard_tokens):
        p.error("resuming requires --shard-tokens and a .bin output")
    tok = load_tokenizer(a.tokenizer)
    eos = tok.token_to_id("<|eos|>")
    if eos is None or (binary and max(tok.get_vocab().values(), default=0) >= 65536):
        p.error("need an EOS token and at most 65536 vocabulary entries for uint16")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    path = Path(str(a.out) + ".manifest.json")
    if not a.resume or not path.exists():
        require_new_output(path, a.out)
        if a.shard_tokens:
            require_new_output(*a.out.parent.glob(f"{a.out.stem}-*.bin"))
    settings = dict(datasets=SOURCES, split="train", seed=a.seed, target_tokens_each=a.tokens_per_language,
                    tokenizer_sha256=hashlib.sha256(Path(a.tokenizer).read_bytes()).hexdigest(),
                    shard_tokens=a.shard_tokens)
    if a.resume and path.exists():
        state = json.loads(path.read_text(encoding="utf-8"))
        if any(state.get(k) != v for k, v in settings.items()):
            p.error("data sources, tokenizer, seed, target and shard size must match the manifest")
        for part in state["shards"]:
            if (path.parent / part["file"]).stat().st_size != 2 * part["tokens"]:
                p.error(f"wrong size for {part['file']}")
        if state["complete"]:
            print(f"Reusing {path}")
            return
    else:
        api = HfApi()
        state = dict(settings, tokenizer=a.tokenizer, output=str(a.out), complete=False, shards=[],
                     dataset_revisions={name: api.dataset_info(name).sha for name, _ in SOURCES.values()},
                     documents=dict.fromkeys(SOURCES, 0), raw_rows=dict.fromkeys(SOURCES, 0),
                     actual_tokens_including_eos=dict.fromkeys(SOURCES, 0), elapsed_seconds=0,
                     dedup="upstream per language, local normalization and quality filters only")
        if a.shard_tokens:
            publish(path, state)

    started = time.monotonic()
    elapsed = state["elapsed_seconds"]
    counts = state["actual_tokens_including_eos"]
    streams = {}
    for lang, (name, config) in SOURCES.items():
        ds = load_dataset(name, config, split="train", streaming=True,
                          revision=state["dataset_revisions"][name], trust_remote_code=False)
        streams[lang] = encoded_rows(ds.shuffle(seed=a.seed, buffer_size=10000), state["raw_rows"][lang], tok)

    target = a.tokens_per_language
    with tqdm(total=target, initial=counts["ko"], desc="Korean", unit="tok") as ko, \
         tqdm(total=target, initial=counts["en"], desc="English", unit="tok") as en:
        bars = {"ko": ko, "en": en}
        while min(counts.values()) < target:
            part = a.out
            if a.shard_tokens:
                part = a.out.with_name(f"{a.out.stem}-{len(state['shards']):05d}.bin")
            tmp = Path(str(part) + ".tmp")
            size = 0
            digest = hashlib.sha256() if binary else None
            with (tmp.open("wb") if binary else gzip.open(tmp, "wt", encoding="utf-8", compresslevel=3)) as f:
                while min(counts.values()) < target and (not a.shard_tokens or size < a.shard_tokens):
                    lang = min(counts, key=counts.get)
                    try:
                        index, row, ids = next(streams[lang])
                    except StopIteration:
                        raise RuntimeError(f"{lang} source ended at {counts[lang]:,} tokens before target") from None
                    if binary:
                        payload = np.asarray(ids + [eos], dtype="<u2").tobytes()
                        f.write(payload)
                        digest.update(payload)
                    else:
                        doc = dict(text=row["text"], doc_id=row["doc_id"], language=lang)
                        f.write(json.dumps(doc, ensure_ascii=False) + "\n")
                    n = len(ids) + 1
                    size += n
                    counts[lang] += n
                    state["raw_rows"][lang] = index
                    state["documents"][lang] += 1
                    bars[lang].update(n)
            os.replace(tmp, part)
            if binary:
                state["shards"].append(dict(file=part.name, tokens=size, sha256=digest.hexdigest()))
            state["complete"] = min(counts.values()) >= target
            state["elapsed_seconds"] = round(elapsed + time.monotonic() - started, 1)
            publish(path, state)
    print(f"Prepared {counts} tokens, manifest: {path}")


if __name__ == "__main__":
    main()
