"""Small Korean/English corpus for a scaled-down pilot.

Streams the same pinned sources as full pretraining (FineWeb-2 kor_Hang, FineWeb),
trains a small byte-level BPE with the project's special tokens, and writes uint16
train/validation token files per language. Validation documents are disjoint from
training documents (taken from the start of each shuffled stream).

    python -m experiments.pilot_data --out work/pilot --train-tokens 30000000
"""
import argparse
import json
from pathlib import Path

import numpy as np
from datasets import load_dataset
from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers

from data.filtering import filter_record
from tokenizer.train import SPECIAL

SOURCES = {"ko": ("HuggingFaceFW/fineweb-2", "kor_Hang"), "en": ("HuggingFaceFW/fineweb", "default")}


def texts(lang, seed):
    name, config = SOURCES[lang]
    ds = load_dataset(name, config, split="train", streaming=True).shuffle(seed=seed, buffer_size=10000)
    for row in ds:
        record = filter_record(row)
        if record is not None:
            yield record["text"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("work/pilot"))
    p.add_argument("--train-tokens", type=int, default=30_000_000, help="per language")
    p.add_argument("--val-tokens", type=int, default=1_000_000, help="per language")
    p.add_argument("--tokenizer-bytes", type=int, default=40_000_000, help="per language")
    p.add_argument("--vocab", type=int, default=16384)
    p.add_argument("--seed", type=int, default=20261227)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    streams = {lang: texts(lang, a.seed) for lang in SOURCES}

    # Tokenizer sample: its documents are also kept for training (never for validation).
    sample = {lang: [] for lang in SOURCES}
    for lang, stream in streams.items():
        used = 0
        while used < a.tokenizer_bytes:
            text = next(stream)
            sample[lang].append(text)
            used += len(text.encode("utf-8"))
        print(f"{lang}: tokenizer sample {len(sample[lang]):,} docs", flush=True)
    tok = Tokenizer(models.BPE(unk_token="<|unk|>"))
    tok.normalizer = normalizers.NFC()
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tok.train_from_iterator((t + "\n" for lang in SOURCES for t in sample[lang]), trainers.BpeTrainer(
        vocab_size=a.vocab, special_tokens=SPECIAL + ["<|unk|>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False))
    tok.save(str(a.out / "tokenizer.json"))
    eos = tok.token_to_id("<|eos|>")

    report = {}
    for lang, stream in streams.items():
        def take(source, budget):
            ids, docs = [], 0
            for text in source:
                ids.extend(tok.encode(text).ids)
                ids.append(eos)
                docs += 1
                if len(ids) >= budget:
                    break
            return np.asarray(ids, dtype="<u2"), docs
        # Validation first from fresh documents, then training = tokenizer sample + more stream.
        val, val_docs = take(stream, a.val_tokens)
        train, train_docs = take((t for src in (sample[lang], stream) for t in src), a.train_tokens)
        val.tofile(a.out / f"{lang}-val.bin")
        train.tofile(a.out / f"{lang}-train.bin")
        chars = sum(len(t) for t in sample[lang][:2000])
        toks = sum(len(tok.encode(t).ids) for t in sample[lang][:2000])
        report[lang] = dict(train_tokens=len(train), train_docs=train_docs, val_tokens=len(val),
                            val_docs=val_docs, chars_per_token=round(chars / toks, 3))
        print(lang, report[lang], flush=True)
    (a.out / "data.json").write_text(json.dumps(dict(report, vocab=a.vocab, seed=a.seed), indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
