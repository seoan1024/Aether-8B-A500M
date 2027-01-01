"""Streaming fingerprints for training inputs and binary provenance."""
import hashlib
import json
from pathlib import Path

import numpy as np


def file_digest(path, *, uint16_vocab=None):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while chunk := stream.read(8 * 1024 * 1024):
            digest.update(chunk)
            if uint16_vocab is not None:
                if len(chunk) % 2 or np.frombuffer(chunk, dtype="<u2").max(initial=0) >= uint16_vocab:
                    raise ValueError(f"invalid uint16 token IDs in {path}")
    return digest.hexdigest()


def training_fingerprint(path, vocab_size, tokenizer_sha256, *, allow_unverified=False):
    path = Path(path)
    if path.name.endswith(".manifest.json"):
        manifest = json.loads(path.read_text(encoding="utf-8"))
        if not manifest.get("complete") or manifest.get("tokenizer_sha256") != tokenizer_sha256:
            raise ValueError("manifest is incomplete or tokenizer does not match")
        parts = []
        for part in manifest["shards"]:
            name = part["file"]
            if Path(name).name != name or Path(name).is_absolute():
                raise ValueError("shard must be inside the manifest directory")
            shard = path.parent / name
            if shard.stat().st_size != part["tokens"] * 2:
                raise ValueError(f"wrong shard size: {shard}")
            digest = file_digest(shard, uint16_vocab=vocab_size)
            if part.get("sha256") and part["sha256"] != digest:
                raise ValueError(f"shard checksum mismatch: {shard}")
            parts.append((name, digest))
        return hashlib.sha256(json.dumps([file_digest(path), parts]).encode()).hexdigest()
    if path.suffix == ".bin":
        digest = file_digest(path, uint16_vocab=vocab_size)
        sidecar = Path(str(path) + ".meta.json")
        if sidecar.is_file():
            meta = json.loads(sidecar.read_text(encoding="utf-8"))
            if meta.get("tokenizer_sha256") != tokenizer_sha256 or meta.get("sha256") != digest:
                raise ValueError("binary data or tokenizer does not match its metadata")
        elif not allow_unverified:
            raise ValueError("binary data needs .bin.meta.json; use --allow-unverified-data only for trusted legacy files")
        return digest
    return file_digest(path)
