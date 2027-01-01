"""Verify model and tokenizer identity before loading training or serving artifacts."""
import hashlib
import json
from pathlib import Path

import torch

from .config import ModelConfig


def tokenizer_digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_checkpoint(path, *, expected=None, tokenizer=None):
    path = Path(path)
    if path.is_dir() and not (path / "config.json").is_file():
        candidates = [path / name for name in ("model.pth", "model.pt") if (path / name).is_file()]
        if not candidates:
            raise FileNotFoundError(f"No config.json, model.pth or model.pt in {path}")
        path = candidates[0]
    if path.is_dir():
        from safetensors.torch import load_file
        meta = json.loads((path / "config.json").read_text(encoding="utf-8"))
        shape = meta.get("model", {key: meta[key] for key in ModelConfig.__dataclass_fields__ if key in meta})
        if "router_top_k" in meta:
            shape["top_k"] = meta["router_top_k"]
        identity = meta.get("model_type") if "model" in meta else ModelConfig.from_dict(shape).model_type
        state = dict(config=shape, model_type=meta.get("native_model_type", identity),
                     tokenizer_sha256=meta.get("tokenizer_sha256"))
        if tokenizer is None and (path / "tokenizer.json").is_file():
            tokenizer = path / "tokenizer.json"
    else:
        state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    config = ModelConfig.from_dict(state["config"])
    if expected is not None and config != expected:
        raise ValueError("checkpoint architecture does not match the selected training config")
    identity = state.get("model_type", config.model_type)
    if identity != config.model_type and not (
        identity == "aether_custom" and config.model_type != "aether_custom" and config.check_token_id >= 0
    ):
        raise ValueError("checkpoint model_type conflicts with its architecture")
    fingerprint = state.get("tokenizer_sha256")
    if tokenizer is not None and fingerprint and tokenizer_digest(tokenizer) != fingerprint:
        raise ValueError("tokenizer does not match the checkpoint")
    if path.is_dir():
        index = path / "model.safetensors.index.json"
        if index.is_file():
            mapping = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
            weights = {}
            for name in sorted(set(mapping.values())):
                if Path(name).name != name or Path(name).is_absolute():
                    raise ValueError("weight shard must be inside the checkpoint directory")
                # Hub snapshots legitimately symlink files into the shared blob cache.
                shard = path / name
                part = load_file(str(shard), device="cpu")
                if set(weights) & set(part):
                    raise ValueError("duplicate tensors in checkpoint shards")
                weights.update(part)
            if set(weights) != set(mapping):
                raise ValueError("checkpoint shard index does not match tensors")
        else:
            weights = load_file(str(path / "model.safetensors"), device="cpu")
        state["state_dict"] = {key.removeprefix("model."): value for key, value in weights.items()}
    # FSDP requires parameters to have at least one dimension. Older
    # experimental checkpoints stored this single weight as a scalar.
    weight = state["state_dict"].get("verifier_match_weight")
    if weight is not None and weight.ndim == 0:
        state["state_dict"]["verifier_match_weight"] = weight.reshape(1)
    return state
