"""Scaled-down pretraining pilot: Aether MoE vs a dense model with the same active FFN width.

Uses the production model, optimizer grouping and LR schedule on one GPU. Reports held-out
loss per language, expert traffic and throughput.

    python -m experiments.pilot_train --arch moe --out work/pilot/moe
    python -m experiments.pilot_train --arch dense --out work/pilot/dense
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from model import Aether8B, ModelConfig
from model.parameter_count import count
from training.common import build_optimizer, decay_names
from training.schedule import lr_at

# Shape ratios follow the 8B profile: expert width ~0.45 x hidden, shared width = hidden,
# GQA with head_dim 128. The dense model runs one always-selected FFN of the same
# total active width (shared 512 + 448 = shared 512 + 2 x 224).
BASE = dict(hidden_size=512, num_layers=8, num_attention_heads=4, num_key_value_heads=1, head_dim=128,
            shared_intermediate_size=512, embedding_rank=512, max_position_embeddings=2048)
ARCHS = {
    "moe": dict(num_experts=64, top_k=2, expert_intermediate_size=224),
    "dense": dict(num_experts=1, top_k=1, expert_intermediate_size=448),
}


def windows(path, seq):
    data = np.memmap(path, dtype="<u2", mode="r")
    n = (len(data) - 1) // (seq - 1)
    return data, n


def batch_from(data, starts, seq, device):
    rows = np.stack([data[s:s + seq] for s in starts]).astype(np.int64)
    return torch.from_numpy(rows).to(device, non_blocking=True)


@torch.no_grad()
def evaluate(model, val, seq, device, limit=None, batch=32):
    model.eval()
    result = {}
    for lang, (data, n) in val.items():
        n = n if limit is None else min(n, limit)
        total = tokens = 0.0
        for i in range(0, n, batch):
            ids = batch_from(data, [j * (seq - 1) for j in range(i, min(n, i + batch))], seq, device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model(ids, labels=ids, return_logits=False)["loss"]
            size = ids.numel() - ids.size(0)
            total += loss.item() * size
            tokens += size
        result[lang] = total / tokens
    model.train()
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--arch", choices=ARCHS, required=True)
    p.add_argument("--data", type=Path, default=Path("work/pilot"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seq-len", type=int, default=512)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--lr", type=float, default=6e-4)
    p.add_argument("--steps", type=int, help="default: one pass over the training tokens")
    p.add_argument("--eval-every", type=int, default=250)
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    device = "cuda"
    tok_vocab = json.loads((a.data / "data.json").read_text(encoding="utf-8"))["vocab"]
    cfg = ModelConfig(vocab_size=tok_vocab, **BASE, **ARCHS[a.arch])
    budget = count(cfg)

    train = {lang: windows(a.data / f"{lang}-train.bin", a.seq_len) for lang in ("ko", "en")}
    val = {lang: windows(a.data / f"{lang}-val.bin", a.seq_len) for lang in ("ko", "en")}
    # Balanced languages: each batch holds half Korean and half English windows, in a fixed order.
    orders = {lang: rng.permutation(n) for lang, (_, n) in train.items()}
    per_lang = a.batch // 2
    steps = a.steps or min(n for _, n in train.values()) // per_lang

    model = Aether8B(cfg).to(device)
    train_cfg = dict(learning_rate=a.lr, betas=(0.9, 0.995), weight_decay=0.02, adam_epsilon=1e-8)
    opt = build_optimizer(model, decay_names(model), train_cfg)
    warmup = math.ceil(steps * 0.01)
    # Expert traffic: routed assignments per expert, per layer, since the last report.
    loads = torch.zeros(cfg.num_layers, cfg.num_experts, device=device)
    def record_load(index):
        def hook(module, inputs, output):
            # Returning None keeps the router output unchanged.
            if module.training:
                loads[index].add_(torch.bincount(output[0].flatten(), minlength=cfg.num_experts))
        return hook

    for i, layer in enumerate(model.layers):
        layer.router.register_forward_hook(record_load(i))

    print(f"{a.arch}: total={budget['total']:,} active={budget['active_per_token']:,} steps={steps} "
          f"tokens/step={a.batch * a.seq_len:,}", flush=True)
    history = []
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    timed_tokens, timed_start = 0, None
    for step in range(steps):
        parts = []
        for lang, (data, n) in train.items():
            idx = orders[lang][(step * per_lang) % n: (step * per_lang) % n + per_lang]
            parts.append(batch_from(data, idx * (a.seq_len - 1), a.seq_len, device))
        ids = torch.cat(parts)
        for g in opt.param_groups:
            g["lr"] = lr_at(step, steps, a.lr, warmup, 0.1)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(ids, labels=ids, return_logits=False)
            loss = out["loss"] + 0.01 * out["router_aux_loss"] + 0.001 * out["router_z_loss"]
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        if step == 20:  # exclude warm-up kernels from throughput
            torch.cuda.synchronize()
            timed_start, timed_tokens = time.perf_counter(), 0
        elif timed_start is not None:
            timed_tokens += ids.numel()
        if (step + 1) % a.eval_every == 0 or step + 1 == steps:
            last = step + 1 == steps
            held = evaluate(model, val, a.seq_len, device, None if last else 200)
            share = loads / loads.sum(-1, keepdim=True).clamp_min(1)
            entropy = -(share * share.clamp_min(1e-12).log()).sum(-1) / math.log(max(2, cfg.num_experts))
            traffic = dict(max_over_mean=round(float((share.max(-1).values * cfg.num_experts).mean()), 2),
                           starved_experts=int((share < 0.1 / cfg.num_experts).sum()),
                           norm_entropy=round(float(entropy.mean()), 4))
            loads.zero_()
            record = dict(step=step + 1, train_lm=round(out["loss"].item(), 4), val_ko=round(held["ko"], 4),
                          val_en=round(held["en"], 4), aux=round(out["router_aux_loss"].item(), 4),
                          grad_norm=round(norm.item(), 3), lr=opt.param_groups[0]["lr"], **traffic)
            history.append(record)
            print(json.dumps(record), flush=True)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - timed_start
    result = dict(arch=a.arch, config=vars(cfg), total_params=budget["total"],
                  active_params=budget["active_per_token"], steps=steps, tokens=steps * ids.numel(),
                  lr=a.lr, final=history[-1], tokens_per_second=round(timed_tokens / elapsed),
                  peak_memory_gib=round(torch.cuda.max_memory_allocated() / 2**30, 2),
                  wall_minutes=round((time.perf_counter() - started) / 60, 1), history=history)
    (a.out / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    # Base weights for experiments.pilot_verify (SFT with and without self-check examples).
    torch.save({"config": vars(cfg), "state_dict": model.state_dict()}, a.out / "model.pt")
    print(json.dumps({k: v for k, v in result.items() if k not in ("history", "config")}), flush=True)


if __name__ == "__main__":
    main()
