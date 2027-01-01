"""Shared optimizer and budget calculations for the CLI and both training stages."""
import math

from training.batch import positive


def precision_mode(training):
    value = training.get("dtype", "bf16")
    modes = {"bf16": "bf16", "fp16": "fp16", "fp32": "no"}
    if value not in modes:
        raise ValueError("training dtype must be bf16, fp16 or fp32")
    return modes[value]


def positive_lr(value):
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise ValueError("learning rate must be positive and finite")
    return value


def pretrain_steps(target, batch, seq_len):
    if seq_len < 2:
        raise ValueError("sequence length must be >= 2")
    predictions = batch * (seq_len - 1)
    return (positive(target) + predictions - 1) // predictions


def sft_steps(rows, batch, epochs):
    return (positive(rows) * positive(epochs) + batch - 1) // batch


def resolve_pretrain_steps(training, batch, seq_len, *, steps=None, target=None):
    """CLI overrides take precedence over either form of YAML budget."""
    if steps is not None:
        return positive(steps)
    if target is not None:
        return pretrain_steps(target, batch, seq_len)
    if "pre_steps" in training:
        return positive(training["pre_steps"])
    return pretrain_steps(training.get("target_tokens", 100_000_000_000), batch, seq_len)


def resolve_sft_steps(training, rows, batch, *, steps=None, epochs=None):
    if steps is not None:
        return positive(steps)
    if epochs is not None:
        return sft_steps(rows, batch, epochs)
    if "sft_steps" in training:
        return positive(training["sft_steps"])
    return sft_steps(rows, batch, training.get("sft_epochs", 1))


def stage_settings(training, total, *, sft=False, lr=None):
    """Resolve an independent stage without mutating the shared YAML config."""
    cfg = {k: v for k, v in training.items() if not k.startswith("sft_")}
    if sft:
        cfg["learning_rate"] *= 0.1  # legacy configs
        cfg.pop("warmup_steps", None)
        cfg["warmup_ratio"] = 0.03
        cfg.update({k[4:]: v for k, v in training.items() if k.startswith("sft_")})
    cfg["learning_rate"] = positive_lr(cfg["learning_rate"] if lr is None else lr)
    cfg.setdefault("min_lr_ratio", 0.1)
    cfg.setdefault("adam_epsilon", 1e-8)
    cfg.setdefault("seed", 42)
    cfg.setdefault("router_z_loss_coef", 0.0)
    ratio = cfg.get("warmup_ratio", 0.01)
    if not 0 <= ratio < 1 or not 0 <= cfg["min_lr_ratio"] <= 1:
        raise ValueError("invalid warmup or minimum LR ratio")
    warmup = cfg.get("warmup_steps", math.ceil(total * ratio))
    if not isinstance(warmup, int) or warmup < 0:
        raise ValueError("warmup_steps must be a non-negative integer")
    cfg["warmup_steps"] = min(warmup, total - 1)
    return cfg


def lr_at(step, total, base, warmup=0, min_ratio=0.1):
    """Zero-based index. Reach the peak once and the floor on the last update."""
    peak = max(1, warmup)
    if step < peak:
        return base * (step + 1) / peak
    progress = min(1.0, (step + 1 - peak) / (total - peak))
    return base * (min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * progress)))


def describe(cfg, total):
    peak = cfg["learning_rate"]
    return (f"optimizer_steps={total:,} warmup_steps={cfg['warmup_steps']:,} "
            f"lr_peak={peak:.6g} lr_last={lr_at(total-1, total, peak, cfg['warmup_steps'], cfg['min_lr_ratio']):.6g} "
            f"betas={cfg['betas']} eps={cfg['adam_epsilon']} weight_decay={cfg['weight_decay']} "
            f"grad_clip={cfg['grad_clip']} aux={cfg['router_aux_loss_coef']} z={cfg['router_z_loss_coef']}")
