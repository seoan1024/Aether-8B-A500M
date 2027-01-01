"""Plan exact SFT row counts independently of corpus sizes and worker count."""
import random
from pathlib import Path

import yaml


def quotas(path, draws):
    weights = yaml.safe_load(Path(path).read_text(encoding="utf-8"))["sft_mix"]
    if not weights or any(type(w) is not int or w <= 0 for w in weights.values()):
        raise ValueError("sft_mix must contain positive integer weights")
    total = sum(weights.values())
    counts = {k: draws * w // total for k, w in weights.items()}
    by_remainder = sorted(weights, key=lambda k: draws * weights[k] % total, reverse=True)
    for k in by_remainder[:draws - sum(counts.values())]:
        counts[k] += 1
    return counts


def balanced_indices(groups, counts, seed):
    """Every rank constructs the same global order before Accelerate shards it."""
    rng = random.Random(seed)
    result = []
    for group, n in counts.items():
        pool = list(groups.get(group, ()))
        if n and not pool:
            raise ValueError(f"No complete SFT rows for {group}. Check source, tokenizer and --seq-len.")
        while n:
            rng.shuffle(pool)
            result.extend(pool[:n])
            n -= min(n, len(pool))
    rng.shuffle(result)
    return result
