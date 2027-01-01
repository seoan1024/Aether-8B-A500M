from .config import ModelConfig


def count(cfg):
    h = cfg.hidden_size
    d = cfg.head_dim
    L = cfg.num_layers
    V = cfg.vocab_size
    # tied factorized token table: V x rank plus rank x hidden; output uses full V x rank table.
    table = V * cfg.embedding_rank
    proj = cfg.embedding_rank * h
    embed_total = table + proj
    embed_active = proj  # the selected row is included in the full tied output table
    attn_layer = h * (cfg.num_attention_heads * d + 2 * cfg.num_key_value_heads * d + cfg.num_attention_heads * d)
    attention = L * (attn_layer + 2 * h)  # two RMSNorm vectors
    router_layer = h * cfg.num_experts
    router = L * router_layer
    expert_one = 3 * h * cfg.expert_intermediate_size
    shared_one = 3 * h * cfg.shared_intermediate_size
    routed = L * cfg.num_experts * expert_one
    shared = L * shared_one
    # Output projection hidden->rank plus tied token table (counted once in total).
    head_active = table + proj
    evidence = 4 * h * min(cfg.verifier_evidence_dim, h) if cfg.check_token_id >= 0 else 0
    verifier = h + 1 + (h if cfg.check_token_id >= 0 else 0) + evidence
    total = embed_total + attention + router + routed + shared + proj + h + verifier  # +h: final RMSNorm; +verifier
    active = (
        embed_active
        + L * (attn_layer + 2 * h + router_layer + cfg.top_k * expert_one + shared_one)
        + head_active
        + h
        + verifier
    )
    return {
        "embedding_total": embed_total,
        "embedding_active": embed_active,
        "attention_total": attention,
        "attention_active": attention,
        "router_total": router,
        "router_active": router,
        "shared_expert_total": shared,
        "shared_expert_active": shared,
        "routed_expert_total": routed,
        "routed_expert_active": L * cfg.top_k * expert_one,
        "output_head_total_incremental": proj + h,
        "output_head_active": head_active + h,
        "verifier_total": verifier,
        "verifier_active": verifier,
        "total": total,
        "active_per_token": active,
    }


# Dense BF16 tensor throughput of one H100 SXM, and a utilization typical of well-tuned
# MoE training. Sparse dispatch usually keeps MoE below dense-model utilization.
H100_BF16_FLOPS = 989e12
ASSUMED_MFU = 0.3


def training_cost(cfg, tokens, seq_len):
    """Rough pretraining compute and memory for ``tokens`` next-token predictions.

    FLOPs: 6 x active parameters per token (forward and backward), plus causal attention
    scores, 6 x layers x seq_len x query width. State: FP32 weights, FP32 gradients and
    two FP32 AdamW moments, 16 bytes per parameter, before activations and buffers.
    """
    sizes = count(cfg)
    per_token = 6 * sizes["active_per_token"] + 6 * cfg.num_layers * seq_len * cfg.num_attention_heads * cfg.head_dim
    flops = per_token * tokens
    return {
        "flops": flops,
        "state_bytes": 16 * sizes["total"],
        "h100_days": flops / (H100_BF16_FLOPS * ASSUMED_MFU) / 86400,
    }


if __name__ == "__main__":
    c = ModelConfig()
    r = count(c)
    for k, v in r.items():
        print(f"{k:32s} {v:>14,d} ({v / 1e6:,.3f}M)")
