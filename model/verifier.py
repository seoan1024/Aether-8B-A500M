"""Causal evidence rereading for the verifier."""
import torch
from torch import nn
import torch.nn.functional as F


class EvidenceAttention(nn.Module):
    """Reread one decoder layer's token representations with separate learned queries.

    The projection widths do not depend on ``heads``, so head count changes how the
    evidence dimension is split, not the parameter count.
    """
    def __init__(self, hidden, dimension, heads=1):
        super().__init__()
        if heads < 1 or dimension % heads:
            raise ValueError("verifier evidence heads must divide the evidence dimension")
        self.heads = heads
        self.q = nn.Linear(hidden, dimension, bias=False)
        self.k = nn.Linear(hidden, dimension, bias=False)
        self.v = nn.Linear(hidden, dimension, bias=False)
        self.out = nn.Linear(dimension, hidden, bias=False)
        for layer in (self.q, self.k, self.v, self.out):
            nn.init.normal_(layer.weight, std=0.02)

    def forward(self, query, source, attention_mask=None, past=None, use_cache=False):
        q, k, v = (self._split(layer(x)) for layer, x in ((self.q, query), (self.k, source), (self.v, source)))
        start = 0 if past is None else past[0].size(2)
        if past is not None:
            k, v = torch.cat((past[0], k), dim=2), torch.cat((past[1], v), dim=2)
        t, total = q.size(2), k.size(2)
        mask = None
        causal = past is None and attention_mask is None
        if attention_mask is not None or (past is not None and t > 1):
            mask = torch.ones(t, total, dtype=torch.bool, device=q.device).tril(start)[None, None]
            if attention_mask is not None:
                extra = attention_mask[:, None, None, :].bool() if attention_mask.ndim == 2 else attention_mask
                if attention_mask.ndim != 2 and extra.is_floating_point():
                    mask = torch.zeros_like(mask, dtype=q.dtype).masked_fill(~mask, float("-inf")) + extra.to(q.dtype)
                else:
                    mask = mask & extra.bool()
                    if attention_mask.ndim == 2:
                        query_valid = attention_mask[:, start:start+t].bool()[:, None, :, None]
                        diagonal = torch.zeros(t, total, dtype=torch.bool, device=q.device)
                        diagonal[torch.arange(t, device=q.device), torch.arange(start, start+t, device=q.device)] = True
                        mask = mask | (~query_valid & diagonal[None, None])
        context = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=causal)
        result = self.out(context.transpose(1, 2).flatten(2))
        return (result, (k, v)) if use_cache else result


    def _split(self, x):
        # [batch, time, dimension] -> [batch, heads, time, dimension / heads]
        return x.unflatten(-1, (self.heads, -1)).transpose(1, 2)


def evidence_module(cfg):
    dimension = min(cfg.verifier_evidence_dim, cfg.hidden_size)
    return EvidenceAttention(cfg.hidden_size, dimension, cfg.verifier_evidence_heads)


def initial_evidence_state(cfg, seed=42):
    """Initialize only the new verifier weights when migrating old checkpoints."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        module = evidence_module(cfg)
    return {"verifier_evidence." + name: value for name, value in module.state_dict().items()}
