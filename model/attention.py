import torch
from torch import nn
import torch.nn.functional as F

try:
    from flash_attn import flash_attn_func
except ImportError:
    flash_attn_func = None


def _rope(x, positions, theta, rotary=None):
    # x: batch, heads, sequence, dim; position values support cached decoding later.
    d = x.shape[-1]
    if rotary is None:
        inv = theta ** (-torch.arange(0, d, 2, device=x.device).float() / d)
        phase = positions.float()[:, None, :, None] * inv[None, None, None, :]
        cos, sin = phase.cos(), phase.sin()
    else:
        cos, sin = rotary
    a, b = x[..., ::2].float(), x[..., 1::2].float()
    return torch.stack((a * cos - b * sin, a * sin + b * cos), -1).flatten(-2).to(x.dtype)


class GQAAttention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        h = cfg.hidden_size
        d = cfg.head_dim
        self.qh = cfg.num_attention_heads
        self.kvh = cfg.num_key_value_heads
        self.d = d
        self.theta = cfg.rope_theta
        self.q = nn.Linear(h, self.qh * d, bias=False)
        self.k = nn.Linear(h, self.kvh * d, bias=False)
        self.v = nn.Linear(h, self.kvh * d, bias=False)
        self.o = nn.Linear(self.qh * d, h, bias=False)

    def forward(self, x, attention_mask=None, past=None, use_cache=False, rotary=None):
        b, t, _ = x.shape
        q = self.q(x).view(b, t, self.qh, self.d).transpose(1, 2)
        k = self.k(x).view(b, t, self.kvh, self.d).transpose(1, 2)
        v = self.v(x).view(b, t, self.kvh, self.d).transpose(1, 2)
        start = 0 if past is None else past[0].size(2)
        pos = torch.arange(start, start + t, device=x.device).expand(b, t)
        q = _rope(q, pos, self.theta, rotary)
        k = _rope(k, pos, self.theta, rotary)
        if past is not None:
            k = torch.cat((past[0], k), 2)
            v = torch.cat((past[1], v), 2)
        total = start + t
        # A padding mask must never disable causality.
        mask = None
        causal = past is None
        if attention_mask is not None or (past is not None and t > 1):
            mask = torch.ones(t, total, dtype=torch.bool, device=x.device).tril(start)[None, None]
            causal = False
            if attention_mask is not None:
                # HF 2-D masks use 1=valid even when stored as floating point.
                extra = attention_mask[:, None, None, :].bool() if attention_mask.dim() == 2 else attention_mask
                if attention_mask.dim() != 2 and extra.is_floating_point():
                    mask = torch.zeros_like(mask, dtype=q.dtype).masked_fill(~mask, float("-inf")) + extra.to(q.dtype)
                else:
                    mask = mask & extra.bool()
                    # Left-padded query rows otherwise have no legal keys.
                    # Give only those padded queries a diagonal fallback so
                    # SDPA never softmaxes an all-masked row. Their outputs are
                    # discarded by the token mask downstream.
                    if attention_mask.dim() == 2:
                        query_valid = attention_mask[:, start : start + t].bool()[:, None, :, None]
                        diagonal = torch.zeros(t, total, dtype=torch.bool, device=x.device)
                        diagonal[torch.arange(t, device=x.device), torch.arange(start, start + t, device=x.device)] = (
                            True
                        )
                        mask = mask | (~query_valid & diagonal[None, None])
        y = None
        # FlashAttention-2 only accepts fp16/bf16; SDPA covers everything else.
        if (
            flash_attn_func is not None
            and mask is None
            and past is None
            and q.is_cuda
            and q.dtype in (torch.float16, torch.bfloat16)
        ):
            y = flash_attn_func(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), causal=True).transpose(1, 2)
        if y is None:
            y = F.scaled_dot_product_attention(
                q, k, v, attn_mask=mask, is_causal=causal, enable_gqa=self.qh != self.kvh
            )
        out = self.o(y.transpose(1, 2).contiguous().view(b, t, -1))
        return (out, (k, v)) if use_cache else out
