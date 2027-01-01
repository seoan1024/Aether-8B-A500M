import torch
from torch import nn
import torch.nn.functional as F


class Top2Router(nn.Module):
    def __init__(self, hidden, experts, top_k=2):
        super().__init__()
        self.proj = nn.Linear(hidden, experts, bias=False)
        self.top_k = top_k
        if not 1 <= top_k <= experts:
            raise ValueError("invalid top_k")

    def forward(self, x, token_mask=None, *, return_z_loss=False):
        scores = self.proj(x).float()
        probs = F.softmax(scores, dim=-1)
        k = self.top_k
        vals, ids = torch.topk(probs, k, dim=-1)
        weights = vals / vals.sum(-1, keepdim=True)

        # Normalise over eligible experts and all selected slots, without a dense one-hot.
        valid = probs.new_ones(len(x)) if token_mask is None else token_mask.reshape(-1).float()
        denom = valid.sum().clamp_min(1)
        importance = (probs * valid[:, None]).sum(0) / denom
        counts = probs.new_zeros(self.proj.out_features)
        counts.scatter_add_(0, ids.flatten(), valid.repeat_interleave(k))
        aux = self.proj.out_features * (importance * (counts / (denom * k))).sum()
        result = (ids, weights.to(x.dtype), aux)
        if not return_z_loss:
            return result
        z_loss = (scores.logsumexp(-1).square() * valid).sum() / denom
        return (*result, z_loss)
