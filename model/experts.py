import torch
from torch import nn
import torch.nn.functional as F


class SwiGLU(nn.Module):
    def __init__(self, hidden, intermediate):
        super().__init__()
        self.gate = nn.Linear(hidden, intermediate, bias=False)
        self.up = nn.Linear(hidden, intermediate, bias=False)
        self.down = nn.Linear(intermediate, hidden, bias=False)

    def forward(self, x):
        return self.down(F.silu(self.gate(x)) * self.up(x))


class ExpertBank(nn.Module):
    """Independent expert matrices; execute only routed expert/token pairs."""

    def __init__(self, hidden, intermediate, n):
        super().__init__()
        self.n = n
        self.hidden = hidden
        self.intermediate = intermediate
        self.gate = nn.Parameter(torch.empty(n, intermediate, hidden))
        self.up = nn.Parameter(torch.empty(n, intermediate, hidden))
        self.down = nn.Parameter(torch.empty(n, hidden, intermediate))
        for p in (self.gate, self.up, self.down):
            nn.init.normal_(p, mean=0, std=0.02)

    def forward(self, x, indices, weights):
        # x [tokens, hidden], indices/weights [tokens, top_k].
        # Same math as a per-expert loop, but experts run together with bmm. Parameters are
        # gathered once: indexing them per expert made backward allocate a full bank each time.
        if not x.size(0):
            return x
        if x.size(0) == 1 and not torch.is_grad_enabled():
            # Decoding a single token needs no host-side load histogram or sorting.
            selected = indices[0]
            inputs = x.expand(len(selected), 1, -1)
            gate = torch.bmm(inputs, self.gate.index_select(0, selected).transpose(1, 2))
            up = torch.bmm(inputs, self.up.index_select(0, selected).transpose(1, 2))
            values = torch.bmm(F.silu(gate) * up, self.down.index_select(0, selected).transpose(1, 2))
            return (values[:, 0] * weights[0, :, None]).sum(0, keepdim=True).to(x.dtype)
        flat = indices.flatten()
        counts = flat.new_zeros(self.n)
        counts.scatter_add_(0, flat, torch.ones_like(flat))
        # One host transfer determines both the expert and token splits. No per-bucket nonzero.
        buckets = {}
        for expert, load in enumerate(counts.tolist()):
            if load:
                buckets.setdefault((load - 1).bit_length(), []).append((expert, load))
        groups = list(buckets.values())
        ns = [len(group) for group in groups]
        lengths = [sum(load for _, load in group) for group in groups]
        used = flat.new_tensor([expert for group in groups for expert, _ in group])
        slot = flat.new_empty(self.n)
        slot[used] = torch.arange(len(used), device=x.device)
        order = slot[flat].argsort(stable=True)
        rows = slot[flat[order]]
        loads = counts[used]
        cols = torch.arange(len(flat), device=x.device) - (loads.cumsum(0) - loads)[rows]
        tokens = order // indices.size(1)
        scores = weights.flatten()[order]
        gates, ups, downs = (p.index_select(0, used).to(x.dtype).split(ns) for p in (self.gate, self.up, self.down))
        out = torch.zeros_like(x)
        first = start = 0
        for group, length, gate, up, down in zip(groups, lengths, gates, ups, downs):
            section = slice(start, start + length)
            row, col, tok = rows[section] - first, cols[section], tokens[section]
            width = max(load for _, load in group)
            z = x.new_zeros(len(group), width, x.size(1))
            z[row, col] = x.index_select(0, tok)
            g = torch.bmm(z, gate.transpose(1, 2))
            u = torch.bmm(z, up.transpose(1, 2))
            y = torch.bmm(F.silu(g) * u, down.transpose(1, 2))
            out.index_add_(0, tok, (y[row, col] * scores[section, None]).to(out.dtype))
            first += len(group)
            start += length
        return out
