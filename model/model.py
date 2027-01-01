import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from .config import ModelConfig
from .checkpoint import read_checkpoint
from .norm import RMSNorm
from .attention import GQAAttention
from .experts import SwiGLU, ExpertBank
from .router import Top2Router
from .verifier import evidence_module


def balanced_binary_loss(logits, targets, valid):
    """Equalize classes when both occur without changing the loss scale."""
    per_item = F.binary_cross_entropy_with_logits(logits.float(), targets, reduction="none")
    positives = (valid * targets).sum()
    negatives = (valid * (1 - targets)).sum()
    positive_mean = (per_item * valid * targets).sum() / positives.clamp_min(1)
    negative_mean = (per_item * valid * (1 - targets)).sum() / negatives.clamp_min(1)
    ordinary_mean = (per_item * valid).sum() / valid.sum().clamp_min(1)
    balanced_mean = 0.5 * (positive_mean + negative_mean)
    return torch.where((positives > 0) & (negatives > 0), balanced_mean, ordinary_mean)


def with_decision_logits(logits, decisions, check_mask, decision_ids):
    """Replace EOS/revision scores at check positions; keep the full vocabulary."""
    selected = logits.index_select(-1, decision_ids)
    decisions = decisions.to(dtype=logits.dtype)
    selected = torch.where(check_mask.unsqueeze(-1), decisions, selected)
    return logits.index_copy(-1, decision_ids, selected)


def chunked_loss(features, table, labels, decisions=None, check_mask=None, decision_ids=None, chunk_size=512):
    """Bound peak vocabulary-logit storage. Recompute each chunk during backward."""
    x = features[:, :-1].reshape(-1, features.size(-1))
    targets = labels[:, 1:].reshape(-1)

    def summed_ce(part, gold, weight, decision=None, mask=None):
        scores = F.linear(part, weight)
        if decision is not None:
            scores = with_decision_logits(scores, decision, mask, decision_ids)
        return F.cross_entropy(scores.float(), gold, ignore_index=-100, reduction="sum")

    loss = x.new_zeros((), dtype=torch.float32)
    ds = [None] * len(x.split(chunk_size)) if decisions is None else decisions[:, :-1].reshape(-1, 2).split(chunk_size)
    ms = [None] * len(x.split(chunk_size)) if check_mask is None else check_mask[:, :-1].reshape(-1).split(chunk_size)
    for part, gold, decision, mask in zip(x.split(chunk_size), targets.split(chunk_size), ds, ms, strict=True):
        if torch.is_grad_enabled() and len(targets) > chunk_size:
            loss = loss + checkpoint(summed_ce, part, gold, table, decision, mask, use_reentrant=False)
        else:
            loss = loss + summed_ce(part, gold, table, decision, mask)
    return loss / targets.ne(-100).sum().clamp_min(1)


class FactorizedEmbedding(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.table = nn.Embedding(cfg.vocab_size, cfg.embedding_rank)
        self.proj = nn.Linear(cfg.embedding_rank, cfg.hidden_size, bias=False)

    def forward(self, ids):
        return self.proj(self.table(ids))


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        h = cfg.hidden_size
        self.attn_norm = RMSNorm(h)
        self.attn = GQAAttention(cfg)
        self.ffn_norm = RMSNorm(h)
        self.shared = SwiGLU(h, cfg.shared_intermediate_size)
        self.router = Top2Router(h, cfg.num_experts, cfg.top_k)
        self.experts = ExpertBank(h, cfg.expert_intermediate_size, cfg.num_experts)

    def forward(self, x, mask=None, past=None, use_cache=False, valid_indices=None, rotary=None):
        a = self.attn(self.attn_norm(x), mask, past, use_cache, rotary)
        present = None
        if use_cache:
            a, present = a
        x = x + a
        shape = x.shape
        z = self.ffn_norm(x).reshape(-1, shape[-1])
        if valid_indices is not None:
            z = z.index_select(0, valid_indices)
        ids, w, aux, z_loss = self.router(z, return_z_loss=True)
        y = self.shared(z) + self.experts(z, ids, w)
        if valid_indices is not None:
            y = y.new_zeros(shape.numel() // shape[-1], shape[-1]).index_copy_(0, valid_indices, y)
        out = x + y.view(shape)
        return (out, aux, z_loss, present) if use_cache else (out, aux, z_loss)


class Aether8B(nn.Module):
    def __init__(self, cfg=None):
        super().__init__()
        self.cfg = cfg or ModelConfig()
        self.embed = FactorizedEmbedding(self.cfg)
        self.layers = nn.ModuleList([Block(self.cfg) for _ in range(self.cfg.num_layers)])
        self.final_norm = RMSNorm(self.cfg.hidden_size)
        self.output_proj = nn.Linear(self.cfg.hidden_size, self.cfg.embedding_rank, bias=False)
        self.verifier = nn.Linear(self.cfg.hidden_size, 1)
        if self.cfg.check_token_id >= 0:
            self.verifier_evidence = evidence_module(self.cfg)
            # The verifier conditions the language head through learned weights.
            self.verifier_condition = nn.Linear(1, self.cfg.hidden_size, bias=False)
        self._rope_cache = None
        self.gradient_checkpointing = False
        self._reset_parameters()

    def _reset_parameters(self):
        # PyTorch defaults (embedding std=1) gave an initial loss far above ln(vocab).
        if self.embed.table.weight.is_meta:
            return
        std = 0.02
        residual = std / (2 * self.cfg.num_layers) ** 0.5
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, 0.0, std)
                if getattr(m, "bias", None) is not None:
                    nn.init.zeros_(m.bias)
        for layer in self.layers:
            for w in (layer.attn.o.weight, layer.shared.down.weight, layer.experts.down):
                nn.init.normal_(w, 0.0, residual)

    def verification_scores(self, hidden):
        return self.verifier(hidden).squeeze(-1)

    def forward(
        self,
        input_ids,
        labels=None,
        attention_mask=None,
        past=None,
        use_cache=False,
        logits_to_keep=0,
        token_mask=None,
        verification_labels=None,
        return_logits=True,
        position_ids=None,
        verification_token_labels=None,
    ):
        if type(logits_to_keep) is not int or logits_to_keep < 0:
            raise ValueError("logits_to_keep must be a nonnegative integer")
        if labels is not None and logits_to_keep:
            raise ValueError("loss needs all logits")
        if input_ids.ndim != 2 or not input_ids.size(1):
            raise ValueError("expected nonempty [batch, sequence] input")
        if labels is not None and (labels.shape != input_ids.shape or input_ids.size(1) < 2):
            raise ValueError("labels must match input_ids and include a next-token target")
        if past is not None and (not use_cache or len(past) != len(self.layers)):
            raise ValueError("past needs use_cache and one KV pair per layer")
        previous = 0 if past is None else past[0][0].size(2)
        if past is not None:
            for index, entry in enumerate(past):
                expected_parts = 4 if self.cfg.check_token_id >= 0 and index == len(past) - 1 else 2
                if len(entry) != expected_parts:
                    raise ValueError("inconsistent verifier KV cache")
                key, value = entry[:2]
                expected = (input_ids.size(0), self.cfg.num_key_value_heads, previous, self.cfg.head_dim)
                if key.shape != expected or value.shape != expected:
                    raise ValueError("inconsistent KV cache shape")
                if expected_parts == 4:
                    heads = self.cfg.verifier_evidence_heads
                    dim = min(self.cfg.verifier_evidence_dim, self.cfg.hidden_size) // heads
                    if any(v.shape != (input_ids.size(0), heads, previous, dim) for v in entry[2:]):
                        raise ValueError("inconsistent verifier KV cache shape")
        if previous + input_ids.size(1) > self.cfg.max_position_embeddings:
            raise ValueError("context exceeds max_position_embeddings")
        if token_mask is not None and token_mask.shape != input_ids.shape:
            raise ValueError("token_mask must match input_ids")
        if attention_mask is not None and attention_mask.ndim == 2:
            if attention_mask.shape != (input_ids.size(0), previous + input_ids.size(1)):
                raise ValueError("attention_mask must cover the full cached sequence")
            if token_mask is None:
                token_mask = attention_mask[:, -input_ids.size(1) :].bool()
            if position_ids is None:
                position_ids = (attention_mask.long().cumsum(-1) - 1).clamp_min(0)[:, -input_ids.size(1) :]
        if position_ids is not None and position_ids.shape != input_ids.shape:
            raise ValueError("position_ids must match input_ids")
        positions = (
            torch.arange(previous, previous + input_ids.size(1), device=input_ids.device).expand(input_ids.size(0), -1)
            if position_ids is None
            else position_ids
        )
        cache_key = (
            input_ids.device.type,
            input_ids.device.index,
            input_ids.size(1),
            self.cfg.head_dim,
            self.cfg.rope_theta,
        )
        if self._rope_cache is not None and self._rope_cache[0] == cache_key and previous == 0 and position_ids is None:
            rotary = self._rope_cache[1]
        else:
            # A cache built by inference must remain usable by a later training forward.
            with torch.inference_mode(False):
                inv = self.cfg.rope_theta ** (
                    -torch.arange(0, self.cfg.head_dim, 2, device=input_ids.device).float() / self.cfg.head_dim
                )
                rope_positions = positions[:1] if position_ids is None else positions
                phase = rope_positions.float()[:, None, :, None] * inv[None, None, None, :]
                rotary = (phase.cos(), phase.sin())
            if previous == 0 and position_ids is None:
                self._rope_cache = (cache_key, rotary)
        # Compact the FFN input once per batch, keeping right-padded attention causal.
        valid_indices = None if token_mask is None else token_mask.reshape(-1).nonzero().flatten()
        x = self.embed(input_ids)
        aux = []
        z_losses = []
        present = []
        evidence_source = None
        for i, layer in enumerate(self.layers):
            if use_cache:
                x, a, z, kv = layer(x, attention_mask, None if past is None else past[i], True, valid_indices, rotary)
                present.append(kv)
            elif self.gradient_checkpointing and self.training:
                x, a, z = checkpoint(
                    lambda v, current=layer: current(v, attention_mask, valid_indices=valid_indices, rotary=rotary),
                    x,
                    use_reentrant=False,
                )
            else:
                x, a, z = layer(x, attention_mask, valid_indices=valid_indices, rotary=rotary)
            if i == self.cfg.verifier_evidence_layer and self.cfg.check_token_id >= 0:
                evidence_source = x
            aux.append(a)
            z_losses.append(z)
        x = self.final_norm(x)
        verification_hidden = x
        if evidence_source is not None:
            old_evidence = None if past is None else past[-1][2:]
            evidence = self.verifier_evidence(x, evidence_source, attention_mask, old_evidence, use_cache)
            if use_cache:
                evidence, evidence_kv = evidence
                present[-1] = (*present[-1], *evidence_kv)
            verification_hidden = x + evidence
        if token_mask is not None:
            indices = torch.arange(x.size(1), device=x.device).expand_as(token_mask)
            last = indices.masked_fill(~token_mask.bool(), -1).max(-1).values.clamp_min(0)
        all_verification_logits = self.verification_scores(verification_hidden)
        if token_mask is None:
            verification_logits = all_verification_logits[:, -1]
        else:
            verification_logits = all_verification_logits[torch.arange(x.size(0), device=x.device), last]
        verify_loss = x.new_zeros((), dtype=torch.float32)
        if verification_labels is not None:
            if verification_labels.shape != (input_ids.size(0),):
                raise ValueError("verification_labels must have one value per sequence")
            if not torch.isin(verification_labels, verification_labels.new_tensor([-1, 0, 1])).all():
                raise ValueError("verification_labels must be -1, 0, or 1")
            valid = (verification_labels >= 0).float()
            targets = verification_labels.clamp_min(0).float()
            verify_loss = balanced_binary_loss(verification_logits, targets, valid)
        if verification_token_labels is not None:
            if verification_token_labels.shape != input_ids.shape:
                raise ValueError("verification_token_labels must match input_ids")
            if not torch.isin(verification_token_labels, verification_token_labels.new_tensor([-1, 0, 1])).all():
                raise ValueError("verification_token_labels must be -1, 0, or 1")
            valid = (verification_token_labels >= 0).float()
            targets = verification_token_labels.clamp_min(0).float()
            token_loss = balanced_binary_loss(all_verification_logits, targets, valid)
            token_count = valid.sum()
            if verification_labels is not None:
                legacy_count = (verification_labels >= 0).sum()
                verify_loss = (verify_loss * legacy_count + token_loss * token_count) / (
                    legacy_count + token_count
                ).clamp_min(1)
            else:
                verify_loss = token_loss
        # The score conditions the decoder. At check tokens, a learned
        # logit supplies the binary EOS/revision comparison at check positions.
        decisions = check_mask = decision_ids = None
        if self.cfg.check_token_id >= 0:
            score = all_verification_logits
            if self.training and verification_token_labels is not None:
                # Unannotated SFT tokens must not train the verifier through
                # the language head's conditioning path either.
                score = torch.where(verification_token_labels >= 0, score, score.detach())
            condition = score.sigmoid().unsqueeze(-1)
            # A signed pair makes the verifier's own binary comparison explicit
            # and trainable around zero, instead of relying on an arbitrary
            # fixed revision baseline.
            decisions = torch.stack((score, -score), dim=-1)
            check_mask = input_ids.eq(self.cfg.check_token_id)
            decision_ids = input_ids.new_tensor([self.cfg.protocol_eos_token_id, self.cfg.revision_token_id])
            x = x + self.verifier_condition(condition.to(x.dtype))
        if logits_to_keep:
            x = x[:, -logits_to_keep:]
            if decisions is not None:
                decisions = decisions[:, -logits_to_keep:]
                check_mask = check_mask[:, -logits_to_keep:]
        if return_logits or labels is not None:
            x = self.output_proj(x)
        table = self.embed.table.weight
        logits = F.linear(x, table) if return_logits else None
        if logits is not None and decisions is not None:
            logits = with_decision_logits(logits, decisions, check_mask, decision_ids)
        loss = None
        if labels is not None:
            if logits is None:
                loss = chunked_loss(x, table, labels, decisions, check_mask, decision_ids)
            else:
                loss = F.cross_entropy(
                    logits[:, :-1].reshape(-1, logits.size(-1)).float(),
                    labels[:, 1:].reshape(-1),
                    ignore_index=-100,
                    reduction="sum",
                )
                loss = loss / labels[:, 1:].ne(-100).sum().clamp_min(1)
        out = {
            "loss": loss,
            "router_aux_loss": torch.stack(aux).mean(),
            "router_z_loss": torch.stack(z_losses).mean(),
            "verification_logits": verification_logits,
            "verification_loss": verify_loss,
        }
        # Avoid an extra FP32 copy of all vocabulary logits in Accelerate during training.
        if return_logits:
            out["logits"] = logits
        if use_cache:
            out["past"] = present
        return out

    @classmethod
    def from_checkpoint(cls, path, *, tokenizer=None):
        """Load model.pt for inference without first allocating random CPU weights."""
        ck = read_checkpoint(path, tokenizer=tokenizer)
        with torch.device("meta"):
            model = cls(ModelConfig.from_dict(ck["config"]))
        if model.cfg.check_token_id >= 0 and "verifier_condition.weight" not in ck["state_dict"]:
            raise ValueError(
                "Legacy verifier checkpoint requires SFT with the neural verifier. See data.upgrade_verifier."
            )
        if model.cfg.check_token_id >= 0 and "verifier_evidence.q.weight" not in ck["state_dict"]:
            raise ValueError("Legacy verifier checkpoint requires migration with data.upgrade_verifier or SFT.")
        model.load_state_dict(ck["state_dict"], assign=True)
        if ck.get("generation_config"):
            from transformers import GenerationConfig

            model.generation_config = GenerationConfig.from_dict(ck["generation_config"])
        return model.eval()

    @torch.inference_mode()
    def verify_answer(self, input_ids):
        """Return the learned acceptance score for the last prefix position."""
        return self(input_ids, return_logits=False)["verification_logits"].sigmoid()

    def as_causal_lm(self):
        """Share these exact weights with standard Transformers generation."""
        from .configuration_aether import AetherConfig
        from .modeling_aether import AetherForCausalLM

        values = dict(vars(self.cfg))
        values["router_top_k"] = values.pop("top_k")
        config = AetherConfig(**values)
        with torch.device("meta"):
            wrapped = AetherForCausalLM(config)
        wrapped.model = self
        if hasattr(self, "generation_config"):
            wrapped.generation_config = self.generation_config
        if self.cfg.protocol_eos_token_id >= 0:
            wrapped.config.eos_token_id = self.cfg.protocol_eos_token_id
            wrapped.generation_config.eos_token_id = self.cfg.protocol_eos_token_id
        return wrapped.train(self.training)

    @torch.inference_mode()
    def generate(self, input_ids, **kwargs):
        """One causal response stream; self-checking is learned in the weights."""
        return self.as_causal_lm().generate(input_ids, **kwargs)

    @classmethod
    def from_pretrained(cls, path, *, revision=None, local_files_only=False, tokenizer=None):
        from pathlib import Path

        if not Path(path).exists():
            from huggingface_hub import snapshot_download

            path = snapshot_download(
                str(path),
                revision=revision,
                local_files_only=local_files_only,
                allow_patterns=["*.json", "*.safetensors", "*.pt", "*.pth"],
            )
        model = cls.from_checkpoint(path, tokenizer=tokenizer)
        config_path = Path(path) / "generation_config.json"
        if config_path.is_file():
            from transformers import GenerationConfig

            model.generation_config = GenerationConfig.from_pretrained(str(path), local_files_only=True)
        return model

    def save_pretrained(self, path, *, tokenizer=None, safe_serialization=False, overwrite=False):
        """Save native .pt/.pth, or an HF safetensors bundle with its tokenizer."""
        from pathlib import Path

        if safe_serialization:
            if tokenizer is None:
                raise ValueError("safetensors export requires a tokenizer")
            from .export import export_pretrained

            export_pretrained(self, tokenizer, path)
            return
        from .checkpoint import tokenizer_digest

        generation = getattr(self, "generation_config", None)
        if tokenizer is not None:
            from tokenizers import Tokenizer
            from transformers import GenerationConfig

            tok = Tokenizer.from_file(str(tokenizer))
            if tok.token_to_id("<|eos|>") is None:
                raise ValueError("native generation tokenizer must contain <|eos|>")
            generation = GenerationConfig(
                eos_token_id=tok.token_to_id("<|eos|>"), pad_token_id=tok.token_to_id("<|pad|>")
            )
        target = Path(path)
        if target.suffix not in (".pt", ".pth"):
            target = target / "model.pt"
        if target.exists() and not overwrite:
            raise FileExistsError(f"checkpoint already exists: {target}")
        target.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "config": vars(self.cfg),
                "model_type": self.cfg.model_type,
                "tokenizer_sha256": tokenizer_digest(tokenizer) if tokenizer else None,
                "generation_config": generation.to_dict() if generation is not None else None,
                "state_dict": self.state_dict(),
            },
            target,
        )
