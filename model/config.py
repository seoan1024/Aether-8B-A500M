"""Canonical Aether-8B-A500M shape and configuration checks."""
from dataclasses import dataclass
import math

MODEL_NAME = "Aether-8B-A500M"
MODEL_TYPE = "aether_8b_a500m"
PROTOCOL_IDS = ("check_token_id", "revision_token_id", "protocol_eos_token_id",
                "protocol_assistant_token_id")


@dataclass
class ModelConfig:
    vocab_size: int = 65536
    hidden_size: int = 1280
    num_layers: int = 32
    num_attention_heads: int = 10
    num_key_value_heads: int = 2
    head_dim: int = 128
    num_experts: int = 108
    expert_intermediate_size: int = 576
    shared_intermediate_size: int = 1280
    embedding_rank: int = 1024
    top_k: int = 2
    max_position_embeddings: int = 8192
    rope_theta: float = 10000.0
    router_aux_loss_coef: float = 0.01
    verifier_evidence_dim: int = 64
    # Decoder layer (0-based) whose output the verifier rereads, and how many
    # attention heads read it. Neither changes the parameter count.
    verifier_evidence_layer: int = 0
    verifier_evidence_heads: int = 1
    check_token_id: int = -1
    revision_token_id: int = -1
    protocol_eos_token_id: int = -1
    protocol_assistant_token_id: int = -1

    def __post_init__(self):
        for name in self.__dataclass_fields__:
            if name in ("rope_theta", "router_aux_loss_coef", "verifier_evidence_layer", *PROTOCOL_IDS):
                continue
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        protocol = (self.check_token_id, self.revision_token_id, self.protocol_eos_token_id)
        if protocol != (-1, -1, -1) and (len(set(protocol)) != 3 or any(type(v) is not int or not 0 <= v < self.vocab_size for v in protocol)):
            raise ValueError("protocol token IDs must be distinct vocabulary IDs")
        if self.protocol_assistant_token_id != -1 and (self.check_token_id < 0 or
                not 0 <= self.protocol_assistant_token_id < self.vocab_size or
                self.protocol_assistant_token_id in protocol):
            raise ValueError("assistant token must be distinct and in the vocabulary")
        if self.head_dim % 2 or self.num_attention_heads * self.head_dim != self.hidden_size:
            raise ValueError("head_dim must be even and query heads must span hidden_size")
        if self.num_attention_heads % self.num_key_value_heads:
            raise ValueError("query heads must be divisible by KV heads")
        if not math.isfinite(self.rope_theta) or self.rope_theta <= 0:
            raise ValueError("rope_theta must be finite and positive")
        if type(self.verifier_evidence_layer) is not int or not 0 <= self.verifier_evidence_layer < self.num_layers:
            raise ValueError("verifier_evidence_layer must index a decoder layer")
        if min(self.verifier_evidence_dim, self.hidden_size) % self.verifier_evidence_heads:
            raise ValueError("verifier_evidence_heads must divide the evidence dimension")
        if self.top_k > self.num_experts:
            raise ValueError("top_k must not exceed num_experts")
        if not math.isfinite(self.router_aux_loss_coef) or self.router_aux_loss_coef < 0:
            raise ValueError("router_aux_loss_coef must be finite and nonnegative")

    @classmethod
    def from_dict(cls, values):
        # Old checkpoints stored role ranges as metadata, although they did not
        # change parameter shapes. Load those weights with unrestricted routing.
        values = dict(values)
        # Hugging Face serializes disabled token IDs as null.
        for key in PROTOCOL_IDS:
            if key in values and values[key] is None:
                values[key] = -1
        values.pop("role_expert_counts", None)
        unknown = set(values) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"unknown model settings: {sorted(unknown)}")
        return cls(**values)

    def check_length(self, length):
        if not 2 <= length <= self.max_position_embeddings:
            raise ValueError(f"sequence length must be in [2, {self.max_position_embeddings}]")

    @property
    def model_type(self):
        from dataclasses import replace
        base = ModelConfig()
        shape = replace(self, check_token_id=-1, revision_token_id=-1,
                        protocol_eos_token_id=-1, protocol_assistant_token_id=-1)
        return MODEL_TYPE if shape == base else "aether_custom"
