"""Transformers configuration; model dimensions stay identical to native checkpoints."""
from transformers import PretrainedConfig

from .config import ModelConfig, PROTOCOL_IDS


class AetherConfig(PretrainedConfig):
    model_type = "aether_8b_a500m"

    def __init__(self, **kwargs):
        values = {key: kwargs.pop(key) for key in ModelConfig.__dataclass_fields__ if key != "top_k" and key in kwargs}
        for key in PROTOCOL_IDS:
            if key in values and values[key] is None:
                values[key] = -1
        values["top_k"] = kwargs.pop("router_top_k", 2)
        shape = ModelConfig.from_dict(values)
        kwargs.pop("tie_word_embeddings", None)
        super().__init__(tie_word_embeddings=False, **kwargs)
        for key, value in vars(shape).items():
            if key in PROTOCOL_IDS and value < 0:
                value = None
            setattr(self, "router_top_k" if key == "top_k" else key, value)
        self.num_hidden_layers = shape.num_layers
        self.use_cache = kwargs.get("use_cache", True)

    def native_config(self):
        values = {key: getattr(self, "router_top_k" if key == "top_k" else key)
                  for key in ModelConfig.__dataclass_fields__}
        for key in PROTOCOL_IDS:
            if values[key] is None:
                values[key] = -1
        return ModelConfig.from_dict(values)


AetherConfig.register_for_auto_class()
