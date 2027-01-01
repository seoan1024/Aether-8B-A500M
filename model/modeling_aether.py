"""Standard causal generation with a learned verifier-conditioned head."""
import torch
from transformers import GenerationMixin, PreTrainedModel
from transformers.modeling_outputs import CausalLMOutputWithPast

from .configuration_aether import AetherConfig
from .model import Aether8B
# Keep transitive modules explicit: HF's local dynamic-module copier follows
# this file's direct relative imports before hashing the entire dependency graph.
from .config import ModelConfig
from .checkpoint import read_checkpoint
from .norm import RMSNorm
from .attention import GQAAttention
from .experts import ExpertBank
from .router import Top2Router
from .verifier import EvidenceAttention, evidence_module
from .export import export_pretrained


class AetherForCausalLM(PreTrainedModel, GenerationMixin):
    config_class = AetherConfig
    base_model_prefix = "model"
    _supports_cache_class = False
    _no_split_modules = ["Block"]

    @classmethod
    def _supports_default_dynamic_cache(cls):
        return False

    def __init__(self, config):
        super().__init__(config)
        self.model = Aether8B(config.native_config())
        self.post_init()
        if self.model.cfg.protocol_eos_token_id >= 0:
            self.config.eos_token_id = self.model.cfg.protocol_eos_token_id
            self.generation_config.eos_token_id = self.model.cfg.protocol_eos_token_id

    def get_input_embeddings(self):
        return self.model.embed.table

    def forward(self, input_ids=None, attention_mask=None, labels=None,
                past_key_values=None, use_cache=None, return_dict=None,
                position_ids=None, logits_to_keep=0, **kwargs):
        use_cache = self.config.use_cache if use_cache is None else use_cache
        if labels is not None:
            use_cache = False
        result = self.model(input_ids, labels=labels, attention_mask=attention_mask,
                            past=past_key_values, use_cache=use_cache,
                            logits_to_keep=logits_to_keep, position_ids=position_ids,
                            )
        output = CausalLMOutputWithPast(loss=result["loss"], logits=result["logits"],
                                      past_key_values=result.get("past"))
        return output if return_dict is not False else output.to_tuple()

    def prepare_inputs_for_generation(self, input_ids, past_key_values=None,
                                      attention_mask=None, use_cache=True, **kwargs):
        if past_key_values is not None:
            processed = past_key_values[0][0].size(2)
            input_ids = input_ids[:, processed:]
        position_ids = None
        if attention_mask is not None:
            position_ids = attention_mask.long().cumsum(-1) - 1
            position_ids.masked_fill_(attention_mask == 0, 0)
            position_ids = position_ids[:, -input_ids.size(1):]
        return dict(input_ids=input_ids, past_key_values=past_key_values,
                    attention_mask=attention_mask, position_ids=position_ids,
                    use_cache=use_cache, logits_to_keep=1)

    @staticmethod
    def _reorder_cache(past_key_values, beam_idx):
        return tuple(tuple(value.index_select(0, beam_idx.to(value.device)) for value in layer)
                     for layer in past_key_values)


AetherForCausalLM.register_for_auto_class("AutoModelForCausalLM")
