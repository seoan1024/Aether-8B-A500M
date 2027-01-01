"""Publishable local HF bundle with the same native MoE weights."""
from pathlib import Path

from transformers import PreTrainedTokenizerFast

from .checkpoint import tokenizer_digest


CHAT_TEMPLATE_NO_CHECK = (
    "{% for message in messages %}"
    "{{ '<|' + message['role'] + '|>\\n' + message['content'] }}"
    "{% if message['role'] == 'assistant' %}{{ eos_token }}{% else %}{{ '\\n' }}{% endif %}"
    "{% endfor %}"
    "{% if add_generation_prompt %}{{ '<|assistant|>\\n' }}{% endif %}"
)

CHAT_TEMPLATE = CHAT_TEMPLATE_NO_CHECK.replace(
    "{{ eos_token }}", "{{ '<|check|>' + eos_token }}"
)


def export_pretrained(model, tokenizer_path, output, max_shard_size="2GB"):
    dest = Path(output)
    if dest.exists() and any(dest.iterdir()):
        raise ValueError(f"export directory must be empty: {dest}")
    tokenizer = PreTrainedTokenizerFast(tokenizer_file=str(tokenizer_path), padding_side="left",
                                       model_max_length=model.cfg.max_position_embeddings,
                                       model_input_names=["input_ids", "attention_mask"])
    required = ["<|system|>", "<|user|>", "<|assistant|>", "<|revision|>", "<|eos|>", "<|pad|>"]
    missing = [token for token in required if token not in tokenizer.get_vocab()]
    if missing:
        raise ValueError(f"tokenizer is missing required special tokens: {missing}")
    vocab = tokenizer.get_vocab()
    if max(vocab.values()) >= model.cfg.vocab_size:
        raise ValueError("tokenizer IDs exceed the model vocabulary")
    if model.cfg.check_token_id >= 0:
        protocol = {"<|check|>": model.cfg.check_token_id,
                    "<|revision|>": model.cfg.revision_token_id,
                    "<|eos|>": model.cfg.protocol_eos_token_id}
        if model.cfg.protocol_assistant_token_id >= 0:
            protocol["<|assistant|>"] = model.cfg.protocol_assistant_token_id
        for token, expected in protocol.items():
            if vocab.get(token) != expected:
                raise ValueError(f"tokenizer protocol mismatch for {token}: expected {expected}, got {vocab.get(token)}")
    tokenizer.eos_token = "<|eos|>"
    tokenizer.pad_token = "<|pad|>"
    extras = required[:4]
    if model.cfg.check_token_id >= 0:
        extras = extras + ["<|check|>"]
    tokenizer.add_special_tokens({"additional_special_tokens": extras})
    tokenizer.padding_side = "left"
    tokenizer.model_max_length = model.cfg.max_position_embeddings
    tokenizer.model_input_names = ["input_ids", "attention_mask"]
    tokenizer.chat_template = CHAT_TEMPLATE if model.cfg.check_token_id >= 0 else CHAT_TEMPLATE_NO_CHECK
    dest.mkdir(parents=True, exist_ok=True)
    tokenizer.save_pretrained(dest)
    wrapped = model.as_causal_lm()
    wrapped.config.eos_token_id = tokenizer.eos_token_id
    wrapped.config.pad_token_id = tokenizer.pad_token_id
    wrapped.config.native_model_type = model.cfg.model_type
    wrapped.config.tokenizer_sha256 = tokenizer_digest(dest / "tokenizer.json")
    wrapped.generation_config.eos_token_id = tokenizer.eos_token_id
    wrapped.generation_config.pad_token_id = tokenizer.pad_token_id
    wrapped.generation_config.do_sample = False
    wrapped.save_pretrained(dest, safe_serialization=True, max_shard_size=max_shard_size)
    return wrapped
