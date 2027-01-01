"""Upgrade a matched native checkpoint/tokenizer pair for check-v1 SFT."""
import argparse
from pathlib import Path
from dataclasses import replace
import torch
from tokenizers import Tokenizer
from model.checkpoint import read_checkpoint, tokenizer_digest
from model.config import ModelConfig
from model.verifier import initial_evidence_state

def main():
    p = argparse.ArgumentParser()
    for name in ("checkpoint", "tokenizer", "out"):
        p.add_argument("--" + name, required=True)
    a = p.parse_args()
    out = Path(a.out)
    if out.exists() and any(out.iterdir()):
        raise ValueError("output directory must be empty")
    state = read_checkpoint(a.checkpoint, tokenizer=a.tokenizer)
    cfg = ModelConfig.from_dict(state["config"])
    tok = Tokenizer.from_file(a.tokenizer)
    tok.add_special_tokens(["<|check|>"])
    ids = [tok.token_to_id(t) for t in ("<|check|>", "<|revision|>", "<|eos|>")]
    if any(i is None for i in ids):
        raise ValueError("tokenizer lacks revision or EOS")
    size = max(cfg.vocab_size, tok.get_vocab_size(with_added_tokens=True))
    assistant_id = tok.token_to_id("<|assistant|>")
    if assistant_id is None:
        raise ValueError("tokenizer lacks assistant token")
    cfg = replace(cfg, vocab_size=size, check_token_id=ids[0], revision_token_id=ids[1], protocol_eos_token_id=ids[2],
                  protocol_assistant_token_id=assistant_id)
    state["state_dict"].pop("verifier_match_weight", None)
    state["state_dict"].setdefault("verifier_condition.weight", torch.zeros(cfg.hidden_size, 1))
    evidence = initial_evidence_state(cfg)
    present = set(evidence) & set(state["state_dict"])
    if present and present != set(evidence):
        raise ValueError("incomplete verifier evidence weights")
    for key, value in evidence.items():
        state["state_dict"].setdefault(key, value)
    state["state_dict"].pop("verifier_decision.weight", None)
    state["state_dict"].pop("verifier_decision.bias", None)
    table = state["state_dict"]["embed.table.weight"]
    if size > table.size(0):
        extra = torch.empty(size - table.size(0), table.size(1), dtype=table.dtype).normal_(0, .02)
        state["state_dict"]["embed.table.weight"] = torch.cat((table, extra))
    out.mkdir(parents=True, exist_ok=True)
    tok.save(str(out / "tokenizer.json"))
    state.update(config=vars(cfg), model_type=cfg.model_type, tokenizer_sha256=tokenizer_digest(out / "tokenizer.json"))
    state.pop("generation_config", None)
    torch.save(state, out / "model.pt")

if __name__ == "__main__":
    main()
