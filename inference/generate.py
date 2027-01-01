"""Prompt-only entry point for native checkpoints and HF repositories."""
import argparse
from pathlib import Path

import torch
from transformers import LogitsProcessor, LogitsProcessorList
from transformers import AutoTokenizer, PreTrainedTokenizerFast

from model import Aether8B
from model.config import MODEL_TYPE
from model.export import CHAT_TEMPLATE, CHAT_TEMPLATE_NO_CHECK


def decode_completion(tokenizer, token_ids, prompt_length):
    completion = token_ids[prompt_length:]
    revision = tokenizer.get_vocab().get("<|revision|>") if hasattr(tokenizer, "get_vocab") else None
    if revision in completion:
        last_revision = len(completion) - 1 - completion[::-1].index(revision)
        revised = completion[last_revision + 1:]
        # A length limit may leave only protocol markers after revision.
        # Keep the last draft instead of returning an empty answer.
        if tokenizer.decode(revised, skip_special_tokens=True).strip():
            completion = revised
        else:
            previous_revisions = [i for i, token in enumerate(completion[:last_revision]) if token == revision]
            start = previous_revisions[-1] + 1 if previous_revisions else 0
            completion = completion[start:last_revision]
    return tokenizer.decode(completion, skip_special_tokens=True).strip()


class RevisionLimit(LogitsProcessor):
    def __init__(self, token_id, limit, prompt_length):
        self.token_id = token_id
        self.limit = limit
        self.prompt_length = prompt_length

    def __call__(self, input_ids, scores):
        if self.token_id >= 0:
            count = input_ids[:, self.prompt_length:].eq(self.token_id).sum(dim=-1)
            scores[count >= self.limit, self.token_id] = -float("inf")
        return scores


@torch.inference_mode()
def generate_ids(model, ids, max_new, eos):
    if max_new < 1 or ids.ndim != 2 or not ids.size(1):
        raise ValueError("expected a nonempty prompt and positive max_new")
    if ids.size(1) + max_new > model.cfg.max_position_embeddings:
        raise ValueError("prompt plus max_new exceeds the context limit")
    options = dict(max_new_tokens=max_new, do_sample=False)
    revision = model.cfg.revision_token_id
    if revision >= 0:
        options["logits_processor"] = LogitsProcessorList([RevisionLimit(revision, 2, ids.size(1))])
    if eos >= 0:
        options.update(eos_token_id=eos, pad_token_id=eos)
    return model.generate(ids, **options), ids.size(1)


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="checkpoints/sft/model.pt", help="native file, HF directory or Hub ID")
    parser.add_argument("--tokenizer", help="tokenizer.json for a standalone native checkpoint")
    parser.add_argument("--revision", help="Hub commit or revision")
    parser.add_argument("--max-new", type=int, default=512)
    parser.add_argument("question")
    args = parser.parse_args(argv)
    checkpoint = Path(args.checkpoint)
    if args.checkpoint == "checkpoints/sft/model.pt" and not checkpoint.is_file():
        parser.error("default SFT checkpoint is missing; run training or supply --checkpoint")
    native = checkpoint.is_file() or (checkpoint.is_dir() and not (checkpoint / "config.json").exists())
    if native and not args.tokenizer:
        adjacent = (checkpoint.parent if checkpoint.is_file() else checkpoint) / "tokenizer.json"
        args.tokenizer = str(adjacent if adjacent.is_file() else Path("tokenizer/tokenizer.json"))
        if not Path(args.tokenizer).is_file():
            parser.error("a native checkpoint needs its matching tokenizer.json; pass --tokenizer")
    model = Aether8B.from_pretrained(args.checkpoint, tokenizer=args.tokenizer, revision=args.revision)
    if model.cfg.model_type != MODEL_TYPE:
        parser.error("chat requires the Aether-8B-A500M architecture")
    if args.tokenizer:
        tok = PreTrainedTokenizerFast(tokenizer_file=args.tokenizer, eos_token="<|eos|>", pad_token="<|pad|>")
        tok.chat_template = CHAT_TEMPLATE if model.cfg.check_token_id >= 0 else CHAT_TEMPLATE_NO_CHECK
    else:
        tok = AutoTokenizer.from_pretrained(args.checkpoint, revision=args.revision)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16) if device == "cuda" else torch.float32
    model.to(device, dtype=dtype).eval()
    prompt = tok.apply_chat_template([{"role": "user", "content": args.question}],
                                     add_generation_prompt=True, return_tensors="pt", return_dict=False).to(device)
    result, length = generate_ids(model, prompt, args.max_new, tok.eos_token_id)
    print(decode_completion(tok, result[0].tolist(), length))


if __name__ == "__main__":
    main()
