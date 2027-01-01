"""Score next-token prediction on a separate, locally supplied JSONL file."""
import json
import math
from pathlib import Path

import torch
from tokenizers import Tokenizer

from model import Aether8B
from model.checkpoint import tokenizer_digest
from data.output_paths import ensure_separate_output, atomic_text_output


@torch.inference_mode()
def evaluate_text(checkpoint, tokenizer, data, output, seq_len=2048):
    path, dest = Path(data), Path(output)
    ensure_separate_output(dest, path, checkpoint, tokenizer)
    tok = Tokenizer.from_file(str(tokenizer))
    eos = tok.token_to_id("<|eos|>")
    if eos is None:
        raise ValueError("missing EOS token")
    model = Aether8B.from_checkpoint(checkpoint, tokenizer=tokenizer)
    model.cfg.check_length(seq_len)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device, dtype=torch.bfloat16 if device == "cuda" else torch.float32)
    nll = torch.zeros((), device=device, dtype=torch.float64)
    tokens = documents = 0
    split = None
    with path.open(encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            row = json.loads(line)
            if row.get("split") not in ("validation", "test") or (split and row["split"] != split):
                raise ValueError(f"line {line_no}: use one held-out split per file")
            split = row["split"]
            text = row.get("text")
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f"line {line_no}: expected nonempty text")
            ids = tok.encode(text).ids
            if not ids:
                raise ValueError(f"line {line_no}: no tokens")
            ids.append(eos)
            documents += 1
            # Share exactly one token across adjacent windows, never across documents.
            for start in range(0, len(ids) - 1, seq_len - 1):
                x = torch.tensor([ids[start:start + seq_len]], device=device)
                result = model(x, labels=x, return_logits=False)
                size = x.size(1) - 1
                nll += result["loss"].double() * size
                tokens += size
    if not tokens:
        raise ValueError("no evaluation targets")
    loss = nll.item() / tokens
    if not math.isfinite(loss):
        raise FloatingPointError("non-finite evaluation loss")
    report = dict(benchmark="perplexity", split=split, checkpoint=str(checkpoint),
                  tokenizer_sha256=tokenizer_digest(tokenizer), seq_len=seq_len,
                  documents=documents, targets=tokens, loss=loss, perplexity=math.exp(loss))
    with atomic_text_output(dest) as stream:
        json.dump(report, stream, indent=2)
    print(json.dumps(report))
    return report
