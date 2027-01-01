"""Small self-check experiment on a pilot base model.

Fine-tunes the same base once per condition and seed, with equal updates:
  verify   all six check-v1 rows per case (accepted, corrected and verifier-only rows)
  nocheck  accepted answers ending in EOS, with no <|check|> protocol: the fair baseline
  plain    accepted answers inside the check protocol but without verifier labels. It cannot
           learn to stop after <|check|>, so it only reproduces the earlier 0% baseline.
Then scores held-out cases:
  verifier AUROC  draft + <|check|> score for correct vs. wrong drafts
  reject rate     share of correct drafts the verifier would revise (score < 0)
  accuracy        greedy answer, first draft and final answer after any revision
  fixed / broken  wrong first drafts revised to correct, and correct ones revised to wrong

The lookup task asks for one value among --lookup-keys in the prompt. Choose a key count
that leaves the nocheck baseline between about 30% and 70% correct: a verifier can only be
judged where the model gets a fair share of first drafts wrong but not nearly all of them.

    python -m experiments.pilot_verify --out work/pilot/verify
    python -m experiments.pilot_verify --conditions verify --evidence-layer 4 --evidence-heads 4 \\
        --out work/pilot/verify-deep
"""
import argparse
import json
import random
import statistics
import time
from dataclasses import replace
from pathlib import Path

import torch
from tokenizers import Tokenizer
from torch.utils.data import DataLoader, RandomSampler
from transformers import PreTrainedTokenizerFast

from data.verification_seed import self_check_rows
from data.verified_tasks import cases, copy_cases, lookup_cases
from inference.generate import decode_completion, generate_ids
from model import Aether8B, ModelConfig
from model.verifier import initial_evidence_state
from training.common import build_optimizer, decay_names
from training.schedule import lr_at
from training.sft import SFT, collate

METRICS = ("verifier_auroc", "correct_draft_reject_rate", "wrong_draft_accept_rate",
           "first_draft_accuracy", "final_accuracy", "revision_rate", "fixed_rate", "broken_rate")


def prompt(q):
    return f"<|user|>\n{q}\n<|assistant|>\n"


def training_cases(a):
    return (list(cases(a.math)) + list(copy_cases(a.copy))
            + list(lookup_cases(a.lookup, keys=a.lookup_keys)))


def training_rows(condition, train):
    rows = []
    for case in train:
        if condition == "verify":
            rows.extend(self_check_rows(case, "local-verified-tasks"))
        else:
            rows.append(dict(messages=[dict(role="user", content=case["q"]),
                                       dict(role="assistant", content=case["final"])]))
    return rows


def held_out(train_questions, count, lookup_keys):
    """In-distribution math (unseen questions), out-of-range math, copying and lookup."""
    math_in = [c for c in cases(count * 3, seed=7) if c["q"] not in train_questions][:count]
    return {"math_in_range": math_in,
            "math_new_range": list(cases(count, held_out=True)),
            "copy": list(copy_cases(count, held_out=True)),
            "lookup": list(lookup_cases(count, held_out=True, keys=lookup_keys))}


def load_base(path, tok, protocol, evidence_layer=0, evidence_heads=1, seed=42):
    state = torch.load(path, map_location="cpu", weights_only=True)
    cfg = ModelConfig.from_dict(state["config"])
    weights = dict(state["state_dict"])
    if protocol:
        cfg = replace(cfg, check_token_id=tok.token_to_id("<|check|>"),
                      revision_token_id=tok.token_to_id("<|revision|>"),
                      protocol_eos_token_id=tok.token_to_id("<|eos|>"),
                      protocol_assistant_token_id=tok.token_to_id("<|assistant|>"),
                      verifier_evidence_layer=evidence_layer, verifier_evidence_heads=evidence_heads)
        # Same initialization of the new verifier weights as training/sft.py.
        weights.setdefault("verifier_condition.weight", torch.zeros(cfg.hidden_size, 1))
        for key, value in initial_evidence_state(cfg, seed).items():
            weights.setdefault(key, value)
    model = Aether8B(cfg)
    model.load_state_dict(weights)
    return model


def auroc(positive, negative):
    wins = sum((p > n) + 0.5 * (p == n) for p in positive for n in negative)
    return wins / (len(positive) * len(negative))


@torch.no_grad()
def evaluate(model, tok, fast, sets, device):
    model.eval()
    protocol = model.cfg.check_token_id >= 0
    check = tok.token_to_id("<|check|>")
    revision = tok.token_to_id("<|revision|>")
    report = {}
    for name, items in sets.items():
        n = len(items)
        result = dict(cases=n)
        if protocol:
            def score(q, draft):
                ids = tok.encode(prompt(q)).ids + tok.encode(draft).ids + [check]
                return model(torch.tensor([ids], device=device), return_logits=False)["verification_logits"].item()
            good = [score(c["q"], c["final"]) for c in items]
            bad = [score(c["q"], c[key]) for c in items for key in ("wrong", "wrong2") if key in c]
            result.update(verifier_auroc=round(auroc(good, bad), 3),
                          correct_draft_reject_rate=round(sum(s < 0 for s in good) / n, 3),
                          wrong_draft_accept_rate=round(sum(s > 0 for s in bad) / len(bad), 3))
        first = final = revised = fixed = broken = 0
        for c in items:
            ids = torch.tensor([tok.encode(prompt(c["q"])).ids], device=device)
            out, length = generate_ids(model, ids, 24, tok.token_to_id("<|eos|>"))
            tokens = out[0].tolist()
            completion = tokens[length:]
            draft = completion[:completion.index(check)] if protocol and check in completion else completion
            first_ok = fast.decode(draft, skip_special_tokens=True).strip() == c["final"]
            final_ok = decode_completion(fast, tokens, length) == c["final"]
            first += first_ok
            final += final_ok
            fixed += final_ok and not first_ok
            broken += first_ok and not final_ok
            revised += protocol and revision in completion
        result.update(first_draft_accuracy=round(first / n, 3), final_accuracy=round(final / n, 3),
                      revision_rate=round(revised / n, 3),
                      fixed_rate=round(fixed / max(1, n - first), 3),
                      broken_rate=round(broken / max(1, first), 3))
        report[name] = result
        print(f"  {name} {result}", flush=True)
    model.train()
    return report


def train_one(a, condition, seed, data_path, tok, device):
    torch.manual_seed(seed)
    random.seed(seed)
    protocol = condition != "nocheck"
    data = SFT(data_path, tok, limit=256, protocol=protocol)
    loader = DataLoader(data, batch_size=a.batch,
                        sampler=RandomSampler(data, num_samples=a.steps * a.batch,
                                              generator=torch.Generator().manual_seed(seed)),
                        collate_fn=lambda b: collate(b, tok.token_to_id("<|pad|>")))
    model = load_base(a.base, tok, protocol, a.evidence_layer, a.evidence_heads, seed).to(device)
    cfg = dict(learning_rate=a.lr, betas=(0.9, 0.999), weight_decay=0.0, adam_epsilon=1e-8)
    opt = build_optimizer(model, decay_names(model), cfg)
    model.train()
    print(f"{condition} seed={seed}: rows={len(data):,} skipped={data.skipped} steps={a.steps}", flush=True)
    start = time.perf_counter()
    for step, batch in enumerate(loader):
        batch = {k: v.to(device) for k, v in batch.items()}
        for g in opt.param_groups:
            g["lr"] = lr_at(step, a.steps, a.lr, int(a.steps * 0.03), 0.1)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(**batch, return_logits=False)
            # Production SFT weights: router 0.001 / 0.0001, verifier 0.1.
            loss = (out["loss"] + 0.001 * out["router_aux_loss"] + 0.0001 * out["router_z_loss"]
                    + 0.1 * out["verification_loss"])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        if (step + 1) % 200 == 0:
            print(f"  step {step + 1} lm={out['loss'].item():.4f} verifier={out['verification_loss'].item():.4f}",
                  flush=True)
    return model, len(data), time.perf_counter() - start


def summarize(runs):
    """Mean and sample standard deviation over seeds for each condition, set and metric."""
    summary = {}
    for condition, by_seed in runs.items():
        reports = [run["held_out"] for run in by_seed.values()]
        summary[condition] = {}
        for name in reports[0]:
            summary[condition][name] = {}
            for metric in METRICS:
                values = [report[name][metric] for report in reports if metric in report[name]]
                if values:
                    spread = statistics.stdev(values) if len(values) > 1 else 0.0
                    summary[condition][name][metric] = dict(mean=round(statistics.fmean(values), 3),
                                                            std=round(spread, 3))
    return summary


def print_table(summary):
    columns = ("verifier_auroc", "wrong_draft_accept_rate", "first_draft_accuracy", "final_accuracy",
               "fixed_rate", "broken_rate")
    print("| set · condition | " + " | ".join(columns) + " |")
    print("| --- |" + " ---: |" * len(columns))
    for condition, sets in summary.items():
        for name, metrics in sets.items():
            cells = [f"{metrics[c]['mean']:.2f} ± {metrics[c]['std']:.2f}" if c in metrics else "–"
                     for c in columns]
            print(f"| {name} · {condition} | " + " | ".join(cells) + " |")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base", type=Path, default=Path("work/pilot/moe/model.pt"))
    p.add_argument("--tokenizer", type=Path, default=Path("work/pilot/tokenizer.json"))
    p.add_argument("--out", type=Path, default=Path("work/pilot/verify"))
    p.add_argument("--conditions", nargs="+", default=["verify", "nocheck"],
                   choices=["verify", "nocheck", "plain"])
    p.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    p.add_argument("--steps", type=int, default=400)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--math", type=int, default=2000, help="training arithmetic/Python cases")
    p.add_argument("--copy", type=int, default=1000, help="training record-copy cases")
    p.add_argument("--lookup", type=int, default=2000, help="training record-lookup cases")
    p.add_argument("--lookup-keys", type=int, default=6, help="values per lookup record")
    p.add_argument("--eval-cases", type=int, default=200, help="held-out cases per set")
    p.add_argument("--evidence-layer", type=int, default=0, help="decoder layer the verifier rereads")
    p.add_argument("--evidence-heads", type=int, default=1, help="verifier evidence attention heads")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    device = "cuda"
    tok = Tokenizer.from_file(str(a.tokenizer))
    fast = PreTrainedTokenizerFast(tokenizer_file=str(a.tokenizer), eos_token="<|eos|>", pad_token="<|pad|>")
    train = training_cases(a)
    sets = held_out({case["q"] for case in train}, a.eval_cases, a.lookup_keys)
    runs = {}
    for condition in a.conditions:
        path = a.out / f"sft-{condition}.jsonl"
        rows = training_rows(condition, train)
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        runs[condition] = {}
        for seed in a.seeds:
            model, count, seconds = train_one(a, condition, seed, path, tok, device)
            runs[condition][seed] = dict(rows=count, steps=a.steps, train_seconds=round(seconds, 1),
                                         held_out=evaluate(model, tok, fast, sets, device))
            del model
            torch.cuda.empty_cache()
    summary = summarize(runs)
    settings = {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()}
    (a.out / "result.json").write_text(json.dumps(dict(settings=settings, summary=summary, runs=runs),
                                                  indent=2, ensure_ascii=False), encoding="utf-8")
    print_table(summary)


if __name__ == "__main__":
    main()
