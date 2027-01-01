import argparse, functools, json, yaml, torch
from collections import Counter, defaultdict
from pathlib import Path
from training.mixture import balanced_indices, quotas
from torch.utils.data import Dataset, DataLoader, RandomSampler
from accelerate.utils import set_seed
from model import ModelConfig
from model.checkpoint import read_checkpoint, tokenizer_digest
from training.schedule import describe, positive_lr, resolve_sft_steps, stage_settings
from training.batch import add_batch_args, positive
from training.common import load_tokenizer, create_model, setup_training, train_updates, save_model


def shorten_qa(row, tok, excess):
    """Shorten long reading rows while retaining their prompt and an answer span when present."""
    user, reply = row["messages"]
    content = user["content"]
    if "\n질문: " in content:
        body, _, question = content.rpartition("\n질문: ")
        prefix = "본문에 근거해서 답하세요.\n" if row["group"] == "mrc" else "문맥을 읽고 질문에 답하세요.\n문맥: "
        if not body.startswith(prefix):
            return None
        context = body[len(prefix):]
        suffix = "\n질문: " + question
    elif row["group"] == "mrc" and content.startswith("다음 글의 핵심을 담은 제목을 한 줄로 쓰세요.\n"):
        prefix = "다음 글의 핵심을 담은 제목을 한 줄로 쓰세요.\n"
        context, suffix = content[len(prefix):], ""
    else:
        return None
    answer = reply["content"]
    start = context.find(answer)
    offsets = tok.encode(context).offsets
    budget = len(offsets) - excess - 8  # leave space for boundary merges
    if budget < 1:
        return None
    if start >= 0:
        first = next((k for k, (_, end) in enumerate(offsets) if end > start), len(offsets))
        last = next((k for k, (begin, _) in enumerate(offsets) if begin >= start + len(answer)), len(offsets))
        if budget < max(1, last - first):
            return None
        left = max(0, last - budget)
        right = min(first, len(offsets) - budget)
        pos = left + (row.get("source_row", 0) * 7919 + 17) % (right - left + 1)
    else:
        # Impossible-answer and title rows have no extractive answer span to preserve.
        pos = min(max(0, (len(offsets) - budget) // 2), len(offsets) - budget)
    excerpt = context[offsets[pos][0]:offsets[pos + budget - 1][1]]
    if start >= 0 and answer not in excerpt:
        return None
    return prefix + excerpt + suffix

class SFT(Dataset):
    def __init__(self, path, tok, limit=2048, protocol=True):
        """``protocol=False`` trains plain answers ending in EOS, without <|check|>,
        even when the tokenizer has the protocol tokens (a no-check baseline)."""
        self.rows = []
        self.targets = []
        self.verification_labels = []
        self.verification_tokens = []
        self.groups = defaultdict(list)
        self.skipped = 0
        eos = tok.token_to_id("<|eos|>")
        if eos is None:
            raise ValueError("SFT tokenizer must contain <|eos|>")
        with open(path, encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                if row.get("verification_label", -1) not in (-1, 0, 1):
                    raise ValueError("verification_label must be -1, 0, or 1")
                if row.get("split", "train") != "train":
                    raise ValueError("Refusing to train on held-out SFT rows")
                ids, labels = [], []

                def add(text, train=False, mask_loss=False):
                    part = tok.encode(text).ids
                    check = tok.token_to_id("<|check|>") if protocol else None
                    if train and check is not None:
                        part.append(check)
                        ids.extend(part)
                        labels.extend(part if not mask_loss else [-100] * len(part))
                        # Ordinary reference answers have no independent
                        # verification annotation. Never invent a positive label.
                        explicit = row.get("verification_label", -1)
                        if explicit in (0, 1):
                            token_targets[len(ids) - 1] = explicit
                        ids.append(eos)
                        # EOS at a check directly trains the verifier decision.
                        # Leave that decision to explicitly labeled examples.
                        labels.append(eos if not mask_loss and explicit == 1 else -100)
                        return
                    if train:
                        part.append(eos)
                    ids.extend(part)
                    labels.extend(part if train and not mask_loss else [-100] * len(part))

                token_targets = {}
                if row.get("protocol") == "check-v1":
                    if not protocol:
                        raise ValueError("check-v1 rows need the check protocol")
                    check = tok.token_to_id("<|check|>")
                    revision = tok.token_to_id("<|revision|>")
                    if check is None or revision is None:
                        raise ValueError("check-v1 requires migrated tokenizer")
                    targets = row.get("verification_targets")
                    expected = 2 if "revision" in row else 1
                    if (not isinstance(targets, list) or len(targets) != expected
                            or any(type(v) is not int or v not in (0, 1) for v in targets)):
                        raise ValueError("check-v1 needs one binary target per check")
                    add(row["prompt"])
                    draft = tok.encode(row["draft"]).ids
                    # Rejected drafts provide context without teaching the error.
                    train_draft = not row.get("verification_only") and "revision" not in row
                    ids.extend(draft)
                    labels.extend(draft if train_draft else [-100] * len(draft))
                    ids.append(check)
                    labels.append(check if not row.get("verification_only") else -100)
                    token_targets[len(ids) - 1] = row["verification_targets"][0]
                    if "revision" in row:
                        ids.append(revision)
                        labels.append(-100 if row.get("verification_only") else revision)
                        part = tok.encode(row["revision"]).ids
                        ids.extend(part)
                        labels.extend([-100] * len(part) if row.get("verification_only") else part)
                        ids.append(check)
                        labels.append(-100 if row.get("verification_only") else check)
                        token_targets[len(ids) - 1] = row["verification_targets"][1]
                    if not row.get("verification_only"):
                        ids.append(eos)
                        labels.append(eos)  # Learn the accept/terminate decision.
                elif "prompt" in row:
                    add(row["prompt"])
                    add(row["completion"], train=True, mask_loss=row.get("verification_label") == 0)
                else:
                    last_turn = 0
                    for message in row.get("messages", []):
                        role = message.get("role", "user").lower()
                        marker = {"system": "<|system|>", "user": "<|user|>"}.get(role, "<|assistant|>")
                        content = str(message.get("content", ""))
                        if role == "assistant":
                            # The generation prompt ends at this newline, so the
                            # reply is encoded separately, as it is generated.
                            add(marker + "\n")
                            add(content, train=True, mask_loss=row.get("verification_label") == 0)
                            if row.get("group") == "dialogue":
                                if len(ids) > limit:
                                    del ids[last_turn:]
                                    del labels[last_turn:]
                                    token_targets = {pos: label for pos, label in token_targets.items() if pos < last_turn}
                                    break
                                last_turn = len(ids)
                        else:
                            # Encode the whole turn as the chat template does, so
                            # leading whitespace merges with the marker newline alike.
                            add(marker + "\n" + content + "\n")
                    if len(ids) > limit and row.get("group") in ("mrc", "kosquad"):
                        excerpt = shorten_qa(row, tok, len(ids) - limit)
                        if excerpt:
                            ids.clear()
                            labels.clear()
                            token_targets.clear()
                            add("<|user|>\n" + excerpt + "\n")
                            add("<|assistant|>\n")
                            add(row["messages"][1]["content"], train=True, mask_loss=row.get("verification_label") == 0)
                # No shifted target after truncation would make cross entropy undefined.
                has_lm_target = any(v != -100 for v in labels[1:limit])
                has_verify_target = bool(token_targets) or row.get("verification_label") in (0, 1)
                if ((row.get("group") or has_verify_target) and len(ids) > limit) or len(ids) < 2 or not (has_lm_target or has_verify_target):
                    self.skipped += 1
                    continue
                # Avoid retaining Python integers for the entire corpus on every rank.
                self.groups[row.get("group", "custom")].append(len(self.rows))
                self.targets.append(sum(v != -100 for v in labels[1:limit]))
                self.verification_labels.append(-1.0 if token_targets else float(row.get("verification_label", -1)))
                self.verification_tokens.append(token_targets)
                self.rows.append(torch.tensor([ids[:limit], labels[:limit]], dtype=torch.int32))

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        ids, labels = self.rows[i].long()
        targets = torch.full_like(ids, -1)
        for pos, label in self.verification_tokens[i].items():
            targets[pos] = label
        return {"input_ids": ids, "labels": labels, "verification_token_labels": targets,
                "verification_labels": torch.tensor(self.verification_labels[i])}


def collate(rows, pad_id):
    from torch.nn.utils.rnn import pad_sequence
    ids = pad_sequence([r["input_ids"] for r in rows], batch_first=True, padding_value=pad_id)
    labels = pad_sequence([r["labels"] for r in rows], batch_first=True, padding_value=-100)
    verify = torch.stack([r["verification_labels"] for r in rows])
    lengths = torch.tensor([len(r["input_ids"]) for r in rows])
    # Right padding preserves causality. The mask skips padded FFNs and routing.
    mask = torch.arange(ids.size(1)) < lengths[:, None]
    token_targets = pad_sequence([r["verification_token_labels"] for r in rows], batch_first=True, padding_value=-1)
    return {"input_ids": ids, "labels": labels, "token_mask": mask, "verification_labels": verify,
            "verification_token_labels": token_targets}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--tokenizer", default="tokenizer/tokenizer.json")
    budget = p.add_mutually_exclusive_group()
    budget.add_argument("--steps", type=positive, help="override SFT optimizer update count")
    budget.add_argument("--epochs", type=positive)
    p.add_argument("--mix", help="YAML with sft_mix row weights for fixed-step training")
    p.add_argument("--lr", type=positive_lr, help="override peak learning rate")
    p.add_argument("--seq-len", type=positive)
    p.add_argument("--out", default="checkpoints/sft")
    p.add_argument("--init", default="checkpoints/pretrain/model.pt")
    add_batch_args(p)
    a = p.parse_args()
    output = Path(a.out)
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        p.error("SFT output directory must be empty; select a new --out")
    if a.mix and a.epochs:
        p.error("--mix requires a fixed step budget")
    with (Path(__file__).resolve().parents[1] / "configs/base.yaml").open(encoding="utf-8") as stream:
        cfg = yaml.safe_load(stream)
    t = cfg["training"]
    shape = ModelConfig.from_dict(cfg["model"])
    a.seq_len = a.seq_len or t.get("seq_len", 2048)
    shape.check_length(a.seq_len)
    state = read_checkpoint(a.init, tokenizer=a.tokenizer)
    actual = ModelConfig.from_dict(state["config"])
    from dataclasses import replace
    if replace(actual, vocab_size=shape.vocab_size, check_token_id=-1, revision_token_id=-1, protocol_eos_token_id=-1, protocol_assistant_token_id=-1) != shape or actual.vocab_size < shape.vocab_size:
        raise ValueError("checkpoint architecture does not match the selected training config")
    digest = tokenizer_digest(a.tokenizer)
    acc, batch, effective = setup_training(a, t)
    tok = load_tokenizer(a.tokenizer)
    if actual.check_token_id >= 0:
        for token, expected in (("<|check|>", actual.check_token_id), ("<|revision|>", actual.revision_token_id), ("<|eos|>", actual.protocol_eos_token_id)):
            if tok.token_to_id(token) != expected:
                raise ValueError(f"tokenizer protocol mismatch: {token}")
    elif tok.token_to_id("<|check|>") is not None:
        # Fresh pretraining already uses the protocol tokenizer. Bind its IDs
        # before SFT so the saved model uses the same generation protocol.
        if tok.token_to_id("<|assistant|>") is None:
            raise ValueError("tokenizer lacks assistant token")
        actual = replace(actual, check_token_id=tok.token_to_id("<|check|>"),
                         revision_token_id=tok.token_to_id("<|revision|>"),
                         protocol_eos_token_id=tok.token_to_id("<|eos|>"),
                         protocol_assistant_token_id=tok.token_to_id("<|assistant|>"))
        state["config"] = vars(actual)
    if actual.check_token_id >= 0 and actual.protocol_assistant_token_id < 0:
        assistant_id = tok.token_to_id("<|assistant|>")
        if assistant_id is None:
            raise ValueError("tokenizer lacks assistant token")
        actual = replace(actual, protocol_assistant_token_id=assistant_id)
    if actual.protocol_assistant_token_id >= 0:
        if tok.token_to_id("<|assistant|>") != actual.protocol_assistant_token_id:
            raise ValueError("tokenizer assistant token mismatch")
        state["config"] = vars(actual)
        state["state_dict"].pop("verifier_match_weight", None)
        state["state_dict"].setdefault("verifier_condition.weight", torch.zeros(actual.hidden_size, 1))
        from model.verifier import initial_evidence_state
        evidence = initial_evidence_state(actual, t.get("seed", 42))
        present = set(evidence) & set(state["state_dict"])
        if present and present != set(evidence):
            raise ValueError("incomplete verifier evidence weights")
        for key, value in evidence.items():
            state["state_dict"].setdefault(key, value)
        state["state_dict"].pop("verifier_decision.weight", None)
        state["state_dict"].pop("verifier_decision.bias", None)
    data = SFT(a.data, tok, limit=a.seq_len)
    if not len(data):
        raise SystemExit("SFT dataset has no trainable rows (increase --seq-len?)")
    steps = resolve_sft_steps(t, len(data), effective, steps=a.steps, epochs=a.epochs)
    t = stage_settings(t, steps, sft=True, lr=a.lr)
    set_seed(t["seed"])
    acc.print(f"rows={len(data):,} skipped={data.skipped:,} draws={steps * effective:,} {describe(t, steps)}", flush=True)
    if a.mix:
        counts = quotas(a.mix, steps * effective)
        sampler = balanced_indices(data.groups, counts, t["seed"])
        if acc.is_main_process:
            frequency = Counter(sampler)
            report = {}
            for group, n in counts.items():
                indices = data.groups[group]
                size = len(indices)
                repeats = max(0, n - size)
                targets = sum(frequency[i] * data.targets[i] for i in indices)
                report[group] = dict(usable=size, draws=n, repeats=repeats, supervised_tokens=targets)
                warning = " WARNING: more than 3 passes" if n > 3 * size else ""
                acc.print(f"{group}: usable={size:,} draws={n:,} repeats={repeats:,} targets={targets:,}{warning}")
            Path(a.out).mkdir(parents=True, exist_ok=True)
            (Path(a.out) / "sft-plan.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    else:
        sampler = RandomSampler(data, num_samples=steps * effective, generator=torch.Generator().manual_seed(t["seed"]))
    dl = DataLoader(data, batch_size=batch, sampler=sampler,
                    collate_fn=functools.partial(collate, pad_id=tok.token_to_id("<|pad|>")))
    model = create_model(acc, state["config"], t, state["state_dict"])
    del state
    for update, wrapped in train_updates(acc, model, dl, t, steps, sft=True):
        if update == steps:
            save_model(acc, wrapped, a.out, digest)


if __name__ == "__main__":
    main()
