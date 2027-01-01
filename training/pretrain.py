import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil

from torch.utils.data import DataLoader
import yaml

from accelerate.utils import set_seed
from model import ModelConfig
from model.checkpoint import tokenizer_digest
from data.fingerprints import training_fingerprint
from training.schedule import describe, positive_lr, resolve_pretrain_steps, stage_settings
from training.batch import add_batch_args, positive
from training.common import (
    PackedText, TokenWindows, load_tokenizer, create_model, setup_training, train_updates, save_model,
)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--tokenizer", default="tokenizer/tokenizer.json")
    budget = p.add_mutually_exclusive_group()
    budget.add_argument("--target-tokens", type=positive, help="next-token prediction budget")
    budget.add_argument("--steps", type=positive)
    p.add_argument("--lr", type=positive_lr, help="override peak learning rate")
    p.add_argument("--seq-len", type=positive)
    p.add_argument("--out", type=Path, default=Path("checkpoints/pretrain"))
    p.add_argument("--save-every", type=int, default=10000, help="resume interval in updates, 0 disables")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--allow-unverified-data", action="store_true", help="allow trusted legacy .bin without provenance metadata")
    p.add_argument("--allow-repeat-data", action="store_true", help="allow repeating the corpus when the budget exceeds available windows")
    add_batch_args(p)
    a = p.parse_args()
    if a.save_every < 0:
        p.error("save interval must be >= 0")
    with (Path(__file__).resolve().parents[1] / "configs/base.yaml").open(encoding="utf-8") as stream:
        cfg = yaml.safe_load(stream)
    t = cfg["training"]
    shape = ModelConfig.from_dict(cfg["model"])
    a.seq_len = a.seq_len or t.get("seq_len", 2048)
    shape.check_length(a.seq_len)
    if not Path(a.tokenizer).is_file():
        p.error("a matching tokenizer file is required")
    digest = tokenizer_digest(a.tokenizer)
    from tokenizers import Tokenizer
    vocab = Tokenizer.from_file(a.tokenizer).get_vocab()
    if not vocab or max(vocab.values()) >= shape.vocab_size:
        p.error("tokenizer IDs exceed the model vocabulary")
    if not a.resume and a.out.exists() and any(a.out.iterdir()):
        p.error("output directory is not empty; select a new --out or use --resume")
    if a.resume and (a.out / "model.pt").exists():
        p.error("training already completed in this output directory; use a new directory")
    acc, batch, effective = setup_training(a, t)
    # Only rank 0 reads the corpus. Broadcast errors as well as the digest.
    from accelerate.utils import broadcast_object_list
    result = [None]
    if acc.is_main_process:
        try:
            result[0] = (training_fingerprint(a.data, shape.vocab_size, digest,
                                              allow_unverified=a.allow_unverified_data), None)
        except (OSError, ValueError, KeyError) as exc:
            result[0] = (None, str(exc))
    broadcast_object_list(result, from_process=0)
    data_digest, error = result[0]
    if error:
        p.error(error)
    tokens = effective * a.seq_len
    total = resolve_pretrain_steps(t, effective, a.seq_len, steps=a.steps, target=a.target_tokens)
    t = stage_settings(t, total, lr=a.lr)
    set_seed(t["seed"])
    acc.print(f"{describe(t, total)} "
              f"global_input_tokens_per_step={tokens:,} predictions_per_step={effective*(a.seq_len-1):,}",
              flush=True)

    step_file = a.out / "step.json"
    previous = None
    start = 0
    layout = {"seq_len": a.seq_len, "effective_batch": effective, "data": str(Path(a.data).resolve())}
    layout.update(model=vars(shape), tokenizer_sha256=digest, data_sha256=data_digest,
                  dtype=t.get("dtype", "bf16"), allow_repeat_data=a.allow_repeat_data,
                  total=total, schedule={k: t[k] for k in (
        "learning_rate", "warmup_steps", "min_lr_ratio", "betas", "weight_decay",
        "adam_epsilon", "grad_clip", "router_aux_loss_coef", "router_z_loss_coef")})
    if a.data.endswith(".manifest.json"):
        manifest = Path(a.data).read_bytes()
        recorded = json.loads(manifest).get("tokenizer_sha256")
        if recorded and recorded != digest:
            p.error("tokenizer does not match the prepared pretraining shards")
        layout["manifest_sha256"] = hashlib.sha256(manifest).hexdigest()
    if a.resume:
        saved = json.loads(step_file.read_text(encoding="utf-8"))
        if any(saved.get(k) != v for k, v in layout.items()):
            p.error("resume requires matching architecture, tokenizer, data, sequence length, batch, total updates and optimizer schedule")
        start = saved["step"]
        if saved["state"] != f"state-{start}" or not 0 < start < total:
            p.error("invalid resume state or no remaining updates")
        previous = a.out / saved["state"]

    windows = dict(length=(total - start) * effective, start=start * effective, allow_repeat=a.allow_repeat_data)
    if a.data.endswith((".bin", ".manifest.json")):
        data = TokenWindows(a.data, a.seq_len, **windows)
    else:
        data = PackedText(a.data, load_tokenizer(a.tokenizer), a.seq_len, **windows)
    loader = DataLoader(data, batch_size=batch, pin_memory=acc.device.type == "cuda")
    model = create_model(acc, cfg["model"], t)
    for update, wrapped in train_updates(acc, model, loader, t, total, start, previous):
        if update == total:
            save_model(acc, wrapped, a.out, digest)
        elif a.save_every and update % a.save_every == 0:
            # Only gather the standalone model at completion. Publish new state before retiring old.
            state = a.out / f"state-{update}"
            acc.save_state(str(state))
            acc.wait_for_everyone()
            if acc.is_main_process:
                tmp = step_file.with_suffix(".json.tmp")
                tmp.write_text(json.dumps(dict(layout, step=update, state=state.name)), encoding="utf-8")
                os.replace(tmp, step_file)
                if previous:
                    shutil.rmtree(previous)
            previous = state


if __name__ == "__main__":
    main()
