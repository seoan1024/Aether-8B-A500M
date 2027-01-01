import gzip, json, os, torch
import numpy as np
from itertools import islice
from training.schedule import lr_at
from torch.utils.data import Dataset, IterableDataset

class PackedText(IterableDataset):
    def __init__(self, path, tokenizer, seq_len, length=None, start=0, allow_repeat=True):
        if seq_len < 2:
            raise ValueError("seq_len must be at least 2")
        self.path, self.tok, self.seq = path, tokenizer, seq_len
        self.length, self.start = length, start
        self.allow_repeat = allow_repeat

    def __iter__(self):
        if self.length is None:
            yield from self.windows()
            return
        # Repeat full windows across corpus boundaries, never flush a short microbatch.
        seen = 0
        while seen < self.start + self.length:
            before = seen
            for row in self.windows():
                if seen >= self.start:
                    yield row
                seen += 1
                if seen == self.start + self.length:
                    return
            if seen == before:
                raise RuntimeError("pretraining stream has no complete windows")
            if not self.allow_repeat and seen < self.start + self.length:
                raise RuntimeError("pretraining data exhausted; explicitly enable repetition to continue")

    def windows(self):
        buf=[]
        eos=self.tok.token_to_id("<|eos|>")
        opener=gzip.open if str(self.path).endswith(".gz") else open
        with opener(self.path,"rt",encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                if row.get("split", "train") != "train":
                    raise ValueError("refusing to pretrain on held-out text")
                buf.extend(self.tok.encode(row.get("text","")).ids)
                buf.append(eos)
                while len(buf)>=self.seq:
                    # The model shifts internally, so inputs and labels are the same window.
                    ids=torch.tensor(buf[:self.seq],dtype=torch.long)
                    del buf[:self.seq-1]
                    yield {"input_ids":ids,"labels":ids.clone()}

class TokenWindows(Dataset):
    """Read uint16 shards as one stream. A boundary never drops a next-token target."""
    def __init__(self, path, seq_len, length=None, start=0, allow_repeat=True):
        from pathlib import Path
        if seq_len < 2:
            raise ValueError("seq_len must be at least 2")
        path = Path(path)
        self.seq, self.start = seq_len, start
        self.paths, self.ends, self.maps = [], [], {}
        if path.name.endswith(".manifest.json"):
            manifest = json.loads(path.read_text(encoding="utf-8"))
            if not manifest.get("complete"):
                raise ValueError("finish data preparation before training")
            for part in manifest["shards"]:
                shard = path.parent / part["file"]
                if shard.stat().st_size != part["tokens"] * 2:
                    raise ValueError(f"wrong shard size: {shard}")
                self.paths.append(shard)
        else:
            self.paths.append(path)
        total = 0
        for shard in self.paths:
            size = shard.stat().st_size
            if not size or size % 2:
                raise ValueError(f"invalid uint16 data: {shard}")
            total += size // 2
            self.ends.append(total)
        self.windows = max(0, (total - 1) // (seq_len - 1))
        if not self.windows:
            raise ValueError(f"{path}: fewer than {seq_len} tokens")
        self.length = self.windows if length is None else length
        if not allow_repeat and self.start + self.length > self.windows:
            raise ValueError("not enough token windows; prepare more data or explicitly enable repetition")

    def __len__(self):
        return self.length

    def __getitem__(self, i):
        from bisect import bisect_right
        pos = (self.start + i) % self.windows * (self.seq - 1)
        part = bisect_right(self.ends, pos)
        window = np.empty(self.seq, dtype=np.int64)
        filled = 0
        while filled < self.seq:
            if part not in self.maps:
                self.maps[part] = np.memmap(self.paths[part], dtype="<u2", mode="r")
            offset = pos - (self.ends[part - 1] if part else 0)
            take = min(self.seq - filled, self.ends[part] - pos)
            window[filled:filled + take] = self.maps[part][offset:offset + take]
            pos += take
            filled += take
            part += 1
        ids = torch.from_numpy(window)
        return {"input_ids": ids, "labels": ids.clone()}

def load_tokenizer(path):
    from tokenizers import Tokenizer
    return Tokenizer.from_file(str(path))

_WRAPPERS=("_fsdp_wrapped_module.","_checkpoint_wrapped_module.","_orig_mod.","module.")

def _clean(name):
    for w in _WRAPPERS:
        name=name.replace(w,"")
    return name

def decay_names(model):
    """Call before accelerate wraps the model (FSDP shards change parameter shapes).
    Only dense 2-D matrices decay. Norms, the token table and the expert bank do not:
    a rarely routed expert would otherwise be decayed every step with no gradient."""
    return {n for n,p in model.named_parameters()
            if p.ndim==2 and "embed.table" not in n and "verifier" not in n}

def build_optimizer(model,decay,train_cfg):
    groups=[[],[]]
    for n,p in model.named_parameters():
        groups[0 if _clean(n) in decay else 1].append(p)
    # Fused kernels only when every parameter is on the GPU (not with FSDP CPU offload).
    fused=all(p.is_cuda for g in groups for p in g)
    return torch.optim.AdamW([{"params":groups[0],"weight_decay":train_cfg["weight_decay"]},{"params":groups[1],"weight_decay":0.0}],
                             lr=train_cfg["learning_rate"],betas=tuple(train_cfg["betas"]),eps=train_cfg["adam_epsilon"],fused=fused)

def set_lr(opt,lr):
    for g in opt.param_groups:
        g["lr"]=lr

def save_model(acc,model,out,tokenizer_sha256=None):
    """Collective under FSDP: every rank must call this."""
    state=acc.get_state_dict(model)
    if acc.is_main_process:
        os.makedirs(out,exist_ok=True)
        tmp=os.path.join(out,"model.pt.tmp")
        config = acc.unwrap_model(model).cfg
        torch.save({"config":dict(config.__dict__), "model_type":config.model_type,
                    "tokenizer_sha256":tokenizer_sha256, "state_dict":state}, tmp)
        os.replace(tmp,os.path.join(out,"model.pt"))
    acc.wait_for_everyone()


def setup_training(args, training=None):
    from accelerate import Accelerator
    from accelerate.utils import GradientAccumulationPlugin
    from training.batch import local_batch
    from training.schedule import precision_mode

    # Reduce each FSDP microbatch so no_sync does not retain full unsharded gradients.
    plugin = GradientAccumulationPlugin(sync_with_dataloader=False, sync_each_batch=True)
    acc = Accelerator(mixed_precision=precision_mode(training or {}), gradient_accumulation_plugin=plugin)
    batch, steps = local_batch(args.batch_size, args.gradient_accumulation_steps, acc.num_processes)
    acc.gradient_accumulation_steps = steps
    effective = batch * steps * acc.num_processes
    acc.print(f"microbatch_per_rank={batch} accumulation={steps} ranks={acc.num_processes} "
              f"effective_batch={effective}", flush=True)
    return acc, batch, effective


def create_model(acc, config, training, checkpoint=None):
    from model import Aether8B, ModelConfig

    # FSDP1 materializes empty blocks on the other ranks and broadcasts rank 0.
    fsdp = getattr(acc.state, "fsdp_plugin", None)
    empty = fsdp is not None and fsdp.sync_module_states and not acc.is_main_process
    with torch.device("meta" if empty or checkpoint is not None else "cpu"):
        model = Aether8B(ModelConfig.from_dict(config))
    if checkpoint is not None and not empty:
        model.load_state_dict(checkpoint, assign=True)
    model.gradient_checkpointing = training.get("gradient_checkpointing", True)
    return model


def accumulate_offloaded_grads(model, buffers, final):
    # FSDP CPU offload overwrites its host gradient on each synced backward.
    # Sum into independent host buffers so we can release GPU gradients immediately.
    for p in model.parameters():
        if p.grad is None:
            if final and p in buffers:
                p.grad = buffers.pop(p)
        elif final:
            if p in buffers:
                p.grad.add_(buffers.pop(p))
        elif p in buffers:
            buffers[p].add_(p.grad)
        else:
            buffers[p] = p.grad.clone()
    if not final:
        model.zero_grad(set_to_none=True)


def weighted_batches(acc, loader, sft):
    """Give each LM target and verifier-labeled row equal weight per update."""
    if not sft:
        for batch in loader:
            yield batch, (1.0, 1.0)
        return
    batches = iter(loader)
    steps = acc.gradient_accumulation_steps
    # Buffer only the integer inputs for one update. Forward activations are never queued.
    while group := list(islice(batches, steps)):
        if len(group) != steps:
            raise RuntimeError("incomplete SFT accumulation cycle")
        counts = torch.stack([(b["labels"][:, 1:] != -100).sum() for b in group])
        verify_counts = torch.stack([
            ((b.get("verification_token_labels", torch.empty(0)) >= 0).sum()
             + (b.get("verification_labels", torch.empty(0)) >= 0).sum()) for b in group
        ])
        total = acc.reduce(counts.sum(), reduction="sum")
        verify_total = acc.reduce(verify_counts.sum(), reduction="sum")
        # Undo Accelerate's division by steps and the distributed gradient mean.
        weights = counts.float() * (steps * acc.num_processes) / total.clamp_min(1)
        verify_weights = verify_counts.float() * (steps * acc.num_processes) / verify_total.clamp_min(1)
        yield from ((batch, (weight, verify_weight))
                    for batch, weight, verify_weight in zip(group, weights, verify_weights))


def train_updates(acc, model, loader, cfg, total, start=0, resume=None, *, sft=False):
    decay = decay_names(model)
    model = acc.prepare(model)
    opt = acc.prepare(build_optimizer(model, decay, cfg))
    if resume:
        acc.load_state(str(resume))
        # Saves are always on update boundaries, even if the rank count changes.
        acc.step = 0
    model.train()
    fsdp = getattr(acc.state, "fsdp_plugin", None)
    offload = getattr(getattr(fsdp, "cpu_offload", None), "offload_params", False)
    buffers = {}
    update = start
    running = torch.zeros(5, device=acc.device)
    micro = 0
    for batch, (weight, verify_weight) in weighted_batches(acc, acc.prepare(loader), sft):
        with acc.accumulate(model):
            with acc.autocast():
                out = model(**batch, return_logits=False)
                lm = out["loss"] * weight
                loss = (lm + cfg["router_aux_loss_coef"] * out["router_aux_loss"]
                        + cfg.get("router_z_loss_coef", 0.0) * out["router_z_loss"]
                        + cfg.get("verifier_loss_coef", 0.0) * verify_weight * out["verification_loss"])
            acc.backward(loss)
            running += torch.stack([loss, lm, out["router_aux_loss"], out["router_z_loss"], out["verification_loss"]]).detach()
            micro += 1
            if offload and acc.gradient_accumulation_steps > 1:
                accumulate_offloaded_grads(model, buffers, acc.sync_gradients)
            if not acc.sync_gradients:
                continue
            lr = lr_at(update, total, cfg["learning_rate"], cfg["warmup_steps"], cfg["min_lr_ratio"])
            set_lr(opt, lr)
            norm = acc.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
            # Do not let one bad update poison the optimizer or a resume checkpoint.
            finite = torch.isfinite(running).all()
            if norm is not None:
                finite = finite & torch.isfinite(norm)
            if acc.reduce(finite.int(), reduction="sum").item() != acc.num_processes:
                raise FloatingPointError(f"non-finite loss or gradient before optimizer step {update + 1}")
            opt.step()
            opt.zero_grad(set_to_none=True)
        update += 1
        if update % 10 == 0 or update in (1, cfg["warmup_steps"], total):
            mean = acc.reduce(running / micro, reduction="mean")
            if acc.is_main_process:
                loss_avg, lm_avg, aux_avg, z_avg, verify_avg = mean.tolist()
                print(f"optimizer_step={update}/{total} lr={lr:.6g} loss={loss_avg:.4f} "
                      f"lm={lm_avg:.4f} router={aux_avg:.4f} z={z_avg:.4f} verifier={verify_avg:.4f}", flush=True)
            running.zero_()
            micro = 0
        yield update, model
    if update != total:
        raise RuntimeError(f"training ended after {update}/{total} updates")
