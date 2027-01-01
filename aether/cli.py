"""User-facing command line for installing, testing, training, evaluating, and exporting."""
import argparse, json, os, shutil, subprocess, sys
from pathlib import Path
from training.batch import add_batch_args, local_batch, positive
from training.schedule import describe, positive_lr, precision_mode, resolve_pretrain_steps, resolve_sft_steps, stage_settings

ROOT=Path(__file__).resolve().parents[1]

def run_module(module,*args):
    subprocess.run([sys.executable,"-m",module,*map(str,args)],check=True)

def prepare_sft(args):
    out=Path(args.work_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    import yaml
    specs = yaml.safe_load((ROOT / "data/sources.yaml").read_text(encoding="utf-8"))["sft"]
    paths = [out / f"sft-{s['group']}.jsonl" for s in specs if "url" in s]
    run_module("data.sft", "--all", "--out", out)
    seq_len = 512 if args.low_vram else args.seq_len
    local = out / "sft-exercises.jsonl"
    run_module("data.exercises", "--out", local, "--tokenizer", Path.cwd() / args.tokenizer,
               "--seq-len", seq_len)
    paths.append(local)
    # Verification cases built from public rows whose answers can be checked by rule.
    from data.general_review import GROUPS
    general = out / "sft-general-review.jsonl"
    run_module("data.general_review", "--inputs", *(out / f"sft-{group}.jsonl" for group in GROUPS),
               "--out", general, "--tokenizer", Path.cwd() / args.tokenizer, "--seq-len", seq_len)
    paths.append(general)
    verified=out/"sft-verified-tasks.jsonl"
    run_module("data.verified_tasks", "--out", verified, "--count", 2000)
    paths.append(verified)
    copy=out/"sft-verified-copy.jsonl"
    run_module("data.verified_tasks", "--out", copy, "--count", 1000, "--task", "copy")
    paths.append(copy)
    seed=out/"sft-verification.jsonl"
    run_module("data.verification_seed","--out",seed)
    paths.append(str(seed))
    run_module("data.combine_sft","--inputs",*paths,"--out",out/"sft.jsonl")

def prepare_pretraining(args):
    work=Path(args.work_dir).resolve()
    work.mkdir(parents=True, exist_ok=True)
    tokenizer=Path.cwd()/args.tokenizer
    sample=work/"tokenizer_corpus.jsonl"
    mixed=work/"pretrain-mix.bin"
    manifest=Path(str(mixed)+".manifest.json")
    if args.resume:
        if not manifest.is_file() or not (Path.cwd()/args.pretrain_out/"step.json").is_file():
            raise SystemExit("--resume needs a prepared manifest and pretraining step.json")
        if not json.loads(manifest.read_text(encoding="utf-8")).get("complete"):
            raise SystemExit("Incomplete data. Use --resume-data to finish preparation first.")
    elif not args.resume_data:
        run_module("data.tokenizer_sample","--bytes-per-language",args.tokenizer_sample_bytes,"--out",sample)
        run_module("tokenizer.train","--files",sample,"--out",tokenizer)
    if not tokenizer.is_file():
        raise SystemExit(f"Missing tokenizer: {tokenizer}")
    resume=["--resume"] if args.resume_data or args.resume else []
    run_module("data.mix_pretrain","--tokenizer",tokenizer,"--tokens-per-language",args.tokens_per_language,
               "--out",mixed,"--shard-tokens",1_000_000_000,*resume)
    return manifest,tokenizer


def check_output_locations(args):
    """Check all stages before any data preparation can overwrite artifacts."""
    work = Path(args.work_dir).resolve()
    def occupied(path):
        path = Path(path)
        return path.exists() and (not path.is_dir() or any(path.iterdir()))
    if args.stage in (None, "pretraining"):
        if args.resume and (Path(args.pretrain_out) / "model.pt").exists():
            raise SystemExit("Pretraining already has a final model.pt; choose a new output directory")
        if not args.resume:
            if occupied(args.pretrain_out):
                raise SystemExit(f"Pretraining output is not empty: {args.pretrain_out}; choose a new --pretrain-out")
            if not args.resume_data and Path(args.tokenizer).exists():
                raise SystemExit(f"Tokenizer already exists: {args.tokenizer}; select a new --tokenizer or use --resume-data")
            if not args.resume_data and (list(work.glob("pretrain-mix*")) or (work / "tokenizer_corpus.jsonl").exists()):
                raise SystemExit(f"Pretraining data already exists in {work}; choose a new --work-dir or use --resume-data")
    if args.stage in (None, "sft"):
        if occupied(args.sft_out):
            raise SystemExit(f"SFT output is not empty: {args.sft_out}; choose a new --sft-out")
        if (work / "sft.jsonl").exists() or list(work.glob("sft-*.jsonl")):
            raise SystemExit(f"SFT data already exists in {work}; choose a new --work-dir")

def print_cost(shape, tokens, seq):
    from model.parameter_count import ASSUMED_MFU, training_cost
    cost = training_cost(shape, tokens, seq)
    print(f"pretraining compute ~{cost['flops']:.2e} FLOPs; ~{cost['h100_days']:,.0f} H100-days at "
          f"{ASSUMED_MFU:.0%} utilization; weights, gradients and AdamW state ~{cost['state_bytes'] / 1e9:,.0f} GB "
          "before activations" + (", more than one 80 GB GPU holds: shard with FSDP or offload to CPU"
                                  if cost["state_bytes"] > 80e9 else ""))


def plan_training(args, seq, training, shape=None):
    if args.stage != "sft":
        batch = args.batch_size * args.gradient_accumulation_steps
        per_update = batch * (seq - 1)
        total = resolve_pretrain_steps(training, batch, seq, steps=args.pre_steps, target=args.target_tokens)
        cfg = stage_settings(training, total, lr=args.pre_lr)
        if args.tokens_per_language is None:
            # A continuous stream needs one initial token before the first target.
            args.tokens_per_language = total * per_update // 2 + 1
        if args.dry_run:
            print(f"pretraining effective_batch={batch} seq_len={seq} targets_per_update={per_update:,} "
                  f"planned_targets={total * per_update:,} tokens_per_language={args.tokens_per_language:,} "
                  f"{describe(cfg, total)}")
            if shape is not None:
                print_cost(shape, total * per_update, seq)
    if args.stage != "pretraining" and args.dry_run:
        batch = args.sft_batch_size * args.gradient_accumulation_steps
        if args.sft_epochs and not args.sft_rows:
            raise SystemExit("For epoch previews supply --sft-rows with an estimated filtered count")
        rows = args.sft_rows
        total = resolve_sft_steps(training, rows, batch, steps=args.sft_steps, epochs=args.sft_epochs)
        cfg = stage_settings(training, total, sft=True, lr=args.sft_lr)
        estimate = f" estimated_rows={rows:,}" if args.sft_rows or args.sft_epochs else ""
        print(f"sft effective_batch={batch} seq_limit={seq}{estimate} draws={batch*total:,} {describe(cfg, total)}")
        if not args.sft_epochs:
            from training.mixture import quotas
            mix = quotas(ROOT / "data/sources.yaml", batch * total)
            print("sft draws by group " + " ".join(f"{k}={v:,}" for k, v in mix.items()))


def train(args):
    low=args.low_vram
    accel="configs/accelerate_fsdp_cpu_offload.yaml" if low else "configs/accelerate_fsdp.yaml"
    import yaml
    from model.config import ModelConfig, MODEL_NAME
    from model.parameter_count import count
    config_path = ROOT / "configs/base.yaml"
    spec = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    shape = ModelConfig.from_dict(spec["model"])
    args.seq_len = args.seq_len or spec["training"].get("seq_len", 2048)
    seq = 512 if low else args.seq_len
    grad = args.gradient_accumulation_steps
    try:
        shape.check_length(seq)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    budget = count(shape)
    print(f"{MODEL_NAME if shape == ModelConfig() else 'custom'} layers={shape.num_layers} "
          f"total={budget['total']:,} active_per_token={budget['active_per_token']:,}", flush=True)
    if shape.check_token_id < 0 and shape.vocab_size >= 3 and args.stage != "pretraining":
        from dataclasses import replace
        verified_shape = replace(shape, check_token_id=0, revision_token_id=1, protocol_eos_token_id=2)
        verified = count(verified_shape)
        print(f"sft_with_verification total={verified['total']:,} "
              f"active_per_token={verified['active_per_token']:,}", flush=True)
    if args.sft_rows and not args.dry_run:
        raise SystemExit("--sft-rows is an estimate for --dry-run only")
    if args.stage == "sft" and (args.resume or args.resume_data or args.pre_steps or args.pre_lr or args.target_tokens):
        raise SystemExit("pretraining options cannot be used for SFT alone")
    if args.stage == "pretraining" and (args.sft_steps or args.sft_lr or args.sft_epochs or args.sft_rows):
        raise SystemExit("SFT options cannot be used for pretraining alone")
    plan_training(args, seq, spec["training"], shape)
    if args.dry_run:
        return
    check_output_locations(args)
    import torch
    precision = precision_mode(spec["training"])
    if precision == "bf16" and torch.cuda.is_available() and not torch.cuda.is_bf16_supported():
        raise SystemExit("This GPU does not support BF16. Select dtype: fp32 or fp16 in the config.")
    gpus=max(1,torch.cuda.device_count())
    if (low or gpus > 1) and (not torch.cuda.is_available() or not torch.distributed.is_nccl_available()):
        raise SystemExit("The FSDP presets require CUDA and NCCL. Use a compatible PyTorch build "
                         "on Linux or WSL2. For an offline check run 'aether test'.")
    for stage, size in (("pretraining", args.batch_size), ("sft", args.sft_batch_size)):
        if args.stage and stage != args.stage:
            continue
        try:
            local_batch(size, grad, 1 if low else gpus)
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc
    # The YAML hard-codes 8 processes; match the machine instead. One GPU needs no FSDP.
    if low:
        launch=[sys.executable,"-m","accelerate.commands.launch","--config_file",str(ROOT/accel)]
    elif gpus==1:
        launch=[sys.executable,"-m","accelerate.commands.launch","--num_processes","1"]
    else:
        launch=[sys.executable,"-m","accelerate.commands.launch","--config_file",str(ROOT/accel),"--num_processes",str(gpus)]
    launch.extend(["--mixed_precision", precision])
    if args.stage in (None,"pretraining"):
        data,tokenizer=prepare_pretraining(args)
        pre_args=["--data",data,"--tokenizer",tokenizer,"--seq-len",seq,
                  "--batch-size",args.batch_size,"--gradient-accumulation-steps",grad,"--out",args.pretrain_out]
        if args.pre_steps:
            pre_args.extend(["--steps",args.pre_steps])
        if args.target_tokens:
            pre_args.extend(["--target-tokens",args.target_tokens])
        if args.pre_lr:
            pre_args.extend(["--lr",args.pre_lr])
        if args.resume:
            pre_args.append("--resume")
        if args.allow_repeat_data:
            pre_args.append("--allow-repeat-data")
        subprocess.run([*launch,"-m","training.pretrain",*map(str,pre_args)],check=True)
    if args.stage in (None,"sft"):
        tokenizer=Path.cwd()/args.tokenizer
        if not tokenizer.exists():
            raise SystemExit(f"Missing {tokenizer}; train pretraining first or run `aether train pretraining`.")
        checkpoint=str(Path(args.checkpoint).resolve()) if args.checkpoint else str(Path.cwd()/args.pretrain_out/"model.pt")
        if not Path(checkpoint).exists():
            raise SystemExit(f"Missing pretrained checkpoint: {checkpoint}")
        from model.checkpoint import read_checkpoint
        read_checkpoint(checkpoint, tokenizer=tokenizer)
        prepare_sft(args)
        cmd=[*launch,"-m","training.sft","--data",str(Path(args.work_dir).resolve()/"sft.jsonl"),"--tokenizer",str(tokenizer),"--init",checkpoint,"--out",args.sft_out,"--batch-size",str(args.sft_batch_size),"--seq-len",str(seq),"--gradient-accumulation-steps",str(grad)]
        if args.sft_lr:
            cmd.extend(["--lr",str(args.sft_lr)])
        if args.sft_epochs:
            cmd.extend(["--epochs",str(args.sft_epochs)])
        else:
            cmd.extend(["--mix", str(ROOT / "data/sources.yaml")])
        if args.sft_steps is not None:
            cmd.extend(["--steps",str(args.sft_steps)])
        subprocess.run(cmd,check=True)

def export_hf(args):
    from model import Aether8B
    from model.export import export_pretrained
    model = Aether8B.from_checkpoint(args.checkpoint, tokenizer=args.tokenizer)
    dest = Path(args.output)
    export_pretrained(model, args.tokenizer, dest)
    (dest / "README.md").write_text(
        "# Aether-8B-A500M\n\n"
        "Native sparse MoE with learned self-checking in a single causal response stream.\n"
        "The learned verifier influences EOS and revision logits at check boundaries. "
        "The model may revise more than once or omit checks.\n\n"
        "Use transformers>=4.51,<5 and torch>=2.5.\n\n"
        "    from transformers import AutoTokenizer, AutoModelForCausalLM\n"
        "    repo = 'name/Aether-8B-A500M'  # replace with a published repo or local directory\n"
        "    tokenizer = AutoTokenizer.from_pretrained(repo)\n"
        "    model = AutoModelForCausalLM.from_pretrained(repo, trust_remote_code=True).eval()\n"
        "    inputs = tokenizer.apply_chat_template([{'role': 'user', 'content': '17 + 25?'}], "
        "add_generation_prompt=True, return_tensors='pt', return_dict=False)\n"
        "    output = model.generate(inputs, max_new_tokens=128)\n"
        "    tokens = output[0, inputs.shape[1]:].tolist()\n"
        "    revision = tokenizer.get_vocab().get('<|revision|>')\n"
        "    if revision in tokens:\n"
        "        last = len(tokens) - 1 - tokens[::-1].index(revision)\n"
        "        revised = tokens[last + 1:]\n"
        "        if tokenizer.decode(revised, skip_special_tokens=True).strip():\n"
        "            tokens = revised\n"
        "        else:\n"
        "            previous = [i for i, token in enumerate(tokens[:last]) if token == revision]\n"
        "            start = previous[-1] + 1 if previous else 0\n"
        "            tokens = tokens[start:last]\n"
        "    print(tokenizer.decode(tokens, skip_special_tokens=True))\n\n"
        "The repository name is an example. Training and evaluation of this checkpoint "
        "must establish its actual abilities. Old checkpoints require SFT on the new "
        "single-stream correction examples. The verifier controls the check boundary in the causal stream.\n",
        encoding="utf-8")
    print(f"Wrote Transformers-compatible export to {dest}.")


def export_ollama(args):
    gguf=Path(args.gguf).resolve()
    if not gguf.is_file():
        raise SystemExit(f"GGUF not found: {gguf}")
    from data.output_paths import require_new_output, ensure_separate_output
    modelfile=ensure_separate_output(args.output, gguf).resolve()
    require_new_output(modelfile)
    modelfile.parent.mkdir(parents=True,exist_ok=True)
    modelfile.write_text(f'FROM "{gguf.as_posix()}"\nPARAMETER num_ctx {args.context}\n',encoding="utf-8")
    print(f"Wrote {modelfile}. `ollama create` requires a GGUF converted by a llama.cpp build that supports this custom MoE architecture.")
    if args.create:
        ollama=shutil.which("ollama")
        if not ollama:
            raise SystemExit("Ollama executable not found; install Ollama or omit --create.")
        subprocess.run([ollama,"create",args.name,"-f",str(modelfile)],check=True)

def build_parser():
    p=argparse.ArgumentParser(prog="aether",description="Aether-8B-A500M training, evaluation and export")
    sub=p.add_subparsers(dest="command")
    sub.add_parser("help",help="show all commands")
    sub.add_parser("test",help="run fast local architecture and verification checks")
    chat = sub.add_parser("chat", help="answer a prompt using the default SFT checkpoint")
    chat.add_argument("prompt")
    chat.add_argument("--checkpoint", default="checkpoints/sft/model.pt")
    chat.add_argument("--tokenizer")
    chat.add_argument("--revision")
    chat.add_argument("--max-new", type=positive, default=512)
    t=sub.add_parser("train",help="download/filter datasets, pretrain from scratch, then run SFT")
    t.add_argument("stage",nargs="?",choices=["pretraining","sft"],help="omit to run pretraining followed by SFT")
    t.add_argument("--tokenizer",default="tokenizer/tokenizer.json")
    t.add_argument("--work-dir", default="work", help="directory for generated datasets")
    t.add_argument("--dry-run",action="store_true",help="print schedule estimates without downloading data or training")
    t.add_argument("--sft-rows",type=positive,help="estimated trainable rows for --dry-run")
    t.add_argument("--tokens-per-language",type=positive,help="data preparation target per language (default covers full training windows)")
    t.add_argument("--allow-repeat-data",action="store_true",help="allow pretraining to repeat an undersized corpus")
    pre=t.add_mutually_exclusive_group()
    pre.add_argument("--target-tokens",type=positive,help="use a prediction budget instead of fixed pretraining steps")
    pre.add_argument("--pre-steps",type=positive,help="override pretraining updates (default 1,500,000)")
    t.add_argument("--pre-lr",type=positive_lr,help="pretraining peak LR")
    t.add_argument("--sft-lr",type=positive_lr,help="SFT peak LR")
    t.add_argument("--tokenizer-sample-bytes",type=positive,default=1_000_000_000)
    t.add_argument("--seq-len",type=positive,help="override the configured sequence window (default 2048)")
    resume=t.add_mutually_exclusive_group()
    resume.add_argument("--resume-data",action="store_true",help="reuse tokenizer and resume shard preparation")
    resume.add_argument("--resume",action="store_true",help="resume pretraining from the last saved state")
    add_batch_args(t)
    sft=t.add_mutually_exclusive_group()
    sft.add_argument("--sft-steps",type=positive,help="override SFT updates (default 5,000)")
    sft.add_argument("--sft-epochs",type=positive,help="number of passes over trainable SFT rows")
    t.add_argument("--sft-batch-size",type=positive,default=4,help="SFT microbatch before distribution (default 4)")
    t.add_argument("--pretrain-out",default="checkpoints/pretrain")
    t.add_argument("--sft-out",default="checkpoints/sft")
    t.add_argument("--checkpoint",help="pretrained checkpoint used by the SFT-only stage")
    t.add_argument("--low-vram",action="store_true",help="CPU-offload parameters, sequence 512, same batch budget")
    e=sub.add_parser("evaluate",help="score Korean questions or local held-out text")
    e.add_argument("--benchmark",choices=["haerae","perplexity"],default="haerae")
    e.add_argument("--subset",default="correct_definition_matching")
    e.add_argument("--split",default="test")
    e.add_argument("--checkpoint",default="checkpoints/sft/model.pt")
    e.add_argument("--tokenizer",default="tokenizer/tokenizer.json")
    e.add_argument("--output")
    e.add_argument("--data", help="local validation or test JSONL for perplexity")
    e.add_argument("--seq-len", type=positive, default=2048, help="perplexity evaluation window")
    e.add_argument("--length-norm",action="store_true",help="score options by mean instead of summed log-probability")
    ex=sub.add_parser("export",help="export trained weights for Hugging Face or Ollama")
    exsub=ex.add_subparsers(dest="target",required=True)
    hf=exsub.add_parser("hf",help="write safetensors/config/tokenizer/source files for a Hugging Face Hub repository")
    hf.add_argument("--checkpoint",default="checkpoints/sft/model.pt")
    hf.add_argument("--tokenizer",default="tokenizer/tokenizer.json")
    hf.add_argument("--output",default="exports/hf")
    ol=exsub.add_parser("ollama",help="write a Modelfile around a compatible custom-architecture GGUF")
    ol.add_argument("--gguf",required=True)
    ol.add_argument("--name",default="aether")
    ol.add_argument("--output",default="exports/ollama/Modelfile")
    ol.add_argument("--context",type=int,default=8192)
    ol.add_argument("--create",action="store_true")
    return p

def main():
    argv=sys.argv[1:]
    if not argv:
        argv=["help"]
    args=build_parser().parse_args(argv)
    if args.command in ("help",None):
        build_parser().print_help()
        return
    if args.command=="test":
        from aether.selftest import run
        run()
        return
    if args.command == "chat":
        from inference.generate import main as generate
        options = ["--checkpoint", args.checkpoint, "--max-new", str(args.max_new)]
        if args.tokenizer:
            options.extend(["--tokenizer", args.tokenizer])
        if args.revision:
            options.extend(["--revision", args.revision])
        generate([*options, "--", args.prompt])
        return
    if args.command=="train":
        train(args)
        return
    if args.command=="evaluate":
        args.output = args.output or f"evaluation/results/{args.benchmark}.json"
        if args.benchmark == "perplexity":
            if not args.data or args.length_norm:
                raise SystemExit("perplexity requires --data and does not use --length-norm")
            from evaluation.perplexity import evaluate_text
            evaluate_text(args.checkpoint, args.tokenizer, args.data, args.output, args.seq_len)
            return
        if args.data:
            raise SystemExit("--data requires --benchmark perplexity")
        from evaluation.korean_bench import evaluate_haerae
        evaluate_haerae(args.checkpoint,args.tokenizer,args.subset,args.split,args.output,args.length_norm)
        return
    if args.command=="export" and args.target=="hf":
        export_hf(args)
        return
    if args.command=="export" and args.target=="ollama":
        export_ollama(args)
        return
    build_parser().print_help()
