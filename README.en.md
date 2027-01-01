<p align="center">
  <img src="assets/diagrams/product.en.svg" alt="Aether-8B-A500M · 8.002B total parameters, about 499M active per token, 32 decoder layers" width="100%">
</p>

<p align="center">
  <a href="README.md">한국어</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="#model-architecture">Architecture</a> ·
  <a href="#training-pipeline">Training</a> ·
  <a href="#evaluation-and-export">Evaluation</a> ·
  <a href="ARCHITECTURE.md">Technical design</a>
</p>

**Aether-8B-A500M** is a Korean-first sparse mixture-of-experts (MoE) language model research project. One decoder architecture supports pretraining and supervised fine-tuning (SFT), with verification and revision learned within the response stream.

> **Research stage** · Trained 8B weights are not included. In a small experiment the verifier accepted 75–79% of wrong drafts, and revisions did not raise accuracy. Reliable self-correction and full-scale 8B quality remain unverified.

## Quick start

Install Python 3.11 or newer and run from the repository root. Training requires GPU memory, sufficient disk space and internet access.

```powershell
python -m pip install -e .
python -m aether test
python -m aether train --dry-run
```

`test` checks a small model, training, caching, data and checkpoints offline. `--dry-run` previews the training plan.

To start training:

```powershell
python -m aether train
```

The default pretraining token files take about **197 GB**. Allow additional space for temporary data, checkpoints and optimizer state. Multi-GPU and CPU-offload presets require an environment with CUDA and NCCL support.

After training, enter a prompt:

```powershell
python -m aether chat "Explain photosynthesis in Korean."
```

The default paths are `checkpoints/sft/model.pt` and `tokenizer/tokenizer.json`. Keep the weights with their matching tokenizer.

## Model architecture

<p align="center">
  <img src="assets/diagrams/model.svg" alt="Token embeddings, 32 decoder blocks and the output head" width="100%">
</p>

| Component | Default |
| --- | --- |
| Total parameters | 8,001,801,985 with verification |
| Active parameters per token | About 499M |
| Decoder | 32 layers · hidden width 1,280 |
| Attention | GQA · 10 query heads / 2 KV heads · RoPE |
| Experts | Top 2 of 108 routed experts + 1 shared per layer |
| Vocabulary | 65,536 tokens · embedding rank 1,024 |
| Context | 2,048 training tokens by default · 8,192 configured maximum |

The router selects experts per token while a shared expert also runs. Input and output share vocabulary weights. See the [technical design](ARCHITECTURE.md) for architecture and memory calculations.

## In-stream verification

<p align="center">
  <img src="assets/diagrams/verify-revise.en.svg" alt="Draft generation followed by a check boundary and an end or revision decision" width="100%">
</p>

The verifier rereads context evidence and influences end or revision token predictions at a check boundary. Revisions continue in the same response stream. Its effectiveness needs independent evaluation.

## Training pipeline

<p align="center">
  <img src="assets/diagrams/training.svg" alt="Tokenizer, pretraining, SFT and evaluation stages" width="100%">
</p>

| Stage | Default plan |
| --- | --- |
| Tokenizer | Korean FineWeb-2 and English FineWeb samples |
| Pretraining | Balanced Korean and English token counts · about 98.256B next-token predictions |
| SFT | 5,000 updates · 160,000 draws |
| Evaluation | HAE-RAE Korean definition matching · separate validation data |

SFT mixes Korean instructions, writing, dialogue, translation, reading, math, code and verification examples. Sources and terms are in the [data ledger](data/sources.yaml). Full corpus preparation and 8B GPU training remain unverified.

<p align="center">
  <img src="assets/diagrams/mixture.en.svg" alt="Default SFT task composition across 160,000 draws" width="100%">
</p>

<details>
<summary><strong>Training options and resume</strong></summary>

```powershell
python -m aether train pretraining --dry-run
python -m aether train sft --dry-run
python -m aether train pretraining --resume
```

Existing outputs are protected. Resume with the same settings and data manifest. If only data preparation was interrupted, use `--resume-data` to continue preparing it. Adjust budgets with `--pre-steps`, `--target-tokens`, `--sft-steps` or `--sft-epochs`.

<p align="center">
  <img src="assets/diagrams/memory.svg" alt="GPU, host RAM and storage roles during CPU offload" width="100%">
</p>

`--low-vram` uses a 512-token window and CPU offload. The full training state can require well over 100 GB of host RAM, and CPU/GPU transfers make the default 1.5M updates impractical on most machines. Use `--pre-steps` or `--target-tokens` to keep a pilot short.

</details>

## Evaluation and export

```powershell
python -m aether evaluate --benchmark haerae
python -m aether export hf
```

Evaluation requires a trained checkpoint. HAE-RAE is for non-commercial evaluation under the terms recorded in the [data ledger](data/sources.yaml). HF export creates a local Transformers bundle.

<details>
<summary><strong>Additional commands</strong></summary>

```powershell
python -m aether evaluate --benchmark perplexity --data work/ko-validation.jsonl
python -m aether export ollama --gguf path/to/compatible.gguf
python -m aether help
```

Perplexity expects a separate validation or test JSONL file. The Ollama command writes a Modelfile for an already compatible GGUF.

</details>

## Small-scale pilot

A scaled-down check of the architecture on one GPU before 8B training. It trains a reduced MoE and a dense model with the same active FFN width per token on the same data, using the same model code, optimizer grouping and LR schedule.

```powershell
python -m experiments.pilot_data --out work/pilot
python -m experiments.pilot_train --arch moe --out work/pilot/moe
python -m experiments.pilot_train --arch dense --out work/pilot/dense
```

`pilot_data` takes 30M training and 1M validation tokens per language from Korean FineWeb-2 and English FineWeb and trains a 16,384-token tokenizer. Validation documents are disjoint from training documents. `pilot_train` makes one pass with half-Korean, half-English batches and writes held-out loss per language, expert traffic and throughput to `result.json` in its output directory.

Results from one seed on an RTX 5090 Laptop GPU (24 GB). Both runs use length 512, batch 32, 3,669 updates and a 6e-4 peak LR.

| | MoE | Dense |
| --- | ---: | ---: |
| Shape | 8 layers · hidden 512 · top 2 of 64 experts + 1 shared | 8 layers · hidden 512 · FFN width 960 |
| Total / active parameters per token | 196.9M / 26.2M | 26.0M / 26.0M |
| Korean / English validation loss | **4.42** / **4.29** | 4.62 / 4.45 |
| Throughput | 84k tokens/s | **123k tokens/s** |
| Training time · peak GPU memory | 12.0 min · 7.1 GiB | **8.2 min · 4.2 GiB** |

At equal tokens the MoE has lower held-out loss and reaches the dense model's final loss after about 65% of the data. Expert dispatch makes it 1.5× slower, so at the dense run's wall time (about update 2,500) its Korean loss of 4.59 is close to the dense result. Normalized expert-traffic entropy was 0.96. With one seed and about two tokens per parameter, this run cannot predict 8B quality or the effect of in-stream verification.

### Self-check pilot

Two SFT runs start from the MoE weights above. `verify` trains all six rows per case: accepted answer, correction after a wrong draft, and verifier-only rows. `plain` trains only the accepted answer, so the verifier receives no labels. Both use 2,000 arithmetic/Python and 1,000 record-copy cases from [the verification tasks](data/verified_tasks.py), 400 updates and batch 32. Each evaluation set holds 100 unseen cases.

```powershell
python -m experiments.pilot_verify --conditions verify plain --seeds 42 --lookup 0 --eval-cases 100
```

| Evaluation set · condition | Verifier AUROC | Correct drafts rejected | Wrong drafts accepted | First-draft accuracy | Final accuracy |
| --- | ---: | ---: | ---: | ---: | ---: |
| Arithmetic, training range · verify | 0.61 | 13% | 75% | 11% | 11% |
| Arithmetic, new range · verify | 0.58 | 10% | 79% | 5% | 5% |
| Record copy · verify | 0.45 | 29% | 77% | 100% | 100% |
| Arithmetic, training range · plain | 0.49 | 13% | 93% | 15% | 0% |
| Record copy · plain | 0.53 | 41% | 67% | 100% | 0% |

Verification training produced only weak discrimination on arithmetic (AUROC 0.58–0.61) and none on copying. It accepted about three quarters of wrong drafts, and revisions (20–29% of answers) did not raise accuracy. The `plain` model never learned EOS after the check token, so its final accuracy fell to 0%. That measures a protocol failure, not verification; the fair comparison is `nocheck`. First-draft arithmetic accuracy was also only 5–15%, so the verifier was judging problems the model could not solve. A verifier is worth measuring on tasks where first drafts are right roughly 30–70% of the time. These are small-model, short-SFT results and need to be measured again at scale.

## Documentation

- [Technical design and training details](ARCHITECTURE.md)
- [Dataset sources and terms](data/sources.yaml)
- [한국어 README](README.md)
- [MIT license](LICENSE)
