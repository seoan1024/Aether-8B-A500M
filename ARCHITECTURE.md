# Aether-8B-A500M architecture and deployment notes

[한국어 README](README.md) · [English README](README.en.md)

> **Implementation status** · The default 8B model has no trained checkpoint or benchmark scores. The tests exercise data preparation, sampling, tiny model training and inference. All full-scale counts below are configured budgets.

[Model](#model-configuration) · [Parameter counts](#parameter-accounting) · [Assistant role](#assistant-role-and-self-checking) · [Data flow](#data-tokenizer-and-training-workflow) · [Training settings](#training-settings-and-rationale) · [Evaluation](#evaluation-design)

The 32-layer network targets a budget of eight billion stored parameters with half a billion active per token. Measure throughput and memory for the sparse layers and held-out quality by language and task after training.

![Decoder block](assets/diagrams/model.svg)

## Design goals

- Korean-first language modeling with English and multilingual byte coverage.
- Random initialization, causal language modeling, and separate supervised fine-tuning.
- No imported pretrained model weights, teacher-logit distillation, external inference API, or RAG.
- The base configuration has 8,001,473,025 total and 498,911,745 active parameters per token, including an unused 1,281-parameter verifier head. Enabling verification adds 327,680 evidence-attention parameters and 1,280 parameters for score conditioning.
- Sparse MoE computation and assistant self-checking learned through ordinary SFT examples.

## Model configuration

| Field | Value |
|---|---:|
| Hidden size / layers | 1,280 / 32 |
| Query heads / KV heads / head dim | 10 / 2 / 128 |
| Target vocabulary | 65,536 |
| Position limit in config | 8,192 |
| Default training window / CPU offload window | 2,048 / 512 |
| Routed experts per layer / top-k | 108 / 2 |
| Routed expert intermediate size | 576 |
| Shared expert intermediate size | 1,280 |
| Router projection | 1,280 → 108 |
| Factorized token-table rank | 1,024 |
| Auxiliary verifier | Learned correctness score conditions next-token prediction |
| Position / norm / FFN | RoPE / RMSNorm / SwiGLU |

The configured position limit bounds generation. The data pipeline trains on shorter windows, so it provides no evidence of reliable 8,192-token reasoning. The [prompt entry point](inference/generate.py) validates prompt plus requested output length and rejects overflow without silently truncating context. HF generation uses left padding and full attention masks for batches.

The assistant has one user-facing responsibility: solve the request, check calculations, evidence and relevance, and provide the final answer. It learns this response pattern in SFT. The router is not partitioned by conversational role; every task trains and uses unrestricted top-2 routing over all experts.

Routed matrices hold 95.5% of the weights. Each layer combines a shared SwiGLU of width 1,280 with two selected SwiGLUs of width 576 for an active intermediate width of 2,432. An input crosses 32 successive attention and feed-forward blocks. Increasing depth adds sequential work. A single 1,280 × 108 projection scores the experts. The tied vocabulary projection has rank at most 1,024.

The single training profile is [base.yaml](configs/base.yaml). The loader uses the saved shape for standalone inference. HF AutoConfig uses `aether_8b_a500m` for the architecture and stores the native identity in `native_model_type`. HF `router_top_k` is separate from generation sampling `top_k`.

## Per-block data path

1. Pre-Norm RMSNorm.
2. GQA projections (10 query heads, 2 KV heads), RoPE, attention, output projection, residual.
3. Pre-Norm RMSNorm.
4. A linear router scores 108 experts and selects top-2 per token. A shared SwiGLU expert also runs.
5. Selected routed outputs and the shared output are combined, then added through the residual path.

The model prefers FlashAttention-2 when available and compatible with the input path. PyTorch SDPA is the fallback. BF16, AdamW, gradient checkpointing, distributed training support, and an auxiliary router load-balancing objective are implemented in the training path. GPU memory use and throughput have not been measured for the full configuration.

RMSNorm uses FP32 statistics and returns the activation dtype. SFT compacts non-padding positions before routing and both FFNs. Experts are grouped by powers of two using one host transfer of per-expert counts per block execution. Token ranges for each group are contiguous, avoiding a dynamic index search for each bucket. This still requires device synchronization.

The objective adds `0.01 × balance + 0.001 × z_loss` to pretraining cross entropy. SFT uses `0.001 × balance + 0.0001 × z_loss`. Each block computes statistics on its own microbatch and the model averages them over layers. For E experts, balance is E times the dot product of mean routing probabilities and assignment fractions across **all** selected slots. Uniform probabilities give 1. The z-loss is the mean squared log-sum-exp of router logits. The coefficients are configurable in both YAML files. Accumulating gradients does not pool router statistics across microbatches.

## Parameter accounting

`python -m model.parameter_count` counts unique parameters. The input projection is active and the entire tied vocabulary table is charged to the output, including the row used for the input. Each layer activates two routed FFNs. The remaining 106 are excluded from the per-token count. As a cross-check, subtract `32 × 106 × 3 × 1,280 × 576` from the stored total. The [production tests](tests/test_aether.py) verify this independently from the actual parameter shapes on the meta device.

| Component | Total | Active per token |
|---|---:|---:|
| Embedding | 68,419,584 | 1,310,720 |
| Attention + norms | 125,911,040 | 125,911,040 |
| Router | 4,423,680 | 4,423,680 |
| Shared experts | 157,286,400 | 157,286,400 |
| Routed experts | 7,644,119,040 | 141,557,760 |
| Additional output-head projection + final norm | 1,312,000 | 68,420,864 |
| Auxiliary verifier head | 1,281 | 1,281 |
| **Base total** | **8,001,473,025** | **498,911,745** |

The table describes the base configuration. With verification enabled, the total is 8,001,801,985 and the active count is 499,240,705. The evidence projections use a default width of 64.

The active parameter count excludes the costs of routing and data movement. Measuring FLOPs and latency requires separate profiling. Block-level FSDP may gather a layer's expert shards even though only selected experts perform FFN math.

## Assistant role and self-checking

The decoder generates a draft followed by `<|check|>`. The verifier uses the final hidden state as a query over the token representations of one decoder layer, with separate learned key, value and output projections. `verifier_evidence_layer` picks that layer (default 0, the first block) and `verifier_evidence_heads` splits the 64-wide evidence projection into heads (default 1); neither changes the parameter count. A single head over first-block states is a shallow second read, and whether a deeper layer or more heads helps has not been measured. Causal attention restricts evidence to the current prefix. This provides a second read of the context, without external facts or a guarantee of correctness. A learned projection of its sigmoid score is added to the decoder representation before vocabulary prediction. At check positions the signed verifier score pair replaces only the EOS and revision logits; all other vocabulary logits remain available. The CLI inference path caps generated revisions at two and retains the preceding draft if only protocol markers follow the last revision. Generic Transformers generation has no such cap unless a caller supplies a logits processor.

SFT trains accepted drafts, rejected drafts followed by a correction, and verifier-only cases with both accepted and rejected revisions. Rejected and verifier-only text targets are masked. The synthetic review rows include negative post-revision checks and both equal and unequal draft/revision pairs for each label; they remain template-based rather than on-policy model generations. Public rows with checkable answers add the same pattern with rule-made errors; open-ended conversation and writing rows stay unlabeled. Verifier BCE averages positive and negative class means equally when both occur in a labeled batch, keeping its scale stable across batch ratios. Ordinary SFT answers receive a check boundary without a verifier label or EOS loss at that boundary. The conditioning path is detached at unlabeled positions during SFT. The model uses a single Transformers generation stream with shared native weights and optional KV caching.

An earlier mixed CPU experiment did not learn reliable correctness discrimination and sometimes rejected every answer. In the GPU pilot in the README the verifier instead accepted most wrong drafts. Full-scale quality remains unmeasured. Older verifier checkpoints require matching tokenizer migration and SFT.

## Data, tokenizer, and training workflow

The [source ledger](data/sources.yaml) specifies datasets, terms and SFT weights. This section maps the stages to the code and the files a run will create.

![Bilingual tokenizer, pretraining targets, SFT draw counts and the separate Korean benchmark](assets/diagrams/training.svg)

### From corpus to checkpoint

| Stage | Input and transformation | Default artifact |
|---|---|---|
| Sample | [FineWeb-2](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2) `kor_Hang` and [FineWeb](https://huggingface.co/datasets/HuggingFaceFW/fineweb) `default`. [Sample](data/tokenizer_sample.py) about one billion UTF-8 bytes per language from shuffled train streams. | `work/tokenizer_corpus.jsonl` |
| Tokenize | [Train byte-level BPE](tokenizer/train.py) with NFC normalization, a byte alphabet and chat role, EOS and padding markers. The sample budget is in bytes. | `tokenizer/tokenizer.json` |
| Prepare | [Mix the two streams](data/mix_pretrain.py) by choosing the language with fewer tokens so far. Finish whole documents and append EOS. | `work/pretrain-mix-00000.bin` and subsequent shards, indexed by `work/pretrain-mix.bin.manifest.json` |
| Pretrain | [Start from random weights](training/pretrain.py) and predict the next token. | `checkpoints/pretrain/model.pt` |
| Build SFT data | [Normalize public examples](data/sft.py), add [rule-generated exercises](data/exercises.py), [computed verification tasks](data/verified_tasks.py), [original cases](data/verification_seed.py) and [verification cases from checkable public rows](data/general_review.py), then [merge and deduplicate](data/combine_sft.py). | `work/sft.jsonl` and per-source `work/sft-*.jsonl.manifest.json` files for public data |
| Fine-tune | [Load the base weights](training/sft.py) and use the matching tokenizer. Mask system text, prompts, role markers and padding. Supervise answer tokens and EOS, including complete earlier assistant turns. | `checkpoints/sft/sft-plan.json` before training and `checkpoints/sft/model.pt` at completion |
| Evaluate | Run [Korean multiple-choice scoring](evaluation/korean_bench.py) separately after training. | `evaluation/results/haerae.json` |

**What the counters mean.** The tokenizer sample uses bytes. Corpus preparation counts project tokens including EOS. Pretraining counts next-token targets, while SFT allocates rows. A multi-turn conversation is a single draw and each generated verification case produces six rows. The local verification sources provide 28,800 + 18,000 + 48 = 46,848 candidate rows before exact deduplication; the 10,000-row `review` quota draws from this pool. The `general_review` quota draws 10,000 rows from at most 2,000 cases per public source group, six rows each, after the sequence-length filter. Counts from upstream tokenizers or word statistics cannot establish how much usable text remains. The full preparation run must confirm that both streams can meet the target.

**What the filters cover.** [Pretraining filters](data/filtering.py) normalize text and reject short documents, null bytes and literal `<|` sequences that could inject tokenizer control tokens. This path relies on upstream deduplication. SFT removes identical conversations or prompt/completion pairs. The test split stays out of the input list. Cross-corpus overlap, semantic duplication and translation quality still require review before interpreting scores.

### SFT preparation and sampling

The CLI reads `sft_mix` from [the ledger](data/sources.yaml). Each group has its own quota, including groups drawn from different configurations of the same public repository.

| Group key | Source | Training target | Default draws |
|:--|:--|:--|--:|
| `chat` | [ChatbotData](https://huggingface.co/datasets/songys/ChatbotData) | Korean conversational reply | 14,000 |
| `dialogue` | [KLUE WoS](https://huggingface.co/datasets/klue/klue/viewer/wos/train) | Simulated service conversation | 10,000 |
| `korean_general` | [KoAlpaca](https://huggingface.co/datasets/royboy0416/ko-alpaca) | Korean general instructions | 8,000 |
| `korean_writing` | [Korean Writing Style Instruct](https://huggingface.co/datasets/coastral/korean-writing-style-instruct) | Korean writing and style instructions | 10,000 |
| `dolly` | [Dolly 15k](https://huggingface.co/datasets/databricks/databricks-dolly-15k) | English instructions, writing and summaries | 10,000 |
| `translation` | [Korean Parallel Corpora](https://huggingface.co/datasets/Moo/korean-parallel-corpora) | Korean to English and English to Korean | 6,000 |
| `kosquad` | [KoSQuAD v2](https://huggingface.co/datasets/KETI-NLP/kor_squad_v2) | Extractive answer or insufficient evidence | 14,000 |
| `qasc` | [kor_qasc](https://huggingface.co/datasets/KETI-NLP/kor_qasc) | Choice supported by two facts | 6,000 |
| `nli` | [KLUE NLI](https://huggingface.co/datasets/klue/klue/viewer/nli/train) | Entailment, neutral or contradiction | 8,000 |
| `gsm8k` | [GSM8K main](https://huggingface.co/datasets/openai/gsm8k) | Worked math answer | 6,000 |
| `arithmetic` | [Local arithmetic](data/exercises.py) | Korean multi-step calculations | 12,000 |
| `programs` | [CodeContests](https://huggingface.co/datasets/deepmind/code_contests) | Accepted Python 3 or C++ program | 8,000 |
| `python` | [Local Python](data/exercises.py) | Write, debug or trace Python in Korean | 10,000 |
| `mrc` | [KLUE MRC](https://huggingface.co/datasets/klue/klue/viewer/mrc/train) | Passage QA or title generation | 10,000 |
| `long` | [Local table joins](data/exercises.py) | Retrieve two records and combine quantities | 8,000 |
| `review` | [Local self-check examples](data/exercises.py) + [computed tasks](data/verified_tasks.py) + [seeds](data/verification_seed.py) | Check a calculation or evidence and answer | 10,000 |
| `general_review` | [Checkable public rows](data/general_review.py) from kor_qasc, KLUE NLI, GSM8K, translation, KoSQuAD and KLUE MRC | Check a choice, label, final number, translated number or passage answer | 10,000 |
| **Total** | **12 public configurations, 4 local groups and 1 derived group** | **5,000 updates × 32 rows** | **160,000** |

#### How to audit a run

Read each public manifest for the resolved dataset revision, configuration and candidate pool. Compare the following fields in the SFT plan before interpreting the balance between tasks.

| Field | Interpretation |
|:--|:--|
| `usable` | Rows left in the group after merging and length checks |
| `draws` | Sampled rows in the planned global order |
| `repeats` | Draws beyond the first pass through that group |
| `supervised_tokens` | Shifted, unmasked language-model targets summed over the planned draws, including repeats |

The plan records intended exposure before optimization. A partial run may process fewer rows. Long answers can contribute a large share of the supervised tokens even if they account for a small share of draws.

#### Preparation details

1. [Public adapters](data/sft.py) stream train splits at resolved revisions. ChatbotData and simulated KLUE WoS conversations preserve turn order. KoAlpaca and Korean Writing Style Instruct add Korean general instructions and writing. The writing source includes synthetic content that needs quality review. Dolly, bidirectional Korean-English translation, KoSQuAD, kor_qasc, KLUE NLI and MRC, GSM8K and CodeContests supply the other public tasks. Uniform reservoir samples cap KoSQuAD at 28,000 candidates and translation at 16,000 before tokenization. Translation filters compare scripts, lengths and numbers. They cannot establish semantic alignment. Code selection keeps at most one short accepted solution per language and problem, parses Python syntax and never runs downloaded submissions.
2. [Local exercises](data/exercises.py) add 12,000 arithmetic problems, 10,000 Python tasks, 8,000 lookups combining two shuffled tables and 4,800 self-check cases producing six rows each. Table length adapts to the tokenizer and sequence budget. At 512 tokens the problems are shorter and more public conversations and programs may be lost. These exercises do not test reasoning beyond the training window.
3. Each generated review case produces an accepted answer, a wrong draft followed by a correction, a different wrong revision, a correct draft damaged by revision, an unchanged correct revision, and an unchanged wrong revision. The last four are verifier-only rows and mask all language-model targets. Equal draft/revision pairs have both positive and negative labels; unequal pairs include both labels as well. The synthetic errors remain narrow and are not on-policy model generations. [Eight original cases](data/verification_seed.py) and the additional [math/Python and record-copy cases](data/verified_tasks.py) use the same six-row pattern. The 10,000-row `review` quota samples the combined examples. [General review](data/general_review.py) applies the pattern to public rows whose answers can be checked by rule: another kor_qasc choice or NLI label, a changed GSM8K final number with the worked steps unchanged, a translation whose numbers no longer match the source, or, for KoSQuAD and KLUE MRC, another question's answer about the same passage or the no-answer reply. Each row keeps its source license and revision. A passage span can occasionally also answer a question, and conversation or writing rows have no rule-based label. Use `python -m data.exercises --held-out --count 100 --out work/probes.jsonl` for separate seeds and input ranges. The templates are shared, so these are diagnostic probes. The SFT loader rejects test rows.
4. The CLI merges only the named training files and removes exact duplicates. For long extractive QA the loader keeps the question and a window containing the answer span. Dialogue retains complete exchanges from the start. The loader drops remaining tagged rows that exceed the sequence limit or have no shifted labels. [Sampling](training/mixture.py) scales proportions by largest remainder, draws shuffled permutations per group and shuffles the combined indices before Accelerate shards them. It records usable rows, draws, repeats and planned shifted labels by group in `sft-plan.json` in the SFT output directory, warns above three passes and fails on an empty group with a positive quota. The standalone trainer enables this behavior with `--mix data/sources.yaml`. Without that option it samples the full corpus uniformly.

### Batch accounting

The CLI and both Python training entry points default to **microbatch 4 × accumulation 8 = 32 sequences globally**. `--batch-size` and `--sft-batch-size` select the stage-specific size in `aether train`. Each standalone module uses `--batch-size`. `--gradient-accumulation-steps` specifies the single-process accumulation count. Distribute those steps over ranks first, then split the microbatch if needed. A world size that does not divide the global budget is rejected.

| Ranks | Local microbatch | Actual accumulation | Global sequences |
|---:|---:|---:|---:|
| 1 | 4 | 8 | 32 |
| 2 | 4 | 4 | 32 |
| 4 | 4 | 2 | 32 |
| 8 | 4 | 1 | 32 |

### Training settings and rationale

The single [training profile](configs/base.yaml) uses 2,048 positions. The table below describes this profile. Quality and convergence remain unmeasured. The `--low-vram` hardware option sets the training length to 512.

| Parameter | Pretraining | SFT |
|---|---:|---:|
| **Optimizer updates** | **1,500,000** | **5,000** |
| Linear warmup | 15,000 (1%) | 150 (3%) |
| Default workload | 98.256B shifted targets | 160,000 draws including repeats |
| Peak LR | 0.00015 | 0.00001 |
| Last LR | 0.000015 | 0.000001 |
| AdamW betas | 0.9, 0.995 | 0.9, 0.999 |
| Weight decay | 0.02 | 0 |
| Router balance / z-loss weights | 0.01 / 0.001 | 0.001 / 0.0001 |

Both stages use BF16, gradient checkpointing, seed 42, AdamW epsilon 1e-8 and global gradient norm clipping at 1.0. Each stage starts its own optimizer. Warmup length is rounded up and capped at one fewer than the total updates. The first update uses peak LR divided by the warmup length, then linear warmup reaches peak. Cosine decay reaches exactly 10% on the final update. A one-update smoke test uses peak LR.

**Pretraining budget.** The configured `pre_steps` counts optimizer updates. At length 2,048, one update processes 65,536 input positions. Windows overlap by one token, giving 32 × 2,047 = 65,504 predictions per update and 98,256,000,000 overall. At length 512 the same 1,500,000 updates give 24,528,000,000 predictions. For an explicit `--target-tokens` budget, use `ceil(targets / (effective_batch × (length − 1)))` updates. The trainer rejects an undersized binary corpus unless `--allow-repeat-data` is set.

**Learning rates.** [OLMoE Appendix C and Table 10](https://arxiv.org/pdf/2409.02060#page=45) report a pretraining peak of 4e-4 at about four million input tokens per batch, and SFT at 2e-5 with 128 examples per update. In Aether the average per layer is 32 × 2,048 × 2 / 108 ≈ 1,213.6 routed assignments per expert per update, with possible imbalance. [MoE sparsity experiments](https://arxiv.org/abs/2609.08690) show that sparsity changes the preferred LR even at matched active parameter counts. Our smaller peak and 1% warmup are conservative choices. Aether's shared expert, very sparse top-2 selection and much smaller batch make direct extrapolation uncertain.

**AdamW.** Following the token half-life analysis in [Small Batch Size Training for Language Models](https://arxiv.org/abs/2507.07101), β₂ = 0.995 gives a second-moment half-life of about 9.06M input tokens at this batch size, from `65,536 × log(0.5) / log(β₂)`. The previous 0.95 gave about 0.89M. [Power Lines](https://arxiv.org/abs/2505.13738) motivates considering decay jointly with LR and update count. A dense matrix sees 1.5M decay applications. We reduce decay to 0.02 and exempt norms, the tied token table, routed banks and verifier weights. The exact value is a tuning choice.

**SFT.** The global batch is one quarter of the OLMoE SFT batch. Halving its LR is a square-root heuristic. The short warmup, higher β₂, zero decay and tenfold reduction of auxiliary weights aim to preserve pretrained features while adapting to short responses. The configured `sft_steps` gives 5,000 updates regardless of how many rows survive filtering. The fixed-step CLI applies group quotas. Explicit `--sft-epochs` disables quotas and selects `ceil(trainable_rows × epochs / effective_batch)` updates. Weight microbatch cross entropy by supervised target counts summed across ranks and accumulation steps. Router terms remain microbatch means.

**Compute and memory.** The default run makes about 3.4 × 10²⁰ FLOPs: six times the 499M active parameters per prediction plus causal attention scores, over 98.256B predictions. At 30% utilization of one H100's 989 dense BF16 TFLOPS that is about 13 H100-days; sparse expert dispatch often keeps MoE utilization below that. FP32 weights, gradients and both AdamW moments take 16 bytes per parameter, about 128 GB for 8.0B parameters before activations, so the state has to be sharded across GPUs with FSDP or offloaded to host memory. The single-GPU pilot sustained about 1.3 × 10¹³ FLOP/s on an RTX 5090 Laptop GPU; at that rate the default run would take close to a year even if the state fit. `aether train --dry-run` prints this estimate for the chosen budget.

**Preview and overrides.** `aether train --dry-run` resolves both schedules without downloading data or building a model. Command-line budgets take precedence over the YAML defaults.

| Stage | Fixed steps | Alternate budget | Peak LR |
|---|---|---|---|
| Pretraining | `--pre-steps` | `--target-tokens` | `--pre-lr` |
| SFT | `--sft-steps` | `--sft-epochs` | `--sft-lr` |

Use `--sft-rows` to supply a preview estimate for epoch mode. Each standalone module accepts `--lr` and `--steps`, with `--target-tokens` for pretraining or `--epochs` for SFT. The CLI requests `floor(planned_predictions / 2) + 1` tokens per language to include the first context token. This gives 49,128,000,001 per language before rounding to whole documents. Use `--tokens-per-language` to match an existing manifest.

For a controlled pilot, hold initialization, token order, stage duration and validation examples fixed. Compare pretraining peaks 1e-4, 1.5e-4 and 2e-4 on held-out Korean and English token loss and check expert traffic. Compare SFT peaks 5e-6, 1e-5 and 2e-5 from the same pretrained weights on held-out answer-token loss and self-check accuracy. Keep the final benchmark out of these decisions. These comparisons have not been run at full scale.

### Storage and restart behavior

`aether train pretraining` streams pinned sources through batched tokenization and writes uint16 shards of about 1B tokens each (about 197 GB total by default). A shard ends at a document boundary. The reader treats all shards as one token stream with a one-token overlap between windows. The standalone training module also accepts a single `.bin` or JSONL stream.

- `--resume-data` reuses the tokenizer and committed shards in `work/pretrain-mix.bin.manifest.json`. It replays the seeded input streams to their raw-row offsets without re-encoding completed rows. Network reads can still be expensive. Keep the dataset software and shuffle settings unchanged. An exhausted source raises an error. Completion starts a fresh pretraining run.
- `--resume` restores optimizer and model state from the latest intermediate `step.json`. Keep the same training settings. Data path, manifest digest, sequence length, effective batch, planned updates and optimizer schedule must match. Older pointers without schedule metadata are rejected. Standalone model files remain usable for SFT and inference. Binary windows seek directly to the saved update. JSONL replays the stream.
- FSDP initializes the full pretraining model on rank 0 and uses meta tensors on other ranks before synchronization. SFT uses `mmap=True` and assigns the checkpoint into a meta model. Intermediate states use `SHARDED_STATE_DICT` every 10,000 pretraining updates by default. A new state is committed before the previous one is removed. Both stages gather a standalone `model.pt` at completion.
- Both FSDP CLI presets check CUDA and NCCL availability before downloading data. A local Windows build without NCCL failed during CPU gradient offload with Gloo. Full distributed GPU training and host memory requirements remain unverified.
- `--low-vram` uses one process, length 512, FSDP CPU offload and the same default 4 × 8 batch. Synced backward passes use a separate host buffer to accumulate offloaded gradients. The full model, gradients, optimizer states and buffers can require well over 100 GB of host memory; repeated CPU/GPU transfers also make the 1.5M-update default impractical for most machines. Treat this as a constrained debugging path and override `--pre-steps` (or use `--target-tokens`) for a short pilot. Storage does not serve as an expert cache.

Run `python -m aether test` for the single offline test suite. It checks parameter counts, a small training step, caching, data and checkpoint export.

### Production safeguards

- Training loss projects at most 512 positions at once to the 65,536-token vocabulary. For a 4 × 2,048 microbatch the largest FP32 score matrix is about 128 MiB per chunk. Backward recomputes chunk logits. Total peak memory also includes activations, weight gathers, gradients and optimizer state.
- A non-finite training loss or gradient norm aborts the update before the optimizer step. Resume metadata includes the model configuration and tokenizer fingerprint where available. Use the exact same tokenizer with the prepared shards and trained checkpoint.
- A single-token inference call gathers only the selected experts and skips host-side bucketing. Prefill still uses grouped expert dispatch. For BF16 keys and values, the raw KV cache per sequence is `32 × 2 × 2 × 128 × 2 = 32,768` bytes per position, or 64 MiB at 2,048 positions. Allocation overhead and transient tensors are extra.
- Validate on target hardware before release. Record peak device and host memory, throughput, median and p95 latency under expected concurrency. Retain a tested checkpoint and its tokenizer for rollback. No full-scale service or multi-GPU qualification has been completed.

## Evaluation design

### Held-out language modeling

Run `aether evaluate --benchmark perplexity --data work/ko-validation.jsonl --output evaluation/results/ko.json` and repeat on a separate English file. Each JSONL row needs a nonempty `text` string and `split` set to `validation` or `test`. Use one split per file and keep the text out of the training sources. The evaluator checks split labels. Corpus overlap must be checked separately.

[Scoring](evaluation/perplexity.py) starts fresh for every document, appends EOS and overlaps consecutive windows by one token. It sums negative log likelihood across targets and exponentiates the token-weighted mean. Keep the tokenizer, window and evaluation text fixed when comparing checkpoints. The report contains aggregate scores and a tokenizer fingerprint without the raw text.

### Korean definition matching

`aether evaluate --benchmark haerae` uses the [HAE-RAE 1.1](https://huggingface.co/datasets/HAERAE-HUB/HAE_RAE_BENCH_1.1) `correct_definition_matching` test split by default. The evaluator parses the options and sums next-token log probabilities for each candidate answer, including the label and option text. The highest score wins. `--length-norm` changes the score to the mean per token. Keep that setting fixed for comparisons.

The result includes the revision, subset, split, example count, accuracy and predictions. The JSON includes question text. Keep it local under the project’s evaluation-only policy. This command measures one Korean task.

### Self-check quality and generalization

Use held-out questions and score the single generated answer against independently checked references. Report task accuracy and separately record whether the answer's stated check is valid. The generated probe file contains exercises, so it needs model predictions and labels before scoring.

| Question to investigate | Suggested evidence after training |
|:--|:--|
| Does self-checking help? | Compare accuracy with and without self-check examples during training, using matched held-out prompts and response length. |
| Does the model use context? | Vary passage length and answer location. Include unanswerable items and unfamiliar document formats. |
| Does bilingual training generalize? | Compare held-out losses separately by language. Have bilingual readers judge meaning preservation and naturalness. |
| Can it solve new problems? | Use unseen math and programming problems with independently checked answers. Keep test solutions out of training. |
| Is the model affordable to serve? | Measure peak device and host memory, throughput, latency and expert traffic on the same hardware. |

### Export boundaries

`aether export hf` produces a complete AutoClass bundle: safetensors shards/index where needed, `config.json` with `auto_map`, `generation_config.json`, tokenizer metadata/chat template and all relative Python dependencies. `AutoTokenizer.from_pretrained(repo)` and `AutoModelForCausalLM.from_pretrained(repo, trust_remote_code=True)` load it using Transformers `>=4.51,<5`; the current cache adapter uses legacy tuple caches. The examples in both READMEs use `name/Aether-8B-A500M` as a deployment ID placeholder, not a published checkpoint. Follow the [HF custom-model contract](https://huggingface.co/docs/transformers/custom_models). Upload the whole export directory after training; no upload is performed by export.

The [native loader](model/checkpoint.py) accepts `.pt`/`.pth` dictionaries containing config/state dict, native directories, old local exports and standard sharded/unsharded HF safetensors bundles. `Aether8B.from_pretrained` also resolves Hub IDs (optional revision/local_files_only), and `save_pretrained("model.pth")` writes a native artifact. Text generation requires its matching tokenizer. Native safetensors loading strips the HF adapter's `model.` prefix; strict state-dict loading checks the architecture. Tokenizer fingerprints are recorded against the tokenizer actually saved in the bundle, so use the exported tokenizer with exported weights. Export refuses nonempty output directories. Standalone weights do not encode tokenizer behavior or executable model structure.

Offline regression coverage currently checks the production parameter budget, tiny-model training, left-padding and cached-step consistency, right-padding causality, review-data labels, rule-based review cases from public rows, long-record sizing, prompt tokenization against the chat template, plain SFT formatting, checkpoint/export round trips, data fingerprints and CLI previews. These are tiny-model CPU tests, not full 8B training or GPU qualification. Ollama export only writes a Modelfile for an already compatible GGUF; it performs no conversion.

## Why this differs from a dense 8B model

| Design choice | Runtime effect | Reason for the choice |
|---|---|---|
| 108 small routed experts per layer | Each token runs top-2 routed FFNs plus one shared FFN | Holds a broad 8.001B parameter pool while limiting routed FFN work per token |
| Single linear router | Scores 108 experts through a 1,280→108 projection | Avoids redundant parameters in the former factorized projection |
| Factorized tied token table | Shares rank-1,024 input/output vocabulary weights | Controls vocabulary parameter size and removes a separate full embedding table |
| Assistant self-check examples | SFT includes a check token | Trains the assistant to check its response without runtime orchestration |
| GQA | 10 query heads share 2 KV heads | Reduces KV projection and cache requirements while retaining multiple query heads |

These choices explain the architecture and its resource trade-offs. Model quality and speed still need measured comparisons against other models under matched conditions.
