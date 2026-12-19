# Changelog

Release history and full benchmark tables across `mvm` versions. Chronological lab notes and diagnostic investigations live in [JOURNAL.md](JOURNAL.md).

---

## `v0.8.0` — Zero-Drift Specialist Outpainting (`1B → 4B` & `2×` Depth), `26 + 6k` Embiggened-Gemma Ladder, 9-Axis `LatentEvalHead`, & Staged `~8.5 GB` Offloading

- **Zero-Drift Specialist Outpainting & Closed-Form Post-Norm Variance Compensation (`src/mvm/outpaint.py`, `src/mvm/theseus.py`, `K = 0` external data / zero `--teacher`):** Mounts multi-draw orthogonalized `Theta-3B` specialist tangents (`coding`, `tool_json`, `math`, `reasoning_ifeval`) directly onto `RMSNorm`-disjoint slices $P_1 \perp \dots \perp P_K \subset P_\perp$ ($P_j^\top \text{diag}(\gamma) P_k \equiv 0$, `0.0000` step-0 logit drift) paired with zero-init writer gates, `bf16`-first low-rank hook contractions, zero-backprop `inference_mode` subspace gain search, topology-invariant `K = 5` self-verified consensus rollouts (`maj@5` math, `ast.parse` Python, RFC-8259 JSON, `IFEval`), plain-completion math/code preservation anchors, and closed-form post-sublayer-norm variance compensation ($\kappa_l = \sqrt{1 + \|\Delta W_k\|_F^2 / \|W\|_F^2}$) on `Gemma-3`.
- **Middle-Band Zero-Drift Depth Unrolling, RePaint OT Block Inpainting, & `Gemma-3` `26 + 6k` Hybrid-RoPE Alignment (`src/mvm/tangent_manifold.py`, `src/mvm/autoconfig_planner.py`, `src/mvm/flow_generator.py`):** Preserves 100% of anchor layers 1-to-1 at step 0, splices new interstitial layers into the middle reasoning band via RePaint masked OT flow inpainting, snaps `Gemma-3` `--params` scale-ups to complete 6-layer `[5 local + 1 global]` hybrid-RoPE epochs (`26L → 32L → 38L → 44L`) with phase-matched local/global Q/K & post-norm reference gains and non-overcomplete `n_heads * head_dim <= hidden_size` GQA, and coordinates simultaneous width+depth expansion (`R` orthogonal width rounds + `1` interstitial depth round).
- **9-Axis `mvm-theta3b-v0.8` (`108`-Model Zoo), `HumanEval`/`BBH`/`docs_recall` Harness, & Staged `~8.5 GB` VRAM Offloading (`src/mvm/eval_harness.py`, `src/mvm/engine.py`, `src/mvm/theta_bridge.py`):** Expanded `hf_olmo_1b` from `11` to `20` same-gauge `OLMo-2-0425-1B` fine-tunes (`108` total checkpoints; `80` `1B` CausalLMs profiled across 9 axes adding `humaneval` and `bbh`), added area-pooled depth resampling on `LatentEvalHead`, self-contained `mvm_docs_context.md` `--docs` eval portability, and staged CPU offloading between `EmbeddingGemma 2`, `Theta-3B`, and post-decode adaptation (cutting `1B` dispense peak GPU VRAM from `14.95 GiB` to **`8.48 GiB`**).
- **Empirical `K = 0` Scaling Finding (`1B → 4B`):** Across `Embiggened-Gemma`, `Slama`, and `solmo`, zero-data / zero-teacher outpainting from a `1B` seed peaks around **`~2B–3B` (`1.5×–3×` trunk size)** — e.g. **`Embiggened-Gemma ~3B` (`3.02B, 38L · d=1856`)** hitting **`54.50%` BBH** (`+2.50` > stock), **`57.75%` MC Avg** (`+0.74` > stock), **`24.00%` GSM8K**, **`40.67%` MBPP**, **`50.0%` Tool-JSON** (vs. `0%` stock), & **`50.0%` IFEval** (`2×` stock); **`Slama 32L` (`2.21B`)** hitting **`58.91%` MC / `50.00%` BBH**, **`Slama ~2B`** hitting **`51.00%` BBH / `28.00%` GSM8K / `100.0%` Tool-JSON**, & **`Slama ~4B`** reaching **`28.05%` HumanEval** (`>` stock `26.83%`); and **`solmo 32L` (`2.56B`)** reaching **`87.5%` Tool-JSON** from raw `0%` Base (`>` AI2 Instruct `75.0%`) with **`solmo ~4B`** at **`63.89%` MC Avg** — before hitting the finite self-teaching signal of a `1B` seed, whereas supplying external `--docs` manuals keeps closed-book recall climbing with width (`37.5% → 75.0% → 79.2%` on `val`).

---

## `v0.7.1` — Coding-Agent `SKILL.md` Overhaul & `val`-Only Default Tuning Hygiene

- **Coding-Agent Skill Rewrite (`skills/mvm/SKILL.md`):** Rewrote `SKILL.md` in plain, skimmable prose with preflight installation & hardware checks, a per-family starting depth/width baseline table (preventing `--arch auto` runs on 28-layer `Qwen3` or 26-layer `Gemma-3` from accidentally shrinking layers), explicit `---` / heading example-closing rules, native-width `--docs` usage, classifier (`ViT`, `ModernBERT`, `Whisper`) flags & `accuracy` gates, rubric defaults (`probe_pass_rate_min = 100.0`, `max_regression_pct = 4.0`, `(0, 1]` fraction gate parsing), and a bounded 3–4 run `val` iteration loop.
- **Hidden Locked-`test` Split During Tuning (`src/mvm/cli.py`, `src/mvm/engine.py`, `src/mvm/theta_bridge.py`, `--eval-split {val,test,both}`):** `--eval` and `--candidates N` now evaluate only `split="val"` by default so iterative agent loops neither spend GPU time on nor see locked `test` scores until running the one-time final audit (`mvm --eval-dir <dir> --eval-split test`, or `--eval-split both`). Patch-version cache checks now compare `(major, minor)` so `0.7.x` updates reuse cached `mvm-theta3b` weights offline, and `ThetaBridge` automatically completes partial `weightspacelabs/theta-3B` Hub cache snapshots missing `preprocessing/lape.safetensors`.

---

## `v0.7.0` — Eval-Steered Latent Flow, Subspace-Locked Orthogonal Outpainting (`--docs`), & Zero-Roster-Overlap Eval Engine

- **Built-In `val`/`test`-Isolated Eval Engine & Zero-Roster-Overlap Benchmarks (`src/mvm/eval_harness.py`, `--eval`, `--eval-dir`, `--pure-flow`):** Added deterministic `val` (even-indexed) vs. locked `test` (odd-indexed) benchmark suites across `ARC-Easy`/`ARC-Challenge`/`PIQA`/`HellaSwag`, `MBPP-Sanitized` (`pass@1`), `GSM8K` (strict `####` + exact match + token conciseness), `40`-scenario active/abstention `Tool-JSON`, `60`-item `24`-rule `google/IFEval`, custom `## Eval` Markdown/JSON/YAML rubrics with unit probes, `--pure-flow` (`0`-gradient-step latent-flow ablation), and **zero-roster-overlap** classifier & real-WAV audio benchmarks (`timm/eurosat-rgb` for `ViT`, `mteb/banking77` for `ModernBERT`, and uncompressed `16kHz` RIFF WAV `ashraq/esc50` for `Whisper`).
- **Eval-Steered Latent Flow, `< 50 ms` `--arch auto` Routing, & `99`-Model Profiled Zoo (`src/mvm/flow_generator.py`, `checkpoints/mvm-theta3b-v0.7`):** Expanded the 7-family modular zoo from `40` to **`99` gauge-verified public checkpoints** (`71` `1B` CausalLMs — `22` `Llama-3.2-1B`, `16` `Gemma-3-1B`, `22` `Qwen3-0.6B`, `11` `OLMo-2-1B` — profiled on the 7-axis `val` calibration slice, plus `28` zero-overlap classifiers and `710` combinatorial `K=2..10` head sub-tasks; `100%` pickle-free `.safetensors` + `.json`). Trained `LapeFlowTransformer` (`8,500` steps, `final_flow_loss = 0.0384`, `192.9 MiB`) with 7-axis capability-delta conditioning and a differentiable `LatentEvalHead` $\hat{R}_\psi$ (in-sample clean `t=1` fit $R^2 = 1.0000$) enabling gradient-guided ODE steering (`--optimize-for`) and `< 50 ms` `--arch auto` trunk ranking.
- **Unified 3-Mode Recursive Weight-Filling, Orthogonal Outpainting (`--docs`), & Decoupled-Head Compression (`src/mvm/outpaint.py`, `src/mvm/theseus.py`, `--hidden-size`, `--layers`, `--docs`):** Unifies CausalLM post-synthesis weight filling across width expansion (Haar-partitioned orthogonal slices $P_1, \dots, P_R \subset P_\perp$ with $P_{\text{iso}}^\top P_k = 0$, $P_j^\top P_k = 0$), depth expansion (interleaved interstitial layer partitioning with all original anchor layers frozen), and width compression (preserving `100%` of pretrained attention heads via stock decoupled `head_dim` across `Llama`/`Qwen3`/`Gemma-3`/`OLMo-2`, `RMSNorm`-folded 3-matrix `SwiGLU` warm-start, and progressive block-stage recursive residual packing with `embed_tokens`/`lm_head` frozen). Decomposes `--docs` files into atomic entries for focused single-entry self-teaching + dual-phrasing zero-context self-audit anchor locking (`0` doc Q/A examples needed in `spec.md`).
- **Closed-Loop Best-of-$N$ Validation Search & Portable Coding-Agent Skill (`--candidates N`, `--json`, `skills/mvm/SKILL.md`):** Samples $N$ diverse `(seed, cfg_scale, eval_guidance_scale)` candidates, ranks strictly on `split="val"`, dispenses the Pareto winner, audits once on locked `split="test"`, and writes `eval_report.json` with trunk regression deltas and actionable recommendations for autonomous coding agents.

### `v0.7.0` Locked `split="test"` & Zero-Roster-Overlap Benchmark (`trust_remote_code=False`, `USE_HUB_KERNELS=0`)

| Pillar / Mode | Loader / Setup | Params | Locked `split="test"` Evaluation Results | Manifold $R^2$ |
| --- | --- | ---: | --- | ---: |
| **`--arch auto` & Eval-Steered `1B` LLMs** | `AutoModelForCausalLM` (`llama`, `gemma`, `qwen`, `olmo`) | **`0.60B – 1.48B`** | `--arch auto` selects `gemma` for coding ($R^2 = \mathbf{0.930}$) and `qwen` for math/tool-calling ($R^2 = \mathbf{0.973}$); locked `test`: **`qwen_0p6b`** **`47.22%` MBPP / `35.00%` `####` GSM8K / `64.29%` active Tool-JSON / `48.65%` IFEval**; **`olmo_1b`** **`61.25%` MC (`81.25%` PIQA, `41.25%` ARC-C) / `83.33%` tool abstention**; **`llama_1b`** **`57.50%` MC / `44.44%` MBPP** | **0.900 – 0.973** |
| **Rules-Only (`0` Q/A) `--pure-flow` Ablation** | `AutoModelForCausalLM` (`Llama-3.2-1B`, `0` inline examples) | **`1.24B`** | `--pure-flow` (`0` grad steps): **`55.62%` MC / `50.00%` MBPP / `25.00%` GSM8K / `7.14%` Tool-Active**; adding self-supervised rules distillation lifts `Tool-Active` **`7.14% → 50.00%` (`7×`)** & `IFEval` **`45.95% → 48.65%`** (`47.22%` MBPP / `20.00%` GSM8K at fixed `d=2048`) | **0.925** |
| **Recursive Orthogonal Outpainting + `--docs`** | `AutoModelForCausalLM` (`--hidden-size 2560/3072 --docs`) | **`1.85B – 2.58B`** | `0` doc Q/A pairs in `spec.md`, $\max |P_{\text{iso}}^\top P_k| \le 10^{-8}$, $\max |P_j^\top P_k| \le 7\times 10^{-8}$: `1.85B` (`d=2560`, `3` slices) hits **`0.0% → 100.0%` direct & `100.0%` unseen paraphrased** `Kilo-7` protocol recall (`0` sys tok) while holding **`55.62%` MC (`55.62%` stock)** & **lifting `MBPP` to `55.56%` (vs. `52.78%` stock)** ($R^2 = \mathbf{0.909}$); `2.58B` (`d=3072`) hits **`100.0%` direct / `75.0%` unseen** ($R^2 = \mathbf{0.910}$) | **0.909 – 0.910** |
| **Best-of-`3` Validation Search (`--eval`)** | `--arch auto --eval --candidates 3` | **`0.60B`** | `val` search shifts from `gemma` (`33.94` / `35.06`, failed `#### 42` probe) $\to$ **`qwen` (`57.12`, `100%` probe)**; single locked `test` audit scores **`56.81` (`passed_locked_test = true`)** | **0.973** |
| **`ViT-Base` on `timm/eurosat-rgb` (`0` overlap)** | `AutoModelForImageClassification` | **`85.80M`** | Zero satellite checkpoints in roster (`n=100..200` test): **`65.00%`** `industrial/forest` (`50%` chance; `50.00%` unflipped), **`44.00%`** `K=3` terrain (`33.3%`), **`32.50%`** `K=4` land-use (`25%`) (`4/4` `on_theta_manifold`) | **0.902 – 0.903** |
| **`ModernBERT` on `mteb/banking77` (`0` overlap)** | `AutoModelForSequenceClassification` | **`149.6M`** | Zero banking77 checkpoints in roster (`n=40..79` test): **`57.50%`** `stolen/arrival` (`50%` chance; `50.00%` unflipped), **`35.00%`** `K=3` payments (`33.3%`), `22.78%` `K=4` (`25%`) (`4/4` `on_theta_manifold`) | **0.863** |
| **`Whisper-Small` on `ashraq/esc50` WAV (`0` overlap)** | `AutoModelForAudioClassification` | **`88.40M`** | Real `16kHz` RIFF WAV environmental clips (`n=40..80` test): **`57.50%`** `dog/rain` & **`52.50%`** flipped `rain/dog` (`50%` chance), `33.33%` `K=3` (`33.3%`), `25.00%` `K=4` (`25%`) (`3/4` `on_theta_manifold`, `global_r2 = 0.951–0.957`) | **0.951 – 0.957** |

Full `v0.7.0` report: [zero_shot_report_v7.json](benchmarks/zero_shot_report_v7.json).

---

## `v0.6.0` — Custom `1B` Standalone `AutoModel` Families, `8,192`-Token `EmbeddingGemma 2` Spec Compiler & Universal `AutoLoRA`

- **Single-Pass `8,192`-Token Specification Compiler (`google/embeddinggemma-2`):** Replaced `48`-token `BAAI/bge-small-en-v1.5` (`384`-d) with `google/embeddinggemma-2` (`271M` text+code backbone, `768`-d, `bfloat16` on GPU / `float32` on CPU) using a single native forward pass up to `8,192` tokens + `64`-span 1D adaptive pooling so multi-page `--prompt-file spec.md` documents compile directly into weights.
- **7 Wild Path C Standalone `AutoModel` Families (`85.8M – 1.48B` Params, `trust_remote_code=False`):** Added 4 `~1B` causal LLM families (`unsloth/Llama-3.2-1B-Instruct` `1.24B`, `unsloth/gemma-3-1b-it` `1.00B`, `Qwen/Qwen3-0.6B` `0.60B`, `allenai/OLMo-2-0425-1B` `1.48B`) and 3 production multimodal classification trunks (`google/vit-base-patch16-224` `85.8M`, `answerdotai/ModernBERT-base` `149.6M`, `openai/whisper-small` `88.4M`) with official `100K–262K` tokenizers and image/audio preprocessors.
- **RMS-Normalized Tangent-Manifold `Theta-3B` Synthesis & Modular Lazy Shards (`src/mvm/tangent_manifold.py`, `mvm-lape-flow-v4-safetensors`):** Factored wild fine-tunes around canonical trunks into row-wide `[12, D]` balanced SVD tangent factors (`0%` `ThetaTokenizer` padding) + 1D norm deltas + native full-rank classification heads (with exact semi-orthogonal `256×768` projector gauge alignment on `Whisper-Small` and Layer-0 stem folding on `ModernBERT`), scaled to `Theta-3B`'s `0.030` weight amplitude. Cuts `1B` tangent flow + `Theta-3B` decoding to `30K–40K` tangent tokens (`~30s` latent decode; `~2–3 min` full dispense with $K=0$ `spec_closed` distillation) and shrinks the entire 7-family modular checkpoint (`checkpoints/mvm-theta3b-v0.6`, `92.0 MiB` per-family `bases/<family>.safetensors` loaded lazily on demand) to **`191.2 MiB`**.
- **Universal Hugging Face `AutoLoRA` (`0.6B – 35B`) & Pure `AutoModel + AutoLoRA` Cleanup (`src/mvm/autolora.py`, `src/mvm/large_loaders.py`):** Pruned all legacy `v0.3–v0.5` toy custom `nn.Module` blueprints and hardcoded model-specific LoRA cartridges in favor of universal `AutoLoRA` (`mvm --lora --base-model <any-hf-repo> --lora-rank r`), auto-discovering linear projections across standard, looped-MoE (`Inkling-2-Mini` `26.4B`), Int8-streamed (`Gemma-4-31B-it` `31B`), and OS-`mmap` PLE + hybrid DeltaNet+QSA+MoE (`Qwen4-35B-A3B` `35B`) models in `< 36 GiB` on a single GPU, distilling specifications zero-data ($K=0$), and applying exact thin-QR SVD + PEFT gauge equilibration $(c B, c A, \alpha / c^2)$ onto `Theta-3B`'s `0.030` manifold.
- **Exact Per-Multiplicity `1 / m` Depth-ODE Step-Halving & Axis-Split Isometric `Theseus` Width Expansion (`src/mvm/tangent_manifold.py`, `src/mvm/theseus.py`):** Added per-anchor multiplicity `1 / m` residual write scaling (routed onto `post_attention_layernorm` / `post_feedforward_layernorm` gains on post-sublayer-norm `OLMo-2` and `Gemma-3`) for `0`-step Continuous Latent Depth Sliding (`16L → 20L`), alongside axis-split isometric `Network of Theseus` width up-cycling ($P^\top P = I$, exact `RMSNorm` + `Gemma3RMSNorm` `(1 + w)` offset + decoupled `Qwen3`/`Gemma-3` `head_dim` & modulo GQA group equivariance).

### `v0.6.0` Standalone `1B` `AutoModel` & Universal `AutoLoRA` Benchmark (Zero External Dataset, `trust_remote_code=False`)

| Family / Mode | Stock Loader | Params | Evaluation / Probe Setup | **`mvm v0.6` Result** | Manifold $R^2$ |
| --- | --- | ---: | --- | --- | ---: |
| **`hf_llama_1b` (`16L d=2048`)** | `AutoModelForCausalLM` (`Llama`) | **`1.24B`** | 2 distinct multi-kilotoken `--prompt-file` specs evaluated on held-out Code / Tool / Science NLL | **`1.32 – 1.35` Code NLL / `3.38 – 3.41` Tool NLL**, valid tool JSON & structured prose, `L2 = 1.93` weight delta | **0.953** |
| **`hf_gemma_1b` (`26L d=1152`)** | `AutoModelForCausalLM` (`Gemma3`) | **`1.00B`** | Deductive & editorial clarity Markdown spec evaluated on held-out Code / Tool NLL | **`1.63` Code NLL / `3.91` Tool NLL**, crisp 1-sentence editorial rewrite | **0.930** |
| **`hf_qwen_1b` (`28L d=1024`)** | `AutoModelForCausalLM` (`Qwen3`) | **`0.60B`** | Systems Python & algorithm Markdown spec evaluated on held-out Code / Tool NLL | **`1.17` Code NLL / `2.98` Tool NLL**, step-by-step invariant planning | **0.972** |
| **`hf_olmo_1b` (`16L d=2048`)** | `AutoModelForCausalLM` (`Olmo2`) | **`1.48B`** | Open-science experimental design Markdown spec evaluated on held-out Code / Science NLL | **`1.38` Code NLL / `3.31` Science NLL** *(best science NLL across all 4 families)* | **0.942** |
| **Slid `20L` `Llama` (`0` morph steps)** | `AutoModelForCausalLM` (`--layers 20`) | **`1.48B`** | Direct latent depth slide `16L → 20L` (`1 / m` Depth-ODE step-halving), held-out Science NLL | **`4.05` Science NLL** (`0` `Theseus` morph steps, fluent scientific completions) | **0.953** |
| **Isometric Width Expansion (`Theseus`)** | `AutoModelForCausalLM` (`--hidden-size`) | **`0.9B – 2.19B`** | Axis-split isometric up-cycling ($P^\top P = I$) across `Llama`, `OLMo-2`, `Qwen3`, & `Gemma-3` | **`95.8% – 100.0%` step-0 top-1 logit agreement** (`cos > 0.9998`, `CKA >= 0.999`) | **0.909 – 0.914** |
| **Morphed `8L d=512` `ViT` (`Theseus`)** | `AutoModelForImageClassification` | **`25.72M`** | `0.30×` synthetic-probe CKA width+depth morph (`85.8M → 25.7M`, `7.6s`) | Stem CKA `0.728 → 0.788`, synthetic output KL `0.0194 → 0.0108` | **0.854** |
| **`hf_vit_base` (`224×224`, `12L d=768`)** | `AutoModelForImageClassification` | **`85.80M`** | Arbitrary-$K$ class-subset & polarity-flip probes on CIFAR-10 @ `224×224` (`K=2` + flipped, `K=3`, `K=4`)\* | **`97.78%` 3-way vehicles** (`33.3%` chance), **`98.75%` 4-way wildlife** (`25%` chance), **`58.8–63.8%`** flipped `cat/dog` | **0.931** |
| **`hf_modernbert_base` (`22L d=768`)** | `AutoModelForSequenceClassification` | **`149.6M`** | Arbitrary-$K$ class-subset & polarity-flip probes on `dair-ai/emotion` (`K=2` + flipped, `K=3`, `K=4`)\* | **`57.75%` / `55.00%` flipped** `joy/sadness` (`50%` chance), **`38.33%`** `K=3` (`33.3%`), **`33.73%`** `K=4` (`25%`) | **0.868** |
| **`hf_whisper_small` (`12L d=768`)** | `AutoModelForAudioClassification` | **`88.40M`** | Oracle agreement on `64` procedural harmonic mel spectrograms (`K=3` GTZAN & flipped binary commands)\* | **`43.75%` 3-way GTZAN** (`33.3%` chance), **`48.44%`** binary command probes (`50%` chance) | **0.943** |
| **Universal `AutoLoRA` (`0.6B–35B`, `r=4`)** | `PeftModel` (`AutoModelForCausalLM`) | **`2.52M – 11.25M`** | In-compilation spec context-distillation KL fit (`16` spec/synthetic probes) + `< 36 GiB` `26.4B–35B` PEFT gauge equilibration | `Llama-3.2-1B` compile KL **`1.608 → 0.194` (`8.29×` drop)**; `Qwen3-0.6B` compile KL **`0.710 → 0.079` (`8.99×` drop)** | **0.827** (`0.822 – 0.829`) |

*\*Note on `v0.6` classifier probes: full 10-way CIFAR-10, 28-way GoEmotions, and 10-way GTZAN / Speech-Commands fine-tunes are part of the 40-model generator roster, so these rows verify arbitrary-$K$ sub-selection and row-order polarity flipping rather than held-out datasets.*

Full `v0.6.0` report: [zero_shot_report_v6_path_c.json](benchmarks/zero_shot_report_v6_path_c.json).

---

## `v0.5.0` — Continuous Multi-Window Synthesis, Native Hugging Face `AutoConfig` & `Network of Theseus`

- **Unified Continuous Pipeline (`50K → 133M+`, `W = 1..256` Theta Windows):** Consolidated single-window, Log-$N$ QK stretched-window (`≤ 32,768` tokens), and batched `2,048`-token multi-window streaming (`up to 524,288` tokens / `~134M` params) into one tierless continuous pipeline (`--params` / `--layers` or prompt sizing cues, with `--size` kept as an optional legacy alias).
- **Native Hugging Face `AutoModel` Dispensing (`--hf-auto` / automatic on `ViT`, `ConvNeXtV2`, `BERT`, `Whisper`, `Llama`):** Outputs standard `transformers` directories (`config.json`, `model.safetensors`, `tokenizer.json` or `preprocessor_config.json`, `mvm_metadata.json`, `verification.json`, `theta_atlas.png`) loadable directly via `AutoModel*.from_pretrained(out_dir, trust_remote_code=False)` without `mvm` installed.
- **Depth-Parameterized Block-Stream Flow (`SlidingBlockFlowNet`):** Shares one orthonormal block basis $\Phi_{\text{blk}}$ ($R_{\text{blk}} \le 32$) across repeater layers $l \in \{0 \dots L-1\}$ with continuous depth queries $\tau_l = l / (L - 1)$ and $\sqrt{L_{\text{anchor}} / L_{\text{target}}}$ residual write calibration, synthesizing `25.28M – 50.35M` `ViT` and `Llama` models and sliding directly to unseen layer counts (`0` morph steps).
- **Zero-Data `Network of Theseus` Stage-Wise CKA Morphing (`src/mvm/theseus.py`):** Morphs synthesized anchor guides into arbitrary intermediate `--params`, `--layers`, `--hidden-size`, or cross-operator (`ViT → ConvNeXtV2`) topologies using SVD semi-orthogonal warm-start + stage-wise Linear CKA + output KL on internal procedural synthetic probes ($K = 0$ real target-task data).
- **Unified Checkpoint (`checkpoints/mvm-theta3b-v0.5`):** `1,072` encoded specialist models across `26` stocked families (`19` custom blueprints + `7` native Hugging Face `AutoConfig` anchors), trained for `11,200` batch-64 steps (`final_flow_loss = 0.16945`).

### `v0.5.0` Native `AutoModel` & Multi-Window Benchmark ($K=0$, `trust_remote_code=False`)

| Family | Stock `transformers` AutoClass | Params / Theta Tokens | Held-Out Zero-Shot Evaluation ($K=0$) | Chance / Baseline | **`mvm v0.5` Zero-Shot ($K=0$)** | Manifold $R^2$ |
| --- | --- | ---: | --- | ---: | ---: | ---: |
| **`hf_llama_small` (6L `d=768`)** | `AutoModelForCausalLM` (`LlamaForCausalLM`) | **`38.55M` / `150,567`** (`74` win) | 4 unseen `(domain, voice)` multi-turn NLL / BPC $\downarrow$ | `7.62 NLL` (`3.83` `v0.4` 11M) | **`3.22 NLL` / `1.40 BPC`** *(down to **`3.06 NLL`**)* | **0.990** |
| **`hf_llama_small` (slid 8L `d=768`)** | `AutoModelForCausalLM` (`LlamaForCausalLM`) | **`50.35M` / `196,659`** (`96` win) | Unseen 8-layer depth slid in latent space (0 morph steps) | `7.62 NLL` (`3.83` `v0.4` 11M) | **`3.51 NLL` / `1.55 BPC`** *(beats `11.01M` anchor)* | **0.986** |
| **`hf_vit_small` (8L $\to$ slid 10L/12L)** | `AutoModelForImageClassification` (`ViT`) | **`25.28M – 37.89M` / `99.2K – 148.4K`** | Binary + unseen `K=5` & `K=8` + slid `10L`/`12L` | `12.5% – 50.0%` | **`58.0%` mean** *(`8L` bin **`83.5%`**, slid `12L` `37.9M` **`97.2%`**, `K=5` **`50.4%`**)* | **0.979** |
| **`hf_llama` (4L `d=512`)** | `AutoModelForCausalLM` (`LlamaForCausalLM`) | `11.01M` / `43,026` (`21` win) | 4 unseen `(domain, voice)` multi-turn NLL / BPC $\downarrow$ | `7.62 NLL` (`3.83` `v0.4` 11M) | **`3.75 NLL` / `1.64 BPC`** *(beats custom `chat_lm_11m`)* | **0.991** |
| **`hf_vit` (4L `d=192`)** | `AutoModelForImageClassification` (`ViT`) | `1.80M` / `8,744 – 8,750` | 8 unseen tasks (`6` binary + `K=5` + `K=8`) | `12.5% – 50.0%` | **`75.8%` mean** *(pairs up to **`99.2%`**, `K=5` **`71.8%`**, `K=8` **`34.7%`**)* | **0.980** |
| **`hf_bert` (4L `d=256`)** | `AutoModelForSequenceClassification` (`BERT`) | `3.82M` / `14,908 – 14,912` | 5 unseen AG News + Emotion tasks (`K=2, 4, 6`) | `16.7% – 50.0%` | **`68.8%` mean** *(`joy/sadness` **`85.6%`**, `K=4` **`85.1%`**, `K=6` **`56.7%`**)* | **0.985** |
| **`hf_whisper` (4L `d=256`)** | `AutoModelForAudioClassification` (`Whisper`) | `3.46M` / `13,656 – 13,662` | 4 unseen Spoken Digits + ESC-50 tasks (`K=2, 4, 8`) | `12.5% – 50.0%` | **`66.1%` mean** *(digits **`98.3%`**, `K=4` **`50.0%`**, `K=8` **`39.2%`**)* | **0.981** |
| **`hf_convnextv2` (8-blk `GRN`)** | `AutoModelForImageClassification` (`ConvNeXtV2`) | `2.68M` / `12,592 – 12,598` | 8 unseen tasks (`6` binary + `K=5` + `K=8`) | `12.5% – 50.0%` | **`64.2%` mean** *(pairs up to **`91.5%`**, `K=5` **`36.8%`**, `K=8` **`20.3%`**)* | **0.988** |

### `v0.5.0` Unseen Topologies via Zero-Data `Network of Theseus` CKA Morphing ($K=0$)

| Unseen Target Topology | Guide $\to$ Target Params (Ratio) | Theta Tokens | Stage CKA (Before $\to$ After) | Held-Out Zero-Shot Metric ($K=0$) | Manifold $R^2$ |
| --- | ---: | ---: | ---: | --- | ---: |
| **Expanded 6L `d=384` Llama LLM** | `11.01M` $\to$ **`15.73M`** (`1.43×`) | `77,338` | `0.930` $\to$ **`0.978`** | **`4.17 NLL` / `1.82 BPC`** *(vs `7.62 NLL` uniform)* | **0.888** |
| **Compressed 3L `d=320` Llama LLM** | `11.01M` $\to$ **`6.23M`** (`0.57×`) | `36,046` | `0.916` $\to$ **`0.975`** | **`4.74 NLL` / `1.90 BPC`** *(vs `7.62 NLL` uniform)* | **0.883** |
| **Compressed 3L `d=128` ViT (`K=5`)** | `1.80M` $\to$ **`610K`** (`0.34×`) | `4,044` | `0.567` $\to$ **`0.943`** | **`57.6%`** *(vs `20.0%` chance)* | **0.941** |
| **Compressed 2L `d=224` BERT (`K=4`)** | `3.82M` $\to$ **`1.58M`** (`0.41×`) | `7,042` | `0.522` $\to$ **`0.665`** | **`57.0%`** *(vs `25.0%` chance)* | **0.912** |
| **Compressed 2L `d=224` Whisper (`K=4`)** | `3.46M` $\to$ **`1.25M`** (`0.36×`) | `5,696` | `0.234` $\to$ **`0.647`** | **`37.5%`** *(vs `25.0%` chance)* | **0.894** |
| **Expanded 6L ViT / 6L BERT / Cross-Op `ViT → ConvNeXtV2`** | `0.61× – 2.21×` (`1.10M – 6.74M`) | `5,831 – 41,625` | `0.364–0.904` $\to$ **`0.530–0.955`** | `50.0%` *(on 2-class morphs, procedural probe logit offsets can bias binary thresholds; up to `69.0%` across seeds)* | **0.902 – 0.929** |

Full `v0.5.0` report: [zero_shot_report_v5_path_b.json](benchmarks/zero_shot_report_v5_path_b.json).

---

## `v0.4.0` — `11.01M` Conversational LLM, `26.4B – 35B` PEFT LoRAs & Stretched-Window Multi-Million Models

- **Stretched-Window `Theta-3B` Scaling (`4.3K – 43.0K` tokens):** Added zero-training Log-$N$ QK softmax temperature scaling ($\sqrt{\ln T / \ln 2048}$) and unpadded tail window merging in `ThetaBridge`, plus symmetric per-row `int8` eigen-basis shard compression.
- **`26.4B – 35B` Open-Weights LLM PEFT LoRA Cartridges:** Added all-layer rank-2 PEFT LoRA synthesis for `google/gemma-4-31B-it` (`31B` dense, `2.89M` LoRA params), `thinkingmachines/Inkling-2-Mini` (`26.4B` / `48` looped passes, `1.09M` LoRA params), and `Qwen/Qwen4-35B-A3B` (`35B` hybrid Gated-DeltaNet + QSA + MoE, `2.40M` LoRA params).
- **`11.01M` Conversational Causal Text LLM (`chat_lm_11m`) & Multi-Million Generative Models:** Added `MiniLlamaChat11M` (`43,026` Theta tokens, `2,048`-token BPE), `vision_vit_6l` (`3.98M`), `diffusion_unet_64` (`3.99M`), `chargpt_4l` (`3.22M`), `lora_qwen3_1p7b_full` (`2.18M`), and `MultiModalFusionCartridge` (`2..5` isolated modality windows).

### `v0.4.0` `26.4B – 35B` Open-Weights LLM PEFT LoRA Benchmark ($K=0$)

| Frozen Base LLM (`26.4B – 35B`) | Architecture & Adapted Modules | Blueprint | LoRA Params / Theta Tok | Unadapted Base NLL (`fmt`) | **`mvm` Zero-Shot ($K=0$) NLL** | **Strict Format Hit ($K=0$)** | Manifold $R^2$ |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| **`google/gemma-4-31B-it`** (`31B` dense) | 60L sliding (`q/v`) + `attention_k_eq_v` global (`q/k`) | `lora_gemma4_31b` | `2.89M` / `11,280` | `13.16` (`0.0%`) | **`1.06 NLL` (`12.40×` better, down to `0.73`)** | **`91.7%`** *(`100%` JSON & KV, `83.3%` XML & YAML)* | **0.937** |
| **`thinkingmachines/Inkling-2-Mini`** (`26.4B` / `5.4B` act) | 24L × 2-loop (`48` passes) MoE + gated attn (`wq,wk,wv,wo,gate`) | `lora_inkling2_mini` | `1.09M` / `4,272` | `4.53` (`0.0%`) | **`0.55 NLL` (`8.18×` better, down to `0.25`)** | **`33.3%`** *(`66.7%` XML & YAML)* | **0.934** |
| **`Qwen/Qwen4-35B-A3B`** (`35B` / `3B` act) | 40L hybrid Gated-DeltaNet (`30L`) + QSA (`10L`) + `shared_expert` + PLE | `lora_qwen4_35b_a3b` | `2.40M` / `9,360` | `4.23` (`0.0%`) | **`0.79 NLL` (`5.36×` better, down to `0.51`)** | **`50.0%`** *(`100%` strict XML & JSON)* | **0.924** |

### `v0.4.0` Multi-Million Model Results (`2.18M – 11.01M` Params, $K=0$)

| Family | Blueprint (`2.18M – 11.01M`) | Theta Tokens | Held-Out Zero-Shot Metric ($K=0$) | Baseline / Copy | **`mvm v0.4` Zero-Shot ($K=0$)** | Manifold $R^2$ |
| --- | --- | ---: | --- | ---: | ---: | ---: |
| **11M Conversational LLM** | `chat_lm_11m` (`11.01M`, 4L `d=512` Llama + 2K BPE) | `43,026` | 4 unseen `(domain, voice)` multi-turn BPC / NLL $\downarrow$ | `1.82 BPC` (`3.89 NLL` copy) | **`1.79 BPC` (`3.83 NLL` < copy on 3/4 pairs)** | **0.991** |
| **Full-Module PEFT LoRA** | `lora_qwen3_1p7b_full` (`2.18M`, 28L × 7 Attn+MLP) | `8,512` | Frozen `Qwen3-1.7B` target NLL $\downarrow$ / strict fmt hit $\uparrow$ | `3.51 NLL` (`0%` fmt) | **`1.27 NLL` (`2.76×` better · `50.0%` fmt, `100%` XML & KV)** | **0.949** |
| **Vision Transformer** | `vision_vit_6l` (`3.98M`, 6-layer `d=256`, `K=2..5`) | `15,760` | 7 held-out pairs + unseen `K=5` (`32×32` / `64×64`) | `96.6%` (`117K` CNX) | **`89.1%` / `88.4%`** *(pairs **`89.2–96.5%`**, `K=5` **`69.4%`**)* | **0.989** |
| **64×64 RGB Diffusion** | `diffusion_unet_64` (`3.99M`, 4-scale + 8h ViT) | `16,241` | 6 unseen `(color, garment)` pairs (`64×64` vs `32×32`) | `53.8%` col / `14.9%` shp | **`43.8%` col / `14.9%` shp / `2.8%` joint** *(up to **`16.7%`**)* | **0.950** |
| **4-Layer Micro-LM** | `chargpt_4l` (`3.22M`, 4-layer `d=256` causal GPT) | `12,566` | 4 unseen `(syntax, schema)` held-out BPC $\downarrow$ | `3.26 BPC` | **`3.76 BPC`** *(SQL **`3.49`**, KV **`4.23`**)* | **0.980** |
| **Trimodal Fusion** | `multimodal_fusion` (`4.08M`: `ViT-6L` + Audio + Text) | `16,317` | 3 isolated clean windows + inverse-entropy log-prob fusion | `79.8%` (`+4.8%` over 1 tower) | **`100%` on-manifold across 3 clean windows** | **0.989** |

Full `v0.4.0` reports: [zero_shot_report_v4_26b_35b_loras.json](benchmarks/zero_shot_report_v4_26b_35b_loras.json), [zero_shot_report_v4_chat_lm_11m.json](benchmarks/zero_shot_report_v4_chat_lm_11m.json), [synthetic_11m_conversation.md](benchmarks/synthetic_11m_conversation.md), [zero_shot_report_v4_mini.json](benchmarks/zero_shot_report_v4_mini.json), and [context_scaling_v3.json](benchmarks/context_scaling_v3.json). Historical checkpoint tag: `ninachaubal/mvm-theta3b@v0.4`.

---

## `v0.3.0` — Dual-Manifold Eigen-Subspace Flow, 10 Model Slots & Static 50k Theta Atlas

- **Dual-Manifold Flow (`SubspaceModeFlowNet` + Per-Row Semantic Head DiT):** Solved unordered hidden-neuron permutation collapse on generative and LoRA latents via orthonormal SVD eigen-weight bases + arbitrary-$K$ semantic head generation.
- **Expanded to 10 Model Slots (`570` models, `≤ 2,048` native Theta tokens):** Added `embed_miniclip`, `diffusion_unet_32`, `tiny_chargpt_2l`, and `lora_qwen3_1p7b` alongside Vision, Audio, Text, Time-Series, Tabular, and LunarLander RL, plus automatic `theta_atlas.png` 50,000-model t-SNE rendering.

### `v0.3.0` Full 10-Slot Benchmark (`≤ 2,048` Tokens, 52 Held-Out Prompts, $K=0$)

| Slot / Family | Blueprint(s) (`<= 2,048` tok) | Evaluation Metric (52 Held-Out Tasks) | Baseline / Chance | Nearest-Train Copy | **`mvm` Zero-Shot ($K=0$)** | Theta-3B Ceiling | Manifold $R^2$ |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| **Time-Series** | `timeseries_conv1d_ln` (206 tok) | 4-ch fault classification acc | 50.0% | 54.6% | **98.6%** | 100.0% | 0.987 |
| **Tabular** | `tabular_mlp_ln` (396 tok) | UCI Wine / Digits / 6-factor acc | 50.0% | 83.1% | **94.1%** *(Wine **100%**)* | 94.7% | 0.987 |
| **Vision** | `vision_convnext_pico` (1,388) + `vision_mini_vit` (1,454) | 120-concept CIFAR/Fashion (`K=2..5`) | 47.7% | 76.0% | **94.1%** *(`K=5` **92.2%**, ViT **91.8%**)* | 96.4% | 0.983 |
| **Audio** | `audio_conv1d_ln` (222 tok) | Spoken Digits + ESC-50 (`K=2..5`) | 45.0% | 58.3% | **87.0%** *(Digits **95.0%**)* | 94.9% | 0.981 |
| **Text / NLP** | `text_conv1d_ln` (334 tok) | Raw-string AG News + Emotion (`K=2..4`) | 45.0% | 47.9% | **82.4%** | 87.8% | 0.984 |
| **RL Control** | `rl_policy_mlp` (139 tok) | Closed-loop LunarLander safe landings | 0.0% | 71.5% | **74.5%** *(2/3 tasks **100%**)* | — | 0.957 |
| **Cross-Modal Embed** | `embed_miniclip` (1,153 tok) | **20-way** Image-to-Text Recall@1 | 5.0% | 43.1% | **42.4%** *(up to **67.7%**, 1-NN **70.2%**)* | 50.5% | 0.988 |
| **Image Diffusion** | `diffusion_unet_32` (1,988 tok) | Unseen Color / Shape / Joint `32×32` hit | 16.7% / 12.5% / 2.1% | 1.0% joint | **71.4% color / 28.1% shape / 3.6% joint** *(up to **20.3%**)* | 80.7% joint | 0.982 |
| **Tiny LLM** | `tiny_chargpt_2l` (1,956 tok) | Held-out Bits-Per-Character (lower = better) | 6.59 BPC | 2.68 BPC | **2.87 BPC** *(SQL **2.36**, JSON **2.60** < copy)* | 0.82 BPC | 0.977 |
| **Qwen3-1.7B LoRA** | `lora_qwen3_1p7b` (1,568 tok) | Frozen `Qwen/Qwen3-1.7B` target NLL (lower = better) | 5.91 NLL (0% fmt) | 1.42 NLL | **3.36 NLL** *(down to **2.01**, **16.7%** strict JSON)* | — | 0.921 |

Full `v0.3.0` reports: [zero_shot_report_v3.json](benchmarks/zero_shot_report_v3.json) and [nonclassifier_probe_v3.json](benchmarks/nonclassifier_probe_v3.json). Historical checkpoint tag: `ninachaubal/mvm-theta3b@v0.3`.

---

## `v0.2.1` & `v0.1.0` — Initial Weight-Space Classifiers, RL & Verifier Calibration

- **`v0.2.1`:** Expanded from 4 to 6 modalities (`472` models across CIFAR-100, Fashion-MNIST, Spoken Digits, ESC-50, AG News, Emotion, UCI Tabular, and DAgger LunarLander RL) with symmetric class-permutation mirroring (`100%` Time-Series, `82.4%` Vision, `76.8%` Audio, `75.0%` LunarLander safe landings).
- **`v0.1.0`:** Initial 4-modality `LapeFlowTransformer` (`167` specialists) and `ThetaVerifier` round-trip $R^2$ calibration separating on-manifold weights (`R² ≈ 0.85–0.99`) from Kaiming random init (`R² ≈ 0.37`) and prior-shell noise (`R² < 0`).
