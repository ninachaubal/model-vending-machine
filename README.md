# Model Vending Machine (`mvm`)

[![Version: v0.7.1](https://img.shields.io/badge/version-v0.7.1-2a6fdb)](CHANGELOG.md)
[![HF Checkpoint](https://img.shields.io/badge/%F0%9F%A4%97%20weights-ninachaubal%2Fmvm--theta3b-ffb000)](https://huggingface.co/ninachaubal/mvm-theta3b)
[![HF Downloads](https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fhuggingface.co%2Fapi%2Fmodels%2Fninachaubal%2Fmvm-theta3b%3Fexpand%3DdownloadsAllTime&query=%24.downloadsAllTime&label=%F0%9F%A4%97%20downloads&color=ffb000)](https://huggingface.co/ninachaubal/mvm-theta3b)
[![License: MIT](https://img.shields.io/badge/license-MIT-4b8b3b)](LICENSE)

> **Experimental Research Prototype:** `mvm` is an early research project exploring direct prompt- and specification-to-weight synthesis in neural weight space. Expect rough edges, evolving interfaces, and active iteration across releases.

**Model Vending Machine (`mvm`)** synthesizes standalone `1B`-class language models, multimodal classifiers, and PEFT LoRA adapters directly from a natural-language prompt or an **`8,192`-token Markdown specification** — with **zero external training dataset** — on top of Weight Space Labs' [**Theta-3B**](https://huggingface.co/weightspacelabs/theta-3B) weight-space autoencoder.

![Model Vending Machine (mvm) Architecture](assets/mvm_architecture.png)

Pass a one-line `--prompt` or a multi-page `--prompt-file spec.md` (compiled in a single native forward pass by [`google/embeddinggemma-2`](https://huggingface.co/google/embeddinggemma-2)), and `mvm` dispenses standard Hugging Face `transformers` or `peft` directories ready to run anywhere without `mvm` installed:

- **Eval-steered `1B`-class causal language models (`AutoModelForCausalLM`, `trust_remote_code=False`):** Synthesizes standalone **`Llama-3.2-1B`** (`1.24B`), **`Gemma-3-1B`** (`1.00B`), **`Qwen3-0.6B`** (`0.60B`), and **`OLMo-2-1B`** (`1.48B`) checkpoints across `71` 7-axis-profiled wild `1B` fine-tunes. By default (`--arch auto`), `mvm` ranks all four trunks in `< 50 ms` via `LatentEvalHead` and steers the 32-step ODE toward `--optimize-for` targets — or pin any specific family/license with `--arch {llama,gemma,qwen,olmo}` (`qwen` and `olmo` are Apache-2.0; `llama` and `gemma` carry upstream community licenses).
- **Zero-roster-overlap vision, text, and audio classifiers (`AutoModelFor*Classification`, `trust_remote_code=False`):** Synthesizes `224×224` **`ViT-Base`** (`85.8M`), `8,192`-context **`ModernBERT-Base`** (`149.6M`), and `16kHz` **`Whisper-Small`** (`88.4M`) classifiers across custom arbitrary-$K$ class lists (`--labels`).
- **Continuous layer sliding, recursive orthogonal outpainting (`--hidden-size`), & `--docs` absorption:** Slides transformer repeater blocks across arbitrary layer counts in `Theta-3B` latent space (`--layers`), or widens hidden capacity (`1.24B → 1.85B / 2.58B` `Llama`, `1.48B → 2.19B / 3.03B` `OLMo-2`) by partitioning the orthonormal complement $P_\perp$ into mutually orthogonal Haar-rotated slices ($P_{\text{iso}}^\top P_k = 0$, $P_j^\top P_k = 0$) and recursively painting `--docs` API/protocol references via atomic self-teaching and zero-context self-audit anchor locking — with zero doc Q/A examples needed in `spec.md`.
- **Closed-loop eval harness (`--eval`, `--candidates N`, `--json`) & coding-agent skill ([skills/mvm/SKILL.md](skills/mvm/SKILL.md)):** Evaluates `## Eval` Markdown rubrics and built-in `val`/`test`-isolated suites (`ARC-C`, `PIQA`, `MBPP`, `GSM8K`, `Tool-JSON`, `IFEval`, `EuroSAT`, `Banking77`, `ESC-50` WAV), ranking $N$ candidate seeds strictly on `val` (`--eval-split val` by default so locked `test` stays hidden during iteration) and auditing the final winner once on `test` (`--eval-dir <dir> --eval-split test`).
- **Universal `AutoLoRA` (`--lora --base-model <any-hf-repo>`):** Auto-discovers linear projections on any Hugging Face CausalLM (from `0.6B–1B` models up to `26.4B–35B` dense, looped-MoE, and hybrid DeltaNet+MoE models on a single `< 36 GiB` GPU), compiles your prompt or `8K` spec into rank-`r` PEFT weights via self-supervised spec context distillation (zero external dataset), and writes standard `adapter_config.json` + `adapter_model.safetensors`.

Every output directory also includes a static **50,000-model `Theta-3B` latent-space map (`theta_atlas.png`)** marking where the synthesized weights landed relative to 50,000 public Hugging Face models.

## Installation

**Requirements:** Python `>= 3.11` and a CUDA or ROCm GPU with **`>= 10 GB` VRAM** (`Theta-3B` and `EmbeddingGemma 2` run in `bfloat16`; CPU fallback works via `--device cpu` with `~16 GB` RAM).

```bash
git clone https://github.com/ninachaubal/mvm.git
cd mvm
python3 -m venv .venv
source .venv/bin/activate

# Install PyTorch >= 2.2 for your platform (CUDA, ROCm, or CPU) first, then install mvm:
pip install -e .
```
*(ROCm users: install your ROCm `torch` wheel before `pip install -e .` so `pip` does not pull a CUDA wheel; see [AGENTS.md](AGENTS.md).)*

On first run, `mvm` downloads [`ninachaubal/mvm-theta3b`](https://huggingface.co/ninachaubal/mvm-theta3b) (`flow` weights + lazy on-demand per-family `bases/<family>.safetensors` shards), [`weightspacelabs/theta-3B`](https://huggingface.co/weightspacelabs/theta-3B), [`google/embeddinggemma-2`](https://huggingface.co/google/embeddinggemma-2), and the requested family trunk into `~/.cache/huggingface`.

## Quick Start

```bash
# 1. Default auto-routing: picks the best 1B trunk (<50ms), steers toward target skills, and searches 3 candidates on val:
mvm --prompt-file ./spec.md --optimize-for "coding,math" --eval --candidates 3 --out ./runs/my-best-1b

# 2. Or pin a specific architecture/license (--arch {llama,gemma,qwen,olmo}), slide depth, or outpaint wider with --docs:
mvm --arch olmo --prompt-file ./spec.md --out ./runs/my-olmo-1b
mvm --arch llama --layers 20 --prompt-file ./spec.md --out ./runs/my-llama-1p5b
mvm --arch llama --hidden-size 3072 --docs ./api_docs/ --prompt-file ./spec.md --out ./runs/my-llama-2p6b

# 3. Synthesize a 224x224 ViT vision, 8K-context ModernBERT text, or 16kHz Whisper audio classifier:
mvm --arch vit --labels "forest,river,residential" \
  --prompt "3-class satellite land-use classifier: forest, river, residential" \
  --out ./runs/my-vit
mvm --arch modernbert --labels "card arrival,lost or stolen card" \
  --prompt "Binary retail banking customer intent classifier: card arrival vs lost or stolen card" \
  --out ./runs/my-modernbert

# 4. Compile a spec-distilled PEFT AutoLoRA adapter for any Hugging Face CausalLM:
mvm --lora --base-model unsloth/Llama-3.2-1B-Instruct --lora-rank 4 \
  --prompt-file ./tool_agent_spec.md --out ./runs/my-llama-lora
```

Load any vended model directory directly in plain `transformers` (`trust_remote_code=False`):

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

tok = AutoTokenizer.from_pretrained("./runs/my-llama-1b", trust_remote_code=False)
llm = AutoModelForCausalLM.from_pretrained(
    "./runs/my-llama-1b", dtype=torch.bfloat16, device_map="auto", trust_remote_code=False
)
```

See **[RECIPES.md](RECIPES.md)** for full CLI & Python recipes (`8K` Markdown spec templates, `## Eval` rubrics, `--arch auto`, `--optimize-for`, `--docs` orthogonal outpainting, `--layers` depth sliding, multimodal classifiers, and `AutoLoRA` attachment with `peft`), **[skills/mvm/SKILL.md](skills/mvm/SKILL.md)** for autonomous coding-agent iteration, or run `mvm --list-menu` to inspect all supported families.

### Output Directory Layout

- `model.safetensors` — synthesized standalone `AutoModel` weights (`bfloat16` for `1B` LLMs, `float32` for classifiers) or PEFT adapter tensors
- `config.json` — standard `transformers` `PretrainedConfig` (`id2label` / `label2id` populated on classifiers), accompanied by official `tokenizer.json` or `preprocessor_config.json` and `mvm_metadata.json`
- `adapter_config.json` + `adapter_model.safetensors` — emitted on `--lora` runs for direct loading via `peft.PeftModel.from_pretrained`
- `eval_report.json` — emitted on `--eval` / `--candidates N` runs (`val` trace, single locked `test` evaluation, rubric gate checks, and actionable iteration recommendations)
- `theta_atlas.png` — static 50,000-model `Theta-3B` t-SNE map highlighting the vended model and its nearest public neighbors
- `verification.json` — `Theta-3B` round-trip manifold audit (`on_theta_manifold`, `roundtrip_global_r2`, `roundtrip_matrix_r2`, 128-d fingerprint, and 50k neighbor lineage)

## Held-Out & Zero-Roster-Overlap Evaluation (`v0.7.0`, Locked `split="test"`)

All `v0.7` metrics in [zero_shot_report_v7.json](benchmarks/zero_shot_report_v7.json) enforce strict `val` (even-indexed items) vs. **locked `test` (odd-indexed items, evaluated once)** isolation. Classifier and audio rows evaluate exclusively on **zero-roster-overlap** benchmarks (`timm/eurosat-rgb` satellite imagery, `mteb/banking77` retail banking intents, and real uncompressed `16kHz` RIFF WAV clips from `ashraq/esc50`), and the rules-only ablation (`0` inline Q/A pairs) separates `0`-gradient-step `--pure-flow` from post-decode self-supervised spec context distillation:

| Pillar / Family | Loader / Flags | Params | Locked `split="test"` Evaluation Results (`zero_shot_report_v7.json`) | Manifold $R^2$ |
| --- | --- | ---: | --- | ---: |
| **Eval-Steered `1B` LLMs & `--arch auto`** | `AutoModelForCausalLM` (`llama`, `gemma`, `qwen`, `olmo`) | `0.60B – 1.48B` | `--arch auto` routes coding $\to$ `gemma` ($R^2 = \mathbf{0.930}$), math & tool-calling $\to$ `qwen` ($R^2 = \mathbf{0.973}$); locked `test`: **`qwen_0p6b`** **`47.22%` MBPP / `35.00%` strict `####` GSM8K / `64.29%` active Tool-JSON / `48.65%` IFEval** ($R^2 = \mathbf{0.973}$); **`olmo_1b`** **`61.25%` MC (`81.25%` PIQA, `41.25%` ARC-C) / `83.33%` tool abstention** ($R^2 = \mathbf{0.900}$); **`llama_1b`** **`57.50%` MC / `44.44%` MBPP** ($R^2 = \mathbf{0.925}$) | **0.900 – 0.973** |
| **Rules-Only (`0` Q/A) `--pure-flow` Ablation** | `AutoModelForCausalLM` (`--pure-flow` vs. full) | `1.24B` | Zero inline examples on `Llama-3.2-1B`: `--pure-flow` (`0` grad steps) preserves **`55.62%` MC / `50.00%` MBPP / `25.00%` GSM8K** ($R^2 = \mathbf{0.925}$); adding self-supervised rules distillation lifts active `Tool-JSON` **`7.14% → 50.00%` (`7×`)** & `IFEval` **`45.95% → 48.65%`** while showing fixed-width (`d=2048`) coding/math trade-off (`47.22%` MBPP / `20.00%` GSM8K) | **0.925** |
| **Recursive Orthogonal Outpainting + `--docs`** | `AutoModelForCausalLM` (`--hidden-size 2560/3072 --docs`) | `1.85B – 2.58B` | `0` doc Q/A pairs in `spec.md`, $\max |P_{\text{iso}}^\top P_k| \le 10^{-8}$, $\max |P_j^\top P_k| \le 7\times 10^{-8}$: `1.85B` (`d=2560`, `3` slices) hits **`0.0% → 100.0%` direct & `100.0%` unseen paraphrased** `Kilo-7` protocol recall (`0` sys tok) while holding **`55.62%` MC (`55.62%` stock)** and **lifting `MBPP` to `55.56%` (vs. `52.78%` stock)** ($R^2 = \mathbf{0.909}$); `2.58B` (`d=3072`) hits **`100.0%` direct / `75.0%` unseen** ($R^2 = \mathbf{0.910}$) | **0.909 – 0.910** |
| **Closed-Loop Best-of-$N$ Search (`--eval`)** | `--arch auto --eval --candidates 3` | `0.60B` | Ranks 3 seeds strictly on `val` (`33.94` & `35.06` failing probe on `gemma` $\to$ **`57.12` passing all gates + `100%` probe on `qwen`**); single locked `test` audit hits **`56.81` (`passed_locked_test = true`)** | **0.973** |
| **Zero-Overlap `ViT`, `ModernBERT`, `Whisper`** | `AutoModelFor*Classification` (`EuroSAT`, `Banking77`, `ESC-50` WAV) | `85.8M – 149.6M` | `0` training-roster overlap: `ViT` on Sentinel-2 `EuroSAT` **`65.00%`** binary (`50%` chance; `50.00%` unflipped), **`44.00%`** `K=3` (`33.3%`), **`32.50%`** `K=4` (`25%`) ($R^2 = \mathbf{0.902–0.903}$); `ModernBERT` on `Banking77` **`57.50%`** binary (`50%` chance; `50.00%` unflipped), **`35.00%`** `K=3` (`33.3%`), `22.78%` `K=4` (`25%`) ($R^2 = \mathbf{0.863}$); `Whisper` on real `16kHz` `ESC-50` WAV **`57.50%` / `52.50%` flipped** `dog/rain` (`50%`), at chance on `K=3,4` ($R^2 = \mathbf{0.951–0.957}$, `3/4` `on_theta_manifold`) | **0.863 – 0.957** |

Release history and benchmark tables from `v0.1` through `v0.7` are in **[CHANGELOG.md](CHANGELOG.md)**, raw JSON reports are in [`benchmarks/`](benchmarks/), and lab logs are in **[JOURNAL.md](JOURNAL.md)**.

## Architecture

1. **Single-Pass `8,192`-Token Specification Compiler (`PromptEncoder`, `google/embeddinggemma-2`):**
   Encodes short CLI prompts or multi-page `--prompt-file` Markdown documents (role, system constraints, JSON tool schemas, `## Eval` rubrics, I/O calibration examples, and class definitions) in one native `8,192`-token `bfloat16` forward pass (`768`-d), pooling both a global document vector and `64` ordered contiguous span tokens via 1D adaptive span pooling alongside `task: classification` per-row label vectors.
2. **Eval-Steered Tangent-Manifold `Theta-3B` Synthesis (`src/mvm/tangent_manifold.py`, `src/mvm/flow_generator.py`):**
   - `mvm v0.7` expands the generator zoo to **`99` gauge-verified public checkpoints across 7 families** (`71` `1B` CausalLMs profiled on a 7-axis `val` calibration slice — `mc_reasoning`, `coding`, `math`, `tool_active`, `tool_abstain`, `ifeval`, `conciseness` — plus `28` zero-overlap `ViT`/`ModernBERT`/`Whisper` classifiers and `710` combinatorial `K=2..10` head sub-tasks), factored around canonical trunks ($W = W_{\text{trunk}} + \Delta W$) into row-wide `[12, D]` balanced SVD tangents normalized to `Theta-3B`'s `0.030` amplitude (`192.9 MiB` modular checkpoint with lazy `bases/<family>.safetensors`).
   - `SlidingBlockFlowNet` conditions on both `EmbeddingGemma 2` spec spans and normalized 7-axis capability deltas while co-training a differentiable **`LatentEvalHead`** $\hat{R}_\psi(c_t, t, \text{bp})$ (in-sample clean `t=1` fit $R^2 = 1.0000$). At dispense time, $\nabla_{c_t} \langle w, \hat{R}_\psi \rangle$ steers the 32-step midpoint ODE velocity toward `--optimize-for` targets and powers `< 50 ms` **`--arch auto`** trunk selection, while $\tau_l = l / (L - 1)$ with `1 / m` Depth-ODE step-halving enables `0`-step Continuous Latent Depth Sliding (`--layers`).
3. **Unified 3-Mode Recursive Weight-Filling (`--hidden-size`, `--layers`, `--docs`), `Network of Theseus` CKA, & Universal `AutoLoRA` (`src/mvm/outpaint.py`, `src/mvm/theseus.py`, `src/mvm/autolora.py`):**
   - One recursive self-audit and KL-anchor-locking loop adapts CausalLM weights across width expansion, depth expansion, and compression (`lm_head` and `embed_tokens` frozen; `--docs` manuals decomposed into atomic entries for focused single-entry self-teaching):
     - *Width expansion (`d_target > d_guide`, e.g. `2048 → 2560 / 3072`):* Partitions the Haar-rotated orthonormal complement $P_\perp$ of $P_{\text{iso}}$ into mutually orthogonal slices $P_1, \dots, P_R$ ($P_{\text{iso}}^\top P_k = 0$, $P_j^\top P_k = 0$), locking mastered `--docs` entries as KL anchors alongside pretrained code/math anchors while painting residuals into $P_{k+1}$.
     - *Depth expansion (`l_target > l_guide`, e.g. `16L → 20L`):* Freezes all original anchor layers and recursively partitions newly slid interstitial layers into disjoint depth groups.
     - *Compression (`d_target < d_guide`, e.g. `2048 → 1536`):* Preserves `100%` of pretrained attention heads via stock decoupled `head_dim` across `Llama`/`Qwen3`/`Gemma-3`/`OLMo-2` with `RMSNorm`-folded 3-matrix `SwiGLU` spectral warm-start, then recursively re-packs high-KL skills and `--docs` across progressive block stages (`ViT` / encoder morphing uses stage-wise `Network of Theseus` Linear CKA).
   - `--lora` auto-discovers linear projections inside any Hugging Face CausalLM (including `< 36 GiB` single-GPU loaders for `26.4B` `Inkling-2-Mini`, `31B` `Gemma-4-31B-it`, and `35B` `Qwen4-35B-A3B`), distills specifications via self-supervised context distillation, and applies exact thin-QR SVD + PEFT gauge equilibration $(c B, c A, \alpha / c^2)$ onto `Theta-3B`'s `0.030` manifold.

## Verification & Security

Every dispense (or `mvm --verify-dir <path>`) runs an automatic data-free audit saved to `verification.json` and `theta_atlas.png`, with remote code execution disabled by default (`USE_HUB_KERNELS=0`, `trust_remote_code=False` across all `transformers` loaders, and pickle-free `safetensors` Hub checkpoints):
- **Native `transformers` Reload & Smoke Generation:** Reloads every standalone model strictly via `AutoConfig` + `AutoModel*.from_pretrained(out_dir, trust_remote_code=False)` (checking 100% parameter finiteness and running a live sample completion on causal LMs).
- **Stratified & Full `Theta-3B` Round-Trip (`ŵ → z' → w̃`):** Checks 100% `LAPE` store resolution across every tensor and runs a full (`≤ 40M` params) or key-order-preserving first/last-block stratified (`> 40M` params, `< 8s` on `1.24B` `Llama`) `Theta-3B` encode-decode round-trip, verifying `roundtrip_global_r2`, `roundtrip_matrix_r2`, `roundtrip_weight_cosine`, and `latent_token_norm_mean` near `Theta-3B`'s $\sqrt{128} \approx 11.31$ shell.
- **50,000-Model Atlas Projection:** Queries the pooled 128-d fingerprint against Weight Space Labs' 50,000-model `theta-embeddings` corpus and renders the neighborhood beacon in `theta_atlas.png`.

## Upstream Attribution & Derivative Model Licenses

`mvm`'s source code and `LapeFlowTransformer` generator architecture are MIT-licensed. Canonical family trunks are downloaded separately from their upstream Hugging Face repositories on demand (`weightspacelabs/theta-3B`, `google/embeddinggemma-2`, Meta `Llama 3.2`, Google `Gemma 3`, Alibaba `Qwen3`, AI2 `OLMo 2`, Google `ViT`, Answer.AI `ModernBERT`, and OpenAI `Whisper`). Standalone models or adapters vended onto `Llama 3.2` or `Gemma 3` trunks inherit the upstream **Meta Llama 3.2 Community License** (including its `"Llama"` prefix naming rule for distributed derivatives) or **Google Gemma Terms of Use**, respectively.

## References

- **Theta-3B (Weight-Space Autoencoder & 50k Model Atlas):** Weight Space Labs & University of St. Gallen (2026) — [weightspacelabs.ai/theta](https://weightspacelabs.ai/theta/) · [huggingface.co/weightspacelabs/theta-3B](https://huggingface.co/weightspacelabs/theta-3B)
- **EmbeddingGemma (`google/embeddinggemma-2` Long-Context Spec Conditioning):** Google DeepMind — [huggingface.co/google/embeddinggemma-2](https://huggingface.co/google/embeddinggemma-2) · [arXiv:2509.20354](https://arxiv.org/abs/2509.20354)
- **SANE (Sequential Autoregressive Neural Embeddings):** Konstantin Schürholt, Michael W. Mahoney, and Damian Borth — *Towards Scalable and Versatile Weight Space Learning* (ICML 2024) — [arXiv:2406.09997](https://arxiv.org/abs/2406.09997)
- **Network of Theseus (Stage-Wise Architecture Morphing):** *Network of Theseus* (2025) — [arXiv:2512.04198](https://arxiv.org/abs/2512.04198)
- **Centered Kernel Alignment (CKA):** Simon Kornblith, Mohammad Norouzi, Honglak Lee, and Geoffrey Hinton — *Similarity of Neural Network Representations Revisited* (ICML 2019) — [arXiv:1905.00414](https://arxiv.org/abs/1905.00414)
- **Rectified Flow & Flow Matching:**
  - Xingchao Liu, Chengyue Gong, and Qiang Liu — *Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow* (ICLR 2023) — [arXiv:2209.03003](https://arxiv.org/abs/2209.03003)
  - Yaron Lipman, Ricky T. Q. Chen, Heli Ben-Hamu, Maximilian Nickel, and Matt Le — *Flow Matching for Generative Modeling* (ICLR 2023) — [arXiv:2210.02747](https://arxiv.org/abs/2210.02747)
- **Diffusion Transformers (DiT / AdaLN-Zero):** William Peebles and Saining Xie — *Scalable Diffusion Models with Transformers* (ICCV 2023) — [arXiv:2212.09748](https://arxiv.org/abs/2212.09748)
- **Graph HyperNetworks (GHN-3):** Boris Knyazev, Doha Hwang, and Simon Lacoste-Julien — *Can We Scale Transformers to Predict Parameters of Diverse ImageNet Models?* (ICML 2023) — [arXiv:2303.04143](https://arxiv.org/abs/2303.04143)
- **Permutation Symmetry & Gauge Alignment (Git Re-Basin):** Samuel K. Ainsworth, Jonathan Hayase, and Siddhartha Srinivasa — *Merging Models modulo Permutation Symmetries* (ICLR 2023) — [arXiv:2209.04836](https://arxiv.org/abs/2209.04836)
- **Log-$N$ QK Attention Scaling for Stretched Context Windows:** David Chiang and Peter Cholak — *Overcoming a Theoretical Limitation of Self-Attention* (ACL 2022) — [arXiv:2202.12172](https://arxiv.org/abs/2202.12172)
- **LoRA (Low-Rank Adaptation):** Edward J. Hu, Yelong Shen, Phillip Wallis, Zeyuan Allen-Zhu, Yuanzhi Li, Shean Wang, Lu Wang, and Weizhu Chen — *Low-Rank Adaptation of Large Language Models* (ICLR 2022) — [arXiv:2106.09685](https://arxiv.org/abs/2106.09685)
