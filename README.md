# Model Vending Machine (`mvm`)

[![Version: v0.6.0](https://img.shields.io/badge/version-v0.6.0-2a6fdb)](CHANGELOG.md)
[![HF Checkpoint](https://img.shields.io/badge/%F0%9F%A4%97%20weights-ninachaubal%2Fmvm--theta3b-ffb000)](https://huggingface.co/ninachaubal/mvm-theta3b)
[![License: MIT](https://img.shields.io/badge/license-MIT-4b8b3b)](LICENSE)

> **Experimental Research Prototype:** `mvm` is an early research project exploring direct prompt- and specification-to-weight synthesis in neural weight space. Expect rough edges, evolving interfaces, and active iteration across releases.

**Model Vending Machine (`mvm`)** synthesizes standalone `1B`-class language models, multimodal classifiers, and PEFT LoRA adapters directly from a natural-language prompt or an **`8,192`-token Markdown specification** — with **zero external training dataset** — on top of Weight Space Labs' [**Theta-3B**](https://huggingface.co/weightspacelabs/theta-3B) weight-space autoencoder.

![Model Vending Machine (mvm) Architecture](assets/mvm_architecture.png)

Pass a one-line `--prompt` or a multi-page `--prompt-file spec.md` (compiled in a single native forward pass by [`google/embeddinggemma-2`](https://huggingface.co/google/embeddinggemma-2)), and `mvm` dispenses standard Hugging Face `transformers` or `peft` directories ready to run anywhere without `mvm` installed:

- **Custom `1B`-class causal language models (`AutoModelForCausalLM`, `trust_remote_code=False`):** Synthesizes standalone **`Llama-3.2-1B`** (`1.24B`), **`Gemma-3-1B`** (`1.00B`), **`Qwen3-0.6B`** (`0.60B`), and **`OLMo-2-1B`** (`1.48B`) checkpoints with official tokenizers (`100K – 262K` BPE vocabularies).
- **Production vision, text, and audio classifiers (`AutoModelFor*Classification`, `trust_remote_code=False`):** Synthesizes `224×224` **`ViT-Base`** (`85.8M`), `8,192`-context **`ModernBERT-Base`** (`149.6M`), and `16kHz` **`Whisper-Small`** (`88.4M`) classifiers across custom arbitrary-$K$ class lists (`--labels`).
- **Continuous layer sliding & bidirectional topology morphing (`--layers`, `--params`, `--hidden-size`):** Slides transformer repeater blocks across arbitrary layer counts in `Theta-3B` latent space (`SlidingBlockFlowNet`), or **expands and shrinks hidden width** (`1.24B → 1.85B+` / `2.19B` isometric up-cycling or compact edge compression) via data-free **Network of Theseus** CKA replacement.
- **Universal `AutoLoRA` (`--lora --base-model <any-hf-repo>`):** Auto-discovers linear projections on any Hugging Face CausalLM (from `0.6B–1B` models up to `26.4B–35B` dense, looped-MoE, and hybrid DeltaNet+MoE models on a single `< 36 GiB` GPU), compiles your prompt or `8K` spec into rank-`r` PEFT weights via self-supervised spec context distillation (using only your spec and model self-rollouts, with zero external dataset), and writes standard `adapter_config.json` + `adapter_model.safetensors`.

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
# 1. Make your own custom Llama 1B from a multi-page Markdown specification (<= 8,192 tokens):
mvm --arch llama --prompt-file ./spec.md --out ./runs/my-llama-1b

# 2. Synthesize a custom Gemma 1B, Qwen 0.6B, or OLMo 1B assistant (or slide depth with --layers):
mvm --arch gemma --prompt "Deductive logic & concise technical editing assistant" --out ./runs/my-gemma-1b
mvm --arch llama --layers 20 --prompt-file ./spec.md --out ./runs/my-llama-1p5b

# 3. Synthesize a 224x224 ViT vision, 8K-context ModernBERT text, or 16kHz Whisper audio classifier:
mvm --arch vit --labels "airplane,ship,truck" \
  --prompt "3-class vision classifier for aerial and maritime vehicles: airplane, ship, truck" \
  --out ./runs/my-vit
mvm --arch modernbert --labels "joy,anger,sadness" \
  --prompt "3-class ModernBERT text emotion classifier: joy, anger, sadness" \
  --out ./runs/my-modernbert

# 4. Compile a zero-data PEFT AutoLoRA adapter for any Hugging Face CausalLM:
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

See **[RECIPES.md](RECIPES.md)** for full CLI & Python recipes (`8K` Markdown spec templates, `--layers` depth sliding, `--params` / `--hidden-size` Theseus morphing, multimodal classifiers, and `AutoLoRA` attachment with `peft`), or run `mvm --list-menu` to inspect all supported families.

### Output Directory Layout

- `model.safetensors` — synthesized standalone `AutoModel` weights (`bfloat16` for `1B` LLMs, `float32` for classifiers) or PEFT adapter tensors
- `config.json` — standard `transformers` `PretrainedConfig` (`id2label` / `label2id` populated on classifiers), accompanied by official `tokenizer.json` or `preprocessor_config.json` and `mvm_metadata.json`
- `adapter_config.json` + `adapter_model.safetensors` — emitted on `--lora` runs for direct loading via `peft.PeftModel.from_pretrained`
- `theta_atlas.png` — static 50,000-model `Theta-3B` t-SNE map highlighting the vended model and its nearest public neighbors
- `verification.json` — `Theta-3B` round-trip manifold audit (`on_theta_manifold`, `roundtrip_global_r2`, `roundtrip_matrix_r2`, 128-d fingerprint, and 50k neighbor lineage)

## Spec-Only Capabilities & Evaluation (Zero External Dataset)

Metrics below are measured from specifications alone (zero external target-task dataset). For the `1B` causal LMs, NLL is evaluated on held-out Python code, JSON tool-call, and scientific prose test suites disjoint from the specification text; for `ViT`, `ModernBERT`, and `Whisper`, probes test arbitrary-$K$ class-subset extraction and binary polarity flips (`[cat, dog]` vs `[dog, cat]`) from label vocabularies present in the 40-model generator roster; for `AutoLoRA`, KL drop measures in-compilation context-distillation fit across `16` spec/synthetic probes:

| Family / Mode | `transformers` / `peft` Loader | Params | Spec-Only Evaluation & Compilation Metrics | Manifold $R^2$ |
| --- | --- | ---: | --- | ---: |
| **`Llama-3.2-1B`** (`16L`, `128K` vocab) | `AutoModelForCausalLM` | `1.24B` | **`1.32` held-out Python code NLL / `3.38` JSON-tool NLL**, fluent tool JSON & prose, `L2 = 1.93` weight separation across distinct `8K` specs | **0.953** |
| **`Gemma-3-1B`** (`26L`, `262K` vocab) | `AutoModelForCausalLM` | `1.00B` | **`1.63` held-out Python code NLL / `3.91` JSON-tool NLL**, sharp single-sentence editorial rewrites | **0.930** |
| **`Qwen3-0.6B`** (`28L`, `152K` vocab) | `AutoModelForCausalLM` | `0.60B` | **`1.17` held-out Python code NLL / `2.98` JSON-tool NLL**, structured step-by-step algorithm planning | **0.972** |
| **`OLMo-2-1B`** (`16L`, `100K` vocab) | `AutoModelForCausalLM` | `1.48B` | **`1.38` held-out Python code NLL / `3.31` scientific prose NLL**, numbered experimental design replies | **0.942** |
| **Slid & Morphed Topologies** | `AutoModel*` (`--layers`, `--hidden-size`) | `25.7M – 2.19B` | `0`-step `20L` slid `1.48B` `Llama` (**`4.05` held-out science NLL**, $R^2 = \mathbf{0.953}$); axis-split isometric `Theseus` width up-cycling ($P^\top P = I$, **`95.8%–100.0%` step-0 top-1 agreement**, `CKA >= 0.999`, $R^2 = \mathbf{0.909–0.914}$); `0.30×` morphed `25.7M` `ViT` (stem CKA `0.728 → 0.788`, synthetic KL `0.0194 → 0.0108`, $R^2 = \mathbf{0.854}$) | **0.854 – 0.953** |
| **`ViT-Base`, `ModernBERT`, `Whisper`** | `AutoModelFor*Classification` | `85.8M – 149.6M` | Arbitrary-$K$ subset & polarity-flip probes: `224×224` `ViT` ($R^2 = \mathbf{0.931}$) 3-way **`97.8%`** (vs `33.3%`), 4-way **`98.8%`** (vs `25%`), flipped binary **`58.8–63.8%`**; `ModernBERT` ($R^2 = \mathbf{0.868}$) emotion **`55.0–57.8%`** (`K=4` **`33.7%`** vs `25%`); `Whisper` ($R^2 = \mathbf{0.943}$) oracle agreement on `64` synthetic harmonic mels: 3-way GTZAN **`43.8%`** (vs `33.3%`), binary commands **`48.4%`** (at `50%` chance) | **0.868 – 0.943** |
| **Universal `AutoLoRA`** | `PeftModel.from_pretrained` (`r=4`) | `2.52M – 11.25M` | In-compilation spec context-distillation KL fit (`16` probes): **`8.29×` drop** on `Llama-3.2-1B` (`1.608 → 0.194`) & **`8.99×` drop** on `Qwen3-0.6B` (`0.710 → 0.079`); `< 36 GiB` single-GPU loaders + exact PEFT gauge equilibration up to `26.4B–35B` | **0.827** (`0.822 – 0.829`) |

Release history and benchmark tables from `v0.1` through `v0.6` are in **[CHANGELOG.md](CHANGELOG.md)**, raw JSON reports are in [`benchmarks/`](benchmarks/), and lab logs are in **[JOURNAL.md](JOURNAL.md)**.

## Architecture

1. **Single-Pass `8,192`-Token Specification Compiler (`PromptEncoder`, `google/embeddinggemma-2`):**
   Encodes short CLI prompts or multi-page `--prompt-file` Markdown documents (role, system constraints, JSON tool schemas, I/O calibration examples, and class definitions) in one native `8,192`-token `bfloat16` forward pass (`768`-d), pooling both a global document vector and `64` ordered contiguous span tokens via 1D adaptive span pooling alongside `task: classification` per-row label vectors.
2. **RMS-Normalized Tangent-Manifold `Theta-3B` Synthesis (`src/mvm/tangent_manifold.py`, `src/mvm/flow_generator.py`):**
   - Full-weight `Theta-3B` decoding across `16–28` layers compounds deep-layer reconstruction error (`layers.27` $R^2 \approx 0.50$). `mvm v0.6` factors wild fine-tune trees around each canonical trunk ($W = W_{\text{trunk}} + \Delta W$) into row-wide `[12, D]` balanced SVD tangent factors (`0%` `ThetaTokenizer` padding) + 1D norm deltas + native full-rank classification heads (with exact semi-orthogonal $256 \times 768$ projector gauge alignment on `Whisper-Small`), normalized to `Theta-3B`'s `0.030` native weight amplitude.
   - This reduces a `1.24B` `Llama` specialization field from `4.8M` weight tokens to `33,288` tangent tokens (`17` native `Theta-3B` windows) and stores modular per-family eigen-bases in `bases/<family>.safetensors` (`92.0 MiB` across all 7 family bases, `191.2 MiB` full generator checkpoint, fetched lazily on demand).
   - `SlidingBlockFlowNet` shares one block basis $\Phi_{\text{blk}}$ ($R \le 48$) across repeater layers parameterized by continuous depth $\tau_l = l / (L - 1)$ with exact per-multiplicity `1 / m` Depth-ODE step-halving (applied to `o_proj`/`down_proj` on pre-norm `Llama`/`Qwen` and post-sublayer `RMSNorm` gains on `OLMo-2`/`Gemma-3`, and auto-folding heterogeneous Layer 0 on `ModernBERT`), while the Arbitrary-$K$ Semantic Head DiT synthesizes variable-arity `classifier.{weight,bias}` hyperplanes trained on combinatorial class-row permutations.
3. **Zero-Data `Network of Theseus` Morphing & Universal `AutoLoRA` (`src/mvm/theseus.py`, `src/mvm/autolora.py`, `src/mvm/large_loaders.py`):**
   - Custom `--params` / `--hidden-size` requests warm-start via **axis-split isometric up-cycling** ($P^\top P = I$ when expanding width, e.g. `d = 2048 → 2560` up to `1.85B–2.19B` with exact `RMSNorm` & GQA group equivariance) or **semi-orthogonal SVD truncation** ($P P^\top = I$ when compressing width), then align stage representations with Linear CKA + sparse top-64 vocabulary KL on procedural synthetic probes ($K=0$).
   - `--lora` auto-discovers linear projections inside any Hugging Face CausalLM (including `< 36 GiB` single-GPU loaders for `26.4B` looped-MoE `Inkling-2-Mini`, `31B` Int8-streamed `Gemma-4-31B-it`, and `35B` OS-`mmap` PLE + Int8 MoE `Qwen4-35B-A3B`), distills inline calibration anchors + self-sampled synthetic rollouts into rank-`r` `(lora_A, lora_B)` matrices ($K=0$), and applies exact thin-QR SVD + PEFT gauge equilibration $(c B, c A, \alpha / c^2)$ so every adapter tensor lands at `Theta-3B`'s `0.030` manifold amplitude with bit-identical `(alpha / r) B @ A` forward behavior.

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
