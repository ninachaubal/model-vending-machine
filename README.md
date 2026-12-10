# Model Vending Machine (`mvm`)

**Model Vending Machine (`mvm`)** — a zero-shot synthetic neural network generator built on top of Weight Space Labs' **Theta-3B** (`weightspacelabs/theta-3B`).

![Model Vending Machine (mvm) Architecture](assets/mvm_architecture.png)

Give `mvm` a natural-language prompt (as a string or from a file), and **one unified Dual-Manifold `LapeFlowTransformer` checkpoint** ([`ninachaubal/mvm-theta3b-v0.3`](https://huggingface.co/ninachaubal/mvm-theta3b-v0.3)) synthesizes functional single-window ($\le 2,048$ Theta tokens) model weights across **10 model slots and 11 neural blueprints** — spanning classifiers (`K=2..N`), closed-loop RL policies, cross-modal MiniCLIP embedding models, `32×32` RGB diffusion/flow image generators, causal Character-GPT micro-LMs, and full 28-layer `Qwen/Qwen3-1.7B` PEFT LoRA cartridges — directly in Theta's 128-d continuous latent space with **zero target-data gradient steps ($K=0$)**. Every output folder automatically includes a static **50,000-model Theta latent-space map (`theta_atlas.png`)** marking where the synthesized model landed.

See [JOURNAL.md](JOURNAL.md) for chronological experiments, diagnostic findings, and run artifacts, and [AGENTS.md](AGENTS.md) for engineering conventions and ROCm setup.

## Installation

**Requirements:** Python `>= 3.11` and a CUDA or ROCm GPU with **`>= 8 GB` VRAM** (`Theta-3B` runs in `bfloat16` at `~6.5 GB`; CPU fallback works via `--device cpu` with `~14 GB` RAM).

1. **Create a virtual environment and install PyTorch + `mvm`:**
   ```bash
   git clone https://github.com/ninachaubal/model-vending-machine.git
   cd model-vending-machine
   python3 -m venv .venv
   source .venv/bin/activate

   # Install PyTorch >= 2.2 for your platform (CUDA, ROCm, or CPU) first, then install mvm:
   pip install -e .
   ```
   *(ROCm note: install your ROCm `torch` wheel first so `pip` satisfies `wsl-theta`'s `torch>=2.2` requirement without pulling a CUDA wheel; see [AGENTS.md](AGENTS.md).)*

2. **First-run Hugging Face auto-downloads (cached in `~/.cache/huggingface`):**
   - On first invocation, `mvm` checks your local HF cache (and local `checkpoints/mvm-theta3b-v0.3/` if present) and automatically downloads:
     - [`ninachaubal/mvm-theta3b-v0.3`](https://huggingface.co/ninachaubal/mvm-theta3b-v0.3) (~175 MiB, pickle-free `safetensors` shards for the 10-slot `mvm` flow generator),
     - [`weightspacelabs/theta-3B`](https://huggingface.co/weightspacelabs/theta-3B) (~6.5 GB),
     - [`BAAI/bge-small-en-v1.5`](https://huggingface.co/BAAI/bge-small-en-v1.5) (~130 MB), and
     - [`weightspacelabs/theta-embeddings`](https://huggingface.co/datasets/weightspacelabs/theta-embeddings) (~30 MB, for 50k neighbor verification).
   - The precomputed 50k 2D t-SNE coordinates (`assets/theta_3B_atlas_2d.npz`) and base map (`assets/theta_3B_atlas_base.png`) ship directly in `assets/` (`~458 KB`), so `theta_atlas.png` renders immediately out of the box.
   - *(Optional)* Pass `--checkpoint <dir_or_hf_repo>` (or `export MVM_CHECKPOINT=...`) to use a custom checkpoint, or retrain from scratch (~90 min on 1 GPU) via `python scripts/prepare_v2_datasets.py && python scripts/train_v3_mvm.py`.

## CLI Usage

```bash
# 1. Cross-Modal 64-d Image+Text Embedding Model (MiniCLIP, 1,153 Theta tokens):
.venv/bin/mvm --prompt "Cross-modal 64-d MiniCLIP image-text embedding model for marine vessels and botanical flora" --out ./runs/m-embed

# 2. 32x32 RGB Image Diffusion / Flow Generator (1,988 Theta tokens; also renders samples_preview.png):
.venv/bin/mvm --prompt "32x32 RGB image diffusion generator for ivory white t-shirt" --out ./runs/m-diffusion

# 3. Causal ASCII Character-GPT Micro-LM (1,956 Theta tokens; includes sample_generation in config.json):
.venv/bin/mvm --prompt "Tiny Char-GPT language model generating SQL SELECT query statements for island crew roster records" --out ./runs/m-chargpt

# 4. Full 28-Layer Qwen3-1.7B PEFT LoRA Cartridge (1,568 Theta tokens; writes adapter_config.json + adapter_model.safetensors):
.venv/bin/mvm --prompt "Qwen3-1.7B PEFT LoRA adapter cartridge emitting strict JSON card objects in pirate high-seas ahoy style" --out ./runs/m-lora

# 5. Classifiers & Closed-Loop RL Control (Vision ConvNeXt-Pico / Mini-ViT, Audio, Text, Time-Series, Tabular, LunarLander):
.venv/bin/mvm --prompt "5-class 32x32 vision classifier: rocket, tiger, sunflower, whale, skyscraper" --out ./runs/m-vision-5way
.venv/bin/mvm --prompt "Binary ViT vision transformer: distinguish airplanes from cats" --out ./runs/m-vit
.venv/bin/mvm --prompt "Binary 16kHz audio classifier: distinguish spoken digit three from spoken digit eight" --out ./runs/m-audio
.venv/bin/mvm --prompt "4-class text NLP classifier: joy, anger, sadness, fear" --out ./runs/m-text
.venv/bin/mvm --prompt "High-gravity east-pad LunarLander RL thruster control policy" --out ./runs/m-rl

# 6. Multimodal Fusion Cartridges (synthesizes 2..5 modality towers in isolated Theta windows + inverse-entropy fusion):
.venv/bin/mvm --prompt "Multimodal 32x32 vision, 16kHz audio, and text NLP classifier: cat, dog, helicopter" --out ./runs/m-fusion

# Or from a prompt file / re-verify & render theta_atlas.png on any existing model directory:
.venv/bin/mvm --prompt-file ./runs/sample_prompt.txt --out ./runs/m-tabular
.venv/bin/mvm --verify-dir ./runs/m-lora
```

Each output directory contains:
- `model.safetensors` — synthesized floating-point parameters decoded by Theta-3B
- `theta_atlas.png` — static 50,000-model Theta-3B t-SNE atlas visualization (matching Weight Space Labs' `theta.html` palette) with a prominent bullseye marker, top-5 neighbor rings, and manifold/lineage summary footer
- `config.json` — blueprint architecture, input specification, output labels, and generation provenance
- `verification.json` — Theta-3B latent verification report (`on_theta_manifold`, `roundtrip_global_r2`, `roundtrip_matrix_r2`, 128-d `pooled_embedding`, 50k Hugging Face atlas neighborhood, and blueprint-lineage cosine similarity)
- Companion family artifacts: `samples_preview.png` (for `diffusion`), `adapter_config.json` + `adapter_model.safetensors` (for `lora`), and `sample_generation` (for `tiny_lm`)

## v0.3 Results (Strict Held-Out Zero-Shot, $K=0$ Gradient Steps across 52 Unseen Prompts & 10 Slots)

Trained **one unified Dual-Manifold `LapeFlowTransformer`** ([`ninachaubal/mvm-theta3b-v0.3`](https://huggingface.co/ninachaubal/mvm-theta3b-v0.3), `4,800` steps in `363s`) across **570 Theta-3B-encoded specialists** spanning **10 model slots and 11 blueprints** (`139` to `1,988` Theta tokens):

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

**52/52 held-out synthetic models (`100%`)** passed `on_theta_manifold` and matched their exact target blueprint lineage in Theta-3B's latent space. Full per-task breakdowns are in [zero_shot_report_v3.json](benchmarks/zero_shot_report_v3.json), [nonclassifier_probe_v3.json](benchmarks/nonclassifier_probe_v3.json), and [JOURNAL.md](JOURNAL.md).

## Architecture

1. **Frozen Weight-Space Autoencoder (`Theta-3B`):** Unpadded single-window tokenization (`ThetaTokenizer`, 256 weights/row, with packed `width <= 2` flattening allowing all 28 layers of rank-2 `Qwen/Qwen3-1.7B` LoRAs to fit in `1,568 / 2,048` tokens) conditioned on LAPE (`tensor name + shape` embeddings).
2. **Dual-Manifold Latent Generator (`LapeFlowTransformer` v3):**
   - **Orthonormal Blueprint Eigen-Subspace Flow (`SubspaceModeFlowNet`):** Projects fixed-topology body tokens onto each blueprint's SVD eigen-weight basis ($R_b \le 48$), eliminating unordered hidden-neuron spectral collapse and `250k`-dimensional prior noise on generative, embedding, RL, and LoRA blueprints.
   - **Arbitrary-$K$ Per-Row Semantic Head DiT (`DiTFlowBlock`):** Generates variable-arity `classifier.{weight,bias}` rows conditioned on `BAAI/bge-small-en-v1.5` label and prompt tokens, enabling zero-shot synthesis at unseen output arities (`K=5+`) with symmetric polarity.
3. **13 Stateless-LayerNorm Blueprints across 10 Slots:** Zero BatchNorm running-statistic buffers (avoiding Theta §5.2 zero-shot activation collapse), including `MiniCLIPDualEncoder`, 3-scale + `8×8` self-attention $x_1$-parameterized `ImageFlowUNet32`, weight-tied `TinyCharGPT`, and SVD half-space aligned `QwenLoRACartridge` (`0.6B`, `1.7B`, `8B`).
4. **Calibrated Theta Latent Verifier & Static 50k Atlas Map (`theta_atlas.png`):** Re-encodes vended weights through Theta-3B to check 2D matrix round-trip $R^2$ and latent norms, queries the 50,000-model Hugging Face `theta-embeddings` population, and renders a static 2D cosine t-SNE atlas PNG marking the synthesized model's exact neighborhood.

## Verification

`mvm` verifies synthesized models at two levels:

1. **Built-in CLI Verification (`verification.json` + `theta_atlas.png`, data-free, `< 1s`):**
   - **Strict Load & Generative Smoke Run:** Every decoded `model.safetensors` is checked for finite parameters (`NaN`/`Inf`-free) and loaded with `strict=True` into a fresh `nn.Module`. Self-contained generative slots execute live during vending (`diffusion` runs a 24-step ODE sampler to write `samples_preview.png`; `tiny_lm` runs autoregressive decoding to write `sample_generation` in `config.json`).
   - **Theta-3B Manifold Round-Trip (`ŵ → z' → w̃`):** Because Theta's encoder conditions on LAPE (`tensor name + shape`), LAPE alone steers even Kaiming random noise into the matching domain cluster of the 50k atlas. To separate genuine on-manifold neural weights from random or collapsed weights without needing target data, `ThetaVerifier` re-encodes $\hat{w} \to z'$, decodes a second time $z' \to \tilde{w}$, and requires `roundtrip_global_r2 ≥ 0.50`, 2D weight `roundtrip_matrix_r2 ≥ 0.65` (random init scores `~0.37`; off-manifold noise scores `< 0`), `roundtrip_weight_cosine ≥ 0.75`, and `latent_token_norm_mean ≥ 7.5` (near Theta's prior shell $\sqrt{128} \approx 11.31$).
   - **50k Atlas & Blueprint Lineage Lookup:** Pools `z'` into a 128-d model fingerprint, queries cosine nearest neighbors across Weight Space Labs' 50,000-model `theta-embeddings` collection and `mvm`'s 11 blueprint centroids, and plots the model's exact neighborhood in `theta_atlas.png`. *(Note: weight-space verification confirms structural manifold validity and architectural lineage, not task-label semantics.)*

2. **Live Functional Evaluation (`scripts/train_v3_mvm.py`, $K=0$ target gradient steps):**
   - Every benchmark metric in the table above is measured by loading the vended `model.safetensors` via `load_vended_model()` with zero fine-tuning and executing it live on held-out test data or simulators: held-out test splits for classifiers and 20-way `MiniCLIP` retrieval, 256 closed-loop 280-step physics episodes for `LunarLander`, independent `ConvNeXt-Pico` shape and color referees over 64 sampled images per `ImageFlowUNet32`, held-out next-character BPC for `TinyCharGPT`, and live forward-hook attachment onto frozen `Qwen/Qwen3-1.7B` for PEFT LoRA target NLL and greedy generation.
