# Model Vending Machine (`mvm`)

**Model Vending Machine (`mvm`)** — a zero-shot synthetic neural network generator built on top of Weight Space Labs' **Theta-3B** (`weightspacelabs/theta-3B`).

![Model Vending Machine (mvm) Architecture](assets/mvm_architecture.png)

Give `mvm` a natural-language prompt (as a string or from a file), and **one unified Dual-Manifold `LapeFlowTransformer` checkpoint** ([`ninachaubal/mvm-theta3b`](https://huggingface.co/ninachaubal/mvm-theta3b), currently `v0.4.0`; `v0.3` archived under tag `@v0.3`) synthesizes functional model weights across **11 model slots, 27 registered blueprints (`19` stocked in the unified `832`-model checkpoint + `multimodal_fusion` + additional LoRA shells), and two parameter tiers** — **`micro` (`< 1M` params, `≤ 2,048` native Theta tokens)** and **`mini` (`1.09M – 11.01M` params, `4,272 – 43,026` Theta tokens)** — spanning an **`11.01M`-parameter conversational causal text LLM (`chat_lm_11m`)**, **`26.4B – 35B` open-weights LLM PEFT LoRA cartridges** (`Qwen4-35B-A3B`, `Gemma-4-31B-it`, `Inkling-2-Mini`, and `Qwen3-1.7B`), classifiers (`K=2..N`), 2..5-tower multimodal fusion cartridges, closed-loop RL policies, cross-modal MiniCLIP embedding models, `32×32` & `64×64` RGB diffusion/flow image generators, and 2-layer & 4-layer Character-GPT micro-LMs directly in Theta's 128-d continuous latent space with **zero target-data gradient steps ($K=0$)**. Every output folder automatically includes a static **50,000-model Theta latent-space map (`theta_atlas.png`)** marking where the synthesized model landed.

> **Scale Ladder:** `--size` and blueprint names are calibrated onto an open-weights roadmap toward `1B–30B` small LLMs:  
> **`micro` (`< 1M`, native `≤ 2K` tok)** $\to$ **`mini` (`1M – 25M`, single stretched `8K–24K` tok)** $\to$ *roadmap:* `small` (`25M – 300M`, block-aligned multi-window) $\to$ `base` (`300M – 3B`, `Inkling-Mini` / `Gemma-2B` class) $\to$ `large` (`3B – 30B`, `Gemma` class).

See [JOURNAL.md](JOURNAL.md) for chronological experiments, diagnostic findings, and scaling studies, and [AGENTS.md](AGENTS.md) for engineering conventions and ROCm setup.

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
   - On first invocation, `mvm` checks local `checkpoints/` and your HF cache (auto-refreshing if your installed `mvm` version is newer than a cached snapshot), automatically downloading:
     - [`ninachaubal/mvm-theta3b`](https://huggingface.co/ninachaubal/mvm-theta3b) (pickle-free `safetensors` shards for the unified `mvm` flow generator; pin any historical tag via `--checkpoint ninachaubal/mvm-theta3b@v0.3`),
     - [`weightspacelabs/theta-3B`](https://huggingface.co/weightspacelabs/theta-3B) (~6.5 GB),
     - [`BAAI/bge-small-en-v1.5`](https://huggingface.co/BAAI/bge-small-en-v1.5) (~130 MB), and
     - [`weightspacelabs/theta-embeddings`](https://huggingface.co/datasets/weightspacelabs/theta-embeddings) (~30 MB, for 50k neighbor verification).
   - The precomputed 50k 2D t-SNE coordinates (`assets/theta_3B_atlas_2d.npz`) and base map (`assets/theta_3B_atlas_base.png`) ship directly in `assets/` (`~458 KB`), so `theta_atlas.png` renders immediately out of the box.

## CLI Usage

```bash
# 0. Inspect the full Dual-Tier (micro <1M + mini 1.09M–11.01M) blueprint menu:
.venv/bin/mvm --list-menu

# 1. 11.01M Conversational Causal Text LLM (43,026 Theta tokens, RoPE + RMSNorm + SwiGLU, 2,048-token BPE):
.venv/bin/mvm --prompt "11M conversational text LLM discussing neural networks, synthetic weights, Theta latent manifolds, and zero-shot model vending machines in a concise first-principles scientific analyst voice" --out ./runs/m-chat11m

# 2. 26.4B–35B Open-Weights LLM PEFT LoRA Cartridges (Qwen4-35B-A3B, Gemma-4-31B-it, 48-pass Inkling-2-Mini):
.venv/bin/mvm --prompt "Qwen4-35B-A3B PEFT LoRA adapter cartridge emitting XML packet tags in warm island aloha style" --out ./runs/m-qwen4-35b-lora
.venv/bin/mvm --prompt "Gemma-4-31B PEFT LoRA adapter cartridge emitting strict JSON card objects in pirate high-seas ahoy style" --out ./runs/m-gemma4-31b-lora
.venv/bin/mvm --prompt "Inkling-2-Mini PEFT LoRA adapter cartridge emitting key-value badge lines in concise academic scholar style" --out ./runs/m-inkling2-lora

# 2. Multi-Million Mini-Tier Cartridges (--size mini, 8.5K–16.3K stretched Theta tokens):
.venv/bin/mvm --size mini --prompt "Full-module Qwen3-1.7B PEFT LoRA adapter cartridge emitting XML packet tags in warm island aloha style" --out ./runs/m-lora-mini
.venv/bin/mvm --size mini --prompt "Binary 6-layer ViT 64x64 vision classifier: distinguish sneaker from dress" --out ./runs/m-vit6l
.venv/bin/mvm --size mini --prompt "64x64 RGB image diffusion generator for royal purple bag" --out ./runs/m-diffusion64
.venv/bin/mvm --size mini --prompt "4-layer Char-GPT language model generating SQL SELECT query statements for island crew roster records" --out ./runs/m-chargpt4l
.venv/bin/mvm --size mini --prompt "Multimodal 6-layer ViT 64x64 vision, 16kHz audio, and text NLP classifier: cat, dog, helicopter" --out ./runs/m-fusion-mini

# 3. Micro-Tier Generative, Embedding, LoRA & Multimodal Fusion Cartridges (<= 2,048 native Theta tokens):
.venv/bin/mvm --prompt "Cross-modal 64-d MiniCLIP image-text embedding model for marine vessels and botanical flora" --out ./runs/m-embed
.venv/bin/mvm --prompt "32x32 RGB image diffusion generator for ivory white t-shirt" --out ./runs/m-diffusion32
.venv/bin/mvm --prompt "Tiny Char-GPT language model generating SQL SELECT query statements for island crew roster records" --out ./runs/m-chargpt2l
.venv/bin/mvm --prompt "Qwen3-1.7B PEFT LoRA adapter cartridge emitting strict JSON card objects in pirate high-seas ahoy style" --out ./runs/m-lora
.venv/bin/mvm --prompt "Multimodal 32x32 vision, 16kHz audio, and text NLP classifier: cat, dog, helicopter" --out ./runs/m-fusion

# 4. Classifiers & Closed-Loop RL Control (Vision ConvNeXt-Pico / Mini-ViT, Audio, Text, Time-Series, Tabular, LunarLander):
.venv/bin/mvm --prompt "5-class 32x32 vision classifier: rocket, tiger, sunflower, whale, skyscraper" --out ./runs/m-vision-5way
.venv/bin/mvm --prompt "Binary 16kHz audio classifier: distinguish spoken digit three from spoken digit eight" --out ./runs/m-audio
.venv/bin/mvm --prompt "4-class text NLP classifier: joy, anger, sadness, fear" --out ./runs/m-text
.venv/bin/mvm --prompt "High-gravity east-pad LunarLander RL thruster control policy" --out ./runs/m-rl

# Or from a prompt file / re-verify & render theta_atlas.png on any existing model directory:
.venv/bin/mvm --prompt-file ./runs/sample_prompt.txt --out ./runs/m-tabular
.venv/bin/mvm --verify-dir ./runs/m-lora-mini
```

Each output directory contains:
- `model.safetensors` — synthesized floating-point parameters decoded by Theta-3B
- `theta_atlas.png` — static 50,000-model Theta-3B t-SNE atlas visualization (matching Weight Space Labs' `theta.html` palette) with a prominent bullseye marker, top-5 neighbor rings, multi-tower sub-anchors (for `fusion`), and manifold/lineage summary footer
- `config.json` — blueprint architecture, input specification, output labels, and generation provenance
- `verification.json` — Theta-3B latent verification report (`on_theta_manifold`, `roundtrip_global_r2`, `roundtrip_matrix_r2`, 128-d `pooled_embedding`, 50k Hugging Face atlas neighborhood, and blueprint-lineage cosine similarity)
- Companion family artifacts: `samples_preview.png` (`32×32` or `64×64` for `diffusion`), `adapter_config.json` + `adapter_model.safetensors` (for `lora`), and `sample_generation` (for `tiny_lm`)

## v0.4 `26.4B – 35B` Open-Weights LLM Zero-Shot PEFT LoRA Cartridges ($K=0$ Gradient Steps)

Because a PEFT LoRA cartridge stores only low-rank residual factors $(A, B)$, a single stretched `Theta-3B` context window (`4,272 – 11,280` tokens) holds complete all-layer adapters for **`26.4B – 35B` open-weights LLMs**. Trained **one unified 18-blueprint / 812-model `LapeFlowTransformer`** (`570` `micro` + `182` `mini` + `60` SVD-aligned `26.4B–35B` LoRA specialists, `9,000` batch-64 steps in `654s`, final flow loss `0.167`) and evaluated **12 held-out compositional `(format, persona)` cartridges** strictly zero-shot ($K=0$) via live forward hooks on the three frozen `26.4B – 35B` base models:

| Frozen Base LLM (`26.4B – 35B`) | Architecture & Adapted Modules | Blueprint (`mini`) | LoRA Params / Theta Tok | Unadapted Base NLL (`fmt`) | **`mvm` Zero-Shot ($K=0$) NLL** | **Strict Format Hit ($K=0$)** | Stretched Manifold $R^2$ |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| **`google/gemma-4-31B-it`** (`31B` dense) | 60L sliding (`q/v`) + `attention_k_eq_v` global (`q/k`) | `lora_gemma4_31b` | `2.89M` / `11,280` | `13.16` (`0.0%`) | **`1.06 NLL` (`12.40×` better, down to `0.73`)** | **`91.7%`** *(`100%` JSON & KV, `83.3%` XML & YAML)* | **0.937** |
| **`thinkingmachines/Inkling-2-Mini`** (`26.4B` / `5.4B` act) | 24L × 2-loop (`48` passes) MoE + gated attn (`wq,wk,wv,wo,gate`) | `lora_inkling2_mini` | `1.09M` / `4,272` | `4.53` (`0.0%`) | **`0.55 NLL` (`8.18×` better, down to `0.25`)** | **`33.3%`** *(`66.7%` XML & YAML)* | **0.934** |
| **`Qwen/Qwen4-35B-A3B`** (`35B` / `3B` act) | 40L hybrid Gated-DeltaNet (`30L`) + QSA (`10L`) + `shared_expert` + PLE | `lora_qwen4_35b_a3b` | `2.40M` / `9,360` | `4.23` (`0.0%`) | **`0.79 NLL` (`5.36×` better, down to `0.51`)** | **`50.0%`** *(`100%` strict XML & JSON)* | **0.924** |

**12/12 held-out `26.4B – 35B` LoRA cartridges** passed `ThetaVerifier` manifold checks (`R² = 0.905 – 0.949`). Full per-pair metrics and greedy generations are in [zero_shot_report_v4_26b_35b_loras.json](benchmarks/zero_shot_report_v4_26b_35b_loras.json).

## v0.4 Multi-Million `mini` Tier Results (`8.5K – 43.0K` Theta Tokens, up to `11.01M` Params, $K=0$ Gradient Steps)

Evaluated strictly zero-shot ($K=0$) across `202` gauge-locked multi-million `mini` specialists (`20` `11.01M` conversational LLMs + `182` `2.18M–3.99M` models) stocked alongside `570` `micro` and `60` `26.4B–35B` LoRA models (`832` total encoded models across `19` stocked blueprints) in `mvm-theta3b-v0.4` on frozen `Theta-3B`:

| Family | `mini` Blueprint (`2.18M – 11.01M`) | Theta Tokens | Held-Out Zero-Shot Metric ($K=0$) | Baseline / Copy | **`mini` (`2.18M – 11.01M`)** | Manifold $R^2$ |
| --- | --- | ---: | --- | ---: | ---: | ---: |
| **11M Conversational LLM** | `chat_lm_11m` (`11.01M`, 4L `d=512` Llama + 2K BPE) | `43,026` | 4 unseen `(domain, voice)` multi-turn BPC / NLL $\downarrow$ | `1.82 BPC` (`3.89 NLL` copy; `7.62` unif) | **`1.79 BPC` (`3.83 NLL` < copy on 3/4 pairs)** | **0.991** |
| **Full-Module PEFT LoRA** | `lora_qwen3_1p7b_full` (`2.18M`, 28L × 7 Attn+MLP) | `8,512` | Frozen `Qwen3-1.7B` target NLL $\downarrow$ / strict fmt hit $\uparrow$ | `3.51 NLL` (`0%` fmt) | **`1.27 NLL` (`2.76×` better · `50.0%` fmt, `100%` XML & KV, `0.41` JSON NLL)** | **0.949** |
| **Vision Transformer** | `vision_vit_6l` (`3.98M`, 6-layer `d=256`, `K=2..5`) | `15,760` | 7 held-out pairs + unseen `K=5` (`32×32` / `64×64`) | `96.6%` (`117K` CNX) | **`89.1%` / `88.4%`** *(pairs **`89.2–96.5%`**, unseen `K=5` **`69.4%`** vs `20%`)* | **0.989** |
| **64×64 RGB Diffusion** | `diffusion_unet_64` (`3.99M`, 4-scale + 8h ViT) | `16,241` | 6 unseen `(color, garment)` pairs (`64×64` vs `32×32`) | `53.8%` col / `14.9%` shp / `2.1%` jnt | **`43.8%` col / `14.9%` shp / `2.8%` joint** *(up to **`100%` col**, **`56.2%` shp**, **`16.7%` joint**)* | **0.950** |
| **4-Layer Micro-LM** | `chargpt_4l` (`3.22M`, 4-layer `d=256` causal GPT) | `12,566` | 4 unseen `(syntax, schema)` held-out BPC $\downarrow$ | `3.26 BPC` | **`3.76 BPC`** *(vs `6.59` uniform; SQL **`3.49`**, KV **`4.23` < micro**)* | **0.980** |
| **Trimodal Fusion** | `multimodal_fusion` (`4.08M`: `ViT-6L` + Audio + Text) | `16,317` | 3 isolated clean windows + inverse-entropy log-prob fusion | `79.8%` (`+4.8%` over single tower) | **`100%` on-manifold across 3 clean windows** | **0.989** |

**100% of vended `mini`-tier models** passed `ThetaVerifier` round-trip manifold checks (`R² = 0.940 – 0.991`) on frozen `Theta-3B` with zero Theta weight updates. See [synthetic_11m_conversation.md](benchmarks/synthetic_11m_conversation.md) for a verbatim 9-turn live dialogue transcript with a zero-shot vended `11.01M` LLM, plus [zero_shot_report_v4_chat_lm_11m.json](benchmarks/zero_shot_report_v4_chat_lm_11m.json), [zero_shot_report_v4_mini.json](benchmarks/zero_shot_report_v4_mini.json), and [context_scaling_v3.json](benchmarks/context_scaling_v3.json).

## v0.3 Full 10-Slot Benchmark (`micro` Tier, `≤ 2,048` Tokens, 52 Held-Out Prompts)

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

Full 52-task breakdown is in [zero_shot_report_v3.json](benchmarks/zero_shot_report_v3.json) and [nonclassifier_probe_v3.json](benchmarks/nonclassifier_probe_v3.json).

## Architecture

1. **Native & Stretched-Window Weight-Space Autoencoder (`Theta-3B`):**
   - `Theta-3B` is a bidirectional Set Transformer with **zero 1D sequence-index position tables** — every 256-weight token is positioned solely by its intrinsic matrix `(row, col)` sinusoids + `LAPE(tensor_name, shape)` + `QK-RMSNorm(128)`.
   - Applying zero-training **Log-$N$ QK softmax compensation** ($\sqrt{\ln T / \ln 2048}$ in `ThetaBridge`) stretches frozen `Theta-3B` from its native `2,048` window up to `32,768+` tokens (`54,565` tokens / `11.58M` params probed at `94.7%` functional retention).
   - Packed `width <= 2` flattening fits rank-2 LoRA adapters across all layers of `Qwen3-1.7B` (`2.18M` full `Attn+SwiGLU MLP` params in `8,512` tokens), `Inkling-2-Mini` (`26.4B` / `48` passes, `1.09M` params in `4,272` tokens), `Qwen4-35B-A3B` (`35B` hybrid DeltaNet+QSA+MoE, `2.40M` params in `9,360` tokens), and `Gemma-4-31B-it` (`31B` 60-layer dense, `2.89M` params in `11,280` tokens; `5.63M` full-attn shell in `21,980` tokens) with 0% row-padding waste.
2. **Dual-Manifold Latent Generator (`LapeFlowTransformer` v0.4):**
   - **Orthonormal Blueprint Eigen-Subspace Flow (`SubspaceModeFlowNet`):** Projects fixed-topology body tokens onto each blueprint's gauge-locked SVD eigen-weight basis ($R_b \le 48$, compressed lossless-equivalent in symmetric per-row `int8` + `fp32` row scale at `> 0.9999` cosine), keeping 32-step flow ODE synthesis $O(1)$ (`< 50 ms`) regardless of whether the target net has `139` tokens or `43,026` tokens (`11.01M` params).
   - **Arbitrary-$K$ Per-Row Semantic Head DiT (`DiTFlowBlock`):** Generates variable-arity `classifier.{weight,bias}` rows conditioned on `BAAI/bge-small-en-v1.5` label and prompt tokens, enabling zero-shot synthesis at unseen output arities (`K=5+`) with symmetric polarity.
3. **27 Stateless-LayerNorm / RMSNorm Blueprints across 11 Slots (`19` Stocked + `multimodal_fusion` + Extended LoRA Shells):** Zero BatchNorm running-statistic buffers (avoiding Theta §5.2 zero-shot activation collapse), canonical Llama RoPE + RMSNorm + SwiGLU hierarchy on `chat_lm_11m` (`37/39` exact LAPE store hits), heterogeneous LoRA hook resolution (`k_eq_v_fallback` for `Gemma-4-31B`, `skip_missing_layer_projs` + dotted `mlp.shared_expert` paths for `Qwen4-35B-A3B`), plus `MultiModalFusionCartridge` decoding 2..5 modality towers in isolated clean Theta windows.
4. **Calibrated Theta Latent Verifier & Static 50k Atlas Map (`theta_atlas.png`):** Re-encodes vended weights through Theta-3B to check 2D matrix round-trip $R^2$ and latent norms, queries the 50,000-model Hugging Face `theta-embeddings` population, and renders a static 2D cosine t-SNE atlas PNG marking the synthesized model's exact neighborhood.

## Verification

`mvm` verifies synthesized models at two levels:

1. **Built-in CLI Verification (`verification.json` + `theta_atlas.png`, data-free):**
   - **Strict Load & Generative Smoke Run:** Every decoded `model.safetensors` is checked for finite parameters (`NaN`/`Inf`-free) and loaded with `strict=True` into a fresh `nn.Module`. Self-contained generative slots execute live during vending (`diffusion` runs a 24-step ODE sampler at `32×32` or `64×64` to write `samples_preview.png`; `tiny_lm` runs autoregressive decoding to write `sample_generation` in `config.json`).
   - **Theta-3B Manifold Round-Trip (`ŵ → z' → w̃`):** `ThetaVerifier` re-encodes $\hat{w} \to z'$ (using stretched Log-$N$ QK scaling for `mini` blueprints), decodes a second time $z' \to \tilde{w}$, and requires `roundtrip_global_r2 ≥ 0.50`, 2D weight `roundtrip_matrix_r2 ≥ 0.65` (random init scores `~0.37`; off-manifold noise scores `< 0`), `roundtrip_weight_cosine ≥ 0.75`, and `latent_token_norm_mean ≥ 7.5` (near Theta's prior shell $\sqrt{128} \approx 11.31$).
   - **50k Atlas & Blueprint Lineage Lookup:** Pools `z'` into a 128-d model fingerprint, queries cosine nearest neighbors across Weight Space Labs' 50,000-model `theta-embeddings` collection and `mvm`'s 19 stocked blueprint centroids, and plots the model's exact neighborhood in `theta_atlas.png`.

2. **Live Functional Evaluation (`scripts/train_v3_mvm.py`, `scripts/train_v4_mini_mvm.py`, `scripts/train_v4_26b_35b_loras.py`, & `scripts/train_v4_11m_chat_lm.py`, $K=0$ target gradient steps):**
   - Every benchmark metric above is measured by loading the vended `model.safetensors` via `load_vended_model()` with zero fine-tuning and executing it live on held-out test data or simulators: held-out test splits (`32×32` & `64×64`) for classifiers and 20-way `MiniCLIP` retrieval, 256 closed-loop physics episodes for `LunarLander`, independent `ConvNeXt-Pico` shape and color referees over sampled images for `ImageFlowUNet32` & `ImageFlowUNet64`, held-out next-character BPC for `TinyCharGPT` & `CharGPT4L`, and live forward-hook attachment onto frozen `Qwen/Qwen3-1.7B`, `thinkingmachines/Inkling-2-Mini` (`26.4B`), `google/gemma-4-31B-it` (`31B`), and `Qwen/Qwen4-35B-A3B` (`35B`) for PEFT LoRA target NLL and greedy generation.
