# theta-weights-generator (`mvm`)

**Model Vending Machine (`mvm`)** — a zero-shot synthetic neural network generator built on top of Weight Space Labs' **Theta-3B** (`weightspacelabs/theta-3B`).

Give `mvm` a natural-language prompt (as a string or from a file), and **one unified `LapeFlowTransformer` checkpoint** (`runs/generator/best.pt`) synthesizes functional single-window ($\le 2,048$ Theta tokens) model weights across **6 modalities, 7 neural architectures, and arbitrary $K$-way output heads** directly in Theta's 128-d continuous latent space, decodes them to `.safetensors` with **zero target-data gradient steps ($K=0$)**, and verifies the generated network in Theta's embedding space.

See [JOURNAL.md](JOURNAL.md) for chronological experiments, diagnostic findings, and run artifacts, and [AGENTS.md](AGENTS.md) for engineering conventions and ROCm setup.

## CLI Usage

```bash
# Vision (120 real concepts across CIFAR-100, CIFAR-10, and Fashion-MNIST; supports ConvNeXt-Pico & Mini-ViT):
.venv/bin/mvm --prompt "Binary 32x32 vision classifier: distinguish rocket from tiger" --out ./runs/m-vision
.venv/bin/mvm --prompt "5-class 32x32 vision classifier: rocket, tiger, sunflower, whale, skyscraper" --out ./runs/m-vision-5way
.venv/bin/mvm --prompt "Binary ViT vision transformer: distinguish airplanes from cats" --out ./runs/m-vit

# Real Audio (Spoken Digits 0-9 + ESC-50 real environmental sounds):
.venv/bin/mvm --prompt "Binary 16kHz audio classifier: distinguish dog from rain" --out ./runs/m-audio

# Real Text / NLP (tokenizer-free raw-string classifier trained on AG News + Emotion):
.venv/bin/mvm --prompt "4-class text NLP classifier: joy, anger, sadness, fear" --out ./runs/m-text

# Time-Series, Tabular (UCI + telemetry), and Closed-Loop RL Control:
.venv/bin/mvm --prompt "Binary time-series telemetry classifier: distinguish thermal upward drift from impulse spike fault" --out ./runs/m-ts
.venv/bin/mvm --prompt "High-gravity east-pad LunarLander RL thruster control policy" --out ./runs/m-rl

# Or from a prompt file / verify an existing model directory:
.venv/bin/mvm --prompt-file ./runs/sample_prompt.txt --out ./runs/m-tabular
.venv/bin/mvm --verify-dir ./runs/m-vision
```

Each output directory contains:
- `model.safetensors` — synthesized floating-point parameters decoded by Theta-3B
- `config.json` — blueprint architecture, input specification, output labels, and generation provenance
- `verification.json` — Theta-3B latent verification report (`on_theta_manifold`, `roundtrip_global_r2`, `roundtrip_matrix_r2`, 128-d pooled embedding, 50k Hugging Face atlas neighborhood, and blueprint-lineage cosine similarity)

## v0.2.1 Results (Strict Held-Out Zero-Shot, $K=0$ Gradient Steps across 34 Unseen Prompts)

Trained **one unified `LapeFlowTransformer`** (`runs/generator/best.pt`) across **472 Theta-3B-encoded specialists** spanning 6 modalities, 7 blueprints (`139` to `1,456` Theta tokens), and real-world datasets:

| Modality | Blueprints (`<= 2,048` Theta tokens) | Real Datasets / Benchmarks | Chance | Nearest-Train Copy | **`mvm` Zero-Shot ($K=0$)** | Theta Oracle Ceiling | Manifold $R^2$ |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| **Time-Series** | `timeseries_conv1d_ln` (258 tok) | 4-ch industrial fault regimes | 50.0% | 55.2% | **100.0%** | 100.0% | 0.986 |
| **Vision** | `vision_convnext_pico` (1,388 tok) + `vision_mini_vit` (1,454 tok) | **CIFAR-100 + CIFAR-10 + Fashion-MNIST** (`K=2..5`) | 47.7% | 77.7% | **82.4%** *(up to **99.5%**)* | 95.2% | 0.980 |
| **Tabular** | `tabular_mlp_ln` (396 tok) | **UCI Wine / Breast Cancer / Digits** + 6-factor | 50.0% | 82.3% | **78.1%** *(UCI Wine **100%**)* | 94.4% | 0.984 |
| **Audio** | `audio_conv1d_ln` (226 tok) | **Free Spoken Digits + ESC-50** (`K=2..5`) | 45.0% | 55.4% | **76.8%** *(ESC-50 **81–94%**)* | 93.0% | 0.977 |
| **Text / NLP** | `text_conv1d_ln` (275 tok, raw strings) | **AG News + Emotion** (`K=2..4`) | 45.0% | 47.8% | **73.8%** *(4-way **58.1%** vs 25%)* | 86.4% | 0.980 |
| **RL Control** | `rl_policy_mlp` (139 tok) | **Closed-loop DAgger LunarLander** / Drone / CartPole | 0.0% | — | **75.0% Lander** *(25.8% 3-env mean)* | — | 0.971 |

**34/34 held-out synthetic models (`100%`)** passed `on_theta_manifold` and matched their exact target modality/blueprint cluster in Theta-3B's embedding space. Full per-task breakdowns are in `runs/evaluation_v2/zero_shot_report_v2.json` and [JOURNAL.md](JOURNAL.md).

## Architecture

1. **Frozen Autoencoder (`Theta-3B`):** Unpadded single-window tokenization (`ThetaTokenizer`, 256 weights/row) mapping between `state_dict` tensors and `[L, 128]` continuous latents conditioned on LAPE (`tensor name + shape` embeddings, backed by an instant cached offline resolver over Theta's 1.59M LAPE store).
2. **Universal Latent Generator (`LapeFlowTransformer` v2):** Architecture- and modality-agnostic Conditional Flow Matching DiT with (a) ordered prompt-token cross-attention (`BAAI/bge-small-en-v1.5`), (b) dedicated per-output-row semantic label embeddings on `classifier.weight` enabling arbitrary-$K$ multi-class composition and exact class-order polarity, and (c) isometric per-blueprint prior centering.
3. **8 Stateless-LayerNorm Blueprints across 6 Modalities:** Zero BatchNorm running-statistic buffers (avoiding Theta §5.2 zero-shot activation collapse), including a tokenizer-free hashed word/trigram 1D ConvNet (`TextConvNetLN`) that executes directly on Python strings.
4. **Calibrated Theta Latent Verifier:** Re-encodes vended weights through Theta-3B to verify 2D matrix round-trip $R^2$, re-encoded latent token norm ($\approx \sqrt{128}$), 50k Hugging Face atlas neighborhood, and blueprint-lineage cosine similarity.
