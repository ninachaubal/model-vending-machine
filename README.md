# theta-weights-generator (`mvm`)

**Model Vending Machine (`mvm`)** — a zero-shot synthetic neural network generator built on top of Weight Space Labs' **Theta-3B** (`weightspacelabs/theta-3B`).

Give `mvm` a natural-language prompt (as a string or from a file), and it synthesizes functional single-window ($\le 2,048$ Theta tokens) model weights directly in Theta's 128-d continuous latent space, decodes them to `.safetensors` with zero target-data gradient steps, and verifies the generated network in Theta's 50,000-model embedding space.

See [JOURNAL.md](JOURNAL.md) for chronological experiments, measurements, and run artifacts, and [AGENTS.md](AGENTS.md) for engineering conventions and ROCm environment setup.

## CLI Usage

```bash
# Vend a zero-shot synthetic model from a prompt string:
.venv/bin/mvm --prompt "Binary 32x32 vision classifier: distinguish airplanes from cats" --out ./runs/demo-vision

# Or from a prompt file:
.venv/bin/mvm --prompt-file ./runs/sample_prompt.txt --out ./runs/demo-tabular

# Verify an existing vended model directory in Theta-3B's latent space:
.venv/bin/mvm --verify-dir ./runs/demo-vision
```

Each output directory contains:
- `model.safetensors` — synthesized floating-point parameters decoded by Theta-3B
- `config.json` — blueprint architecture, input specification, class/action labels, and generation provenance
- `verification.json` — Theta-3B latent verification report (`on_theta_manifold`, `roundtrip_global_r2`, `roundtrip_matrix_r2`, 128-d pooled embedding, 50k Hugging Face atlas neighborhood, and modality-lineage cosine similarity)

## Current v0.1 Results (Strict Held-Out Zero-Shot, $K=0$ Gradient Steps)

One unified `LapeFlowTransformer` checkpoint (`runs/generator/best.pt`, trained across 167 Theta-3B-encoded networks spanning 4 modalities and token lengths `139–1,396`) synthesizes functional weights zero-shot on unseen compositional task prompts:

| Modality Slot | Blueprint (`<= 2,048` Theta tokens) | Chance / Prior | Nearest-Train Copy | `mvm` Zero-Shot ($K=0$) | Theta Oracle Ceiling | Manifold $R^2$ |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **Tabular** | `tabular_mlp_ln` (37K params, 396 tok) | 50.0% | 50.0% | **90.3%** | 91.6% | 0.984 |
| **Audio** | `audio_conv1d_ln` (43K params, 226 tok) | 43.8% | 75.8% | **87.5%** | 99.7% | 0.984 |
| **Vision** | `vision_convnext_pico` (117K params, 1,388 tok) | 50.0% | 88.6% | **80.9%** *(4/6 pairs: **93.8–94.8%**)* | 96.7% | 0.979 |
| **RL Control** | `rl_policy_mlp` (5.3K params, 139 tok) | 0.0% land | — | **3.5% land** *(thin 9-policy zoo)* | — | 0.967 |

Full breakdown, class-order reversal controls (e.g., `airplanes vs cats` **94.75%** and `cats vs airplanes` **94.80%**; `thermal vs pressure` **89.71%** and `pressure vs thermal` **90.88%**), and verifier calibration against Kaiming random init and prior-noise decodes are recorded in [JOURNAL.md](JOURNAL.md) and `runs/evaluation/zero_shot_report.json`.

## Architecture

1. **Frozen Autoencoder (`Theta-3B`):** Tokenizes `state_dict` tensors row-by-row into 256-weight tokens padded to a single 2,048-token window, mapping between weights and `[2048, 128]` continuous latents conditioned on LAPE (`tensor name + shape` embeddings).
2. **Universal Latent Generator (`LapeFlowTransformer`):** Architecture- and modality-agnostic Conditional Flow Matching transformer over variable-length LAPE-conditioned sequences. Takes `[row, col]`, LAPE vectors, and a prompt text embedding (`BAAI/bge-small-en-v1.5`), and integrates an ODE from Gaussian noise to Theta's posterior latent manifold.
3. **Multi-Slot Blueprint Registry:** Maps user prompts to runnable single-window PyTorch architectures across modalities (vision, audio, tabular/RL) with zero BatchNorm running-statistic buffers so vended weights run zero-shot immediately.
4. **Theta Latent Verifier:** Re-encodes synthesized weights through Theta-3B to check manifold consistency (round-trip $R^2$) and domain/lineage placement against `weightspacelabs/theta-embeddings`.
