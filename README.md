# Model Vending Machine (`mvm`)

**Model Vending Machine (`mvm`)** generates functional neural network weights zero-shot from a natural-language prompt — with **zero training data and zero gradient steps ($K=0$)** — on top of Weight Space Labs' [**Theta-3B**](https://huggingface.co/weightspacelabs/theta-3B) weight-space autoencoder.

![Model Vending Machine (mvm) Architecture](assets/mvm_architecture.png)

Give `mvm` a prompt (and an optional `--params` or `--layers` target), and one unified latent flow generator ([`ninachaubal/mvm-theta3b`](https://huggingface.co/ninachaubal/mvm-theta3b)) synthesizes ready-to-run weights directly in `Theta-3B`'s 128-d latent space:
- **Standard `transformers` `AutoModel` repositories (`trust_remote_code=False`):** `Llama` conversational causal LLMs (`11M – 50M+` params), `ViT` and `ConvNeXtV2` vision classifiers, `BERT` text classifiers, and `Whisper` audio classifiers — dispensed in standard Hugging Face `transformers` format so they load anywhere without `mvm` installed.
- **Custom parameter & layer sizing (`--params`, `--layers`, `--morph-from`):** Slides transformer repeater blocks across arbitrary depths in latent space or morphs into intermediate parameter budgets and cross-operator (`ViT → ConvNeXtV2`) geometries via zero-data **Network of Theseus** CKA replacement.
- **PEFT LoRA adapters for `1.7B – 35B` open-weights LLMs:** All-layer rank-2 adapters for `Qwen4-35B-A3B`, `Gemma-4-31B-it`, `Inkling-2-Mini` (`26.4B`), and `Qwen3-1.7B`.
- **Multimodal & specialty models:** `2..5`-modality fusion classifiers, `32×32` & `64×64` RGB image diffusion generators, `MiniCLIP` cross-modal embeddings, closed-loop `LunarLander` RL policies, and tabular/time-series models.

Every output folder also includes a static **50,000-model Theta latent-space map (`theta_atlas.png`)** showing where the synthesized network landed relative to 50,000 public Hugging Face models.

## Installation

**Requirements:** Python `>= 3.11` and a CUDA or ROCm GPU with **`>= 8 GB` VRAM** (`Theta-3B` runs in `bfloat16` at `~6.5 GB`; CPU fallback works via `--device cpu` with `~14 GB` RAM).

```bash
git clone https://github.com/ninachaubal/model-vending-machine.git
cd model-vending-machine
python3 -m venv .venv
source .venv/bin/activate

# Install PyTorch >= 2.2 for your platform (CUDA, ROCm, or CPU) first, then install mvm:
pip install -e .
```
*(ROCm users: install your ROCm `torch` wheel before `pip install -e .` so `pip` does not pull a CUDA wheel; see [AGENTS.md](AGENTS.md).)*

On first run, `mvm` automatically downloads and caches [`ninachaubal/mvm-theta3b`](https://huggingface.co/ninachaubal/mvm-theta3b), [`weightspacelabs/theta-3B`](https://huggingface.co/weightspacelabs/theta-3B), [`BAAI/bge-small-en-v1.5`](https://huggingface.co/BAAI/bge-small-en-v1.5), and [`weightspacelabs/theta-embeddings`](https://huggingface.co/datasets/weightspacelabs/theta-embeddings) into `~/.cache/huggingface`.

## Quick Start

```bash
# 1. Synthesize a 50M-parameter 8-layer Llama conversational LLM (dispensed as a standard AutoModel repo):
mvm --prompt "50M 8-layer Llama conversational text LLM discussing ocean ecology in a warm Pacific island aloha hospitality voice" \
  --out ./runs/m-llama-50m

# 2. Synthesize a custom-sized ViT vision or BERT text AutoModel classifier:
mvm --params 38M --prompt "Binary vision classifier: distinguish sneaker from dress" --out ./runs/m-vit-38m
mvm --prompt "4-class BERT text NLP classifier: world news, sports, joy, anger" --out ./runs/m-bert

# 3. Synthesize a zero-shot PEFT LoRA adapter for a 31B or 35B open-weights LLM:
mvm --prompt "Gemma-4-31B PEFT LoRA adapter cartridge emitting strict JSON card objects in pirate high-seas ahoy style" \
  --out ./runs/m-gemma4-31b-lora

# 4. Synthesize a trimodal (Vision + Audio + Text) classifier or 64x64 image generator:
mvm --prompt "Multimodal 32x32 vision, 16kHz audio, and text NLP classifier: cat, dog, helicopter" --out ./runs/m-fusion
mvm --params 4M --prompt "64x64 RGB image diffusion generator for royal purple bag" --out ./runs/m-diffusion64
```

Load any vended `AutoModel` directory directly in standard `transformers` (`trust_remote_code=False`):

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

tok = AutoTokenizer.from_pretrained("./runs/m-llama-50m", trust_remote_code=False)
llm = AutoModelForCausalLM.from_pretrained("./runs/m-llama-50m", trust_remote_code=False)
```

See **[RECIPES.md](RECIPES.md)** for the full recipe book (custom `--params` / `--layers` sizing, cross-operator `ViT → ConvNeXtV2` morphing, prompt files, audio/RL/embeddings, and Python loaders), or run `mvm --list-menu` to list all supported families.

### Output Directory Layout

- `model.safetensors` — synthesized floating-point weights decoded by `Theta-3B`
- `config.json` — standard Hugging Face `PretrainedConfig` (accompanied by `tokenizer.json` or `preprocessor_config.json` and `mvm_metadata.json`) or specialty model spec
- `theta_atlas.png` — static 50,000-model `Theta-3B` t-SNE map with a beacon marking the synthesized model and its nearest public neighbors
- `verification.json` — `Theta-3B` round-trip manifold report (`on_theta_manifold`, `roundtrip_global_r2`, `roundtrip_matrix_r2`, 128-d fingerprint, and 50k neighbor lineage)
- Family extras when applicable: `adapter_config.json` + `adapter_model.safetensors` (PEFT LoRA) and `samples_preview.png` (image diffusion)

## Zero-Shot Capabilities & Evaluation ($K=0$)

Every metric below is measured on held-out tasks and combinations excluded from `mvm`'s training zoo, running the vended weights directly with **zero target-task fine-tuning ($K=0$)**:

| Capability | Output Format | Size / Theta Tokens | Held-Out Zero-Shot Performance ($K=0$) | Manifold $R^2$ |
| --- | --- | ---: | --- | ---: |
| **Conversational `Llama` LLMs** | `AutoModelForCausalLM` | `11.0M – 50.35M` (`43K – 196.7K` tok) | **`3.22 NLL` / `1.40 BPC`** at `38.55M`; **`3.51 NLL` / `1.55 BPC`** slid to `8L` `50.35M` (`7.62` uniform) | **0.986 – 0.991** |
| **Vision `ViT` & `ConvNeXtV2`** | `AutoModelForImageClassification` | `610K – 37.89M` (`4.0K – 148.4K` tok) | **`75.8%` mean** across `K=2..8` (`1.8M` ViT, pairs up to **`99.2%`**); **`97.2%`** slid to `12L` `37.9M` | **0.941 – 0.988** |
| **Text `BERT` & Audio `Whisper`** | `AutoModelForSequence/AudioClassification` | `1.25M – 6.74M` (`5.7K – 41.6K` tok) | `BERT` **`68.8%` mean** (`K=4` **`85.1%`** vs `25%`); `Whisper` **`66.1%` mean** (digits **`98.3%`**) | **0.894 – 0.985** |
| **Custom-Sized `Theseus` Morphs** | `AutoModel*` (`0.34× – 2.21×` + `ViT→CNX`) | `610K – 15.73M` (`4.0K – 77.3K` tok) | **`0.804` mean stage CKA** (`15.7M` 6L Llama **`4.17 NLL`**, `610K` 3L ViT `K=5` **`57.6%`** vs `20%`) | **0.883 – 0.941** |
| **`26.4B – 35B` LLM PEFT LoRAs** | PEFT `adapter_model.safetensors` | `1.09M – 2.89M` (`4.3K – 11.3K` tok) | `Gemma-4-31B` **`12.4×` lower NLL (`91.7%` strict fmt)**; `Inkling-2-Mini` **`8.2×`**; `Qwen4-35B` **`5.4×` (`50%` fmt)** | **0.924 – 0.937** |
| **Specialty & Multimodal Models** | `load_vended_model()` / `safetensors` | `35K – 4.08M` (`139 – 16.3K` tok) | Time-series **`98.6%`**, Tabular **`94.1%`**, `32×32` Vision **`94.1%`**, `LunarLander` RL **`74.5%`**, `MiniCLIP` 20-way R@1 **`42.4%`** (vs `5%`), `32×32`/`64×64` Diffusion | **0.950 – 0.989** |

Full per-version benchmark tables and release notes are in **[CHANGELOG.md](CHANGELOG.md)**, raw JSON reports are in [`benchmarks/`](benchmarks/), and chronological research notes are in **[JOURNAL.md](JOURNAL.md)**.

## Architecture

1. **Multi-Window Weight-Space Autoencoding (`Theta-3B`):**
   `Theta-3B` is a bidirectional Set Transformer with no 1D sequence-index position tables — every 256-weight token is addressed by its matrix `(row, col)` sinusoids + `LAPE(tensor_name, shape)` + `QK-RMSNorm(128)`. `ThetaBridge` combines zero-training Log-$N$ QK attention scaling ($\sqrt{\ln T / \ln 2048}$ up to `32,768` single-window tokens) with batched `2,048`-token multi-window streaming (`W = 1..256`, up to `524,288` tokens / `~133M` params) at constant GPU memory, plus `width ≤ 2` flat packing for rank-2 `1.7B – 35B` PEFT LoRAs.
2. **Unified Block-Stream & Semantic Head Latent Flow (`LapeFlowTransformer`):**
   - **Block-Stream & Eigen-Subspace Flow:** Shares orthonormal SVD block bases ($R \le 48$, stored in symmetric per-row `int8` + `fp32` scale) across architectural layers, parameterizing repeater blocks by continuous normalized depth $\tau_l = l / (L - 1)$ with $\sqrt{L_{\text{anchor}} / L_{\text{target}}}$ residual write calibration so models synthesize in `< 0.1s` and slide directly across layer counts in latent space.
   - **Arbitrary-$K$ Per-Row Semantic Head DiT:** Synthesizes variable-arity `classifier.{weight,bias}` rows conditioned on `BAAI/bge-small-en-v1.5` class-label and prompt tokens, enabling zero-shot classification heads on unseen class lists.
3. **Zero-Data `Network of Theseus` CKA Morphing (`src/mvm/autoconfig_planner.py`, `src/mvm/theseus.py`):**
   When `--params`, `--layers`, `--hidden-size`, or `--morph-from` targets an unstocked geometry, `mvm` solves a stock `transformers` `PretrainedConfig` (free of BatchNorm running-stat buffers) and replaces architectural stages sequentially from the synthesized guide using SVD semi-orthogonal warm-start + Linear CKA + output KL alignment on internal procedural synthetic probes ($K=0$ real task examples).

## Verification

Every dispense (or `mvm --verify-dir <path>`) runs an automatic data-free audit written to `verification.json` and `theta_atlas.png`:
- **Strict Load & Smoke Execution:** Confirms all decoded tensors are finite (`NaN`/`Inf`-free) and load with `strict=True` into `transformers.AutoModel*.from_pretrained(..., trust_remote_code=False)` or their target `nn.Module` (sampling a live preview image on diffusion models or a sample completion on causal LMs).
- **Theta-3B Manifold Round-Trip (`ŵ → z' → w̃`):** Re-encodes $\hat{w} \to z'$ and decodes a second time $z' \to \tilde{w}$, checking `roundtrip_global_r2 ≥ 0.50`, 2D weight `roundtrip_matrix_r2 ≥ 0.65` (random init scores `~0.37`; off-manifold noise scores `< 0`), `roundtrip_weight_cosine ≥ 0.75`, and `latent_token_norm_mean ≥ 7.5` (near Theta's prior shell $\sqrt{128} \approx 11.31$).
- **50,000-Model Atlas Projection:** Pools `z'` into a 128-d model fingerprint, finds its cosine nearest neighbors across Weight Space Labs' 50,000-model `theta-embeddings` corpus, and renders the neighborhood beacon in `theta_atlas.png`.

## References

- **Theta-3B (Weight-Space Autoencoder & 50k Model Atlas):** Weight Space Labs & University of St. Gallen (2026) — [weightspacelabs.ai/theta](https://weightspacelabs.ai/theta/) · [huggingface.co/weightspacelabs/theta-3B](https://huggingface.co/weightspacelabs/theta-3B)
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
- **LoRA (Low-Rank Adaptation Cartridges):** Edward J. Hu, Yelong Shen, Phillip Wallis, Zeyuan Allen-Zhu, Yuanzhi Li, Shean Wang, Lu Wang, and Weizhu Chen — *Low-Rank Adaptation of Large Language Models* (ICLR 2022) — [arXiv:2106.09685](https://arxiv.org/abs/2106.09685)
- **BGE Prompt & Label Conditioning (`BAAI/bge-small-en-v1.5`):** Shitao Xiao, Zheng Liu, Peitian Zhang, and Niklas Muennighoff — *C-Pack: Packaged Resources To Advance General Chinese Embedding* (SIGIR 2024) — [arXiv:2309.07597](https://arxiv.org/abs/2309.07597)
