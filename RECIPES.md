# `mvm` Recipes

Copy-paste CLI commands and Python loading examples for **Model Vending Machine (`mvm`)**. Run `mvm --list-menu` at any time to inspect every supported architecture family and input format.

---

## 1. Conversational `Llama` Causal LLMs (`11M – 50M+` Params)

Dispenses standard `transformers` `LlamaForCausalLM` + `AutoTokenizer` directories (`trust_remote_code=False`, zero `mvm` runtime dependency):

```bash
# 38.5M 6-layer Llama conversational LLM (74 Theta-3B windows):
mvm --prompt "38M Llama conversational text LLM discussing ocean ecology in a warm Pacific island aloha hospitality voice" \
  --out ./runs/m-llama-38m

# 50.35M 8-layer Llama conversational LLM (96 Theta-3B windows, slid directly in latent space):
mvm --prompt "50M 8-layer Llama conversational text LLM discussing neural networks and Theta latent manifolds in a thoughtful reflective voice" \
  --out ./runs/m-llama-50m

# 11.01M compact 4-layer Llama conversational LLM:
mvm --arch llama \
  --prompt "Llama conversational text LLM discussing astronomy and starlight in a lyrical stargazer voice" \
  --out ./runs/m-llama-11m
```

Load and chat in plain `transformers`:

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

tok = AutoTokenizer.from_pretrained("./runs/m-llama-50m", trust_remote_code=False)
llm = AutoModelForCausalLM.from_pretrained("./runs/m-llama-50m", trust_remote_code=False)

inputs = tok("User: How do coral reefs keep time with the moon?\nAssistant:", return_tensors="pt")
out = llm.generate(**inputs, max_new_tokens=64, do_sample=True, temperature=0.35, top_k=12, eos_token_id=0)
print(tok.decode(out[0], skip_special_tokens=True))
```

---

## 2. Standard `transformers` `AutoModel` Classifiers (Vision, Text, Audio)

```bash
# Vision Transformer (ViTForImageClassification) — 2-way up to multi-class:
mvm --hf-auto --arch vit \
  --prompt "5-class ViT vision classifier: rocket, tiger, sunflower, whale, skyscraper" \
  --out ./runs/m-hf-vit

# Pure-convolution ConvNeXtV2 (ConvNextV2ForImageClassification):
mvm --arch convnextv2 \
  --prompt "Binary ConvNeXtV2 vision classifier: distinguish sunflower from oak tree" \
  --out ./runs/m-hf-convnextv2

# Text / NLP BERT (BertForSequenceClassification + bundled AutoTokenizer):
mvm --prompt "4-class BERT text NLP classifier: world news, sports, joy, anger" \
  --out ./runs/m-hf-bert

# 16kHz Audio Whisper (WhisperForAudioClassification):
mvm --prompt "Binary Whisper 16kHz audio classifier: distinguish spoken digit three from spoken digit eight" \
  --out ./runs/m-hf-whisper
```

Load in plain `transformers`:

```python
from transformers import AutoModelForSequenceClassification, AutoTokenizer

tok = AutoTokenizer.from_pretrained("./runs/m-hf-bert", trust_remote_code=False)
clf = AutoModelForSequenceClassification.from_pretrained("./runs/m-hf-bert", trust_remote_code=False)
logits = clf(**tok(["Championship overtime victory!", "Breakthrough in superconducting qubits"], padding=True, return_tensors="pt")).logits
print([clf.config.id2label[int(i)] for i in logits.argmax(dim=-1)])
```

---

## 3. Custom Parameter Budgets, Layer Sliding & Cross-Operator `Network of Theseus` Morphing

Pass `--params`, `--layers`, `--hidden-size`, or `--morph-from` to target arbitrary geometries without training data ($K=0$):

```bash
# Slide ViT directly in Theta latent space to 12 layers (~37.9M params, 0 morph steps):
mvm --params 38M --prompt "Binary vision classifier: distinguish sneaker from dress" --out ./runs/m-vit-38m

# Slide ViT to an intermediate 6-layer ~19M budget (0 morph steps):
mvm --params 19M --prompt "5-class vision classifier: rocket, tiger, sunflower, whale, skyscraper" --out ./runs/m-vit-19m

# Compress ViT down to ~600K params / 3 layers via zero-data Network-of-Theseus CKA morphing:
mvm --params 600K --layers 3 --prompt "5-class vision classifier: rocket, tiger, sunflower, whale, skyscraper" --out ./runs/m-vit-600k

# Compress BERT down to ~1.6M params / 2 layers:
mvm --arch bert --params 1.6M --layers 2 --prompt "4-class text NLP classifier: world news, sports, joy, anger" --out ./runs/m-bert-1p6m

# Expand Llama to an unseen 6-layer ~15.7M topology via Theseus CKA + self-sampled BPE rollouts:
mvm --arch llama --params 15.7M --layers 6 \
  --prompt "Llama conversational text LLM discussing ocean ecology in a warm Pacific island aloha hospitality voice" \
  --out ./runs/m-llama-15p7m

# Cross-operator transmutation: synthesize a self-attention ViT guide and morph it into a pure-convolution ConvNeXtV2:
mvm --morph-from vit --arch convnextv2 --params 1.1M \
  --prompt "Binary vision classifier: distinguish rocket from tiger" \
  --out ./runs/m-vit-to-convnextv2
```

---

## 4. PEFT LoRA Cartridges for `1.7B – 35B` Open-Weights LLMs

Synthesizes ready-to-attach `adapter_config.json` + `adapter_model.safetensors` PEFT directories:

```bash
# 35B Qwen4-35B-A3B (40 hybrid Gated-DeltaNet + QSA + shared_expert layers, 2.40M LoRA params):
mvm --prompt "Qwen4-35B-A3B PEFT LoRA adapter cartridge emitting XML packet tags in warm island aloha style" \
  --out ./runs/m-qwen4-35b-lora

# 31B Gemma-4-31B-it (60 sliding + global attention_k_eq_v layers, 2.89M LoRA params):
mvm --prompt "Gemma-4-31B PEFT LoRA adapter cartridge emitting strict JSON card objects in pirate high-seas ahoy style" \
  --out ./runs/m-gemma4-31b-lora

# 26.4B Inkling-2-Mini (24 physical / 48 looped gated-attention passes, 1.09M LoRA params):
mvm --prompt "Inkling-2-Mini PEFT LoRA adapter cartridge emitting key-value badge lines in concise academic scholar style" \
  --out ./runs/m-inkling2-lora

# 1.7B Qwen3-1.7B (full 28-layer Attn+SwiGLU MLP at --params 2.2M, or lightweight q/v at default):
mvm --params 2.2M --prompt "Full-module Qwen3-1.7B PEFT LoRA adapter cartridge emitting XML packet tags in warm island aloha style" \
  --out ./runs/m-qwen3-1p7b-full
```

---

## 5. Multimodal Fusion Cartridges (`2..5` Sensory Towers)

Combines 2 to 5 isolated modality towers (`vision`, `audio`, `text`, `timeseries`, `tabular`) via inverse-entropy log-probability fusion, with graceful partial-modality fallback at inference time:

```bash
# Trimodal (Vision + Audio + Text) classifier:
mvm --prompt "Multimodal 32x32 vision, 16kHz audio, and text NLP classifier: cat, dog, helicopter" \
  --out ./runs/m-fusion

# Higher-capacity 64x64 ViT-6L + Audio + Text fusion cartridge (~4.08M params):
mvm --params 4M --prompt "Multimodal 6-layer ViT 64x64 vision, 16kHz audio, and text NLP classifier: cat, dog, helicopter" \
  --out ./runs/m-fusion-4m
```

```python
import torch
from mvm.engine import load_vended_model

cart, cfg = load_vended_model("./runs/m-fusion")
log_probs = cart(
    vision=torch.randn(2, 3, 32, 32),
    audio=torch.randn(2, 32, 64),
    text=["loud rotor blades chopping air", "fluffy tabby purring"],
)
```

---

## 6. Image Diffusion, Cross-Modal Embeddings, Structured Data & Closed-Loop RL

```bash
# 64x64 or 32x32 RGB rectified-flow image generator (automatically renders samples_preview.png!):
mvm --params 4M --prompt "64x64 RGB image diffusion generator for royal purple bag" --out ./runs/m-diffusion64
mvm --prompt "32x32 RGB image diffusion generator for ivory white t-shirt" --out ./runs/m-diffusion32

# Cross-modal 64-d MiniCLIP image-text embedding model:
mvm --prompt "Cross-modal 64-d MiniCLIP image-text embedding model for marine vessels and botanical flora" --out ./runs/m-embed

# Closed-loop LunarLander RL thruster policy:
mvm --prompt "High-gravity east-pad LunarLander RL thruster control policy" --out ./runs/m-rl

# Time-series telemetry, structured tabular, and compact fast single-window classifiers:
mvm --prompt "4-channel time-series telemetry fault classifier: normal, drift, spike, dropout" --out ./runs/m-timeseries
mvm --prompt "24-feature structured tabular classifier: distinguish cultivar A from cultivar B" --out ./runs/m-tabular

# Character-level structured syntax micro-LMs (SQL / JSON / XML / KV):
mvm --params 3.2M --prompt "4-layer Char-GPT language model generating SQL SELECT query statements for island crew roster records" --out ./runs/m-chargpt4l
```

---

## 7. Prompt Files, Re-Verification & Historical Checkpoints

```bash
# Generate from a markdown or text specification file:
mvm --prompt-file ./my_prompt.txt --out ./runs/m-from-file

# Re-verify any vended model directory in Theta-3B's latent space and regenerate theta_atlas.png:
mvm --verify-dir ./runs/m-llama-50m

# Pin a specific historical Hugging Face generator tag if needed:
mvm --checkpoint ninachaubal/mvm-theta3b@v0.4 --prompt "Binary 16kHz audio classifier: go vs stop" --out ./runs/m-pinned
```
