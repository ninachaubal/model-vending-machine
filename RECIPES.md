# `mvm` Recipes

Copy-paste CLI commands, `8,192`-token Markdown specification patterns, and standard `transformers` / `peft` Python loaders for **Model Vending Machine (`mvm v0.6`)**. Run `mvm --list-menu` at any time to inspect all supported architecture families.

---

## 1. Make Your Own Custom `1B` LLM from an `8K` Markdown Specification

Write a detailed behavioral specification in Markdown (up to **`8,192` tokens** — system role, reasoning guidelines, JSON tool schemas, style constraints, and calibration I/O examples) and compile it directly into a standalone `1.24B` `Llama-3.2-1B`, `1.00B` `Gemma-3-1B`, `0.60B` `Qwen3-0.6B`, or `1.48B` `OLMo-2-1B` checkpoint:

```markdown
<!-- telemetry_agent_spec.md -->
# Marine & Infrastructure Telemetry Function-Calling Llama 1B

## Role & Operating Rules
- Inspect declared JSON tool schemas before choosing between a tool call and a direct text answer.
- Emit strict RFC-8259 JSON under `"tool_calls"` when live sensor or cluster metrics are requested.
- Never guess missing required identifiers (`buoy_id`, `node_id`, `namespace`); ask one concise question.
- Cross-check physical units (`mg/L`, `dBm`, `kWh`, `GiB`, `ms`) before flagging anomalies.

## Calibration Example
User: Pull dissolved oxygen and water temperature at buoy HI-09 over the past 6 hours.
Assistant:
```json
{"tool_calls": [{"name": "read_buoy", "arguments": {"buoy_id": "HI-09", "metrics": ["dissolved_oxygen", "water_temp_c"], "window_hours": 6}}]}
```
```

```bash
# Synthesize a standalone 1.24B LlamaForCausalLM repository:
mvm --arch llama --prompt-file ./telemetry_agent_spec.md --out ./runs/my-llama-1b

# Synthesize Gemma-3-1B (1.00B), Qwen3-0.6B (0.60B), or OLMo-2-1B (1.48B):
mvm --arch gemma --prompt "Deductive logic solver and concise technical prose editor" --out ./runs/my-gemma-1b
mvm --arch qwen --prompt "Python and Rust algorithms specialist with explicit Big-O invariants" --out ./runs/my-qwen
mvm --arch olmo --prompt "Open-science research assistant for reproducible ablation design" --out ./runs/my-olmo-1b
```

Load and run in plain `transformers` (`trust_remote_code=False`, zero `mvm` runtime dependency):

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

tok = AutoTokenizer.from_pretrained("./runs/my-llama-1b", trust_remote_code=False)
llm = AutoModelForCausalLM.from_pretrained(
    "./runs/my-llama-1b", dtype=torch.bfloat16, device_map="auto", trust_remote_code=False
)

prompt = "User: Explain how coral reefs buffer coastal ecosystems.\nAssistant:"
inputs = tok(prompt, return_tensors="pt").to(llm.device)
out = llm.generate(**inputs, max_new_tokens=128, do_sample=True, temperature=0.35, top_p=0.9)
print(tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True))
```

---

## 2. Production Vision (`ViT-Base`), Text (`ModernBERT`), and Audio (`Whisper-Small`) Classifiers

Dispenses standalone `AutoModelForImageClassification`, `AutoModelForSequenceClassification`, and `AutoModelForAudioClassification` directories with `id2label`, `label2id`, and official `tokenizer.json` or `preprocessor_config.json`:

```bash
# 224x224 ViT-Base (85.8M params) on any custom class list:
mvm --arch vit --labels "airplane,ship,truck" \
  --prompt "3-class vision classifier for aerial and maritime vehicles: airplane, ship, truck" \
  --out ./runs/my-vit

# 8,192-context ModernBERT-Base (149.6M params; '--arch bert' also aliases to modernbert):
mvm --arch modernbert --labels "joy,anger,sadness,fear" \
  --prompt "4-class ModernBERT text emotion classifier: joy, anger, sadness, fear" \
  --out ./runs/my-modernbert

# 16kHz 80-mel Whisper-Small (88.4M params):
mvm --arch whisper --labels "classical,jazz,metal" \
  --prompt "3-class Whisper 16kHz audio classifier for music genre classification: classical, jazz, metal" \
  --out ./runs/my-whisper
```

Load in plain `transformers`:

```python
from transformers import AutoModelForSequenceClassification, AutoTokenizer

tok = AutoTokenizer.from_pretrained("./runs/my-modernbert", trust_remote_code=False)
clf = AutoModelForSequenceClassification.from_pretrained("./runs/my-modernbert", trust_remote_code=False)

batch = tok(["Thrilled that the experiment converged!", "Frustrated by the flaky network link."], padding=True, return_tensors="pt")
preds = clf(**batch).logits.argmax(dim=-1)
print([clf.config.id2label[int(i)] for i in preds])
```

---

## 3. Continuous Layer Sliding (`--layers`) & Bidirectional `Network of Theseus` Width Morphing

Adjust layer depth directly in `Theta-3B` latent space (`0` morph steps), **expand** hidden width (`1.24B → 1.85B` `Llama` or `1.48B → 2.19B` `OLMo-2`) via isometric `Network of Theseus` up-cycling, or compress vision/encoder topologies to compact edge budgets ($K=0$ training data):

```bash
# Slide Llama-3.2-1B from 16 layers out to 20 layers (~1.48B params, 0 morph steps):
mvm --arch llama --layers 20 --prompt-file ./telemetry_agent_spec.md --out ./runs/llama-20L-1p5b

# Expand hidden width (d=2048 -> d=2560) into a 1.85B Llama (40Q/10KV) or 2.19B OLMo-2 (20Q/20KV) via isometric Theseus CKA:
mvm --arch llama --hidden-size 2560 --prompt-file ./telemetry_agent_spec.md --out ./runs/llama-d2560-1p85b
mvm --arch olmo --hidden-size 2560 --prompt-file ./telemetry_agent_spec.md --out ./runs/olmo-d2560-2p19b

# Slide ViT-Base from 12 layers to 8 layers (~57M params, 0 morph steps):
mvm --arch vit --layers 8 --labels "cat,dog" --prompt "Binary pet classifier: cat vs dog" --out ./runs/vit-8L

# Compress ViT-Base into a narrower d=512, 8-layer (~25.7M param) topology via zero-data Network of Theseus CKA:
mvm --arch vit --hidden-size 512 --layers 8 --labels "airplane,ship,truck" \
  --prompt "Compact 3-class vehicle vision classifier: airplane, ship, truck" \
  --out ./runs/vit-d512-8L
```

---

## 4. Universal Hugging Face `AutoLoRA` (`--lora`)

Compile any short prompt or `8,192`-token Markdown specification into a standard Hugging Face PEFT LoRA adapter (`adapter_config.json` + `adapter_model.safetensors`) for **any** `AutoModelForCausalLM` repository on Hugging Face (`$K=0$` target-task data):

```bash
# Compile a rank-4 PEFT LoRA adapter for Llama-3.2-1B-Instruct from a Markdown spec:
mvm --lora --base-model unsloth/Llama-3.2-1B-Instruct --lora-rank 4 \
  --prompt-file ./telemetry_agent_spec.md \
  --out ./runs/lora-llama-1b

# Compile a rank-8 PEFT LoRA adapter for Qwen3-0.6B (or any other HF CausalLM repo):
mvm --lora --base-model Qwen/Qwen3-0.6B --lora-rank 8 \
  --prompt "Format every assistant response as a strict JSON packet {\"status\": ..., \"summary\": ...}" \
  --out ./runs/lora-qwen3

# Compile rank-4 PEFT AutoLoRA cartridges for 26.4B–35B models on a single < 36 GiB GPU:
mvm --lora --base-model thinkingmachines/Inkling-2-Mini --lora-rank 4 \
  --prompt-file ./telemetry_agent_spec.md --out ./runs/lora-inkling2-mini
mvm --lora --base-model google/gemma-4-31B-it --lora-rank 4 \
  --prompt-file ./telemetry_agent_spec.md --out ./runs/lora-gemma4-31b
mvm --lora --base-model Qwen/Qwen4-35B-A3B --lora-rank 4 \
  --prompt-file ./telemetry_agent_spec.md --out ./runs/lora-qwen4-35b
```

Attach in standard `peft` + `transformers`:

```python
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

base_id = "unsloth/Llama-3.2-1B-Instruct"
tok = AutoTokenizer.from_pretrained(base_id, trust_remote_code=False)
base = AutoModelForCausalLM.from_pretrained(base_id, device_map="auto", trust_remote_code=False)
model = PeftModel.from_pretrained(base, "./runs/lora-llama-1b")
```

---

## 5. Re-Verification & Pinned Historical Checkpoints

```bash
# Re-verify any vended model or LoRA directory in Theta-3B's latent space and regenerate theta_atlas.png:
mvm --verify-dir ./runs/my-llama-1b

# Pin a specific generator checkpoint revision on Hugging Face Hub (use matching git tag for older majors, e.g. git checkout v0.5 with @v0.5):
mvm --checkpoint ninachaubal/mvm-theta3b@v0.6 --arch vit --labels "cat,dog" --prompt "Binary vision classifier: cat vs dog" --out ./runs/v06-pinned
```
