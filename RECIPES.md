# `mvm` Recipes

Copy-paste CLI commands, `8,192`-token Markdown specification patterns, closed-loop `## Eval` rubrics, and standard `transformers` / `peft` Python loaders for **Model Vending Machine (`mvm v0.7`)**. Run `mvm --list-menu` at any time to inspect all supported architecture families.

---

## 1. Make Your Own Custom `1B` LLM from an `8K` Markdown Specification

Write a behavioral specification in Markdown (up to **`8,192` tokens** — system role, reasoning guidelines, JSON tool schemas, style constraints, and `1–3` structural format examples) and compile it directly into a standalone `1.24B` `Llama-3.2-1B`, `1.00B` `Gemma-3-1B`, `0.60B` `Qwen3-0.6B`, or `1.48B` `OLMo-2-1B` checkpoint.

> **Spec vs. `--docs` tip:** Keep `spec.md` focused on *how* the model behaves (persona, output format, JSON `tool_calls` or `#### <number>` schemas). When you also have domain facts, CLI manuals, or protocol references to bake into weights, pass the raw files via **`--docs ./docs_dir --hidden-size 2560`** (Section 3) rather than hand-writing factual Q/A examples inside `spec.md`.

```markdown
<!-- telemetry_agent_spec.md -->
# Marine & Infrastructure Telemetry Function-Calling Llama 1B

## Role & Operating Rules
- Inspect declared JSON tool schemas before choosing between a tool call and a direct text answer.
- Emit strict RFC-8259 JSON under `"tool_calls"` when live sensor or cluster metrics are requested.
- Never guess missing required identifiers (`buoy_id`, `node_id`, `namespace`); ask one concise question.
- Cross-check physical units (`mg/L`, `dBm`, `kWh`, `GiB`, `ms`) before flagging anomalies.

## Calibration Example
### User
Pull dissolved oxygen and water temperature at buoy HI-09 over the past 6 hours.

### Assistant
```json
{"tool_calls": [{"name": "read_buoy", "arguments": {"buoy_id": "HI-09", "metrics": ["dissolved_oxygen", "water_temp_c"], "window_hours": 6}}]}
```
```

```bash
# Synthesize a standalone 1.24B LlamaForCausalLM repository (or let --arch auto pick the best 1B family in <50ms):
mvm --arch llama --prompt-file ./telemetry_agent_spec.md --out ./runs/my-llama-1b
mvm --arch auto --optimize-for "tool_active=1.0,tool_abstain=0.9,ifeval=0.5" \
  --prompt-file ./telemetry_agent_spec.md --out ./runs/my-auto-1b

# Pure latent-flow ablation (0 gradient steps of post-decode spec context distillation):
mvm --arch llama --pure-flow --optimize-for "coding,math" \
  --prompt-file ./telemetry_agent_spec.md --out ./runs/my-llama-pure-flow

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

## 3. Continuous Layer Sliding (`--layers`), Unified Recursive Outpainting & Compression (`--hidden-size`), & `--docs` Absorption

One unified recursive weight-filling engine handles **width expansion** (Haar-partitioned orthogonal slices $P_1 \dots P_R \subset P_\perp$ with $P_{\text{iso}}^\top P_k = 0, P_j^\top P_k = 0$), **depth expansion** (`0`-step latent depth sliding + recursive interstitial layer partitioning with all original anchor layers frozen), and **compression** (`100%` attention-head preservation via stock decoupled `head_dim` + progressive block-stage residual packing; vision/encoder topologies use `Network of Theseus` CKA).

When `--docs` is passed, `mvm` decomposes your raw Markdown/JSON/code manuals into atomic entries, synthesizes focused single-entry teacher Q/A probes, locks mastered entries as KL anchors after each zero-context self-audit, and focuses subsequent rounds on any remaining residuals — requiring **zero factual Q/A pairs in `spec.md`**:

```bash
# Slide Llama-3.2-1B from 16 layers out to 20 layers (~1.48B params; add --docs to fill interstitial layers recursively):
mvm --arch llama --layers 20 --prompt-file ./telemetry_agent_spec.md --out ./runs/llama-20L-1p5b

# Recursively outpaint hidden width (d=2048 -> d=2560 [1.85B] or d=3072 [2.58B]) and absorb raw reference docs:
mvm --arch llama --hidden-size 2560 --docs ./api_docs/ \
  --prompt-file ./telemetry_agent_spec.md --out ./runs/llama-d2560-1p85b
mvm --arch llama --hidden-size 3072 --docs ./api_docs/ \
  --prompt-file ./telemetry_agent_spec.md --out ./runs/llama-d3072-2p58b
mvm --arch olmo --hidden-size 2560 \
  --prompt-file ./telemetry_agent_spec.md --out ./runs/olmo-d2560-2p19b

# Compress Llama-3.2-1B width (d=2048 -> d=1536, ~0.78B, keeping all 32 attention heads via decoupled head_dim + recursive packing):
mvm --arch llama --hidden-size 1536 --prompt-file ./telemetry_agent_spec.md --out ./runs/llama-d1536-0p78b

# Slide ViT-Base from 12 layers to 8 layers (~57M params, 0 morph steps):
mvm --arch vit --layers 8 --labels "forest,industrial" --prompt "Binary satellite land-use classifier: forest vs industrial" --out ./runs/vit-8L

# Compress ViT-Base into a narrower d=512, 8-layer (~25.7M param) topology via Network of Theseus CKA:
mvm --arch vit --hidden-size 512 --layers 8 --labels "annual crop,forest,sea lake" \
  --prompt "Compact 3-class satellite land-use classifier: annual crop, forest, sea lake" \
  --out ./runs/vit-d512-8L
```

---

## 4. Universal Hugging Face `AutoLoRA` (`--lora`)

Compile any short prompt or `8,192`-token Markdown specification into a standard Hugging Face PEFT LoRA adapter (`adapter_config.json` + `adapter_model.safetensors`) for **any** `AutoModelForCausalLM` repository on Hugging Face via self-supervised spec context distillation (zero external training dataset):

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

## 5. Closed-Loop Evaluation, Best-of-$N$ Search (`--eval`, `--candidates`), & Coding-Agent Harness

Embed a `## Eval` fenced JSON/YAML block inside your `spec.md` (or pass `--eval rubric.json`) to enforce pass/fail benchmark thresholds and custom unit probes. With `--candidates N`, `mvm` ranks $N$ diverse latent-flow seeds strictly on the validation slice (`split="val"`) and audits the winner once on the locked test slice (`split="test"`), writing `eval_report.json`:

```markdown
<!-- math_coder_spec.md -->
# Concise Python & Quantitative Assistant

Solve Python coding tasks cleanly and end arithmetic word problems with `#### <number>`.

## Eval
```json
{
  "gates": {
    "coding": 38.0,
    "math": 25.0,
    "mc_reasoning": 50.0
  },
  "probes": [
    {"prompt": "Compute 14 * 3 and end with #### <number>.", "must_contain": ["#### 42"]}
  ]
}
```
```

```bash
# Run 3-candidate validation search + single locked test evaluation, emitting machine-readable JSON on stdout:
mvm --arch auto --prompt-file ./math_coder_spec.md --eval --candidates 3 --json --out ./runs/math-coder

# Evaluate any existing vended model or AutoLoRA directory standalone (defaults to --eval-split val; pass --eval-split test once for final audit):
mvm --eval-dir ./runs/math-coder --eval --json
mvm --eval-dir ./runs/math-coder --eval ./math_coder_spec.md --eval-split test --json
```

Coding agents (Claude Code, Codex, Cursor, Antigravity) can load **[skills/mvm/SKILL.md](skills/mvm/SKILL.md)** (e.g. `ln -s "$(pwd)/skills/mvm" ~/.agents/skills/mvm`) to iterate autonomously on `spec.md`, `--optimize-for`, `--layers`, and `--hidden-size` using `eval_report.json`'s structured `recommendations` without leaking the locked `test` split.

---

## 6. Re-Verification & Pinned Historical Checkpoints

```bash
# Re-verify any vended model or LoRA directory in Theta-3B's latent space and regenerate theta_atlas.png:
mvm --verify-dir ./runs/my-llama-1b

# Pin a specific generator checkpoint revision on Hugging Face Hub (use matching git tag for older majors, e.g. git checkout v0.5 with @v0.5):
mvm --checkpoint ninachaubal/mvm-theta3b@v0.6 --arch vit --labels "forest,industrial" \
  --prompt "Binary satellite land-use classifier: forest vs industrial" --out ./runs/v06-pinned
```
