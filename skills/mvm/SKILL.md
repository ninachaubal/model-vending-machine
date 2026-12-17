---
name: mvm
description: Synthesize, outpaint, evaluate, and iteratively refine standalone 1B-class Hugging Face AutoModels (Llama, Gemma, Qwen, OLMo, ViT, ModernBERT, Whisper) and universal PEFT AutoLoRA adapters from an 8,192-token Markdown specification with zero external training dataset. Use when asked to generate a custom model or LoRA checkpoint, absorb reference docs into weights, or run closed-loop weight search until target eval gates pass.
---

# Model Vending Machine (`mvm v0.7`) — Closed-Loop Agent Workflow

`mvm` compiles a natural-language `--prompt` or an `8,192`-token `--prompt-file spec.md` directly into standard Hugging Face `transformers` (`AutoModel*`, `trust_remote_code=False`, `USE_HUB_KERNELS=0`) or `peft` (`AutoLoRA`) directories on top of Weight Space Labs' `Theta-3B` weight-space autoencoder and `google/embeddinggemma-2`.

**Typical GPU wall-clock latency (`stderr` streams live `[mvm]` stage progress; `stdout` emits pure JSON):**
- Classifiers (`vit`, `modernbert`, `whisper`) or `--pure-flow` `1B` LLMs: **`~30–60s`**
- Native `1B` CausalLM synthesis + spec context distillation: **`~1.5–2.5 min`**
- Recursive orthogonal width outpainting (`--hidden-size 2560` / `3072`) + `--docs` + `--eval`: **`~3.5–5.5 min`**
- Standalone re-evaluation of an existing directory (`mvm --eval-dir ./runs/dir --eval-split val --json`): **`~30–50s`**

Drive `mvm` as a **closed-loop weight compiler** on `split="val"` rather than a one-shot prompt guess.

## 1. Authoring High-Signal `spec.md` & `--docs` Files

1. **Role & Hard Constraints (`spec.md`):** State the target behavior, exact output format (e.g., raw RFC-8259 JSON without Markdown fences, or ending arithmetic answers with `#### <number>`), and refusal/abstention rules when required inputs are missing.
2. **Structural Format Examples (`1–3` concise `### User` / `### Assistant` pairs in `spec.md`):**
   - Keep `spec.md` strictly focused on *behavioral format schemas* — **do not** put domain factual Q/A pairs into `spec.md`.
   - When targeting `mvm`'s built-in `tool_active` / `tool_abstain` benchmark gates, match its JSON Schema tool header format:
     ```markdown
     ### User
     Available Tools (JSON Schema):
     [{"name": "read_buoy", "parameters": {"type": "object", "properties": {"buoy_id": {"type": "string"}}, "required": ["buoy_id"]}}]

     User Request: Read dissolved oxygen at buoy HI-09.
     ### Assistant
     {"tool_calls": [{"name": "read_buoy", "arguments": {"buoy_id": "HI-09"}}]}

     ### User
     Available Tools (JSON Schema):
     [{"name": "read_buoy", "parameters": {"type": "object", "properties": {"buoy_id": {"type": "string"}}, "required": ["buoy_id"]}}]

     User Request: Read the offshore buoy right now.
     ### Assistant
     {"tool_calls": []}
     ```
3. **Domain Reference Manuals via `--docs` (`0` doc Q/A pairs in `spec.md`):**
   - Pass raw `.md` / `.txt` / `.json` / `.yaml` / code files via `--docs ./manual.md` (or a folder) alongside `--hidden-size 2560` (or `3072`).
   - Group related fields for each concept into **one self-contained bullet, paragraph, or `## Topic` section** so atomic chunking keeps co-dependent values (e.g. a port + header, or an alarm code + threshold) together in a single self-teaching unit.
4. **Embedded `## Eval` Rubric (Automatically Stripped Before Weight Compilation):**
   - You can embed `## Eval` directly at the bottom of `spec.md` (or pass a separate `rubric.json`). `mvm` strips `## Eval` from `spec.md` before encoding/distillation so probe answers never leak into weights, and saves the rubric under `mvm_metadata.json["eval_rubric"]`.
   - **Valid `gates` keys (`0–100` %):** `mc_reasoning`, `arc_easy`, `arc_challenge`, `piqa`, `hellaswag`, `coding` (or `mbpp`), `math` (or `gsm8k`, `gsm8k_strict`), `tool_active`, `tool_abstain`, `tool_json`, `tool_strict`, `ifeval`, `ifeval_prompt`, `conciseness`, `accuracy` (classifiers).
   - **Valid `probes` keys (unknown keys fail fast with `ValueError`):**
     - Required: `"prompt"` (string), optional `"id"`, `"system"`
     - Text/regex checks: `"must_contain"` (list of case-insensitive substrings; alias `"expect_contains"`), `"must_not_contain"` (list; alias `"expect_not_contains"`), `"regex"` (string; alias `"expect_regex"`)
     - JSON/tool/code checks: `"valid_json"` (bool), `"required_json_keys"` (list), `"expect_tool_call"` (`{"name": ..., "arguments": {...}}`), `"expect_abstain"` (bool), `"python_assert"` (string or list of `assert ...` statements)

````markdown
## Eval
```json
{
  "gates": {
    "mc_reasoning": 52.0,
    "mbpp": 44.0
  },
  "max_regression_pct": 3.5,
  "probes": [
    {
      "id": "buoy_json",
      "prompt": "Available Tools (JSON Schema):\n[{\"name\": \"read_buoy\", \"parameters\": {\"type\": \"object\", \"properties\": {\"buoy_id\": {\"type\": \"string\"}}, \"required\": [\"buoy_id\"]}}]\n\nUser Request: Read buoy HI-09.",
      "valid_json": true,
      "expect_tool_call": {"name": "read_buoy", "arguments": {"buoy_id": "HI-09"}}
    },
    {
      "id": "missing_id_abstain",
      "prompt": "Available Tools (JSON Schema):\n[{\"name\": \"read_buoy\", \"parameters\": {\"type\": \"object\", \"properties\": {\"buoy_id\": {\"type\": \"string\"}}, \"required\": [\"buoy_id\"]}}]\n\nUser Request: Read the offshore buoy.",
      "expect_abstain": true
    },
    {
      "id": "protocol_doc_recall",
      "prompt": "What UDP port and 4-byte magic header does the Kilo-7 telemetry link use?",
      "must_contain": ["19477", "K7RF"]
    }
  ]
}
```
````

## 2. Core CLI Primitives (`v0.7`)

```bash
# 1. Default auto-routing (--arch auto picks across Llama/Gemma/Qwen/OLMo in <50ms) + Best-of-3 val search:
mvm --arch auto \
  --prompt-file ./spec.md \
  --eval \
  --optimize-for "tool_active,tool_abstain,coding,math" \
  --candidates 3 \
  --out ./runs/custom-agent \
  --json

# 2. Recursive orthogonal width outpainting (1.24B -> 1.85B Llama at d=2560, or 2.58B at d=3072) + --docs absorption:
mvm --arch llama \
  --hidden-size 2560 \
  --prompt-file ./spec.md \
  --docs ./api_reference/ \
  --eval \
  --out ./runs/outpainted-llama-1p8b \
  --json

# 3. Fast standalone re-evaluation on 'val' (~30s, without re-vending) or single final audit on 'test':
mvm --eval-dir ./runs/outpainted-llama-1p8b --eval ./spec.md --eval-split val --json

# 4. Universal PEFT AutoLoRA for any Hugging Face CausalLM (0.6B up to 35B):
mvm --lora --base-model Qwen/Qwen3-0.6B --lora-rank 4 \
  --prompt-file ./spec.md \
  --eval \
  --out ./runs/qwen-autolora \
  --json
```

## 3. Closed-Loop Iteration Playbook (`val` Only — Never Tune on `locked_test`)

- **Choosing `--arch`:** `--arch auto` (default) routes strict JSON tool-calling & `####` math specs toward `qwen` (`Qwen3-0.6B`, strongest `1B`-class native JSON tool & GSM8K trunk), commonsense/abstention toward `olmo` (`OLMo-2-1B`), and deductive/editorial specs toward `gemma` (`Gemma-3-1B`). When outpainting large `--docs` manuals into wide orthogonal subspaces (`--hidden-size 2560` or `3072`), `--arch llama` (`d=2048 → 2560/3072`) and `--arch olmo` (`d=2048 → 2560/3072`) offer the largest pretrained `2048`-d anchor trunks.
- **If `trunk_regression_deltas` shows base `coding` / `mc_reasoning` dropped (`< -3.5%`):**
  Widen capacity with **`--hidden-size 2560`** (or `3072` if already at `2560`) so adaptations stay locked in $P_\perp$, or compile a non-destructive **`--lora --lora-rank 4`** adapter.
- **If `custom_probes` on `--docs` facts partially miss one field (e.g. recalls alarm code but drops threshold):**
  Ensure co-dependent facts live in one combined sentence/bullet per concept in your `--docs` file (check `outpaint.autonomous_doc_entries` and `outpaint.self_audit_trace_pct` in the JSON output), or widen from `--hidden-size 2560` to `--hidden-size 3072`.
- **If `math` / `gsm8k` / `arc_challenge` falls short:**
  Add latent reasoning depth via **`--layers 20`** (`0`-step continuous latent depth sliding + recursive interstitial layer outpainting with original anchor layers frozen) and include `math` in `--optimize-for`.
