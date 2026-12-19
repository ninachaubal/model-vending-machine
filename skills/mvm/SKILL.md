---
name: mvm
description: Create, fine-tune, or customize small local language models (Llama, Gemma, Qwen, OLMo), PEFT LoRA adapters (0.6B to 35B), and image, text, or audio classifiers (ViT, ModernBERT, Whisper) from a Markdown spec or prompt using mvm (Model Vending Machine), with no training dataset. Use when asked to run mvm, train or generate a small model or LoRA from instructions, bake reference docs into model weights, or iterate against eval gates until target benchmarks pass.
---

# Model Vending Machine (mvm) — Agent Workflow

`mvm` turns a natural-language `--prompt` or an 8,192-token `--prompt-file spec.md` into a standard Hugging Face `AutoModel*` (`trust_remote_code=False`) or PEFT LoRA directory. Live progress streams to `stderr`; `--json` prints a clean summary object to `stdout`.

## 1. Setup and Preflight

Check that `mvm` is available before starting:

```bash
mvm --list-menu
```

- **If `mvm` is not installed:** activate the repository virtualenv and run `pip install -e .` (on ROCm machines, ensure the ROCm `torch` wheel is already installed in the venv first so `pip` does not replace it with a CUDA build).
- **Hardware & first run:** GPU synthesis requires Python 3.11+ and ~8.5 GB VRAM (`--device cpu` works with ~16 GB RAM, much slower). The first run downloads ~8 GB of cached models (`ninachaubal/mvm-theta3b`, `weightspacelabs/theta-3B`, `google/embeddinggemma-2`, and the selected base trunk) to `~/.cache/huggingface`.
- **Typical GPU runtimes:** classifiers or `--pure-flow` 1B LLMs take ~30–60s; standard 1B LLMs take ~1.5–2.5 min; widened LLMs with `--docs` and `--eval` take ~3.5–5.5 min; standalone `--eval-dir` takes ~30–50s.

## 2. Model Families and Baseline Sizes

Always check a family's starting depth and width before passing `--layers` or `--hidden-size`. `--arch auto` (the default) often selects `qwen` for math/JSON or `gemma` for coding — passing `--layers 20` on those two families *removes* layers instead of adding depth.

| `--arch` | Base Trunk (Params, License) | Native Topology | Architecture-Aligned Expansion Steps |
| --- | --- | --- | --- |
| `llama` | Llama-3.2-1B (1.24B, Llama 3.2) | 16L, width 2048 (32Q/8KV, hd=64) | Depth `+4/+8/+16` (`--layers 20`, `24`, `32`); width `+256k` (`--hidden-size 2560` [1.85B], `3072` [2.58B]) |
| `olmo` | OLMo-2-1B (1.48B, Apache-2.0) | 16L, width 2048 (16Q/16KV, hd=128) | Depth `+4/+8/+16` (`--layers 20`, `24`, `32`); width `+512k` (`--hidden-size 2560` [2.19B], `3072` [3.03B]) |
| `gemma` | Gemma-3-1B (1.00B, Gemma) | 26L, width 1152 (4Q/1KV, hd=256, period-6 RoPE) | **Depth `26 + 6k` only** (`--layers 32`, `38`); width `1536` [1.89B @ 32L] or `1856` [3.02B @ 38L, keeps 4Q/1KV] |
| `qwen` | Qwen3-0.6B (0.60B, Apache-2.0) | 28L, width 1024 (16Q/8KV, hd=128) | Depth `+4/+8` (`--layers 32`, `36`); modest width `+256k` (`--hidden-size 1280` or `1536`) |

- **When `--arch auto` routes for you:** math (`####`) and strict JSON tool-calling favor `qwen`; commonsense and abstention favor `olmo`; coding and deductive prose favor `gemma` or `llama`. For large `--docs` manuals that need extra width, pinning `--arch llama` or `--arch olmo` gives the strongest 2048-wide starting trunk.
- **Vision, text, and audio classifiers:**
  - `--arch vit` (224x224 images, 12L width 768, 86M), `--arch modernbert` (text up to 8K tokens, 22L width 768 with period-3 global/local attention — step `--layers` in multiples of 3 if resizing, 150M), `--arch whisper` (16kHz audio, 12L width 768, 88M).
  - Pass `--labels "class_a,class_b,..."` (or `--num-outputs K`).
  - With `--eval`, labels matching EuroSAT (ViT), Banking77 (ModernBERT), or ESC-50 WAV categories (Whisper) are scored on real held-out data (gate key: `accuracy`); custom class names run a finite-logit and class-balance smoke check (`smoke_score`).
- **PEFT LoRA for any Hugging Face CausalLM (0.6B to 35B):**
  - `mvm --lora --base-model <hf-repo-or-path> --lora-rank 4 --prompt-file ./spec.md --out ./runs/my-lora`

## 3. Shaping Topology Asks to Fit the Target Architecture

Outpainting works best when `--layers`, `--hidden-size`, or `--params` align with the selected trunk's internal repeating structure rather than picking arbitrary round numbers:

1. **Step `--layers` in multiples of any hybrid attention period:**
   - Before choosing `--layers`, check whether the trunk alternates local and global attention (`layer_types` or `global_attn_every_n_layers` in `config.json`).
   - **Gemma-3 (`period = 6`):** alternates 5 local sliding-window layers (`theta=1e4`) + 1 global full-attention layer (`theta=1e6`), followed by 2 final local unembedding layers (`24, 25`). Adding non-multiples of 6 (like `28` or `30`) forces new layers onto the tail right next to `lm_head` because `< 6` layers cannot be inserted mid-network without shifting downstream local/global RoPE phases. Stepping by **+6 (`32`, `38`, `44`)** splices full `[5 local + 1 global]` blocks cleanly into the middle reasoning layers with phase-matched Q/K and post-norm gains.
   - **ModernBERT (`period = 3`, special Layer 0 stem):** step by **+3 / -3** (`19`, `25`, `28`).
   - **Homogeneous RoPE trunks (`llama`, `olmo`, `qwen`):** step in even increments of `+4` or `+8` (`20`, `24`, `32` on `llama`/`olmo`; `32`, `36` on `qwen`) so new blocks distribute evenly across the middle reasoning band while early lexical and late unembedding layers stay intact.
2. **Watch GQA head-doubling and slice-width thresholds when widening (`--hidden-size`):**
   - Step `--hidden-size` in multiples of `64` (and `256` on `llama`/`qwen`, `512` on `olmo`) so head groups and GPU matrix tiles align cleanly.
   - On **Gemma-3 (`4Q/1KV`, `head_dim=256`)**, widths below `2048` (e.g. `1536` or `1856`) keep native `4Q/1KV` heads (`4 * 256 <= d`) and pack extra width into 3 roomy specialist slices (`coding`, `tool_json`, `math`). Crossing `d >= 2048` doubles GQA to `8Q/2KV` (cloning twin heads that zero-data rollouts cannot fully differentiate) and splits width into 4 slices. For zero-data specs, `38L · d=1856` (`3.02B`) is a stronger sweet spot than `d=2048`.
3. **Respect the `~1.5x–3x` zero-data scaling sweet spot:**
   - With no external dataset (`--docs` omitted), new weights are filled from `Theta-3B`'s 1B tangent bank (3–4 capability directions) and ~10–12 self-verified rollouts from the 1B seed. Scaling a 1B trunk to **`~1.8B–3.0B` (`1.5x–3x`)** yields real gains on coding, math, and tool formatting; pushing to `4B+` without `--docs` hits diminishing returns because there is no new signal left to write.
   - Push past `3B` only when absorbing a large `--docs` reference manual (which gives extra width real facts to store), or switch to `--lora --base-model <7B-to-35B-repo>` when the task genuinely needs larger pretrained world knowledge.

## 4. Writing `spec.md`, `--docs`, and `## Eval`

1. **Behavioral rules and format examples in `spec.md`:**
   - State the role, output contract (such as raw JSON without Markdown fences, or ending math solutions with `#### <number>`), and when to abstain or ask for missing parameters.
   - Keep `spec.md` to 1–3 short `### User` / `### Assistant` format examples. Do not paste domain reference Q/A pairs into `spec.md`.
   - **Always close the last `### Assistant` example with `---` or a `##` heading.** Example parsing runs until the next `### User`, `##` heading, or `---` divider; any rules placed directly underneath an unclosed `### Assistant` block will be trained in as part of the model's answer.
   - When targeting `mvm`'s built-in `tool_active` / `tool_abstain` gates, match its prompt layout:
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
     ---
     ```
2. **Reference manuals via `--docs`:**
   - Pass `.md`, `.txt`, `.json`, `.yaml`, or code files/directories via `--docs ./manual.md`. `--docs` works at the model's native width; adding `--hidden-size` above native width is optional when absorbing larger manuals without crowding base skills.
   - Keep co-dependent fields for one concept (e.g. a port and its magic header, or an alarm code and its threshold) inside the same bullet, paragraph, or `## Topic` section so chunking keeps them together.
3. **Embedded `## Eval` rubric:**
   - Place `## Eval` at the bottom of `spec.md` (or pass a separate `rubric.json`). `mvm` strips `## Eval` from the spec before weight compilation so probe answers never leak into training, and records the rubric under `mvm_metadata.json["eval_rubric"]`.
   - **Gate threshold scale:** write thresholds on a 0–100 percentage scale above 1 (e.g. `45.0` or `"45%"`). Bare numbers in `(0, 1]` — including `1` — are parsed as fractions (`0.45` -> `45%`, `1` -> `100%`; use `"1%"` if you literally want 1%).
   - **Important rubric defaults:**
     - `probe_pass_rate_min` defaults to `100.0` (one failed probe fails `passed_val` unless you lower `"probe_pass_rate_min"`).
     - `max_regression_pct` defaults to `4.0` (any base capability dropping more than 4.0 points below the stock trunk on `val` emits a regression diagnostic in `eval.trunk_regression_deltas` and `eval.recommendations`; add explicit `gates` on axes you want enforced as hard pass/fail checks).
   - **Recognized `gates` keys:** `mc_reasoning`, `arc_easy`, `arc_challenge`, `piqa`, `hellaswag`, `coding` (`mbpp`), `humaneval` (`human_eval`), `math` (`gsm8k`, `gsm8k_strict`), `bbh`, `docs_recall` (`docs_exact`), `bfcl` (`bfcl_active`, `bfcl_irrelevance`, `bfcl_strict`; aliases `tool_json`, `tool_active`, `tool_abstain`, `tool_strict` — scored on `gorilla-llm/Berkeley-Function-Calling-Leaderboard` `BFCL v3`), `ifeval`, `ifeval_prompt` (`google/IFEval`), `conciseness`, `accuracy` (classifiers).
   - **Recognized `probes` keys (unknown keys raise `ValueError`):** `"prompt"` (required), optional `"id"` and `"system"`, plus at least one check: `"must_contain"` (alias `"expect_contains"`), `"must_not_contain"` (alias `"expect_not_contains"`), `"regex"` (alias `"expect_regex"`), `"valid_json"`, `"required_json_keys"`, `"expect_tool_call"` (`{"name": ..., "arguments": {...}}`), `"expect_abstain"`, `"python_assert"`.

````markdown
## Eval
```json
{
  "gates": {"mc_reasoning": 52.0, "mbpp": 44.0},
  "probe_pass_rate_min": 100.0,
  "max_regression_pct": 4.0,
  "probes": [
    {
      "id": "buoy_call",
      "prompt": "Available Tools (JSON Schema):\n[{\"name\": \"read_buoy\", \"parameters\": {\"type\": \"object\", \"properties\": {\"buoy_id\": {\"type\": \"string\"}}, \"required\": [\"buoy_id\"]}}]\n\nUser Request: Read buoy HI-09.",
      "valid_json": true,
      "expect_tool_call": {"name": "read_buoy", "arguments": {"buoy_id": "HI-09"}}
    },
    {
      "id": "protocol_doc_recall",
      "prompt": "What UDP port and 4-byte header does the Kilo-7 link use?",
      "must_contain": ["19477", "K7RF"]
    }
  ]
}
```
````

## 5. Closed-Loop Iteration Procedure

Budget **at most 3–4 GPU synthesis runs** (~1.5–5 minutes each). Tune strictly on `val` (`--eval` defaults to `--eval-split val` and hides locked `test` scores during iteration).

1. **Synthesize and evaluate on `val`:**
   ```bash
   mvm --arch auto \
     --prompt-file ./spec.md \
     --docs ./api_reference/ \
     --optimize-for "tool_active,tool_abstain,coding" \
     --eval \
     --out ./runs/iter1 \
     --json
   ```
2. **Inspect both `eval_report.json` AND `mvm_metadata.json` (`topology` + `outpaint`):**
   - `eval.passed_val`: `true` only when every `gates` threshold and `probe_pass_rate_min` check passes on `val`. If `true`, stop iterating and jump to Step 4.
   - `eval.failed_gates`, `eval.val_metrics`, `eval.trunk_regression_deltas`, and `eval.recommendations`: exact gates or probes that missed and any trunk capability regressions.
   - When `--layers`, `--hidden-size`, or `--params` was used, also check `mvm_metadata.json["outpaint"]` for structural kinks:
     - `active_layer_groups`: new interstitial layers should sit in the middle indices of the network (e.g. `[12..17]` on 32L Gemma). If they bunch at the very end near `topology.layers - 1`, your `--layers` ask broke the model's periodic attention cycle — adjust `--layers` to a multiple of the period (Section 3).
     - `slice_widths`, `subspace_gains`, and `spec_kl_after`: if a width slice is narrower than ~180 channels, if `subspace_gains[0]` (the primary specialist slice) was damped below `1.0` (e.g. `0.72`), or if `spec_kl_after` jumped relative to a smaller run, you likely landed on an awkward head-doubling or extra-slice boundary — adjust `--hidden-size` so each slice gets >= 200 channels or step just below the head-doubling threshold (e.g. `d=1856` instead of `2048` on Gemma).
3. **Diagnose and adjust (up to 3–4 runs total):**
   - **Format, JSON, or abstention probe failed:** tighten the wording in `spec.md`, verify `---` closes the last `### Assistant` block, or add one short format example matching the target structure.
   - **`--docs` fact probe missed one of several fields:** inspect `outpaint.autonomous_doc_entries` and `outpaint.self_audit_trace_pct`; merge split fields for that concept into a single bullet/section in `--docs`, or widen `--hidden-size` one architecture-aligned step above native width (Section 2).
   - **Base capability regression (`trunk_regression_deltas` below `-max_regression_pct`):** widen `--hidden-size` one aligned step above native width so new behavior writes into orthogonal channels instead of overwriting trunk weights, or use `--lora --lora-rank 4`.
   - **Benchmark gate missed by ~2–5 points:** emphasize the missing axis in `--optimize-for` and add `--candidates 3` (samples 3 seeds/guidance scales and picks the `val` winner), or add one architecture-aligned depth step (`+6` layers on `gemma`, `+3` on `modernbert`, `+4` or `+8` on `llama`/`olmo`/`qwen`).
   - **Still failing after 3–4 runs:** stop burning GPU, report the best `val_metrics` and remaining `failed_gates` to the user, and ask whether to relax thresholds or move to `--lora --base-model` on a larger trunk.
4. **Run the one-time final `test` audit (~30–50s, no re-synthesis):**
   ```bash
   mvm --eval-dir ./runs/iter1 --eval ./spec.md --eval-split test --json
   ```
   Report both the `val` results and this single held-out `test` result honestly without tuning further on `test`.
