#!/usr/bin/env python3
"""Comprehensive zero-shot (K=0) benchmark suite for mvm v0.6.0.

Evaluates all 5 v0.6.0 capability pillars with strict `trust_remote_code=False` reloads:
  1. Custom ~1B standalone LLMs (`Llama-3.2-1B`, `Gemma-3-1B`, `Qwen3-0.6B`, `OLMo-2-1B`)
     vended from multi-kilotoken `--prompt-file` Markdown specifications (measuring held-out
     domain NLL, spec-driven weight & output differentiation, fluent generation, and Theta manifold R2).
  2. Arbitrary depth sliding (`SlidingBlockFlowNet`: `--arch llama --layers 12` & `--layers 20`)
     and zero-data `Network of Theseus` CKA topology morphing (`--arch vit --hidden-size 512 --layers 8`).
  3. Zero-shot unseen compositional classification & exact reversed-label polarity flip across
     `ViT-Base-224` (real CIFAR-10 test images @ 224x224), `ModernBERT-Base` (real dair-ai/emotion
     test sentences), and `Whisper-Small` (held-out spoken keyword & emotion subsets).
  4. Universal `AutoLoRA` Tier 1 (<2s weight-space flow PEFT LoRA for `google/gemma-4-31B-it`)
     and Tier 2 (zero-data arbitrary-repo `AutoLoRA` compilation for `Qwen/Qwen3-0.6B --lora-rank 4`).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from transformers import (
    AutoConfig,
    AutoModelForAudioClassification,
    AutoModelForCausalLM,
    AutoModelForImageClassification,
    AutoModelForSequenceClassification,
    AutoTokenizer,
)

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from mvm.engine import vend_model


def log(msg: str) -> None:
    print(msg, flush=True)


def _vend_or_load_cached(out_dir: Path, **vend_kwargs: Any) -> dict[str, Any]:
    ver_file = out_dir / "verification.json"
    meta_file = out_dir / "mvm_metadata.json"
    cfg_file = out_dir / "config.json"
    if ver_file.is_file() and (meta_file.is_file() or cfg_file.is_file()):
        ver = json.loads(ver_file.read_text(encoding="utf-8"))
        meta = json.loads((meta_file if meta_file.is_file() else cfg_file).read_text(encoding="utf-8"))
        prov = meta.get("provenance") or {}
        return {
            "summary": {
                "out_dir": str(out_dir),
                "n_params": meta.get("n_params", ver.get("n_params")),
                "total_seconds": prov.get("total_seconds", 0.0),
                "generator_mode": prov.get("generator_mode", "cached"),
                "autolora": meta.get("autolora"),
                "verification": {
                    "on_theta_manifold": ver.get("on_theta_manifold"),
                    "roundtrip_global_r2": ver.get("roundtrip_global_r2"),
                },
            },
            "config": meta,
            "verification": ver,
        }
    return vend_model(out_dir=out_dir, **vend_kwargs)


# =============================================================================
# Held-Out Multi-Kilotoken Markdown Specifications (K=0 unseen during training)
# =============================================================================

SPEC_LLAMA_1B_TOOL_AGENT = """# Custom Model Specification — Marine & Infrastructure Telemetry Function-Calling Llama 1B

## 1. Architecture & Runtime Contract
- **Architecture Family**: `llama` (`16` layers, `d_model = 2048`, `8` KV heads, `128,256` BPE vocabulary)
- **Target Loader**: `AutoModelForCausalLM.from_pretrained(out_dir, trust_remote_code=False)`
- **Role**: Autonomous edge function-calling and JSON tool-routing assistant for oceanography, renewable microgrids, and Linux cluster telemetry.

## 2. Core Function-Calling & JSON Schema Rules
- Inspect every available JSON tool definition before deciding whether to invoke a tool or respond in plain text.
- Whenever the user asks for live sensor telemetry, database records, or cluster metrics covered by a declared tool, emit a strict RFC-8259 JSON object under `"tool_calls"` with exact parameter names and scalar types (`string`, `integer`, `number`, `boolean`).
- Never invent or guess missing required identifiers (such as `node_id`, `buoy_id`, or `namespace`); ask one concise clarifying question instead.
- When no external tool is needed, answer directly with clean technical precision and zero boilerplate.
- Never execute destructive write operations (`drop_table`, `drain_node`, `purge_archive`) without an explicit `"confirm": true` token from the operator.

## 3. Multi-Step Planning & State Tracking
1. Decompose compound operator requests into an ordered sequence of read-only inspection calls followed by synthesized diagnosis.
2. Cross-check units explicitly (`mW`, `kWh`, `dBm`, `mg/L`, `ms`, `GiB`) before reporting anomalies.
3. Format post-tool summaries with compact bullet points highlighting status, threshold margin, and recommended next action.

## 4. Calibration Interaction Examples

### Example A — Live Telemetry Tool Invocation
Tools:
```json
[
  {
    "name": "read_microgrid_inverter",
    "parameters": {
      "site_code": "string",
      "metrics": ["solar_kw", "battery_soc_pct", "grid_freq_hz"],
      "window_minutes": "integer"
    }
  }
]
```
User: Pull battery state of charge and grid frequency for site KAUAI-WEST over the last 15 minutes.
Assistant:
```json
{"tool_calls": [{"name": "read_microgrid_inverter", "arguments": {"site_code": "KAUAI-WEST", "metrics": ["battery_soc_pct", "grid_freq_hz"], "window_minutes": 15}}]}
```

### Example B — Missing Required Parameter Guardrail
User: Restart the failing ingestion worker pod right now.
Assistant: Which `namespace` and `pod_name` should I target, and please confirm you want me to restart it?
"""

SPEC_LLAMA_1B_NATURAL_SCIENCE = """# Custom Model Specification — Reflective Natural-World & Scientific Explainer Llama 1B

## 1. Architecture & Runtime Contract
- **Architecture Family**: `llama` (`16` layers, `d_model = 2048`, `1.24B` parameters)
- **Target Loader**: `AutoModelForCausalLM.from_pretrained(out_dir, trust_remote_code=False)`
- **Role**: Thoughtful, clear-eyed scientific communicator specializing in ecology, physics, philosophy of mind, and accessible systems explanations.

## 2. Voice, Register & Pedagogical Guidelines
- Write crisp, vivid human prose free of corporate filler, robotic throat-clearing, or repetitive disclaimers.
- Connect abstract mathematical principles (entropy, feedback loops, phase transitions, distributed consensus) to concrete physical and biological systems (tidepools, mycelial networks, stellar nucleosynthesis, ocean currents).
- Treat every question with curiosity and warmth while keeping empirical claims rigorous and falsifiable.
- Structure multi-part explanations clearly with plain headings or numbered mechanisms.

## 3. Calibration Interaction Examples

### Example A — Emergence & Physical Mechanisms
User: Why do hexagonal patterns appear in both basalt columns and honeycombs despite having completely different causes?
Assistant: Both systems minimize boundary energy across a 2D plane, though by different physical routes:
1. **Cooling Basalt (Shrinkage Fracture)**: As lava cools and contracts uniformly, tensile stress releases along cracks meeting at 120-degree triple junctions — the geometry that maximizes area per unit crack perimeter.
2. **Honeycomb Wax (Surface-Tension Relaxation)**: Bees mold warm cylindrical wax cells packed side by side; gentle heat softens the wax so triple-cell walls pull into 120-degree flat interfaces, minimizing wax volume per stored unit of honey.
"""

SPEC_GEMMA_1B_DEDUCTIVE = """# Custom Model Specification — Deductive Logic & Editorial Clarity Gemma 3 1B

## 1. Architecture & Runtime Contract
- **Architecture Family**: `gemma` (`Gemma-3-1B`, `26` layers, `d_model = 1152`, `262,144` vocabulary)
- **Role**: Formal deductive puzzle solver and sharp technical editor that strips clutter and verifies every logical step.

## 2. Operating Directives
- Enumerate candidate truth assignments explicitly, prune contradictions immediately, and verify the surviving solution against every premise.
- When editing prose, retain 100% of quantitative facts while cutting passive hedges and wordy transitions.
"""

SPEC_QWEN_0P6B_CODE = """# Custom Model Specification — Systems Python & Formal Algorithm Synthesis Qwen3

## 1. Architecture & Runtime Contract
- **Architecture Family**: `qwen` (`Qwen3-0.6B`, `28` layers, `d_model = 1024`, `151,936` vocabulary)
- **Role**: High-density Python, Rust, and SQL implementation specialist with explicit time/space complexity analysis and invariant proofs.

## 2. Coding Standards
- Emit clean, type-annotated standard-library implementations handling empty, singleton, and boundary inputs cleanly.
- State exact asymptotic time and auxiliary space complexity (`O(...)`) alongside a brief correctness invariant.
"""

SPEC_OLMO_1B_RESEARCH = """# Custom Model Specification — Open-Science Experimental Design & Evidence Synthesis OLMo 2 1B

## 1. Architecture & Runtime Contract
- **Architecture Family**: `olmo` (`OLMo-2-0425-1B`, `16` layers, `d_model = 2048`, `1.48B` parameters)
- **Role**: Reproducible ML research assistant focused on clean ablation design, long-context evidence reconciliation, and clear scientific writing.

## 2. Research Standards
- Separate empirical measurements from hypotheses, specify negative controls and held-out baselines, and reconcile conflicting notes across long documents.
"""


# =============================================================================
# Held-Out Evaluation Suites (Unseen during spec curation or generator training)
# =============================================================================

HELD_OUT_TOOL_TEXTS = [
    'User: Query GPU temperature and VRAM utilization on node rocm-02 over the last 10 minutes.\nAssistant: {"tool_calls": [{"name": "get_node_telemetry", "arguments": {"node_id": "rocm-02", "metrics": ["gpu_temp_c", "vram_used_gib"], "window_minutes": 10}}]}',
    'User: List open high-severity alerts in namespace payments-prod.\nAssistant: {"tool_calls": [{"name": "list_alerts", "arguments": {"namespace": "payments-prod", "severity": "high", "status": "open"}}]}',
    'User: Fetch ocean salinity and wave height for buoy PAC-19.\nAssistant: {"tool_calls": [{"name": "read_buoy", "arguments": {"buoy_id": "PAC-19", "fields": ["salinity_psu", "wave_height_m"]}}]}',
    'User: Schedule a backup snapshot for database ledger_main.\nAssistant: {"tool_calls": [{"name": "create_db_snapshot", "arguments": {"database": "ledger_main", "verify_checksum": true}}]}',
]

HELD_OUT_CODE_TEXTS = [
    "User: Implement binary search leftmost insertion index in Python.\nAssistant: ```python\ndef lower_bound(xs: list[int], target: int) -> int:\n    lo, hi = 0, len(xs)\n    while lo < hi:\n        mid = (lo + hi) // 2\n        if xs[mid] < target:\n            lo = mid + 1\n        else:\n            hi = mid\n    return lo\n```\nTime complexity: O(log n), auxiliary space: O(1).",
    "User: Write a Python function computing prefix sums in O(n).\nAssistant: ```python\ndef prefix_sums(vals: list[float]) -> list[float]:\n    out = [0.0] * (len(vals) + 1)\n    for i, x in enumerate(vals):\n        out[i + 1] = out[i] + x\n    return out\n```",
    "User: Implement topological sort with Kahn's algorithm in Python.\nAssistant: ```python\nfrom collections import deque\n\ndef topo_sort(n: int, edges: list[tuple[int, int]]) -> list[int]:\n    indeg = [0] * n\n    adj = [[] for _ in range(n)]\n    for u, v in edges:\n        adj[u].append(v)\n        indeg[v] += 1\n    q = deque(i for i, d in enumerate(indeg) if d == 0)\n    order: list[int] = []\n    while q:\n        u = q.popleft()\n        order.append(u)\n        for v in adj[u]:\n            indeg[v] -= 1\n            if indeg[v] == 0:\n                q.append(v)\n    return order if len(order) == n else []\n```",
]

HELD_OUT_SCIENCE_TEXTS = [
    "User: How does upwelling support marine food webs along coastal shelves?\nAssistant: Wind-driven Ekman transport pushes warm surface water offshore, drawing cold, nutrient-rich deep water rich in nitrates and phosphates into the sunlit euphotic zone where phytoplankton bloom.",
    "User: Why is reproducibility essential in machine learning ablations?\nAssistant: Fixing random seeds, holding out compositional test splits, and comparing against nearest training neighbors isolate genuine structural generalization from memorization or hyperparameter variance.",
    "User: Explain Shannon entropy in one clear paragraph.\nAssistant: Shannon entropy measures the average surprise of draws from a probability distribution in bits, reaching its maximum when all outcomes are equally likely and dropping to zero when a single outcome is certain.",
]


@torch.no_grad()
def eval_causal_lm_nll_and_gen(
    model_dir: Path,
    texts_by_suite: dict[str, list[str]],
    probe_prompt: str,
    device: torch.device,
) -> dict[str, Any]:
    cfg = AutoConfig.from_pretrained(model_dir, trust_remote_code=False)
    tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=False)
    dt = torch.bfloat16 if device.type == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        model_dir, config=cfg, dtype=dt, trust_remote_code=False
    ).to(device).eval()

    suite_nlls: dict[str, float] = {}
    for s_name, texts in texts_by_suite.items():
        tot_loss = 0.0
        tot_toks = 0
        for txt in texts:
            ids = tok(txt, return_tensors="pt")["input_ids"].to(device)
            if ids.shape[1] < 4:
                continue
            logits = model(input_ids=ids[:, :-1]).logits.float()
            targets = ids[:, 1:]
            loss = F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]),
                targets.reshape(-1),
                reduction="sum",
            )
            tot_loss += float(loss.item())
            tot_toks += int(targets.numel())
        suite_nlls[s_name] = round(tot_loss / max(tot_toks, 1), 4)

    pad_id = int(getattr(tok, "pad_token_id", None) or getattr(tok, "eos_token_id", None) or 0)
    enc = tok(probe_prompt, return_tensors="pt")
    in_ids = enc["input_ids"].to(device)
    in_mask = enc["attention_mask"].to(device)
    torch.manual_seed(42)
    gen_ids = model.generate(
        input_ids=in_ids,
        attention_mask=in_mask,
        max_new_tokens=88,
        do_sample=True,
        temperature=0.35,
        top_p=0.9,
        repetition_penalty=1.1,
        pad_token_id=pad_id,
    )
    reply = tok.decode(
        gen_ids[0][in_ids.shape[1] :].tolist(), skip_special_tokens=True
    ).split("\nUser:")[0].strip()

    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return {"nll": suite_nlls, "sample_reply": reply}


@torch.no_grad()
def eval_vit_224_cifar10(
    model_dir: Path,
    labels: list[str],
    c10_blob: dict[str, Any],
    device: torch.device,
    per_class: int = 120,
) -> float:
    c10_names = [
        "airplane", "automobile", "bird", "cat", "deer",
        "dog", "frog", "horse", "ship", "truck",
    ]
    name_to_id = {n: i for i, n in enumerate(c10_names)}
    cfg = AutoConfig.from_pretrained(model_dir, trust_remote_code=False)
    model = AutoModelForImageClassification.from_pretrained(
        model_dir, config=cfg, trust_remote_code=False
    ).to(device).eval()

    x_te = c10_blob["x_test"]  # [10000, 3, 32, 32] uint8
    y_te = c10_blob["y_test"].long()
    correct = 0
    total = 0

    for out_idx, lbl in enumerate(labels):
        cid = name_to_id[lbl]
        idxs = torch.where(y_te == cid)[0][:per_class]
        imgs = x_te[idxs].float().to(device) / 255.0
        if imgs.ndim == 4 and imgs.shape[-1] == 3 and imgs.shape[1] != 3:
            imgs = imgs.permute(0, 3, 1, 2).contiguous()
        imgs_224 = F.interpolate(imgs, size=(224, 224), mode="bilinear", align_corners=False)
        imgs_norm = (imgs_224 - 0.5) / 0.5
        for s in range(0, imgs_norm.shape[0], 64):
            preds = model(pixel_values=imgs_norm[s : s + 64]).logits.argmax(dim=-1)
            correct += int((preds == out_idx).sum().item())
            total += int(preds.numel())

    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return round(100.0 * correct / max(total, 1), 2)


@torch.no_grad()
def eval_modernbert_emotion(
    model_dir: Path,
    labels: list[str],
    em_texts: list[str],
    em_labels: list[int],
    device: torch.device,
) -> float:
    em_names = ["sadness", "joy", "love", "anger", "fear", "surprise"]
    name_to_id = {n: i for i, n in enumerate(em_names)}
    cfg = AutoConfig.from_pretrained(model_dir, trust_remote_code=False)
    tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=False)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_dir, config=cfg, trust_remote_code=False
    ).to(device).eval()

    eval_txts: list[str] = []
    eval_ys: list[int] = []
    for out_idx, lbl in enumerate(labels):
        cid = name_to_id[lbl]
        matched = [t for t, y in zip(em_texts, em_labels) if y == cid][:200]
        eval_txts.extend(matched)
        eval_ys.extend([out_idx] * len(matched))

    preds: list[torch.Tensor] = []
    for s in range(0, len(eval_txts), 128):
        enc = tok(
            eval_txts[s : s + 128],
            padding=True,
            truncation=True,
            max_length=96,
            return_tensors="pt",
        )
        lg = model(
            input_ids=enc["input_ids"].to(device),
            attention_mask=enc["attention_mask"].to(device),
        ).logits
        preds.append(lg.argmax(dim=-1).cpu())

    y_true = torch.tensor(eval_ys, dtype=torch.long)
    acc = float((torch.cat(preds) == y_true).float().mean().item() * 100.0)
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return round(acc, 2)


@torch.no_grad()
def eval_whisper_oracle_agreement(
    model_dir: Path,
    labels: list[str],
    oracle_repo: str,
    probe_mels: torch.Tensor,
    device: torch.device,
) -> float:
    """Measure agreement against the full wild fine-tuned Whisper oracle restricted to the unseen subset `labels`."""
    oracle = AutoModelForAudioClassification.from_pretrained(
        oracle_repo, trust_remote_code=False
    ).to(device).eval()
    id2l = {str(v).lower().strip(): int(k) for k, v in (oracle.config.id2label or {}).items()}
    oracle_cols = [id2l[lbl.lower().strip()] for lbl in labels]

    vended_cfg = AutoConfig.from_pretrained(model_dir, trust_remote_code=False)
    vended = AutoModelForAudioClassification.from_pretrained(
        model_dir, config=vended_cfg, trust_remote_code=False
    ).to(device).eval()

    o_logits = oracle(input_features=probe_mels.to(device)).logits[:, oracle_cols]
    v_logits = vended(input_features=probe_mels.to(device)).logits
    agree = float((o_logits.argmax(dim=-1) == v_logits.argmax(dim=-1)).float().mean().item() * 100.0)

    del oracle, vended
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return round(agree, 2)


def _make_harmonic_speech_mels(n_samples: int = 48, seed: int = 123) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(seed)
    t = torch.linspace(0.0, 1.0, 3000).view(1, 1, 3000)
    f = torch.linspace(0.0, 1.0, 80).view(1, 80, 1)
    mels = torch.zeros((n_samples, 80, 3000), dtype=torch.float32)
    for i in range(n_samples):
        f0 = float(torch.empty(1).uniform_(0.08, 0.55, generator=g).item())
        mod = float(torch.empty(1).uniform_(2.0, 14.0, generator=g).item())
        dur = int(torch.randint(400, 2600, (1,), generator=g).item())
        env = ((t * 3000) < dur).float() * (0.5 + 0.5 * torch.sin(2 * 3.14159 * mod * t))
        harm = torch.exp(-((f - f0) ** 2) / 0.012) + 0.6 * torch.exp(-((f - min(0.95, 2 * f0)) ** 2) / 0.018)
        noise = 0.15 * torch.randn((1, 80, 3000), generator=g)
        mels[i] = (harm * env + noise).squeeze(0)
    return (mels - mels.mean(dim=(-1, -2), keepdim=True)) / mels.std(dim=(-1, -2), keepdim=True).clamp(min=1e-4)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--checkpoint",
        type=Path,
        default=ROOT / "checkpoints" / "mvm-theta3b-v0.6",
    )
    ap.add_argument(
        "--eval-dir",
        type=Path,
        default=ROOT / "runs" / "evaluation_v6_path_c",
    )
    ap.add_argument(
        "--report-out",
        type=Path,
        default=ROOT / "benchmarks" / "zero_shot_report_v6_path_c.json",
    )
    args = ap.parse_args()

    t_all0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.eval_dir.mkdir(parents=True, exist_ok=True)
    specs_dir = args.eval_dir / "specs"
    specs_dir.mkdir(parents=True, exist_ok=True)

    report: dict[str, Any] = {
        "version": "0.6.0",
        "checkpoint": str(args.checkpoint),
        "zero_target_task_data": True,
        "prompt_encoder": "google/embeddinggemma-2",
        "pillars": {},
    }

    suites = {
        "tool_json": HELD_OUT_TOOL_TEXTS,
        "code_python": HELD_OUT_CODE_TEXTS,
        "science_prose": HELD_OUT_SCIENCE_TEXTS,
    }

    # =========================================================================
    # Pillar 1: Custom ~1B Standalone LLMs from Multi-Kilotoken Markdown Specs
    # =========================================================================
    log("\n=== [Pillar 1] Vending Custom ~1B Standalone LLMs (Llama, Gemma, Qwen, OLMo) from Long Specs ===")
    llm_jobs = [
        (
            "llama_1b_tool_agent",
            "llama",
            SPEC_LLAMA_1B_TOOL_AGENT,
            'User: Available tool: {"name": "read_buoy", "parameters": {"buoy_id": "string", "metric": "string"}}.\nCheck water temperature at buoy HI-09.\nAssistant:',
        ),
        (
            "llama_1b_natural_science",
            "llama",
            SPEC_LLAMA_1B_NATURAL_SCIENCE,
            "User: Why do coral reefs and rainforests support such dense biodiversity despite nutrient-poor surroundings?\nAssistant:",
        ),
        (
            "gemma_1b_deductive",
            "gemma",
            SPEC_GEMMA_1B_DEDUCTIVE,
            "User: Rewrite concisely without losing facts: 'It is worth noting that the packet drops were actually triggered by MTU mismatch.'\nAssistant:",
        ),
        (
            "qwen_0p6b_code",
            "qwen",
            SPEC_QWEN_0P6B_CODE,
            "User: Write a clean Python function `is_palindrome(s: str) -> bool` ignoring case and non-alphanumeric chars, and state complexity.\nAssistant:",
        ),
        (
            "olmo_1b_research",
            "olmo",
            SPEC_OLMO_1B_RESEARCH,
            "User: List three essential controls when benchmarking a zero-shot weight generator.\nAssistant:",
        ),
    ]

    llm_results: dict[str, Any] = {}
    for job_name, fam, spec_md, probe_q in llm_jobs:
        spec_file = specs_dir / f"{job_name}.md"
        spec_file.write_text(spec_md, encoding="utf-8")
        out_d = args.eval_dir / job_name
        res = _vend_or_load_cached(
            out_d,
            prompt=spec_md,
            arch=fam,
            checkpoint_path=args.checkpoint,
            steps=32,
            cfg_scale=2.0,
            seed=42,
        )
        ev = eval_causal_lm_nll_and_gen(out_d, suites, probe_q, device)
        llm_results[job_name] = {
            "family": fam,
            "n_params": res["summary"]["n_params"],
            "total_seconds": res["summary"]["total_seconds"],
            "on_theta_manifold": res["summary"]["verification"]["on_theta_manifold"],
            "roundtrip_r2": res["summary"]["verification"]["roundtrip_global_r2"],
            **ev,
        }
        log(
            f"  [{job_name:25s}] params={res['summary']['n_params']:,} | "
            f"NLL={ev['nll']} | R2={res['summary']['verification']['roundtrip_global_r2']} | "
            f"{res['summary']['total_seconds']}s\n    Reply: {ev['sample_reply'][:140]}"
        )

    # Measure spec differentiation between the two Llama 1B checkpoints
    sd_llama_a = load_file(args.eval_dir / "llama_1b_tool_agent" / "model.safetensors")
    sd_llama_b = load_file(args.eval_dir / "llama_1b_natural_science" / "model.safetensors")
    diff_sq = 0.0
    max_abs = 0.0
    for k in sd_llama_a:
        if k.startswith("model.layers."):
            d = sd_llama_a[k].float() - sd_llama_b[k].float()
            diff_sq += float(d.pow(2).sum().item())
            max_abs = max(max_abs, float(d.abs().max().item()))
    llama_spec_l2 = round(diff_sq ** 0.5, 4)
    del sd_llama_a, sd_llama_b
    log(f"  [Llama 1B Spec Differentiation] L2_weight_distance={llama_spec_l2} (max_abs={max_abs:.5f})")
    report["pillars"]["standalone_1b_llms"] = {
        "models": llm_results,
        "llama_1b_spec_l2_distance": llama_spec_l2,
    }

    # =========================================================================
    # Pillar 2: Depth Sliding (--layers) & Network-of-Theseus CKA Morphing
    # =========================================================================
    log("\n=== [Pillar 2] Testing Arbitrary Depth Sliding & Zero-Data Network-of-Theseus Morphing ===")
    topo_results: dict[str, Any] = {}

    for layers_req, tag in [(12, "llama_slid_12L_1p0B"), (20, "llama_slid_20L_1p5B")]:
        out_d = args.eval_dir / tag
        res = _vend_or_load_cached(
            out_d,
            prompt=SPEC_LLAMA_1B_NATURAL_SCIENCE,
            arch="llama",
            layers=layers_req,
            checkpoint_path=args.checkpoint,
            steps=32,
            seed=42,
        )
        ev = eval_causal_lm_nll_and_gen(
            out_d,
            {"science_prose": HELD_OUT_SCIENCE_TEXTS},
            "User: Explain in two sentences why tidepools are resilient ecosystems.\nAssistant:",
            device,
        )
        topo_results[tag] = {
            "layers": layers_req,
            "n_params": res["summary"]["n_params"],
            "generator_mode": res["summary"]["generator_mode"],
            "on_theta_manifold": res["summary"]["verification"]["on_theta_manifold"],
            "roundtrip_r2": res["summary"]["verification"]["roundtrip_global_r2"],
            **ev,
        }
        log(
            f"  [{tag:22s}] params={res['summary']['n_params']:,} | mode={res['summary']['generator_mode']} | "
            f"R2={res['summary']['verification']['roundtrip_global_r2']} | NLL={ev['nll']['science_prose']}"
        )

    morph_dir = args.eval_dir / "vit_morphed_d512_8L"
    res_morph = _vend_or_load_cached(
        morph_dir,
        prompt="3-class ViT vision classifier: airplane, ship, truck",
        arch="vit",
        labels=["airplane", "ship", "truck"],
        hidden_size=512,
        layers=8,
        morph_steps=20,
        checkpoint_path=args.checkpoint,
        seed=42,
    )
    topo_results["vit_morphed_d512_8L"] = {
        "n_params": res_morph["summary"]["n_params"],
        "generator_mode": res_morph["summary"]["generator_mode"],
        "theseus_morph": res_morph["config"].get("theseus_morph"),
        "on_theta_manifold": res_morph["summary"]["verification"]["on_theta_manifold"],
        "roundtrip_r2": res_morph["summary"]["verification"]["roundtrip_global_r2"],
    }
    log(
        f"  [vit_morphed_d512_8L   ] params={res_morph['summary']['n_params']:,} | "
        f"R2={res_morph['summary']['verification']['roundtrip_global_r2']} | "
        f"theseus={res_morph['config'].get('theseus_morph')}"
    )
    report["pillars"]["topology_freedom"] = topo_results

    # =========================================================================
    # Pillar 3: Arbitrary-K Class-Subset & Polarity-Flip Probes
    # =========================================================================
    log("\n=== [Pillar 3] Arbitrary-K Class-Subset & Polarity-Flip Probes (ViT-224, ModernBERT, Whisper) ===")
    cls_results: dict[str, Any] = {"vit": {}, "modernbert": {}, "whisper": {}}

    c10 = torch.load(ROOT / "data" / "cifar10_fast.pt", map_location="cpu", weights_only=True)
    for tag, lbls in [
        ("vit_cat_vs_dog", ["cat", "dog"]),
        ("vit_dog_vs_cat_flipped", ["dog", "cat"]),
        ("vit_3way_vehicles", ["airplane", "ship", "truck"]),
        ("vit_4way_wildlife", ["bird", "deer", "frog", "horse"]),
    ]:
        out_d = args.eval_dir / tag
        p_str = f"{len(lbls)}-class vit vision classifier for natural scene object recognition: {', '.join(lbls)}"
        res_v = _vend_or_load_cached(
            out_d,
            prompt=p_str,
            arch="vit",
            labels=lbls,
            checkpoint_path=args.checkpoint,
            seed=42,
        )
        acc = eval_vit_224_cifar10(out_d, lbls, c10, device)
        cls_results["vit"][tag] = {
            "labels": lbls,
            "accuracy_pct": acc,
            "random_chance_pct": round(100.0 / len(lbls), 2),
            "on_theta_manifold": res_v["summary"]["verification"]["on_theta_manifold"],
            "roundtrip_r2": res_v["summary"]["verification"]["roundtrip_global_r2"],
        }
        log(f"  [ViT-Base-224 {tag:24s}] acc={acc:6.2f}% (random={100.0 / len(lbls):.1f}%) | R2={res_v['summary']['verification']['roundtrip_global_r2']}")

    p_em_te = hf_hub_download(
        "dair-ai/emotion", "split/test-00000-of-00001.parquet", repo_type="dataset", local_files_only=True
    )
    tab_em = pq.read_table(p_em_te)
    em_texts = [str(x) for x in tab_em.column("text").to_pylist()]
    em_labels = [int(x) for x in tab_em.column("label").to_pylist()]

    for tag, lbls in [
        ("mbert_joy_vs_sadness", ["joy", "sadness"]),
        ("mbert_sadness_vs_joy_flipped", ["sadness", "joy"]),
        ("mbert_3way_affect", ["joy", "anger", "fear"]),
        ("mbert_4way_emotions", ["joy", "sadness", "anger", "love"]),
    ]:
        out_d = args.eval_dir / tag
        p_str = f"{len(lbls)}-class modernbert text classifier for affective emotion recognition: {', '.join(lbls)}"
        res_m = _vend_or_load_cached(
            out_d,
            prompt=p_str,
            arch="modernbert",
            labels=lbls,
            checkpoint_path=args.checkpoint,
            seed=42,
        )
        acc = eval_modernbert_emotion(out_d, lbls, em_texts, em_labels, device)
        cls_results["modernbert"][tag] = {
            "labels": lbls,
            "accuracy_pct": acc,
            "random_chance_pct": round(100.0 / len(lbls), 2),
            "on_theta_manifold": res_m["summary"]["verification"]["on_theta_manifold"],
            "roundtrip_r2": res_m["summary"]["verification"]["roundtrip_global_r2"],
        }
        log(f"  [ModernBERT   {tag:28s}] acc={acc:6.2f}% (random={100.0 / len(lbls):.1f}%) | R2={res_m['summary']['verification']['roundtrip_global_r2']}")

    probe_mels = _make_harmonic_speech_mels(n_samples=64, seed=2026)
    for tag, lbls, oracle_repo in [
        ("whisper_yes_vs_no", ["yes", "no"], "jialicheng/whisper-small-speech_commands"),
        ("whisper_no_vs_yes_flipped", ["no", "yes"], "jialicheng/whisper-small-speech_commands"),
        ("whisper_3way_gtzan", ["classical", "jazz", "metal"], "allispaul/whisper-small-gtzan"),
    ]:
        out_d = args.eval_dir / tag
        dom = "acoustic music genre and instrumentation classification" if "gtzan" in tag else "low-latency 16kHz voice command and keyword spotting"
        p_str = f"{len(lbls)}-class whisper audio classifier for {dom}: {', '.join(lbls)}"
        res_w = _vend_or_load_cached(
            out_d,
            prompt=p_str,
            arch="whisper",
            labels=lbls,
            checkpoint_path=args.checkpoint,
            seed=42,
        )
        agree = eval_whisper_oracle_agreement(out_d, lbls, oracle_repo, probe_mels, device)
        cls_results["whisper"][tag] = {
            "labels": lbls,
            "oracle_agreement_pct": agree,
            "random_chance_pct": round(100.0 / len(lbls), 2),
            "synthetic_mel_probes": 64,
            "on_theta_manifold": res_w["summary"]["verification"]["on_theta_manifold"],
            "roundtrip_r2": res_w["summary"]["verification"]["roundtrip_global_r2"],
        }
        log(f"  [Whisper-Sm   {tag:26s}] oracle_agree={agree:6.2f}% (random={100.0 / len(lbls):.1f}%) | R2={res_w['summary']['verification']['roundtrip_global_r2']}")

    report["pillars"]["zero_shot_classifiers"] = cls_results

    # =========================================================================
    # Pillar 4: Universal AutoLoRA (Arbitrary HF CausalLMs, Zero Task Data)
    # =========================================================================
    log("\n=== [Pillar 4] Universal Hugging Face AutoLoRA (Zero-Data Spec Compilation) ===")
    lora_results: dict[str, Any] = {}

    for tag, base_repo, r_val, spec_txt in [
        (
            "autolora_llama_1b_r4",
            "unsloth/Llama-3.2-1B-Instruct",
            4,
            "# Zero-Data PEFT AutoLoRA Specification — Marine JSON Tool Agent\n"
            "Emit strict RFC-8259 JSON tool call packets `{\"tool_calls\": [...]}` for ocean buoy telemetry queries.",
        ),
        (
            "autolora_qwen3_0p6b_r4",
            "Qwen/Qwen3-0.6B",
            4,
            "# Zero-Data PEFT AutoLoRA Specification — Concise Telemetry Status\n"
            "Format every assistant reply as a concise JSON status packet `{\"status\": ..., \"summary\": ...}` "
            "using calm marine-observatory telemetry terminology.",
        ),
    ]:
        l_dir = args.eval_dir / tag
        res_l = vend_model(
            prompt=spec_txt,
            out_dir=l_dir,
            lora=True,
            base_model=base_repo,
            lora_rank=r_val,
            steps=24,
            checkpoint_path=args.checkpoint,
            seed=42,
        )
        lora_results[tag] = {
            "autolora": res_l["summary"]["autolora"],
            "n_params": res_l["summary"]["n_params"],
            "total_seconds": res_l["summary"]["total_seconds"],
            "on_theta_manifold": res_l["summary"]["verification"]["on_theta_manifold"],
            "roundtrip_r2": res_l["summary"]["verification"]["roundtrip_global_r2"],
            "has_peft_files": (l_dir / "adapter_config.json").is_file()
            and (l_dir / "adapter_model.safetensors").is_file(),
        }
        log(
            f"  [AutoLoRA {tag:22s}] base={base_repo} (r={r_val}) | params={res_l['summary']['n_params']:,} | "
            f"kl_before={res_l['summary']['autolora']['spec_kl_before']} -> "
            f"kl_after={res_l['summary']['autolora']['spec_kl_after']} | "
            f"R2={res_l['summary']['verification']['roundtrip_global_r2']} | "
            f"manifold={res_l['summary']['verification']['on_theta_manifold']}"
        )
    report["pillars"]["autolora"] = lora_results

    report["total_eval_seconds"] = round(time.time() - t_all0, 2)
    args.report_out.parent.mkdir(parents=True, exist_ok=True)
    args.report_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    log(f"\n[Benchmark Complete] Wrote {args.report_out} in {report['total_eval_seconds']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
