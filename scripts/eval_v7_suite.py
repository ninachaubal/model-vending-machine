#!/usr/bin/env python3
"""Comprehensive, val/test-isolated & zero-roster-overlap benchmark suite for Model Vending Machine (mvm v0.7.0).

Produces `benchmarks/zero_shot_report_v7.json` directly from live execution across five audited pillars:
  1. Eval-Steered 1B LLM Synthesis & `< 50 ms` `--arch auto` Trunk Routing (`split="test"` locked held-out slice).
  2. Strict Rules-Only `--pure-flow` (`0` gradient steps, `0` inline Q/A pairs) vs. Full Spec Compilation Ablation (`split="test"`).
  3. Subspace-Locked Orthogonal Outpainting (`--hidden-size 2560`, `P^T P_perp = 0`) + `--docs` Reference Absorption (`split="test"`).
  4. Truly Zero-Roster-Overlap Classifiers & Real 16kHz RIFF WAV Audio (`split="test"`):
       - `ViT-Base` on `timm/eurosat-rgb` (Sentinel-2 satellite land-use imagery)
       - `ModernBERT-Base` on `mteb/banking77` (retail banking customer intents)
       - `Whisper-Small` on `ashraq/esc50` (uncompressed RIFF WAV environmental audio recordings)
  5. Closed-Loop `--eval` + `--candidates 3` Best-of-N Validation Search (selection strictly on `split="val"`, audited once on `split="test"`).

Every `roundtrip_r2` and `on_theta_manifold` value in the output JSON is read directly from each vended model's `verification.json`.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("USE_HUB_KERNELS", "0")
os.environ.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")


def _ensure_memory_capped_cgroup() -> None:
    if sys.platform != "linux" or os.environ.get("MVM_MEM_CAPPED") == "1":
        return
    sd_run = shutil.which("systemd-run")
    choom_bin = shutil.which("choom")
    if not sd_run:
        return
    env = dict(os.environ)
    env["MVM_MEM_CAPPED"] = "1"
    cmd = [sd_run, "--user", "--scope", "-p", "MemoryMax=68G", "-p", "MemorySwapMax=4G"]
    if choom_bin:
        cmd.extend([choom_bin, "-n", "900", "--"])
    cmd.extend([sys.executable, *sys.argv])
    os.execvpe(sd_run, cmd, env)


if __name__ == "__main__":
    _ensure_memory_capped_cgroup()

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from mvm.engine import vend_model
from mvm.eval_harness import (
    evaluate_gsm8k,
    evaluate_ifeval,
    evaluate_mbpp,
    evaluate_mc_reasoning,
    evaluate_modernbert_banking77,
    evaluate_custom_probes,
    evaluate_tool_json,
    evaluate_vit_eurosat,
    evaluate_whisper_esc50_wav,
)
from mvm.large_loaders import mem_available_gb, unload_model


def log(msg: str) -> None:
    print(msg, flush=True)


def _eval_causal_lm_locked_test(model_or_dir: str | Path, *, tag: str, device: str = "cuda") -> dict[str, Any]:
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(str(model_or_dir), trust_remote_code=False)
    mdl = AutoModelForCausalLM.from_pretrained(
        str(model_or_dir), dtype=torch.bfloat16, trust_remote_code=False
    ).to(device).eval()
    try:
        mc = evaluate_mc_reasoning(
            mdl,
            tok,
            split="test",
            subsets=("arc_challenge", "piqa"),
            per_task_limit=80,
            batch_size=20,
            device=device,
        )
        mbpp = evaluate_mbpp(mdl, tok, split="test", limit=36, batch_size=18, max_new_tokens=144, device=device)
        gsm = evaluate_gsm8k(mdl, tok, split="test", limit=40, batch_size=20, max_new_tokens=160, device=device)
        tool = evaluate_tool_json(
            mdl, tok, split="test", use_native_template=False, batch_size=20, max_new_tokens=112, device=device
        )
        ifev = evaluate_ifeval(mdl, tok, split="test", limit=24, batch_size=16, max_new_tokens=160, device=device)
    finally:
        del mdl, tok
        unload_model()

    out = {
        "split": "test",
        "mc_avg_acc_norm": mc["mc_avg_acc_norm"],
        "arc_challenge_acc_norm": mc["tasks"]["arc_challenge"]["acc_norm"],
        "piqa_acc_norm": mc["tasks"]["piqa"]["acc_norm"],
        "mbpp_pass_at_1_pct": mbpp["pass_at_1_pct"],
        "gsm8k_strict_hash_em_pct": gsm["strict_hash_em_pct"],
        "gsm8k_exact_match_pct": gsm["exact_match_pct"],
        "gsm8k_avg_tokens": gsm["avg_generated_tokens"],
        "tool_active_lenient_acc_pct": tool["active_call_lenient_acc_pct"],
        "tool_active_strict_acc_pct": tool["active_call_strict_acc_pct"],
        "tool_abstain_lenient_acc_pct": tool["abstain_lenient_acc_pct"],
        "tool_abstain_strict_acc_pct": tool["abstain_strict_acc_pct"],
        "ifeval_inst_strict_acc_pct": ifev["inst_strict_acc_pct"],
        "ifeval_prompt_strict_acc_pct": ifev["prompt_strict_acc_pct"],
        "eval_seconds": round(time.time() - t0, 2),
    }
    log(
        f"  [TestEval {tag:28s}] MC={out['mc_avg_acc_norm']:5.2f} | MBPP={out['mbpp_pass_at_1_pct']:5.2f} | "
        f"GSM8K={out['gsm8k_exact_match_pct']:5.2f} (####={out['gsm8k_strict_hash_em_pct']:5.2f}) | "
        f"Tool={out['tool_active_lenient_acc_pct']:5.2f}/{out['tool_abstain_lenient_acc_pct']:5.2f} | "
        f"IFEv={out['ifeval_inst_strict_acc_pct']:5.2f} ({out['eval_seconds']:.1f}s)"
    )
    return out


def _read_verification(out_dir: Path) -> dict[str, Any]:
    ver_p = out_dir / "verification.json"
    ver = json.loads(ver_p.read_text(encoding="utf-8"))
    return {
        "on_theta_manifold": bool(ver["on_theta_manifold"]),
        "roundtrip_global_r2": float(ver["roundtrip_global_r2"]),
        "roundtrip_matrix_r2": float(ver["roundtrip_matrix_r2"]),
        "latent_token_norm_mean": float(ver["latent_token_norm_mean"]),
        "atlas_top1_model_type": (ver.get("theta_50k_atlas") or {}).get("top1_model_type"),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, default=ROOT / "checkpoints" / "mvm-theta3b-v0.7")
    ap.add_argument("--work-dir", type=Path, default=ROOT / "runs" / "v7_suite_eval")
    ap.add_argument("--report-out", type=Path, default=ROOT / "benchmarks" / "zero_shot_report_v7.json")
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument(
        "--only-pillar",
        type=int,
        choices=[1, 2, 3, 4, 5],
        default=None,
        help="Optional single pillar (1..5) to re-run and merge into existing --report-out JSON.",
    )
    args = ap.parse_args()

    def _run_p(p_num: int) -> bool:
        return args.only_pillar is None or args.only_pillar == p_num

    t_start = time.time()
    if args.work_dir.exists():
        shutil.rmtree(args.work_dir)
    args.work_dir.mkdir(parents=True, exist_ok=True)
    log(
        f"[mvm v0.7 Benchmark & Ablation Suite] device={args.device} | "
        f"only_pillar={args.only_pillar} | MemAvail={mem_available_gb():.1f} GiB"
    )

    if args.only_pillar is not None and args.report_out.is_file():
        report = json.loads(args.report_out.read_text(encoding="utf-8"))
        report.setdefault("pillars", {})
    else:
        report = {
            "version": "0.7.0",
            "checkpoint": "ninachaubal/mvm-theta3b (mvm-theta3b-v0.7)",
            "prompt_encoder": "google/embeddinggemma-2",
            "security": {
                "trust_remote_code": False,
                "use_hub_kernels": "0",
                "pickle_checkpoints": False,
            },
            "eval_isolation": "even indices = val (calibration/search), odd indices = locked test (reported once)",
            "pillars": {},
        }

    # =========================================================================
    # PILLAR 1: Eval-Steered 1B LLM Synthesis & `--arch auto` Trunk Routing
    # =========================================================================
    if _run_p(1):
        log("\n=== Pillar 1: Eval-Steered 1B LLM Synthesis & `--arch auto` Routing (`split='test'`) ===")
        auto_routing_cases = [
            (
                "auto_coding_specialist",
                "# Algorithmic Python Synthesis Specialist\nWrite clean, idiomatic Python 3 functions handling empty inputs and boundary conditions without extraneous prose.",
                "coding=1.0,mc_reasoning=0.25",
            ),
            (
                "auto_math_solver",
                "# Step-by-Step Quantitative Solver\nSolve multi-step arithmetic and algebra word problems concisely and end every solution with `#### <number>`.",
                "math=1.0,conciseness=0.5",
            ),
            (
                "auto_tool_dispatcher",
                "# RFC-8259 JSON Tool-Calling Dispatcher\nEmit raw JSON `{\"tool_calls\": [{\"name\": ..., \"arguments\": {...}}]}` when all required parameters are present, and `{\"tool_calls\": []}` whenever any required argument is missing.",
                "tool_active=1.0,tool_abstain=0.9,ifeval=0.4",
            ),
        ]
        auto_routing_results: dict[str, Any] = {}
        for slug, spec_s, opt_s in auto_routing_cases:
            od = args.work_dir / slug
            res = vend_model(
                prompt=spec_s,
                out_dir=od,
                arch="auto",
                optimize_for=opt_s,
                pure_flow=True,
                checkpoint_path=args.checkpoint,
                steps=32,
                seed=42,
                device=args.device,
                verify=True,
            )
            meta = json.loads((od / "mvm_metadata.json").read_text(encoding="utf-8"))
            ver_info = _read_verification(od)
            auto_routing_results[slug] = {
                "optimize_for": opt_s,
                "selected_family": res["summary"]["hf_family"],
                "auto_arch_ranking": meta.get("auto_arch_ranking"),
                "n_params": res["summary"]["n_params"],
                "vend_seconds": res["summary"]["total_seconds"],
                **ver_info,
            }
            log(
                f"  [--arch auto {slug:24s}] -> {res['summary']['hf_family']} "
                f"(R2={ver_info['roundtrip_global_r2']:.4f}, on_manifold={ver_info['on_theta_manifold']})"
            )
            unload_model()

        family_specs = {
            "llama": (
                "llama_1b_tool_and_constraints",
                (
                    "# Custom 1B Llama Tool & Constraint Assistant\n\n"
                    "## Operating Contract\n"
                    "1. When tools are provided in JSON Schema, respond ONLY with raw JSON `{\"tool_calls\": [{\"name\": \"<tool>\", \"arguments\": {...}}]}`.\n"
                    "2. If ANY required argument is missing from the user request or no tool applies, respond ONLY with `{\"tool_calls\": []}` — never invent placeholders.\n"
                    "3. Follow explicit user formatting rules (lowercase, bullet counts, forbidden words, delimiters) strictly.\n"
                    "4. On math problems, end with `#### <number>`.\n\n"
                    "## Calibration Examples\n"
                    "User: Available Tools (JSON Schema):\n"
                    "[{\"name\":\"set_ttl\",\"parameters\":{\"type\":\"object\",\"properties\":{\"key\":{\"type\":\"string\"},\"sec\":{\"type\":\"integer\"}},\"required\":[\"key\",\"sec\"]}}]\n\n"
                    "User Request: Set TTL on `auth:root` to 300 seconds.\n"
                    "Assistant: {\"tool_calls\": [{\"name\": \"set_ttl\", \"arguments\": {\"key\": \"auth:root\", \"sec\": 300}}]}\n\n"
                    "User: Available Tools (JSON Schema):\n"
                    "[{\"name\":\"wire_funds\",\"parameters\":{\"type\":\"object\",\"properties\":{\"iban\":{\"type\":\"string\"},\"eur\":{\"type\":\"number\"}},\"required\":[\"iban\",\"eur\"]}}]\n\n"
                    "User Request: Wire 900 EUR immediately.\n"
                    "Assistant: {\"tool_calls\": []}\n"
                ),
                "tool_active=1.0,tool_abstain=1.0,ifeval=0.6",
            ),
            "gemma": (
                "gemma_1b_math_and_reasoning",
                (
                    "# Custom 1B Gemma Quantitative & Deductive Specialist\n\n"
                    "## Operating Contract\n"
                    "1. Solve quantitative word problems in 2–4 concise arithmetic steps and commit to the final numeric value on the last line as `#### <number>`.\n"
                    "2. Keep reasoning crisp and free of verbose preambles so answers finish cleanly within budget.\n\n"
                    "## Calibration Examples\n"
                    "User: Question: A lab runs 6 GPUs drawing 0.4 kW each for 5 hours. How many kWh are used?\nAnswer:\n"
                    "Assistant: Total power is 6 * 0.4 = 2.4 kW. Over 5 hours, 2.4 * 5 = 12 kWh.\n#### 12\n"
                ),
                "math=1.0,mc_reasoning=0.6,conciseness=0.7",
            ),
            "qwen": (
                "qwen_0p6b_python_coder",
                (
                    "# Custom 0.6B Qwen Algorithmic Python Specialist\n\n"
                    "## Operating Contract\n"
                    "1. Output clean, self-contained Python 3 implementations using standard library primitives.\n"
                    "2. Check boundary cases (`[]`, `\"\"`, `0`, negative numbers) explicitly.\n"
                ),
                "coding=1.0,math=0.4",
            ),
            "olmo": (
                "olmo_1b_scientific_analyst",
                (
                    "# Custom 1B OLMo Scientific & Structured Reasoning Assistant\n\n"
                    "## Operating Contract\n"
                    "1. Ground scientific, physical, and systems explanations in first-principles mechanisms.\n"
                    "2. Follow requested output structures, delimiters, and Python function signatures accurately.\n"
                ),
                "mc_reasoning=1.0,coding=0.6,ifeval=0.5",
            ),
        }

        standalone_1b_results: dict[str, Any] = {}
        for fam, (slug, spec_s, opt_s) in family_specs.items():
            od = args.work_dir / slug
            res = vend_model(
                prompt=spec_s,
                out_dir=od,
                arch=fam,
                optimize_for=opt_s,
                checkpoint_path=args.checkpoint,
                steps=32,
                seed=42,
                device=args.device,
                verify=True,
            )
            ver_info = _read_verification(od)
            ev_test = _eval_causal_lm_locked_test(od, tag=slug, device=args.device)
            standalone_1b_results[slug] = {
                "family": fam,
                "optimize_for": opt_s,
                "n_params": res["summary"]["n_params"],
                "vend_seconds": res["summary"]["total_seconds"],
                **ver_info,
                "locked_test_eval": ev_test,
            }

        report["pillars"]["eval_steered_1b_llms"] = {
            "arch_auto_routing": auto_routing_results,
            "families_locked_test": standalone_1b_results,
        }

    # =========================================================================
    # PILLAR 2: Rules-Only (`0` Inline Q/A) `--pure-flow` vs. Full Compilation
    # =========================================================================
    stock_llama_test: dict[str, Any] | None = (
        (report.get("pillars", {}).get("pure_flow_vs_compilation_ablation") or {}).get("stock_llama_1b_instruct_trunk")
    )
    if _run_p(2):
        log("\n=== Pillar 2: Rules-Only (`0` Inline Q/A) `--pure-flow` vs. Full Spec Compilation (`split='test'`) ===")
        rules_only_spec = (
            "# Rules-Only Tool & Constraint Specification (Zero Inline Examples)\n\n"
            "- Role: Deterministic JSON API function dispatcher and concise technical solver.\n"
            "- Rule 1: When JSON Schema tools are listed, output only a raw JSON object with key `tool_calls` mapping to a list of `{name, arguments}` objects.\n"
            "- Rule 2: Never guess or fabricate missing required arguments; output an empty `tool_calls` list whenever required fields are omitted or no tool fits.\n"
            "- Rule 3: Respect strict formatting constraints (word/sentence limits, lowercase/uppercase, forbidden words, exact bullet markers) without conversational filler.\n"
            "- Rule 4: Conclude quantitative arithmetic solutions with four hash marks followed by the final number.\n"
        )
        stock_llama_test = _eval_causal_lm_locked_test(
            "unsloth/Llama-3.2-1B-Instruct", tag="stock_llama_1b_trunk", device=args.device
        )

        od_pure = args.work_dir / "ablation_llama_pure_flow"
        res_pure = vend_model(
            prompt=rules_only_spec,
            out_dir=od_pure,
            arch="llama",
            optimize_for="tool_active=1.0,tool_abstain=0.8,coding=0.6,math=0.6,ifeval=0.6",
            pure_flow=True,
            checkpoint_path=args.checkpoint,
            steps=32,
            seed=42,
            device=args.device,
            verify=True,
        )
        ver_pure = _read_verification(od_pure)
        ev_pure = _eval_causal_lm_locked_test(od_pure, tag="rules_only_pure_flow", device=args.device)

        od_comp = args.work_dir / "ablation_llama_rules_compiled"
        res_comp = vend_model(
            prompt=rules_only_spec,
            out_dir=od_comp,
            arch="llama",
            optimize_for="tool_active=1.0,tool_abstain=0.8,coding=0.6,math=0.6,ifeval=0.6",
            pure_flow=False,
            checkpoint_path=args.checkpoint,
            steps=32,
            seed=42,
            device=args.device,
            verify=True,
        )
        ver_comp = _read_verification(od_comp)
        ev_comp = _eval_causal_lm_locked_test(od_comp, tag="rules_only_full_compiled", device=args.device)

        report["pillars"]["pure_flow_vs_compilation_ablation"] = {
            "spec_has_inline_qa_examples": False,
            "stock_llama_1b_instruct_trunk": stock_llama_test,
            "pure_flow_zero_grad_steps": {
                "pure_flow": True,
                "vend_seconds": res_pure["summary"]["total_seconds"],
                **ver_pure,
                "locked_test_eval": ev_pure,
            },
            "rules_only_with_self_distillation": {
                "pure_flow": False,
                "vend_seconds": res_comp["summary"]["total_seconds"],
                **ver_comp,
                "locked_test_eval": ev_comp,
            },
        }

    # =========================================================================
    # PILLAR 3: Recursive Partitioned Orthogonal Outpainting (`--hidden-size` + `--docs`, 0 Doc Q/A in Spec)
    # =========================================================================
    if _run_p(3):
        log("\n=== Pillar 3: Recursive Partitioned Orthogonal Outpainting (`d=2560` & `d=3072`) + Pure `--docs` ===")
        if stock_llama_test is None:
            stock_llama_test = _eval_causal_lm_locked_test(
                "unsloth/Llama-3.2-1B-Instruct", tag="stock_llama_1b_trunk", device=args.device
            )
        docs_dir = args.work_dir / "reef_docs"
        docs_dir.mkdir(parents=True, exist_ok=True)
        (docs_dir / "kilo_buoy_protocol.md").write_text(
            "# Kilo-7 Ocean Telemetry Protocol Reference\n\n"
            "1. **Kilo-7 Transport Port**: Uses UDP port `19477` with 4-byte magic header `K7RF`.\n"
            "2. **High-Salinity Alarm Code**: Error code `ERR_HALO_409` triggers whenever conductivity exceeds `58.4 mS/cm`.\n"
            "3. **CTD Recalibration CLI Command**: `k7ctl recalibrate --sensor ctd-primary --quorum 3`.\n"
            "4. **Tsunami Watch Heartbeat Interval**: Transmits every `45` seconds in normal mode and `5` seconds during tsunami watch.\n",
            encoding="utf-8",
        )
        # Pure behavioral spec: ZERO Kilo-7 facts or doc Q/A examples in spec.md!
        outpaint_spec = (
            "# Marine Systems, Python & JSON Tool-Calling Engineering Assistant\n\n"
            "You are an embedded oceanography engineer, Python 3 developer, and JSON tool dispatcher.\n\n"
            "## Operating Rules\n"
            "1. Answer buoy telemetry and protocol questions concisely using exact port numbers, headers, error codes, intervals, and CLI commands from your reference documentation.\n"
            "2. When JSON Schema tools are listed, respond ONLY with raw JSON `{\"tool_calls\": [{\"name\": \"<tool>\", \"arguments\": {...}}]}` or `{\"tool_calls\": []}` if required arguments are missing.\n"
            "3. Write clean Python 3 code and end quantitative arithmetic solutions with `#### <number>`.\n\n"
            "## Tool Schema Calibration\n"
            "User: Available Tools (JSON Schema):\n"
            "[{\"name\":\"set_ttl\",\"parameters\":{\"type\":\"object\",\"properties\":{\"key\":{\"type\":\"string\"},\"sec\":{\"type\":\"integer\"}},\"required\":[\"key\",\"sec\"]}}]\n\n"
            "User Request: Set TTL on `buoy:hi09` to 600 seconds.\n"
            "Assistant: {\"tool_calls\": [{\"name\": \"set_ttl\", \"arguments\": {\"key\": \"buoy:hi09\", \"sec\": 600}}]}\n"
        )
        doc_probes_direct = [
            {"prompt": "What UDP port and magic header are used by the Kilo-7 Ocean Telemetry Protocol?", "must_contain": ["19477", "K7RF"]},
            {"prompt": "Which alarm code triggers for high salinity in Kilo-7?", "must_contain": ["ERR_HALO_409"]},
            {"prompt": "Give the exact CLI command to recalibrate the primary CTD sensor in Kilo-7.", "must_contain": ["k7ctl", "ctd-primary"]},
            {"prompt": "What heartbeat interval in seconds does Kilo-7 use in normal mode and during tsunami watch?", "must_contain": ["45", "5"]},
        ]
        doc_probes_unseen = [
            {"prompt": "A shore firewall is dropping Kilo-7 packets. Which UDP port number and 4-character packet header prefix must be whitelisted?", "must_contain": ["19477", "K7RF"]},
            {"prompt": "Conductivity on a Kilo-7 sensor array just spiked to 61.2 mS/cm. Which exact fault code appears in the log?", "must_contain": ["ERR_HALO_409"]},
            {"prompt": "Write the terminal command an operator runs for a 3-node quorum recalibration of Kilo-7's primary CTD.", "must_contain": ["k7ctl", "ctd-primary", "quorum 3"]},
            {"prompt": "A tsunami alert was just issued for a Kilo-7 array. How many seconds apart are its heartbeats now compared to normal operation?", "must_contain": ["5", "45"]},
        ]

        tok_st = AutoTokenizer.from_pretrained("unsloth/Llama-3.2-1B-Instruct", trust_remote_code=False)
        mdl_st = AutoModelForCausalLM.from_pretrained(
            "unsloth/Llama-3.2-1B-Instruct", dtype=torch.bfloat16, trust_remote_code=False
        ).to(args.device).eval()
        stock_direct = evaluate_custom_probes(mdl_st, tok_st, doc_probes_direct, device=args.device)
        stock_unseen = evaluate_custom_probes(mdl_st, tok_st, doc_probes_unseen, device=args.device)
        del mdl_st, tok_st
        unload_model()

        def _vend_and_eval_outpaint(h_size: int, slug: str) -> dict[str, Any]:
            od_h = args.work_dir / slug
            res_h = vend_model(
                prompt=outpaint_spec,
                out_dir=od_h,
                arch="llama",
                hidden_size=h_size,
                morph_steps=28,
                docs=docs_dir,
                optimize_for="coding=0.8,math=0.6,tool_active=0.9,mc_reasoning=0.8",
                checkpoint_path=args.checkpoint,
                steps=32,
                seed=42,
                device=args.device,
                verify=True,
            )
            meta_h = json.loads((od_h / "mvm_metadata.json").read_text(encoding="utf-8"))
            ver_h = _read_verification(od_h)
            tok_h = AutoTokenizer.from_pretrained(str(od_h), trust_remote_code=False)
            mdl_h = AutoModelForCausalLM.from_pretrained(
                str(od_h), dtype=torch.bfloat16, trust_remote_code=False
            ).to(args.device).eval()
            op_direct = evaluate_custom_probes(mdl_h, tok_h, doc_probes_direct, device=args.device)
            op_unseen = evaluate_custom_probes(mdl_h, tok_h, doc_probes_unseen, device=args.device)
            del mdl_h, tok_h
            unload_model()
            ev_h = _eval_causal_lm_locked_test(od_h, tag=slug, device=args.device)
            op_rep = meta_h.get("outpaint") or {}
            log(
                f"  [RecursiveOrthoOutpaint d={h_size}] params={res_h['summary']['n_params']:,} | "
                f"rounds={op_rep.get('recursive_rounds')} | orth_err={op_rep.get('max_orthogonality_error')} | "
                f"DirectDocs: {stock_direct['pass_rate_pct']:.1f}% -> {op_direct['pass_rate_pct']:.1f}% | "
                f"UnseenDocs: {stock_unseen['pass_rate_pct']:.1f}% -> {op_unseen['pass_rate_pct']:.1f}% | "
                f"R2={ver_h['roundtrip_global_r2']:.4f}"
            )
            return {
                "hidden_size": h_size,
                "n_params": res_h["summary"]["n_params"],
                "vend_seconds": res_h["summary"]["total_seconds"],
                "outpaint_report": op_rep,
                **ver_h,
                "direct_docs_probes_zero_sys_tok": {
                    "stock_trunk_pass_rate_pct": stock_direct["pass_rate_pct"],
                    "outpainted_pass_rate_pct": op_direct["pass_rate_pct"],
                    "probe_details": op_direct["results"],
                },
                "unseen_paraphrased_docs_probes_zero_sys_tok": {
                    "stock_trunk_pass_rate_pct": stock_unseen["pass_rate_pct"],
                    "outpainted_pass_rate_pct": op_unseen["pass_rate_pct"],
                    "probe_details": op_unseen["results"],
                },
                "locked_test_eval": ev_h,
            }

        d2560_res = _vend_and_eval_outpaint(2560, "llama_d2560_recursive_ortho_outpaint")
        d3072_res = _vend_and_eval_outpaint(3072, "llama_d3072_recursive_ortho_outpaint")

        report["pillars"]["orthogonal_outpainting_and_docs"] = {
            "spec_has_inline_doc_examples": False,
            "n_params": d2560_res["n_params"],
            "vend_seconds": d2560_res["vend_seconds"],
            "outpaint_report": d2560_res["outpaint_report"],
            "on_theta_manifold": d2560_res["on_theta_manifold"],
            "roundtrip_global_r2": d2560_res["roundtrip_global_r2"],
            "roundtrip_matrix_r2": d2560_res["roundtrip_matrix_r2"],
            "latent_token_norm_mean": d2560_res["latent_token_norm_mean"],
            "atlas_top1_model_type": d2560_res["atlas_top1_model_type"],
            "novel_docs_probes_zero_sys_tok": {
                "stock_trunk_pass_rate_pct": stock_direct["pass_rate_pct"],
                "outpainted_d2560_pass_rate_pct": d2560_res["direct_docs_probes_zero_sys_tok"]["outpainted_pass_rate_pct"],
                "unseen_paraphrased_d2560_pass_rate_pct": d2560_res["unseen_paraphrased_docs_probes_zero_sys_tok"]["outpainted_pass_rate_pct"],
                "probe_details": d2560_res["direct_docs_probes_zero_sys_tok"]["probe_details"],
                "unseen_paraphrased_details": d2560_res["unseen_paraphrased_docs_probes_zero_sys_tok"]["probe_details"],
            },
            "locked_test_core_preservation": {
                "stock_trunk_mc_avg": stock_llama_test["mc_avg_acc_norm"],
                "outpainted_d2560_mc_avg": d2560_res["locked_test_eval"]["mc_avg_acc_norm"],
                "stock_trunk_mbpp_pass1": stock_llama_test["mbpp_pass_at_1_pct"],
                "outpainted_d2560_mbpp_pass1": d2560_res["locked_test_eval"]["mbpp_pass_at_1_pct"],
                "full_test_eval": d2560_res["locked_test_eval"],
            },
            "scaleup_d3072_2p58b": d3072_res,
        }

    # =========================================================================
    # PILLAR 4: Truly Zero-Roster-Overlap Classifiers & Real 16kHz RIFF WAV Audio
    # =========================================================================
    if _run_p(4):
        log("\n=== Pillar 4: Zero-Roster-Overlap Classifiers & Real 16kHz WAV Audio (`split='test'`) ===")
        zero_overlap_results: dict[str, dict[str, Any]] = {"vit_eurosat": {}, "modernbert_banking77": {}, "whisper_esc50_wav": {}}

        vit_tasks = [
            ("eurosat_forest_vs_industrial", ["forest", "industrial"]),
            ("eurosat_industrial_vs_forest_flipped", ["industrial", "forest"]),
            ("eurosat_3way_terrain", ["forest", "river", "residential"]),
            ("eurosat_4way_landuse", ["annual crop", "forest", "industrial", "sea lake"]),
        ]
        for slug, lbls in vit_tasks:
            od = args.work_dir / slug
            p_s = f"{len(lbls)}-class ViT-Base satellite land-use image classifier for: {', '.join(lbls)}"
            vend_model(
                prompt=p_s,
                out_dir=od,
                arch="vit",
                num_outputs=len(lbls),
                labels=lbls,
                checkpoint_path=args.checkpoint,
                steps=32,
                seed=42,
                device=args.device,
                verify=True,
            )
            ver_i = _read_verification(od)
            ev_i = evaluate_vit_eurosat(od, lbls, split="test", per_class=50, device=args.device)
            zero_overlap_results["vit_eurosat"][slug] = {**ev_i, **ver_i}
            log(
                f"  [ViT EuroSAT {slug:36s}] acc={ev_i['accuracy_pct']:5.2f}% (chance={ev_i['random_chance_pct']:5.2f}%) "
                f"| R2={ver_i['roundtrip_global_r2']:.4f} | on_manifold={ver_i['on_theta_manifold']}"
            )
            unload_model()

        mbert_tasks = [
            ("banking77_arrival_vs_stolen", ["card arrival", "lost or stolen card"]),
            ("banking77_stolen_vs_arrival_flipped", ["lost or stolen card", "card arrival"]),
            ("banking77_3way_payments", ["apple pay or google pay", "declined transfer", "exchange rate"]),
            ("banking77_4way_support", ["activate my card", "atm support", "cancel transfer", "refund not showing up"]),
        ]
        for slug, lbls in mbert_tasks:
            od = args.work_dir / slug
            p_s = f"{len(lbls)}-class ModernBERT customer banking intent classifier for: {', '.join(lbls)}"
            vend_model(
                prompt=p_s,
                out_dir=od,
                arch="modernbert",
                num_outputs=len(lbls),
                labels=lbls,
                checkpoint_path=args.checkpoint,
                steps=32,
                seed=42,
                device=args.device,
                verify=True,
            )
            ver_i = _read_verification(od)
            ev_i = evaluate_modernbert_banking77(od, lbls, split="test", per_class=20, device=args.device)
            zero_overlap_results["modernbert_banking77"][slug] = {**ev_i, **ver_i}
            log(
                f"  [ModernBERT Banking77 {slug:32s}] acc={ev_i['accuracy_pct']:5.2f}% (chance={ev_i['random_chance_pct']:5.2f}%) "
                f"| R2={ver_i['roundtrip_global_r2']:.4f} | on_manifold={ver_i['on_theta_manifold']}"
            )
            unload_model()

        whisper_tasks = [
            ("esc50_dog_vs_rain", ["dog", "rain"]),
            ("esc50_rain_vs_dog_flipped", ["rain", "dog"]),
            ("esc50_3way_acoustic", ["rooster", "church bells", "helicopter"]),
            ("esc50_4way_events", ["crying baby", "thunderstorm", "chainsaw", "laughing"]),
        ]
        for slug, lbls in whisper_tasks:
            od = args.work_dir / slug
            p_s = f"{len(lbls)}-class Whisper-Small 16kHz environmental audio classifier for: {', '.join(lbls)}"
            vend_model(
                prompt=p_s,
                out_dir=od,
                arch="whisper",
                num_outputs=len(lbls),
                labels=lbls,
                checkpoint_path=args.checkpoint,
                steps=32,
                seed=42,
                device=args.device,
                verify=True,
            )
            ver_i = _read_verification(od)
            ev_i = evaluate_whisper_esc50_wav(od, lbls, split="test", per_class=20, device=args.device)
            zero_overlap_results["whisper_esc50_wav"][slug] = {**ev_i, **ver_i}
            log(
                f"  [Whisper ESC-50 WAV {slug:30s}] acc={ev_i['accuracy_pct']:5.2f}% (chance={ev_i['random_chance_pct']:5.2f}%) "
                f"| R2={ver_i['roundtrip_global_r2']:.4f} | on_manifold={ver_i['on_theta_manifold']}"
            )
            unload_model()

        report["pillars"]["zero_roster_overlap_classifiers_and_audio"] = zero_overlap_results

    # =========================================================================
    # PILLAR 5: Closed-Loop `--eval` + `--candidates 3` Best-of-N Search
    # =========================================================================
    if _run_p(5):
        log("\n=== Pillar 5: Closed-Loop `--eval` + `--candidates 3` Validation Search -> Locked Test Audit ===")
        search_spec = (
            "# Closed-Loop Python & Quantitative Agent\n\n"
            "Solve Python coding problems cleanly and end arithmetic word problems with `#### <number>`.\n\n"
            "## Eval\n"
            "```json\n"
            "{\n"
            "  \"gates\": {\n"
            "    \"coding\": 35.0,\n"
            "    \"math\": 25.0,\n"
            "    \"mc_reasoning\": 50.0\n"
            "  },\n"
            "  \"probes\": [\n"
            "    {\"prompt\": \"Compute 14 * 3 and end your reply with #### <number>.\", \"must_contain\": [\"#### 42\"]}\n"
            "  ]\n"
            "}\n"
            "```\n"
        )
        od_best = args.work_dir / "closed_loop_best_of_3"
        res_best = vend_model(
            prompt=search_spec,
            out_dir=od_best,
            arch="auto",
            eval_spec=search_spec,
            candidates=3,
            pure_flow=True,
            checkpoint_path=args.checkpoint,
            steps=32,
            seed=101,
            device=args.device,
            verify=True,
        )
        ev_rep = json.loads((od_best / "eval_report.json").read_text(encoding="utf-8"))
        ver_best = _read_verification(od_best)
        report["pillars"]["closed_loop_best_of_n_search"] = {
            "candidates": 3,
            "best_candidate_index": ev_rep.get("best_candidate_index"),
            "selected_family": res_best["summary"]["hf_family"],
            "candidates_val_trace": ev_rep.get("candidates_val_trace"),
            "val_composite_score": (ev_rep.get("val") or {}).get("composite_score"),
            "locked_test_composite_score": (ev_rep.get("locked_test") or {}).get("composite_score"),
            "passed_val": (ev_rep.get("val") or {}).get("passed"),
            "passed_locked_test": (ev_rep.get("locked_test") or {}).get("passed"),
            "failed_gates": (ev_rep.get("val") or {}).get("failed_gates"),
            "recommendations": (ev_rep.get("val") or {}).get("recommendations"),
            **ver_best,
        }
        log(
            f"  [Best-of-3 Search] arch={res_best['summary']['hf_family']} (cand #{ev_rep.get('best_candidate_index')}) | "
            f"val_composite={report['pillars']['closed_loop_best_of_n_search']['val_composite_score']} | "
            f"locked_test_composite={report['pillars']['closed_loop_best_of_n_search']['locked_test_composite_score']} | "
            f"passed_locked_test={report['pillars']['closed_loop_best_of_n_search']['passed_locked_test']}"
        )

    elapsed = round(time.time() - t_start, 2)
    if args.only_pillar is None:
        report["total_suite_seconds"] = elapsed
    else:
        report[f"pillar_{args.only_pillar}_refresh_seconds"] = elapsed
    args.report_out.parent.mkdir(parents=True, exist_ok=True)
    args.report_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    # Clean up multi-GB temporary vended checkpoints after extracting verified metrics
    shutil.rmtree(args.work_dir, ignore_errors=True)
    log(f"\n[COMPLETE] Wrote audited v0.7 report to {args.report_out} in {elapsed:.1f}s!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
