#!/usr/bin/env python3
"""Augment all ~80 cached 1B CausalLM zoo items with `humaneval` and `bbh` validation scores (9-axis v0.8).

Reconstructs each model's standalone weights directly from `canonical_trunk + B^T A` using the locally
cached pickle-free tangent shards in `runs/v7_raw_cache/<blueprint>/*.safetensors` (zero Hugging Face
model downloads and zero `Theta-3B` re-encoding required, since `.safetensors` latents are invariant!).
"""
from __future__ import annotations

import argparse
import gc
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from build_and_profile_v7_zoo import _read_hf_card_snippet, _synthesize_grounded_prompts  # noqa: E402
from mvm.autoconfig_planner import (  # noqa: E402
    build_anchor_hf_config,
    instantiate_hf_model,
    load_family_tokenizer,
)
from mvm.eval_harness import CAPABILITY_AXES, evaluate_bbh, evaluate_humaneval  # noqa: E402
from mvm.large_loaders import mem_available_gb, unload_model  # noqa: E402
from mvm.tangent_manifold import (  # noqa: E402
    load_canonical_trunk_state_dict,
    merge_tangent_into_standalone_sd,
)

LLM_BLUEPRINTS: tuple[tuple[str, str, str], ...] = (
    ("llama", "hf_llama_1b", "unsloth/Llama-3.2-1B-Instruct"),
    ("gemma", "hf_gemma_1b", "unsloth/gemma-3-1b-it"),
    ("qwen", "hf_qwen_1b", "Qwen/Qwen3-0.6B"),
    ("olmo", "hf_olmo_1b", "allenai/OLMo-2-0425-1B"),
)


def _slugify(repo_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "__", repo_id.strip())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-cache", type=Path, default=ROOT / "runs" / "v7_raw_cache")
    ap.add_argument("--encoded-dir", type=Path, default=ROOT / "runs" / "v7_encoded")
    ap.add_argument("--summary-out", type=Path, default=ROOT / "data" / "v7_wild_roster_and_evals.json")
    ap.add_argument("--force", action="store_true", help="Re-profile even if humaneval & bbh exist")
    args = ap.parse_args()

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        try:
            torch.cuda.set_per_process_memory_fraction(0.45, 0)
        except Exception:
            pass

    print(
        f"[mvm v0.8 9-Axis Eval Augmenter] axes={list(CAPABILITY_AXES)} | device={device} | Mem={mem_available_gb():.1f}G",
        flush=True,
    )

    updated_by_bp: dict[str, dict[str, Any]] = {}

    for family, bp_name, trunk_repo in LLM_BLUEPRINTS:
        t_f0 = time.time()
        enc_js_path = args.encoded_dir / f"{bp_name}.json"
        if not enc_js_path.is_file():
            raise FileNotFoundError(f"Missing encoded manifest: {enc_js_path}")

        enc_man = json.loads(enc_js_path.read_text(encoding="utf-8"))
        items = list(enc_man["items"])
        print(f"\n=== Augmenting [{bp_name}] ({len(items)} models) with HumanEval & BBH ===", flush=True)

        trunk_sd = load_canonical_trunk_state_dict(family)
        anchor_cfg = build_anchor_hf_config(family, num_outputs=1)
        tok = load_family_tokenizer(family)
        lm_dt = torch.bfloat16 if device.type == "cuda" else torch.float32
        model = instantiate_hf_model(anchor_cfg).to(device=device, dtype=lm_dt).eval()
        model.requires_grad_(False)

        item_scores_list: list[dict[str, float]] = []
        for it in items:
            repo_id = str(it["repo_id"])
            slug = _slugify(repo_id)
            raw_js = args.raw_cache / bp_name / f"{slug}.json"
            raw_st = args.raw_cache / bp_name / f"{slug}.safetensors"
            if not raw_js.is_file() or not raw_st.is_file():
                raise FileNotFoundError(f"Missing cached raw tangent shard for {repo_id}: {raw_st}")

            c_meta = json.loads(raw_js.read_text(encoding="utf-8"))
            ev_prof = dict(c_meta.get("eval_profile") or {})
            scores: dict[str, float] = {str(k): float(v) for k, v in (ev_prof.get("scores") or {}).items()}

            need_profile = args.force or ("humaneval" not in scores) or ("bbh" not in scores)
            if need_profile:
                t_m0 = time.time()
                raw_tan = load_file(raw_st, device="cpu")
                merged_sd = merge_tangent_into_standalone_sd(
                    target_config=anchor_cfg,
                    family=family,
                    unscaled_tangent_sd=raw_tan,
                    trunk_sd=trunk_sd,
                    device=device,
                    out_dtype=lm_dt,
                )
                model.load_state_dict(merged_sd, strict=True)
                del raw_tan, merged_sd

                he_res = evaluate_humaneval(
                    model,
                    tok,
                    split="val",
                    limit=16,
                    batch_size=16,
                    max_new_tokens=144,
                    device=device,
                )
                bbh_res = evaluate_bbh(
                    model,
                    tok,
                    split="val",
                    per_task_limit=10,
                    batch_size=20,
                    max_new_tokens=88,
                    device=device,
                )
                scores["humaneval"] = float(he_res["pass_at_1_pct"])
                scores["bbh"] = float(bbh_res["bbh_avg_acc_pct"])

                vec9 = [float(scores.get(ax, 0.0)) for ax in CAPABILITY_AXES]
                ev_prof["axes"] = list(CAPABILITY_AXES)
                ev_prof["scores"] = scores
                ev_prof["vector"] = vec9
                c_meta["eval_profile"] = ev_prof

                snip = _read_hf_card_snippet(repo_id)
                c_meta["prompts"] = _synthesize_grounded_prompts(
                    family=family,
                    slot="llm",
                    repo_id=repo_id,
                    labels=[],
                    eval_scores=scores,
                    card_snippet=snip,
                )
                raw_js.write_text(json.dumps(c_meta, indent=2) + "\n", encoding="utf-8")
                print(
                    f"  [9-Axis] {repo_id:50s} | heval={scores['humaneval']:5.1f}% "
                    f"bbh={scores['bbh']:5.1f}% (mbpp={scores.get('coding', 0):4.1f}% "
                    f"gsm={scores.get('math', 0):4.1f}%) | {time.time() - t_m0:.1f}s",
                    flush=True,
                )
            else:
                vec9 = [float(scores.get(ax, 0.0)) for ax in CAPABILITY_AXES]
                if c_meta.get("eval_profile", {}).get("axes") != list(CAPABILITY_AXES):
                    ev_prof["axes"] = list(CAPABILITY_AXES)
                    ev_prof["vector"] = vec9
                    c_meta["eval_profile"] = ev_prof
                    raw_js.write_text(json.dumps(c_meta, indent=2) + "\n", encoding="utf-8")
                print(
                    f"  [Cached] {repo_id:50s} | heval={scores['humaneval']:5.1f}% bbh={scores['bbh']:5.1f}%",
                    flush=True,
                )

            it["prompts"] = list(c_meta["prompts"])
            item_scores_list.append(scores)

        del model, tok, trunk_sd
        gc.collect()
        unload_model()

        # Recompute 9-axis trunk_eval_baseline and per-item eval_vector / eval_delta
        trunk_vec9: list[float] | None = None
        for it, sc_d in zip(items, item_scores_list):
            if it["repo_id"] == trunk_repo:
                trunk_vec9 = [round(float(sc_d.get(ax, 0.0)), 2) for ax in CAPABILITY_AXES]
                break
        if trunk_vec9 is None:
            mat = torch.tensor(
                [[float(sc_d.get(ax, 0.0)) for ax in CAPABILITY_AXES] for sc_d in item_scores_list],
                dtype=torch.float32,
            )
            trunk_vec9 = [round(float(v), 2) for v in mat.mean(dim=0).tolist()]

        for it, sc_d in zip(items, item_scores_list):
            ev_vec = [round(float(sc_d.get(ax, 0.0)), 2) for ax in CAPABILITY_AXES]
            ev_delta = [round(a - b, 3) for a, b in zip(ev_vec, trunk_vec9)]
            it["eval_vector"] = ev_vec
            it["eval_delta"] = ev_delta

        enc_man["version"] = "0.8.0"
        enc_man["eval_axes"] = list(CAPABILITY_AXES)
        enc_man["trunk_eval_baseline"] = trunk_vec9
        enc_man["items"] = items
        enc_js_path.write_text(json.dumps(enc_man, indent=2) + "\n", encoding="utf-8")
        print(
            f"[Updated {bp_name}] trunk_9axis={trunk_vec9} ({time.time() - t_f0:.1f}s)",
            flush=True,
        )
        updated_by_bp[bp_name] = {
            "family": family,
            "blueprint": bp_name,
            "slot": "llm",
            "trunk_repo": trunk_repo,
            "count": len(items),
            "trunk_eval_baseline": trunk_vec9,
            "models": [
                {
                    "repo_id": it["repo_id"],
                    "num_outputs": it["num_outputs"],
                    "eval_vector": it["eval_vector"],
                    "eval_delta": it["eval_delta"],
                }
                for it in items
            ],
        }

    # Also update non-LLM family manifests' eval_axes header & data/v7_wild_roster_and_evals.json
    for non_llm_bp in ("hf_vit_base", "hf_modernbert_base", "hf_whisper_small"):
        n_js = args.encoded_dir / f"{non_llm_bp}.json"
        if n_js.is_file():
            nm = json.loads(n_js.read_text(encoding="utf-8"))
            nm["version"] = "0.8.0"
            nm["eval_axes"] = list(CAPABILITY_AXES)
            n_js.write_text(json.dumps(nm, indent=2) + "\n", encoding="utf-8")

    if args.summary_out.is_file():
        prev = json.loads(args.summary_out.read_text(encoding="utf-8"))
        merged_fams = [
            updated_by_bp.get(f.get("blueprint"), f) for f in (prev.get("families") or [])
        ]
        tot_cnt = sum(int(f.get("count", 0)) for f in merged_fams)
        args.summary_out.write_text(
            json.dumps(
                {
                    "version": "0.8.0",
                    "eval_axes": list(CAPABILITY_AXES),
                    "total_encoded_models": tot_cnt,
                    "elapsed_seconds": round(time.time() - t0, 2),
                    "families": merged_fams,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

    print(f"\n[ALL 80 1B LLMs AUGMENTED TO 9 AXES IN {time.time() - t0:.1f}s]", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
