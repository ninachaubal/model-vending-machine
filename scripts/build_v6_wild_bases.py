#!/usr/bin/env python3
"""Encode all 7 wild Path C AutoModel families + 4 Tier-1 LoRAs into Theta-3B latents for mvm v0.6.0.

Caches each family independently to `runs/v6_encoded/<blueprint>.pt` as soon as it finishes so
progress is crash-proof and resumable.
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
import types
from pathlib import Path
from typing import Any

import torch
from transformers import (
    AutoModelForAudioClassification,
    AutoModelForCausalLM,
    AutoModelForImageClassification,
    AutoModelForSequenceClassification,
)

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from mvm.autoconfig_planner import HF_CAUSAL_LM_FAMILIES, normalize_hf_family_name
from mvm.flow_generator import split_body_and_head_masks
from mvm.tangent_manifold import (
    compute_family_tangent_scales,
    compute_whisper_canonical_projector,
    extract_raw_tangent_factors,
    load_canonical_trunk_state_dict,
    scale_tangent_sd_for_theta,
)
from mvm.theta_bridge import get_theta_bridge


def log(msg: str) -> None:
    print(msg, flush=True)


def _loader_for_family(family: str) -> Any:
    fam = normalize_hf_family_name(family)
    if fam in HF_CAUSAL_LM_FAMILIES:
        return AutoModelForCausalLM
    if fam == "vit":
        return AutoModelForImageClassification
    if fam == "modernbert":
        return AutoModelForSequenceClassification
    if fam == "whisper":
        return AutoModelForAudioClassification
    raise ValueError(f"Unsupported family: {fam}")


def _clean_label_list(cfg: Any, expected_k: int, fallback_labels: list[str]) -> list[str]:
    if len(fallback_labels) == expected_k and all(str(x).strip() for x in fallback_labels):
        return [str(x).strip() for x in fallback_labels]
    id2label = getattr(cfg, "id2label", None) or {}
    out: list[str] = []
    for i in range(expected_k):
        raw = id2label.get(i, id2label.get(str(i), f"class_{i}"))
        out.append(str(raw).replace("_", " ").strip() or f"class_{i}")
    return out


def _load_wild_checkpoint_sd(
    family: str,
    repo_id: str,
    trunk_sd: dict[str, torch.Tensor],
    fallback_labels: list[str],
    fallback_k: int,
) -> tuple[dict[str, torch.Tensor], int, list[str]] | None:
    fam = normalize_hf_family_name(family)
    is_llm = fam in HF_CAUSAL_LM_FAMILIES
    load_dtype = torch.bfloat16 if is_llm else torch.float32
    loader_cls = _loader_for_family(fam)

    try:
        try:
            model = loader_cls.from_pretrained(
                repo_id,
                dtype=load_dtype,
                local_files_only=True,
                trust_remote_code=False,
            )
        except Exception:
            model = loader_cls.from_pretrained(
                repo_id,
                dtype=load_dtype,
                local_files_only=False,
                trust_remote_code=False,
            )
    except Exception as exc:
        log(f"  [WARN] Skipping {repo_id}: from_pretrained failed ({exc})")
        return None

    cfg = model.config
    ft_sd: dict[str, torch.Tensor] = {}
    for k, v in model.state_dict().items():
        if torch.is_tensor(v) and v.is_floating_point():
            if not bool(torch.isfinite(v).all()):
                log(f"  [WARN] Skipping {repo_id}: non-finite values in tensor {k!r}")
                del model
                return None
            ft_sd[k] = v.detach().cpu().contiguous()
    del model

    matched = sum(
        1 for k, w0 in trunk_sd.items() if k in ft_sd and tuple(ft_sd[k].shape) == tuple(w0.shape)
    )
    match_ratio = matched / float(max(len(trunk_sd), 1))
    if match_ratio < 0.80:
        log(
            f"  [WARN] Skipping {repo_id}: trunk shape match ratio {match_ratio:.2%} < 80% "
            f"({matched}/{len(trunk_sd)} keys)"
        )
        return None

    if is_llm:
        probe_k = "model.layers.0.self_attn.q_proj.weight"
        if probe_k in trunk_sd and probe_k in ft_sd:
            rel_d = float(
                (ft_sd[probe_k].float() - trunk_sd[probe_k].float()).norm()
                / trunk_sd[probe_k].float().norm().clamp(min=1e-8)
            )
            if rel_d > 0.85:
                log(
                    f"  [WARN] Skipping {repo_id}: layer-0 q_proj rel_diff={rel_d:.3f} > 0.85 "
                    "(independent pretraining gauge)"
                )
                return None
        return ft_sd, 1, []

    if "classifier.weight" not in ft_sd or ft_sd["classifier.weight"].ndim != 2:
        log(f"  [WARN] Skipping {repo_id}: missing 2D classifier.weight")
        return None

    actual_k = int(ft_sd["classifier.weight"].shape[0])
    if actual_k < 2:
        log(f"  [WARN] Skipping {repo_id}: regression/single-output head (K={actual_k} < 2)")
        return None

    if fam == "whisper":
        if "projector.weight" not in ft_sd or tuple(ft_sd["projector.weight"].shape) != (256, 768):
            log(f"  [WARN] Skipping {repo_id}: unexpected Whisper projector shape")
            return None

    labels = _clean_label_list(cfg, actual_k, fallback_labels if fallback_k == actual_k else [])
    return ft_sd, actual_k, labels


def _augment_lora_markdown_spec(bp_name: str, short_prompts: list[str]) -> list[str]:
    base_map = {
        "lora_gemma4_31b": ("google/gemma-4-31B-it", "Gemma-4-31B-IT", "q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj"),
        "lora_qwen4_35b_a3b": ("Qwen/Qwen4-35B-A3B", "Qwen4-35B-A3B Hybrid MoE", "shared attention & shared dense router projections"),
        "lora_inkling2_mini": ("thinkingmachines/Inkling-2-Mini", "Inkling-2-Mini Looped-Depth LM", "looped self-attention projections"),
        "lora_qwen3_1p7b_full": ("Qwen/Qwen3-1.7B", "Qwen3-1.7B", "all self-attention & SwiGLU MLP projections"),
    }
    repo_id, title, mods = base_map.get(bp_name, ("Qwen/Qwen3-1.7B", bp_name, "all linear projections"))
    core_desc = short_prompts[0]
    alt_desc = short_prompts[1] if len(short_prompts) > 1 else core_desc
    md_spec = (
        f"# PEFT AutoLoRA Specification — {title} (`{repo_id}`)\n\n"
        f"## Target Base Model & Adapter Contract\n"
        f"- **Base Model Repository:** `{repo_id}`\n"
        f"- **Adapter Type:** Instant weight-space PEFT LoRA (`rank=2`, `lora_alpha=8.0`)\n"
        f"- **Target Projections:** `{mods}`\n\n"
        f"## Behavioral Objective\n"
        f"{core_desc}\n\n"
        f"## Output Formatting & Tone Constraints\n"
        f"- {alt_desc}\n"
        f"- Maintain schema fidelity, low perplexity, and deterministic stylistic adherence without modifying base vocabulary tokens.\n"
    )
    return list(short_prompts) + [md_spec]


def extract_tier1_loras(out_path: Path, rebuild: bool = False) -> None:
    if out_path.is_file() and not rebuild:
        blob = torch.load(out_path, map_location="cpu", weights_only=True)
        log(f"[Cached Tier-1 LoRAs] {len(blob['items'])} items already at {out_path}")
        return

    mod = types.ModuleType("train_v3_mvm")

    class EncodedZooItem:
        pass

    class ZooItem:
        pass

    EncodedZooItem.__module__ = "train_v3_mvm"
    EncodedZooItem.__qualname__ = "EncodedZooItem"
    ZooItem.__module__ = "train_v3_mvm"
    ZooItem.__qualname__ = "ZooItem"
    mod.EncodedZooItem = EncodedZooItem  # type: ignore[attr-defined]
    mod.ZooItem = ZooItem  # type: ignore[attr-defined]
    sys.modules["train_v3_mvm"] = mod

    wanted = {
        "lora_gemma4_31b",
        "lora_inkling2_mini",
        "lora_qwen4_35b_a3b",
        "lora_qwen3_1p7b_full",
    }
    sources = [
        (ROOT / "runs" / "zoo_v4_26b_31b_loras.pt", "large_lora_items"),
        (ROOT / "runs" / "zoo_v4_qwen4_loras.pt", "qwen4_items"),
        (ROOT / "runs" / "zoo_v4_mini_addon.pt", "mini_items"),
    ]
    extracted: list[dict[str, Any]] = []
    for src_path, key in sources:
        if not src_path.is_file():
            raise FileNotFoundError(f"Missing cached Tier-1 LoRA zoo file: {src_path}")
        with torch.serialization.safe_globals([EncodedZooItem, ZooItem]):
            blob = torch.load(src_path, map_location="cpu", weights_only=True)
        raw_items = blob.get(key) or next(iter(blob.values()))
        for x in raw_items:
            bp = str(getattr(x, "blueprint", ""))
            if bp not in wanted:
                continue
            ref_sd = getattr(x, "reference_state_dict", {})
            ref_shapes = [
                (k, tuple(v.shape))
                for k, v in ref_sd.items()
                if torch.is_tensor(v) and v.is_floating_point() and v.numel() > 0
            ]
            prompts = _augment_lora_markdown_spec(bp, [str(p) for p in x.prompts])
            extracted.append(
                {
                    "task_id": str(getattr(x, "task_id", f"{bp}_{len(extracted)}")),
                    "repo_id": bp,
                    "family": "lora",
                    "blueprint": bp,
                    "slot": "lora",
                    "num_outputs": 1,
                    "labels": ["peft_lora_adapter"],
                    "prompts": prompts,
                    "latents": x.latents.detach().float().cpu().contiguous(),
                    "pos": x.pos.detach().to(torch.int32).cpu().contiguous(),
                    "head_lape": torch.empty((0, 512), dtype=torch.float32),
                    "reference_shapes": ref_shapes,
                }
            )
        del blob, raw_items
        gc.collect()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"items": extracted}, out_path)
    log(f"[Saved Tier-1 LoRAs] {len(extracted)} items across {sorted(wanted)} -> {out_path}")


def encode_family_group(
    fam_group: dict[str, Any],
    bridge: Any,
    out_dir: Path,
    svd_device: torch.device,
    rebuild: bool = False,
) -> None:
    family = str(fam_group["family"])
    blueprint = str(fam_group["blueprint"])
    slot = str(fam_group["slot"])
    trunk_repo = str(fam_group["trunk_repo"])
    out_path = out_dir / f"{blueprint}.pt"

    if out_path.is_file() and not rebuild:
        cached = torch.load(out_path, map_location="cpu", weights_only=True)
        log(
            f"[Cached {blueprint:18s}] {len(cached['items'])} encoded checkpoints "
            f"(tok={cached['items'][0]['latents'].shape[0]:,}) at {out_path}"
        )
        return

    t_fam0 = time.time()
    log(f"\n=== Encoding {blueprint} ({family}, trunk={trunk_repo}, n={len(fam_group['checkpoints'])}) ===")
    trunk_sd = load_canonical_trunk_state_dict(family)

    raw_tan_sds: list[dict[str, torch.Tensor]] = []
    valid_meta: list[dict[str, Any]] = []
    whisper_canon_proj: tuple[torch.Tensor, torch.Tensor] | None = None

    if family == "whisper":
        loaded_whisper: list[tuple[dict[str, Any], dict[str, torch.Tensor], int, list[str]]] = []
        for ckpt in fam_group["checkpoints"]:
            res = _load_wild_checkpoint_sd(
                family=family,
                repo_id=str(ckpt["repo_id"]),
                trunk_sd=trunk_sd,
                fallback_labels=list(ckpt.get("labels") or []),
                fallback_k=int(ckpt.get("num_outputs") or 2),
            )
            if res is not None:
                loaded_whisper.append((ckpt, res[0], res[1], res[2]))
        if len(loaded_whisper) < 2:
            raise RuntimeError(f"Insufficient valid Whisper checkpoints ({len(loaded_whisper)} < 2)")
        whisper_canon_proj = compute_whisper_canonical_projector([x[1] for x in loaded_whisper])
        for ckpt, ft_sd, actual_k, labels in loaded_whisper:
            t_svd0 = time.time()
            raw_tan = extract_raw_tangent_factors(
                trunk_sd,
                ft_sd,
                family=family,
                num_outputs=actual_k,
                device=svd_device,
                canonical_projector=whisper_canon_proj,
            )
            raw_tan_sds.append(raw_tan)
            valid_meta.append(
                {
                    "repo_id": str(ckpt["repo_id"]),
                    "num_outputs": actual_k,
                    "labels": labels,
                    "prompts": [str(p) for p in ckpt["prompts"]],
                }
            )
            log(
                f"  [SVD {ckpt['repo_id']:48s}] K={actual_k:2d} | {time.time() - t_svd0:.2f}s"
            )
        del loaded_whisper
        gc.collect()
    else:
        for ckpt in fam_group["checkpoints"]:
            repo_id = str(ckpt["repo_id"])
            t_ck0 = time.time()
            res = _load_wild_checkpoint_sd(
                family=family,
                repo_id=repo_id,
                trunk_sd=trunk_sd,
                fallback_labels=list(ckpt.get("labels") or []),
                fallback_k=int(ckpt.get("num_outputs") or 1),
            )
            if res is None:
                continue
            ft_sd, actual_k, labels = res
            raw_tan = extract_raw_tangent_factors(
                trunk_sd,
                ft_sd,
                family=family,
                num_outputs=max(2, actual_k) if slot != "llm" else 1,
                device=svd_device,
            )
            del ft_sd
            gc.collect()
            if svd_device.type == "cuda":
                torch.cuda.empty_cache()
            raw_tan_sds.append(raw_tan)
            valid_meta.append(
                {
                    "repo_id": repo_id,
                    "num_outputs": actual_k,
                    "labels": labels,
                    "prompts": [str(p) for p in ckpt["prompts"]],
                }
            )
            log(
                f"  [SVD {repo_id:50s}] K={actual_k:2d} | {time.time() - t_ck0:.2f}s"
            )

    del trunk_sd
    gc.collect()

    if len(raw_tan_sds) < 2:
        raise RuntimeError(f"Family {blueprint} has fewer than 2 valid checkpoints ({len(raw_tan_sds)})!")

    fam_scales = compute_family_tangent_scales(raw_tan_sds)
    encoded_items: list[dict[str, Any]] = []

    for meta, raw_tan in zip(valid_meta, raw_tan_sds, strict=True):
        t_enc0 = time.time()
        scaled_sd = scale_tangent_sd_for_theta(raw_tan, fam_scales)
        z, prep = bridge.encode_single_window(
            scaled_sd, pad_to_window=False, force_native_windows=True
        )
        _, h_mask = split_body_and_head_masks(prep.pos, prep.reference_state_dict)
        head_lape = (
            prep.signals["lape"][h_mask].float().cpu().contiguous()
            if bool(h_mask.any())
            else torch.empty((0, 512), dtype=torch.float32)
        )
        ref_shapes = [
            (k, tuple(v.shape))
            for k, v in prep.reference_state_dict.items()
            if torch.is_tensor(v) and v.is_floating_point() and v.numel() > 0
        ]
        encoded_items.append(
            {
                "task_id": f"{blueprint}::{meta['repo_id']}",
                "repo_id": meta["repo_id"],
                "family": family,
                "blueprint": blueprint,
                "slot": slot,
                "num_outputs": int(meta["num_outputs"]),
                "labels": list(meta["labels"]),
                "prompts": list(meta["prompts"]),
                "latents": z.float().cpu().contiguous(),
                "pos": prep.pos.to(torch.int32).cpu().contiguous(),
                "head_lape": head_lape,
                "reference_shapes": ref_shapes,
            }
        )
        log(
            f"  [Theta-3B Encoded {meta['repo_id']:44s}] tok={z.shape[0]:6,d} "
            f"(head={int(h_mask.sum()):3d}) | {time.time() - t_enc0:.2f}s"
        )

    payload: dict[str, Any] = {
        "family": family,
        "blueprint": blueprint,
        "slot": slot,
        "trunk_repo": trunk_repo,
        "tangent_scales": fam_scales,
        "items": encoded_items,
    }
    if whisper_canon_proj is not None:
        payload["whisper_canonical_projector_shape"] = tuple(whisper_canon_proj[0].shape)

    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(payload, out_path)
    log(
        f"[Saved {blueprint:18s}] {len(encoded_items)} models in {time.time() - t_fam0:.1f}s -> {out_path}"
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--roster",
        type=Path,
        default=ROOT / "data" / "v6_wild_roster_specs.json",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "runs" / "v6_encoded",
    )
    ap.add_argument("--family", type=str, default=None, help="Optional single family filter")
    ap.add_argument("--rebuild", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"[v0.6 Wild Basis Encoder] device={device} | roster={args.roster}")

    roster = json.loads(args.roster.read_text(encoding="utf-8"))
    bridge = get_theta_bridge(device=str(device))

    for fam_group in roster:
        if args.family and fam_group["family"] != args.family and fam_group["blueprint"] != args.family:
            continue
        encode_family_group(
            fam_group=fam_group,
            bridge=bridge,
            out_dir=args.out_dir,
            svd_device=device,
            rebuild=args.rebuild,
        )

    log(f"\n[Done] Encoded all v0.6 wild families + Tier-1 LoRAs in {time.time() - t0:.1f}s -> {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
