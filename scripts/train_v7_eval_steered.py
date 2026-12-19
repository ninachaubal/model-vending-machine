#!/usr/bin/env python3
"""Train unified mvm v0.7.0 Eval-Steered LapeFlowTransformer + LatentEvalHead on ~111 wild checkpoints.

Features:
  1. 100% pickle-free loading from `runs/v7_encoded/<blueprint>.{safetensors,json}`.
  2. `google/embeddinggemma-2` (768-d, single native 8,192-token forward pass + 64-span adaptive pooling).
  3. Eval-Conditioned `SlidingBlockFlowNet` + Differentiable `LatentEvalHead` (`eval_cond_dim=7`) trained
     on real measured 7-axis validation capability deltas (`mc_reasoning`, `coding`, `math`, `tool_active`,
     `tool_abstain`, `ifeval`, `conciseness`) across ~82 1B CausalLM checkpoints (`Llama`, `Gemma`, `Qwen`, `OLMo`).
  4. Arbitrary-K Per-Row Semantic Head DiT trained on zero-overlap `ViT`, `ModernBERT`, and `Whisper` heads
     (including 96 combinatorial K=2..8 hyperplane sub-tasks from `google/vit-base-patch16-224`'s 1,000-class head).
  5. Saves modular lazy-loaded basis shards (`bases/<blueprint>.safetensors`) to `checkpoints/mvm-theta3b-v0.7`
     and mirrors to `checkpoints/mvm-theta3b`.
"""
from __future__ import annotations

import argparse
import copy
import json
import random
import shutil
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from mvm.eval_harness import CAPABILITY_AXES
from mvm.flow_generator import (
    FlowGeneratorConfig,
    LapeFlowTransformer,
    build_token_semantic_conditioning,
    partition_sliding_block_masks,
    resolve_blueprint_token_prior,
    split_body_and_head_masks,
)
from mvm.prompt_encoder import PromptEncoder
from mvm.tangent_manifold import get_tangent_layer_prefix

WILD_BLUEPRINT_TO_FAMILY: dict[str, str] = {
    "hf_llama_1b": "llama",
    "hf_gemma_1b": "gemma",
    "hf_qwen_1b": "qwen",
    "hf_olmo_1b": "olmo",
    "hf_vit_base": "vit",
    "hf_modernbert_base": "modernbert",
    "hf_whisper_small": "whisper",
}


def log(msg: str) -> None:
    print(msg, flush=True)


def _meta_ref_sd(ref_shapes: list[list[Any]]) -> dict[str, torch.Tensor]:
    return {
        str(k): torch.empty(tuple(int(d) for d in sh), dtype=torch.float32, device="meta")
        for k, sh in ref_shapes
    }


def load_v7_encoded_zoo(
    encoded_dir: Path,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, float]], dict[str, list[float]]]:
    items: list[dict[str, Any]] = []
    all_tangent_scales: dict[str, dict[str, float]] = {}
    trunk_eval_baselines: dict[str, list[float]] = {}

    for bp_name in sorted(WILD_BLUEPRINT_TO_FAMILY.keys()):
        js_path = encoded_dir / f"{bp_name}.json"
        st_path = encoded_dir / f"{bp_name}.safetensors"
        if not js_path.is_file() or not st_path.is_file():
            raise FileNotFoundError(f"Missing encoded v0.7 family files: {js_path} / {st_path}")
        manifest = json.loads(js_path.read_text(encoding="utf-8"))
        tensors = load_file(st_path, device="cpu")
        all_tangent_scales[bp_name] = {
            str(k): float(v) for k, v in manifest["tangent_scales"].items()
        }
        if manifest.get("trunk_eval_baseline") is not None:
            trunk_eval_baselines[bp_name] = [float(x) for x in manifest["trunk_eval_baseline"]]

        for raw_it in manifest["items"]:
            pfx = str(raw_it["prefix"])
            lat = tensors[f"{pfx}.latents"].float()
            if not bool(torch.isfinite(lat).all()):
                log(f"  [WARN] Filtering non-finite item {raw_it.get('repo_id')}")
                continue
            it = dict(raw_it)
            it["latents"] = lat
            it["pos"] = tensors[f"{pfx}.pos"].to(torch.int32)
            it["head_lape"] = tensors[f"{pfx}.head_lape"].float()
            it["reference_state_dict"] = _meta_ref_sd(raw_it["reference_shapes"])
            items.append(it)

    return items, all_tangent_scales, trunk_eval_baselines


def build_prior_bank_v7(
    items: list[dict[str, Any]],
    sliding_max_rank: int = 48,
) -> dict[str, Any]:
    by_bp: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for it in items:
        by_bp[it["blueprint"]].append(it)

    bank: dict[str, Any] = {}
    for bp_id, bp_name in enumerate(sorted(by_bp.keys())):
        bp_items = by_bp[bp_name]
        stat_sample = torch.cat(
            [it["latents"][: min(4096, it["latents"].shape[0])].float() for it in bp_items],
            dim=0,
        )
        bp_gmean = stat_sample.mean(dim=0)
        bp_gstd = stat_sample.std(dim=0).clamp(min=0.18)

        ref_sd0 = bp_items[0]["reference_state_dict"]
        f_keys = [
            k
            for k, v in ref_sd0.items()
            if torch.is_tensor(v) and v.is_floating_point() and v.numel() > 0
        ]
        layer_specs: dict[str, Any] = {}
        for layer_idx, key_name in enumerate(f_keys):
            if key_name not in ("classifier.weight", "classifier.bias"):
                continue
            slices = [
                it["latents"][it["pos"][:, 0].long() == layer_idx].float()
                for it in bp_items
            ]
            all_rows = torch.cat(slices, dim=0)
            layer_specs[key_name] = {
                "mean": all_rows.mean(dim=0, keepdim=True),
                "std": all_rows.std(dim=0, keepdim=True).clamp(min=0.22),
                "per_row_tiled": True,
            }

        fam = WILD_BLUEPRINT_TO_FAMILY[bp_name]
        lpfx = get_tangent_layer_prefix(fam)
        nb0, blks0, _ = partition_sliding_block_masks(bp_items[0]["pos"], ref_sd0, lpfx)
        t_nb = int(nb0.sum().item())
        l_anc = len(blks0)
        t_blk = int(blks0[0].sum().item())

        nb_mats: list[torch.Tensor] = []
        per_depth_lists: list[list[torch.Tensor]] = [[] for _ in range(l_anc)]
        for it in bp_items:
            nb_i, blks_i, _ = partition_sliding_block_masks(
                it["pos"], it["reference_state_dict"], lpfx
            )
            nb_mats.append(it["latents"][nb_i].float().reshape(-1))
            for li in range(l_anc):
                per_depth_lists[li].append(it["latents"][blks_i[li]].float())

        nb_stack = torch.stack(nb_mats, dim=0)
        nb_mean_flat = nb_stack.mean(dim=0)
        nb_cent = nb_stack - nb_mean_flat.unsqueeze(0)
        _, nb_s, nb_vh = torch.linalg.svd(nb_cent, full_matrices=False)
        r_nb = max(1, min(int((nb_s > 1e-5).sum().item()), sliding_max_rank, nb_vh.shape[0]))
        nb_basis = nb_vh[:r_nb].contiguous()
        nb_proj = nb_cent @ nb_basis.T
        nb_scales = nb_proj.std(dim=0, correction=0).clamp(min=1e-4)

        depth_means = torch.stack(
            [torch.stack(per_depth_lists[li], dim=0).mean(dim=0) for li in range(l_anc)],
            dim=0,
        )
        blk_res_list: list[torch.Tensor] = []
        for li in range(l_anc):
            mu_li = depth_means[li]
            for blk_lat in per_depth_lists[li]:
                diff = (blk_lat - mu_li).reshape(-1)
                if float(diff.norm().item()) > 1e-4:
                    blk_res_list.append(diff)

        if len(blk_res_list) >= 2:
            blk_mat = torch.stack(blk_res_list, dim=0)
            _, blk_s, blk_vh = torch.linalg.svd(blk_mat, full_matrices=False)
            r_blk = max(
                1,
                min(int((blk_s > 1e-4).sum().item()), sliding_max_rank, blk_vh.shape[0]),
            )
            blk_basis = blk_vh[:r_blk].contiguous()
            blk_proj = blk_mat @ blk_basis.T
            blk_scales = blk_proj.std(dim=0, correction=0).clamp(min=1e-4)
            recon = blk_proj @ blk_basis
            var_exp = 1.0 - float(
                (blk_mat - recon).pow(2).sum() / blk_mat.pow(2).sum().clamp(min=1e-8)
            )
        else:
            r_blk = 1
            blk_basis = torch.zeros((1, t_blk * 128), dtype=torch.float32)
            blk_scales = torch.ones(1, dtype=torch.float32)
            var_exp = 1.0

        bank[bp_name] = {
            "global_mean": bp_gmean,
            "global_std": bp_gstd,
            "layers": layer_specs,
            "sliding_blocks": {
                "bp_id": bp_id,
                "r_nb": r_nb,
                "r_blk": r_blk,
                "anchor_num_layers": l_anc,
                "layer_prefix": lpfx,
                "nb_mean": nb_mean_flat.reshape(t_nb, 128),
                "nb_basis_vh": nb_basis,
                "nb_scales": nb_scales,
                "depth_means": depth_means,
                "blk_basis_vh": blk_basis,
                "blk_scales": blk_scales,
                "mode_weights": torch.ones(sliding_max_rank, dtype=torch.float32),
            },
        }
        log(
            f"  [SlidingBlock {bp_name:18s}] n={len(bp_items):2d} | L={l_anc:2d} | "
            f"T_nb={t_nb:4,d} (r_nb={r_nb:2d}) | T_blk={t_blk:4,d} (r_blk={r_blk:2d}, R2={var_exp:.4f})"
        )
    return bank


def build_combinatorial_head_subtasks(
    zoo_items: list[dict[str, Any]],
    item_label_vecs: dict[int, torch.Tensor],
    generator: LapeFlowTransformer,
    prompt_enc: PromptEncoder,
    *,
    subtasks_per_item: int = 22,
    large_head_subtasks: int = 96,
    seed: int = 2027,
) -> list[dict[str, Any]]:
    """Build permuted k-way `classifier.weight` row sub-tasks (k in 2..10) for zero-shot class composition."""
    rng = random.Random(seed)
    arch_title = {
        "hf_vit_base": "ViT-Base image vision classifier",
        "hf_modernbert_base": "ModernBERT-Base text sequence classifier",
        "hf_whisper_small": "Whisper-Small 16kHz audio classifier",
    }

    raw_specs: list[dict[str, Any]] = []
    prompt_strings: list[str] = []

    for idx_it, it in enumerate(zoo_items):
        labels = it["labels"]
        k_full = len(labels)
        if it["slot"] not in ("vision", "text", "audio") or k_full < 2:
            continue

        _, h_mask = split_body_and_head_masks(it["pos"], it["reference_state_dict"])
        if not bool(h_mask.any()):
            continue

        tm_full, ts_full = resolve_blueprint_token_prior(
            generator.prior_bank,
            it["blueprint"],
            it["pos"],
            it["reference_state_dict"],
            generator.z_mean.cpu(),
            generator.z_std.cpu(),
        )
        z_h = it["latents"][h_mask].float()
        pos_h = it["pos"][h_mask].clone()
        lape_h = it["head_lape"].float()
        tm_h = tm_full[h_mask]
        ts_h = ts_full[h_mask]

        f_keys = [
            k
            for k, v in it["reference_state_dict"].items()
            if torch.is_tensor(v) and v.is_floating_point() and v.numel() > 0
        ]
        cw_lid = f_keys.index("classifier.weight")
        cw_mask_in_h = pos_h[:, 0].long() == cw_lid
        z_cw = z_h[cw_mask_in_h]
        pos_cw = pos_h[cw_mask_in_h]
        lape_cw = lape_h[cw_mask_in_h]
        tm_cw = tm_h[cw_mask_in_h]
        ts_cw = ts_h[cw_mask_in_h]

        cols_per_row = int(z_cw.shape[0]) // k_full
        if cols_per_row * k_full != int(z_cw.shape[0]):
            continue

        lbl_vecs = item_label_vecs[idx_it]
        if k_full == 2:
            n_gen = 4
        elif k_full > 60:
            n_gen = large_head_subtasks
        else:
            n_gen = subtasks_per_item
        possible_ks = [k for k in (2, 3, 4, 5, 6, 8, 10) if k <= k_full]

        for s_i in range(n_gen):
            k_sub = rng.choice(possible_ks)
            if k_full == 2:
                perm = [1, 0] if (s_i % 2 == 1) else [0, 1]
            else:
                perm = rng.sample(range(k_full), k_sub)

            z_rows, pos_rows, lape_rows, tm_rows, ts_rows, tsem_rows = [], [], [], [], [], []
            for out_row, src_row in enumerate(perm):
                r_s = src_row * cols_per_row
                r_e = r_s + cols_per_row
                z_rows.append(z_cw[r_s:r_e])
                p_slice = pos_cw[r_s:r_e].clone()
                p_slice[:, 1] = min(out_row, 9)
                pos_rows.append(p_slice)
                lape_rows.append(lape_cw[r_s:r_e])
                tm_rows.append(tm_cw[r_s:r_e])
                ts_rows.append(ts_cw[r_s:r_e])
                tsem_rows.append(lbl_vecs[src_row].unsqueeze(0).expand(cols_per_row, -1))

            chosen_lbls = [labels[r] for r in perm]
            atag = arch_title.get(it["blueprint"], f"{it['slot']} classifier")
            p_txt = (
                f"Binary {atag}: distinguish {chosen_lbls[0]} versus {chosen_lbls[1]}"
                if k_sub == 2
                else f"{k_sub}-class {atag} for: {', '.join(chosen_lbls)}"
            )
            prompt_strings.append(p_txt)
            raw_specs.append(
                {
                    "blueprint": it["blueprint"],
                    "z_h": torch.cat(z_rows, dim=0),
                    "pos_h": torch.cat(pos_rows, dim=0),
                    "lape_h": torch.cat(lape_rows, dim=0),
                    "tm_h": torch.cat(tm_rows, dim=0),
                    "ts_h": torch.cat(ts_rows, dim=0),
                    "tsem_h": torch.cat(tsem_rows, dim=0),
                }
            )

    if not raw_specs:
        return []

    pcond = prompt_enc.encode_with_tokens(
        prompt_strings, max_tokens=generator.config.max_prompt_tokens
    )
    for i, sp in enumerate(raw_specs):
        sp["p_pool"] = pcond.pooled[i]
        sp["p_tok"] = pcond.tokens[i]
        sp["p_mask"] = pcond.mask[i]
    return raw_specs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoded-dir", type=Path, default=ROOT / "runs" / "v7_encoded")
    ap.add_argument("--flow-steps-train", type=int, default=8500)
    ap.add_argument("--batch-size", type=int, default=48)
    ap.add_argument("--lr", type=float, default=8.0e-4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument(
        "--out-checkpoint",
        type=Path,
        default=ROOT / "checkpoints" / "mvm-theta3b-v0.8",
    )
    ap.add_argument("--ckpt-version", type=str, default="0.8.0")
    ap.add_argument("--mirror-default", action="store_true", default=True)
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t_all0 = time.time()

    log(f"[mvm v0.7.0 Eval-Steered Trainer] device={device} | encoded_dir={args.encoded_dir}")
    zoo_items, all_tangent_scales, trunk_eval_baselines = load_v7_encoded_zoo(args.encoded_dir)

    slot_counts: dict[str, int] = defaultdict(int)
    bp_counts: dict[str, int] = defaultdict(int)
    for it in zoo_items:
        slot_counts[it["slot"]] += 1
        bp_counts[it["blueprint"]] += 1

    log(f"\n=== [Loaded v0.7 Zoo] {len(zoo_items)} models across {len(bp_counts)} modular families ===")
    for bp_k, cnt in sorted(bp_counts.items()):
        log(f"  {bp_k:22s}: {cnt:3d} models")

    # Compute 7-axis capability delta normalization scales across all profiled 1B LLMs
    raw_deltas = [
        torch.tensor(it["eval_delta"], dtype=torch.float32)
        for it in zoo_items
        if it.get("eval_delta") is not None and len(it["eval_delta"]) == len(CAPABILITY_AXES)
    ]
    if raw_deltas:
        d_mat = torch.stack(raw_deltas, dim=0)
        eval_delta_scales = d_mat.std(dim=0, correction=0).clamp(3.5, 25.0)
    else:
        eval_delta_scales = torch.full((len(CAPABILITY_AXES),), 10.0, dtype=torch.float32)
    log(
        "  [Eval Delta Scales] "
        + ", ".join(f"{ax}={float(sc):.2f}" for ax, sc in zip(CAPABILITY_AXES, eval_delta_scales))
    )

    ref_zoo_embs: dict[str, list[float]] = {}
    for bp_k in sorted(bp_counts.keys()):
        vecs = [it["latents"].float().mean(dim=0) for it in zoo_items if it["blueprint"] == bp_k]
        if vecs:
            ref_zoo_embs[bp_k] = torch.stack(vecs).mean(dim=0).tolist()

    cfg = FlowGeneratorConfig(
        latent_dim=128,
        lape_dim=512,
        prompt_dim=768,
        max_prompt_tokens=64,
        d_model=384,
        num_layers=6,
        num_heads=6,
        mlp_ratio=4,
        prompt_dropout=0.10,
        subspace_rank=48,
        subspace_layers=4,
        max_blueprints=32,
        sliding_block_rank=48,
        sliding_block_layers=4,
        eval_cond_dim=len(CAPABILITY_AXES),
        eval_dropout=0.20,
    )
    generator = LapeFlowTransformer(cfg).to(device)
    sampled_lat = torch.cat(
        [it["latents"][: min(1024, it["latents"].shape[0])].float() for it in zoo_items],
        dim=0,
    )
    generator.set_latent_stats(
        sampled_lat.mean(dim=0), sampled_lat.std(dim=0).clamp(min=0.05)
    )

    t_pb0 = time.time()
    generator.prior_bank = build_prior_bank_v7(
        zoo_items,
        sliding_max_rank=cfg.sliding_block_rank,
    )
    log(f"[Prior Bank] Built {len(generator.prior_bank)}-family modular prior bank in {time.time() - t_pb0:.2f}s")

    t_pe0 = time.time()
    prompt_enc = PromptEncoder(PromptEncoder.DEFAULT_MODEL_ID, device=str(device))

    max_blocks = max(
        int(entry["sliding_blocks"]["anchor_num_layers"])
        for entry in generator.prior_bank.values()
    )
    max_sb_win = 1 + max_blocks
    sb_rmax = cfg.sliding_block_rank

    item_pconds: list[list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]] = []
    item_label_vecs: dict[int, torch.Tensor] = {}
    sb_indices: list[int] = []
    item_sb_targets: dict[
        int, tuple[torch.Tensor, int, torch.Tensor, torch.Tensor, int, torch.Tensor, float]
    ] = {}

    head_records: list[dict[str, Any]] = []
    head_buckets: dict[int, list[int]] = defaultdict(list)

    for idx_it, it in enumerate(zoo_items):
        pcond = prompt_enc.encode_with_tokens(it["prompts"], max_tokens=cfg.max_prompt_tokens)
        lbl_vecs = (
            prompt_enc.encode_labels(it["labels"], slot=it["slot"])
            if (it["labels"] and it["slot"] in ("vision", "text", "audio"))
            else torch.empty((0, cfg.prompt_dim), dtype=torch.float32)
        )
        item_label_vecs[idx_it] = lbl_vecs
        _, h_mask = split_body_and_head_masks(it["pos"], it["reference_state_dict"])
        has_head = bool(h_mask.any())
        n_head_toks = int(h_mask.sum().item()) if has_head else 0

        plist: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []
        for k_p in range(len(it["prompts"])):
            if has_head and n_head_toks <= 180:
                t_sem_full = build_token_semantic_conditioning(
                    pos=it["pos"],
                    reference_state_dict=it["reference_state_dict"],
                    pooled_prompt=pcond.pooled[k_p],
                    label_vecs=lbl_vecs,
                )
                t_sem_h = t_sem_full[h_mask]
            else:
                t_sem_h = pcond.pooled[k_p].unsqueeze(0)
            plist.append((pcond.pooled[k_p], pcond.tokens[k_p], pcond.mask[k_p], t_sem_h))
        item_pconds.append(plist)

        sb_spec = generator.prior_bank[it["blueprint"]]["sliding_blocks"]
        bp_id = int(sb_spec["bp_id"])
        r_nb = int(sb_spec["r_nb"])
        r_blk = int(sb_spec["r_blk"])
        lpfx = str(sb_spec["layer_prefix"])
        nb_m, blk_ms, _ = partition_sliding_block_masks(
            it["pos"], it["reference_state_dict"], lpfx
        )
        l_anc = len(blk_ms)

        c_seq = torch.zeros((max_sb_win, sb_rmax), dtype=torch.float32)
        m_seq = torch.zeros((max_sb_win, sb_rmax), dtype=torch.bool)
        w_val = torch.zeros(max_sb_win, dtype=torch.bool)

        nb_flat = it["latents"][nb_m].float().reshape(-1)
        nb_mean = sb_spec["nb_mean"].float().reshape(-1)
        nb_vh = sb_spec["nb_basis_vh"].float()[:r_nb]
        nb_sc = sb_spec["nb_scales"].float()[:r_nb]
        c_seq[0, :r_nb] = ((nb_flat - nb_mean) @ nb_vh.T) / nb_sc
        m_seq[0, :r_nb] = True
        w_val[0] = True

        d_means = sb_spec["depth_means"].float()
        blk_vh = sb_spec["blk_basis_vh"].float()[:r_blk]
        blk_sc = sb_spec["blk_scales"].float()[:r_blk]
        for li in range(l_anc):
            b_flat = it["latents"][blk_ms[li]].float().reshape(-1)
            mu_flat = d_means[li].reshape(-1)
            c_seq[1 + li, :r_blk] = ((b_flat - mu_flat) @ blk_vh.T) / blk_sc
            m_seq[1 + li, :r_blk] = True
            w_val[1 + li] = True

        if it.get("eval_delta") is not None and len(it["eval_delta"]) == len(CAPABILITY_AXES):
            ev_norm = (
                torch.tensor(it["eval_delta"], dtype=torch.float32) / eval_delta_scales
            ).clamp(-3.0, 3.0)
            ev_valid = 1.0
        else:
            ev_norm = torch.zeros(len(CAPABILITY_AXES), dtype=torch.float32)
            ev_valid = 0.0

        item_sb_targets[idx_it] = (c_seq, bp_id, w_val, m_seq, l_anc, ev_norm, ev_valid)
        sb_indices.append(idx_it)

        # Keep full head batches bounded (`<= 180` tokens -> `K <= 45`); `K > 45` heads contribute via combinatorial subtasks!
        if has_head and n_head_toks <= 180:
            tm, ts = resolve_blueprint_token_prior(
                generator.prior_bank,
                it["blueprint"],
                it["pos"],
                it["reference_state_dict"],
                generator.z_mean.cpu(),
                generator.z_std.cpu(),
            )
            z_h = it["latents"][h_mask].float()
            pos_h = it["pos"][h_mask].clone()
            pos_h[:, 1] = pos_h[:, 1].clamp(max=9)
            lape_h = it["head_lape"].float()
            for pp, pt, pm, tsem_h in plist:
                rec_idx = len(head_records)
                head_records.append(
                    {
                        "blueprint": it["blueprint"],
                        "z_h": z_h,
                        "pos_h": pos_h,
                        "lape_h": lape_h,
                        "tm_h": tm[h_mask],
                        "ts_h": ts[h_mask],
                        "p_pool": pp,
                        "p_tok": pt,
                        "p_mask": pm,
                        "tsem_h": tsem_h,
                    }
                )
                head_buckets[int(z_h.shape[0])].append(rec_idx)

    combo_subtasks = build_combinatorial_head_subtasks(
        zoo_items,
        item_label_vecs,
        generator,
        prompt_enc,
        subtasks_per_item=22,
        large_head_subtasks=96,
        seed=args.seed,
    )
    for sp in combo_subtasks:
        rec_idx = len(head_records)
        head_records.append(sp)
        head_buckets[int(sp["z_h"].shape[0])].append(rec_idx)

    log(
        f"[EmbeddingGemma 2 Specs] Encoded all specs & {len(combo_subtasks)} combinatorial head sub-tasks "
        f"({len(head_records)} head records across {len(head_buckets)} arity buckets) in {time.time() - t_pe0:.2f}s"
    )

    del prompt_enc
    if device.type == "cuda":
        torch.cuda.empty_cache()

    sb_weights = torch.tensor(
        [
            (1.40 if zoo_items[i]["slot"] == "llm" else 1.0)
            / (bp_counts[zoo_items[i]["blueprint"]] ** 0.85)
            for i in sb_indices
        ],
        dtype=torch.float32,
    )
    sb_weights = sb_weights / sb_weights.sum()

    head_bkeys = sorted(head_buckets.keys())
    head_bweights = torch.tensor(
        [float(len(head_buckets[hk])) ** 0.65 for hk in head_bkeys],
        dtype=torch.float32,
    )
    head_bweights = head_bweights / head_bweights.sum()

    ema_gen = copy.deepcopy(generator).eval()
    ema_gen.requires_grad_(False)
    ema_decay = 0.994

    opt = torch.optim.AdamW(
        generator.parameters(), lr=args.lr, weight_decay=1e-2, betas=(0.9, 0.95)
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=args.flow_steps_train, eta_min=2e-5
    )

    generator.train()
    t_tr0 = time.time()
    loss_hist: list[float] = []
    bsz = args.batch_size
    head_bsz = min(32, bsz)

    for step in range(1, args.flow_steps_train + 1):
        opt.zero_grad(set_to_none=True)

        sb_loc = torch.multinomial(sb_weights, bsz, replacement=True).tolist()
        sb_chosen = [sb_indices[j] for j in sb_loc]
        csb_b = torch.stack([item_sb_targets[i][0] for i in sb_chosen]).to(device)
        bpsb_b = torch.tensor(
            [item_sb_targets[i][1] for i in sb_chosen], dtype=torch.long, device=device
        )
        wvsb_b = torch.stack([item_sb_targets[i][2] for i in sb_chosen]).to(device)
        mmsb_b = torch.stack([item_sb_targets[i][3] for i in sb_chosen]).to(device)
        nbsb_b = torch.tensor(
            [item_sb_targets[i][4] for i in sb_chosen], dtype=torch.long, device=device
        )
        evsb_b = torch.stack([item_sb_targets[i][5] for i in sb_chosen]).to(device)
        evms_b = torch.tensor(
            [item_sb_targets[i][6] for i in sb_chosen], dtype=torch.float32, device=device
        )

        sbpp_l, sbpt_l, sbpm_l = [], [], []
        for i in sb_chosen:
            pp, pt, pm, _ = random.choice(item_pconds[i])
            sbpp_l.append(pp)
            sbpt_l.append(pt)
            sbpm_l.append(pm)

        hb_idx = int(torch.multinomial(head_bweights, 1).item())
        hk = head_bkeys[hb_idx]
        bucket_pool = head_buckets[hk]
        h_chosen = [random.choice(bucket_pool) for _ in range(head_bsz)]
        zh_b = torch.stack([head_records[r]["z_h"] for r in h_chosen]).to(device)
        posh_b = torch.stack([head_records[r]["pos_h"] for r in h_chosen]).to(device)
        lapeh_b = torch.stack([head_records[r]["lape_h"] for r in h_chosen]).to(device)
        tmh_b = torch.stack([head_records[r]["tm_h"] for r in h_chosen]).to(device)
        tsh_b = torch.stack([head_records[r]["ts_h"] for r in h_chosen]).to(device)
        hpp_b = torch.stack([head_records[r]["p_pool"] for r in h_chosen]).to(device)
        hpt_b = torch.stack([head_records[r]["p_tok"] for r in h_chosen]).to(device)
        hpm_b = torch.stack([head_records[r]["p_mask"] for r in h_chosen]).to(device)
        hsem_b = torch.stack([head_records[r]["tsem_h"] for r in h_chosen]).to(device)
        vmh_b = torch.ones((head_bsz, hk), dtype=torch.bool, device=device)

        with torch.autocast("cuda", enabled=(device.type == "cuda"), dtype=torch.bfloat16):
            loss_sb = generator.compute_sliding_block_flow_loss(
                c_seq_target=csb_b,
                bp_ids=bpsb_b,
                window_valid_mask=wvsb_b,
                mode_mask=mmsb_b,
                num_blocks_vec=nbsb_b,
                prompt_emb=torch.stack(sbpp_l).to(device),
                prompt_tokens=torch.stack(sbpt_l).to(device),
                prompt_mask=torch.stack(sbpm_l).to(device),
                eval_cond=evsb_b,
                eval_valid_mask=evms_b,
                eval_head_weight=0.25,
            )
            loss_head = generator.compute_flow_loss(
                z_target_raw=zh_b,
                pos=posh_b,
                lape=lapeh_b,
                prompt_emb=hpp_b,
                valid_mask=vmh_b,
                prompt_tokens=hpt_b,
                prompt_mask=hpm_b,
                token_sem=hsem_b,
                tok_mean=tmh_b,
                tok_std=tsh_b,
            )
            loss = 1.30 * loss_sb + loss_head

        loss.backward()
        torch.nn.utils.clip_grad_norm_(generator.parameters(), 1.0)
        opt.step()
        sched.step()
        with torch.no_grad():
            for p_ema, p_cur in zip(ema_gen.parameters(), generator.parameters()):
                p_ema.mul_(ema_decay).add_(p_cur, alpha=1.0 - ema_decay)

        loss_hist.append(float(loss.item()))
        if step % 850 == 0 or step == 1 or step == args.flow_steps_train:
            rec = sum(loss_hist[-80:]) / len(loss_hist[-80:])
            log(
                f"  [Flow v0.7 step {step:5d}/{args.flow_steps_train}] "
                f"loss={rec:.4f} (slide+eval={loss_sb.item():.3f}, head={loss_head.item():.3f}) "
                f"| elapsed={time.time() - t_tr0:.1f}s"
            )

    # Audit LatentEvalHead fit on clean t=1 LLM coordinates
    ema_gen.prior_bank = generator.prior_bank
    with torch.no_grad():
        llm_sb_idxs = [i for i in sb_indices if item_sb_targets[i][6] > 0.5]
        if llm_sb_idxs:
            c_all = torch.stack([item_sb_targets[i][0] for i in llm_sb_idxs]).to(device)
            bp_all = torch.tensor([item_sb_targets[i][1] for i in llm_sb_idxs], dtype=torch.long, device=device)
            wv_all = torch.stack([item_sb_targets[i][2] for i in llm_sb_idxs]).to(device)
            mm_all = torch.stack([item_sb_targets[i][3] for i in llm_sb_idxs]).to(device)
            ev_true = torch.stack([item_sb_targets[i][5] for i in llm_sb_idxs]).to(device)
            ev_pred = ema_gen.predict_latent_eval_delta(
                c_all,
                torch.ones(len(llm_sb_idxs), device=device),
                bp_all,
                window_valid_mask=wv_all,
                mode_mask=mm_all,
            )
            ev_mse = float((ev_pred - ev_true).pow(2).mean().item())
            ss_res = float((ev_true - ev_pred).pow(2).sum().item())
            ss_tot = float((ev_true - ev_true.mean(dim=0, keepdim=True)).pow(2).sum().item())
            ev_r2 = round(1.0 - ss_res / max(ss_tot, 1e-8), 4)
        else:
            ev_mse, ev_r2 = 0.0, 0.0
    log(f"[LatentEvalHead Audit] clean t=1 MSE={ev_mse:.4f} | R2={ev_r2:.4f} across {len(llm_sb_idxs)} profiled 1B LLMs")

    flow_train_sec = round(time.time() - t_tr0, 2)
    final_flow_loss = round(sum(loss_hist[-80:]) / len(loss_hist[-80:]), 5)

    ckpt_meta: dict[str, Any] = {
        "version": str(args.ckpt_version),
        "prompt_encoder": PromptEncoder.DEFAULT_MODEL_ID,
        "prompt_max_input_tokens": PromptEncoder.MAX_INPUT_TOKENS,
        "prompt_span_tokens": cfg.max_prompt_tokens,
        "eval_axes": list(CAPABILITY_AXES),
        "trunk_eval_baselines": trunk_eval_baselines,
        "eval_delta_scales": [round(float(x), 4) for x in eval_delta_scales.tolist()],
        "latent_eval_head_r2": ev_r2,
        "trained_steps": args.flow_steps_train,
        "flow_train_seconds": flow_train_sec,
        "final_flow_loss": final_flow_loss,
        "zoo_size": len(zoo_items),
        "slot_counts": dict(slot_counts),
        "blueprint_counts": dict(bp_counts),
        "hf_autoconfig_anchors": {
            "llama": "hf_llama_1b",
            "gemma": "hf_gemma_1b",
            "qwen": "hf_qwen_1b",
            "olmo": "hf_olmo_1b",
            "vit": "hf_vit_base",
            "modernbert": "hf_modernbert_base",
            "whisper": "hf_whisper_small",
        },
        "tangent_scales": all_tangent_scales,
        "reference_zoo_embeddings": ref_zoo_embs,
    }

    ema_gen.save_safetensors_dir(
        args.out_checkpoint,
        metadata=ckpt_meta,
        modular_bases=True,
    )
    v06_readme = ROOT / "checkpoints" / "mvm-theta3b-v0.6" / "README.md"
    if not (args.out_checkpoint / "README.md").is_file() and v06_readme.is_file():
        shutil.copy2(v06_readme, args.out_checkpoint / "README.md")
    v06_arch_png = ROOT / "assets" / "mvm_architecture.png"
    if v06_arch_png.is_file():
        shutil.copy2(v06_arch_png, args.out_checkpoint / "mvm_architecture.png")

    log(f"\n[Saved Checkpoint] {args.out_checkpoint} (modular_bases=True, format=mvm-lape-flow-v4-safetensors)")

    if args.mirror_default:
        default_dir = ROOT / "checkpoints" / "mvm-theta3b"
        if default_dir.resolve() != args.out_checkpoint.resolve():
            if default_dir.exists():
                shutil.rmtree(default_dir)
            shutil.copytree(args.out_checkpoint, default_dir)
            log(f"[Mirrored Default] {default_dir}")

    total_bytes = sum(p.stat().st_size for p in args.out_checkpoint.rglob("*") if p.is_file())
    log(
        f"[Done] mvm v0.7.0 trained in {time.time() - t_all0:.1f}s "
        f"| checkpoint_size={total_bytes / (1024 * 1024):.1f} MiB"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
