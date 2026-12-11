#!/usr/bin/env python3
"""Train & evaluate mvm v0.4: Unified Dual-Tier (Micro <1M + Mini 2.18M-3.99M) Generator!

Scale ladder calibrated toward 1B-30B open-weights LLMs (Gemma / Inkling-Mini):
  - micro (<1M params, <=2,048 Theta tokens): 11 blueprints (570 specialists from runs/zoo_v3_10slot.pt)
  - mini  (1M-25M params, stretched 8K-16K Theta windows): 4 blueprints (~166 specialists):
       1. vision_vit_6l         (3.98M params, 15,760 Theta tokens): 6-layer d=256 dynamic-res ViT (K=2..5+)
       2. diffusion_unet_64     (3.99M params, 16,241 Theta tokens): Native 64x64 RGB x1-Rectified-Flow UNet + 8-head ViT
       3. chargpt_4l            (3.22M params, 12,566 Theta tokens): 4-layer d=256 causal Character-GPT micro-LM
       4. lora_qwen3_1p7b_full  (2.18M params,  8,512 Theta tokens): All 28 layers x 7 Attn+SwiGLU MLP Qwen3-1.7B PEFT LoRAs
  - [roadmap: small (25M-300M) -> base (300M-3B, Inkling-Mini/Gemma-2B) -> large (3B-30B, Gemma-27B)]
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import os
import random
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import train_v3_mvm as tv3  # noqa: E402

EncodedZooItem = tv3.EncodedZooItem
PendingSpec = tv3.PendingSpec
sys.modules["__main__"].EncodedZooItem = EncodedZooItem

from mvm.blueprints import CharGPT4L, build_blueprint_model  # noqa: E402
from mvm.engine import load_vended_model, vend_model  # noqa: E402
from mvm.flow_generator import (  # noqa: E402
    FlowGeneratorConfig,
    LapeFlowTransformer,
    build_token_semantic_conditioning,
    resolve_blueprint_token_prior,
    split_body_and_head_masks,
)
from mvm.lora_utils import (  # noqa: E402
    FULL_LORA_MODULES,
    QwenLoRACartridge,
    attach_lora_to_causal_lm,
    canonicalize_lora_svd,
)
from mvm.prompt_encoder import PromptEncoder  # noqa: E402
from mvm.theta_bridge import ThetaBridge, _stretched_window_qk_scale, get_theta_bridge  # noqa: E402


def log(msg: str) -> None:
    print(msg, flush=True)


@torch.inference_mode()
def batch_encode_stretched(bridge: ThetaBridge, pending: list[PendingSpec]) -> list[EncodedZooItem]:
    """Batch-encode Mini-tier specialists through stretched-window Theta-3B with bfloat16 autocast + Log-N QK scaling."""
    by_len: dict[int, list[tuple[PendingSpec, Any]]] = defaultdict(list)
    for item in pending:
        prep = bridge.prepare_single_window(item.state_dict, pad_to_window=False)
        by_len[prep.n_valid_tokens].append((item, prep))

    encoded_out: list[EncodedZooItem] = []
    use_amp = bridge.device.type == "cuda"
    for n_tok, bucket in sorted(by_len.items()):
        bs = 4 if n_tok >= 14000 else (8 if n_tok >= 7000 else 16)
        qk_alpha = 0.5 if n_tok > bridge.NATIVE_WINDOW_TOKENS else 0.0
        tokens_list = [p.tokens for _, p in bucket]
        pos_list = [p.pos for _, p in bucket]
        sig_list = [p.signals for _, p in bucket]
        with (
            torch.autocast(bridge.device.type, enabled=use_amp, dtype=torch.bfloat16),
            _stretched_window_qk_scale(bridge.pipeline.model, seq_len=n_tok, alpha=qk_alpha),
        ):
            zs = bridge.pipeline.model.encode(
                tokens_list, pos_list, signals=sig_list, batch_size=bs
            )
        for (spec, prep), z in zip(bucket, zs, strict=True):
            encoded_out.append(
                EncodedZooItem(
                    task_id=spec.task_id,
                    slot=spec.slot,
                    blueprint=spec.blueprint,
                    num_outputs=spec.num_outputs,
                    labels=spec.labels,
                    prompts=spec.prompts,
                    latents=z.float().cpu(),
                    pos=prep.pos,
                    lape=prep.signals["lape"].float(),
                    reference_state_dict=prep.reference_state_dict,
                    oracle_metric=spec.oracle_metric,
                )
            )
    return encoded_out


def build_prior_bank_v4(
    items: list[EncodedZooItem],
    micro_max_rank: int = 48,
    mini_max_rank: int = 42,
) -> dict[str, Any]:
    """Build unified 15-blueprint prior bank, omitting dead body layer tables on >2,048-token Mini-tier blueprints."""
    by_bp: dict[str, list[EncodedZooItem]] = defaultdict(list)
    for it in items:
        by_bp[it.blueprint].append(it)

    bank: dict[str, Any] = {}
    for bp_id, bp_name in enumerate(sorted(by_bp.keys())):
        bp_items = by_bp[bp_name]
        all_bp_lat = torch.cat([it.latents for it in bp_items], dim=0)
        bp_gmean = all_bp_lat.mean(dim=0)
        bp_gstd = all_bp_lat.std(dim=0).clamp(min=0.20)

        ref_sd = bp_items[0].reference_state_dict
        b_mask0, _ = split_body_and_head_masks(bp_items[0].pos, ref_sd)
        n_body = int(b_mask0.sum().item())
        is_mini = n_body > 2048

        f_keys = [
            k for k, v in ref_sd.items() if torch.is_tensor(v) and v.is_floating_point() and v.numel() > 0
        ]
        layer_specs: dict[str, Any] = {}
        for layer_idx, key_name in enumerate(f_keys):
            is_head_w = key_name == "classifier.weight"
            is_head_b = key_name == "classifier.bias"
            if is_mini and not (is_head_w or is_head_b):
                continue
            slices = [it.latents[it.pos[:, 0].long() == layer_idx] for it in bp_items]
            if is_head_w or any(s.shape != slices[0].shape for s in slices):
                all_rows = torch.cat(slices, dim=0)
                layer_specs[key_name] = {
                    "mean": all_rows.mean(dim=0, keepdim=True),
                    "std": all_rows.std(dim=0, keepdim=True).clamp(min=0.25),
                    "per_row_tiled": True,
                }
            else:
                stacked = torch.stack(slices, dim=0)
                layer_specs[key_name] = {
                    "mean": stacked.mean(dim=0),
                    "std": stacked.std(dim=0).clamp(min=0.18),
                    "per_row_tiled": False,
                }

        body_mats = []
        for it in bp_items:
            bm_i, _ = split_body_and_head_masks(it.pos, it.reference_state_dict)
            if int(bm_i.sum().item()) == n_body:
                body_mats.append(it.latents[bm_i].float().reshape(-1))

        subspace_spec: dict[str, Any] | None = None
        if len(body_mats) >= 2 and n_body > 0:
            z_mat = torch.stack(body_mats, dim=0)
            mean_flat = z_mat.mean(dim=0)
            centered = z_mat - mean_flat.unsqueeze(0)
            _, s_vals, vh = torch.linalg.svd(centered, full_matrices=False)
            n_pos = int((s_vals > 1e-3).sum().item())
            cap_r = mini_max_rank if is_mini else micro_max_rank
            r_eff = max(1, min(n_pos, cap_r, vh.shape[0]))
            basis_vh = vh[:r_eff].contiguous()
            proj = centered @ basis_vh.T
            scales = proj.std(dim=0, correction=0).clamp(min=1e-3)
            mw = (scales / scales.mean().clamp(min=1e-6)).clamp(0.35, 3.0)
            mw_pad = torch.zeros(micro_max_rank, dtype=torch.float32)
            mw_pad[:r_eff] = mw
            subspace_spec = {
                "bp_id": bp_id,
                "r_eff": r_eff,
                "mean_body": mean_flat.reshape(n_body, 128),
                "basis_vh": basis_vh.to(torch.bfloat16),
                "scales": scales,
                "mode_weights": mw_pad,
            }

        entry: dict[str, Any] = {
            "global_mean": bp_gmean,
            "global_std": bp_gstd,
            "layers": layer_specs,
        }
        if subspace_spec is not None:
            entry["subspace"] = subspace_spec
        bank[bp_name] = entry
    return bank


def colorize_fmn_64(u8_rgb: torch.Tensor, rgb_tuple: tuple[float, float, float], device: torch.device) -> torch.Tensor:
    """Turn Fashion-MNIST [N, 32, 32, 3] uint8 into crisp 64x64 [-1, 1] RGB [N, 3, 64, 64]."""
    x32 = tv3.colorize_fmn_gray(u8_rgb, rgb_tuple, device)
    x64 = F.interpolate(x32, size=(64, 64), mode="bicubic", align_corners=False)
    return x64.clamp(-1.0, 1.0)


def prompts_for_vision_mini(labels: list[str]) -> list[str]:
    if len(labels) == 2:
        a, b = labels
        ap = tv3.CIFAR10_PLURALS.get(a, f"{a}s")
        bp = tv3.CIFAR10_PLURALS.get(b, f"{b}s")
        return [
            f"Binary 6-layer ViT 64x64 vision classifier: distinguish {ap} from {bp}",
            f"Multi-million ViT-6L vision classifier to classify {a} vs {b}",
            f"Mini-tier high-capacity vision detector separating {ap} and {bp}",
        ]
    joined = ", ".join(labels)
    return [
        f"{len(labels)}-class 6-layer ViT 64x64 vision classifier: {joined}",
        f"Multi-million ViT-6L vision model recognizing: {joined}",
        f"Mini-tier high-capacity {len(labels)}-class vision classifier for: {joined}",
    ]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--flow-steps-train", type=int, default=7200)
    ap.add_argument("--micro-batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=8.5e-4)
    ap.add_argument("--reuse-mini-zoo", action="store_true")
    ap.add_argument("--patch-mini-gauge", action="store_true")
    ap.add_argument(
        "--out-checkpoint",
        type=Path,
        default=ROOT / "checkpoints" / "mvm-theta3b-v0.4",
    )
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t_all0 = time.time()
    bridge = get_theta_bridge(device=str(device))
    prompt_enc = PromptEncoder(device=str(device))

    v3_zoo_path = ROOT / "runs" / "zoo_v3_10slot.pt"
    mini_zoo_cache_path = ROOT / "runs" / "zoo_v4_mini_addon.pt"
    if not v3_zoo_path.is_file():
        raise FileNotFoundError(f"Expected cached micro-tier zoo at {v3_zoo_path}")

    log(f"[Zoo] Loading 570 micro-tier specialists from {v3_zoo_path}...")
    micro_blob = torch.load(v3_zoo_path, map_location="cpu", weights_only=False)
    micro_items: list[EncodedZooItem] = micro_blob["zoo_items"]
    log(f"  Loaded {len(micro_items)} micro-tier items across {len({it.blueprint for it in micro_items})} blueprints.")

    vis = tv3.load_unified_vision_120(device)
    vx_tr, vy_tr, vx_te, vy_te, vnames = vis["x_tr"], vis["y_tr"], vis["x_te"], vis["y_te"], vis["names"]
    vname_to_id = {n: idx for idx, n in enumerate(vnames)}

    heldout_c10_unordered = {(0, 3), (8, 5), (9, 6), (1, 4), (2, 7), (8, 3)}
    heldout_c100_pairs = [
        ("rocket", "tiger"),
        ("tiger", "rocket"),
        ("sunflower", "oak tree"),
        ("whale", "skyscraper"),
        ("sneaker", "dress"),
    ]
    heldout_diffusion_pairs = [(0, 5), (1, 2), (3, 7), (2, 1), (4, 6), (5, 0)]
    heldout_diffusion_set = set(heldout_diffusion_pairs)
    heldout_chargpt_pairs = [("json", "flight"), ("sql", "crew"), ("kv", "agent"), ("xml", "weather")]
    heldout_chargpt_set = set(heldout_chargpt_pairs)
    heldout_lora_pairs = [("xml_packet", "aloha"), ("json_card", "pirate"), ("yaml_block", "mission"), ("kv_badge", "scholar")]
    heldout_lora_set = set(heldout_lora_pairs)

    log("[Referees] Preparing Fashion-MNIST Color x Garment banks & Shape/Color Referees...")
    diff64_tr_bank: dict[tuple[int, int], torch.Tensor] = {}
    diff_ref_x, diff_ref_shape_y, diff_ref_color_y = [], [], []
    need_mini_build = not (args.reuse_mini_zoo and mini_zoo_cache_path.is_file())
    need_tr_banks = need_mini_build or args.patch_mini_gauge
    for g_idx, (_, fmn_cls) in enumerate(tv3.DIFFUSION_GARMENTS):
        g_u8_tr = vis["fmn_u8_tr"][vis["fmn_y_tr"] == fmn_cls][:1600]
        g_u8_te = vis["fmn_u8_te"][vis["fmn_y_te"] == fmn_cls][:300]
        for c_idx, (_, rgb_t) in enumerate(tv3.DIFFUSION_COLORS):
            if need_tr_banks:
                diff64_tr_bank[(c_idx, g_idx)] = colorize_fmn_64(g_u8_tr, rgb_t, device).to(torch.bfloat16)
            te_col = tv3.colorize_fmn_gray(g_u8_te, rgb_t, device)
            diff_ref_x.append(te_col)
            diff_ref_shape_y.append(torch.full((te_col.shape[0],), g_idx, dtype=torch.long, device=device))
            diff_ref_color_y.append(torch.full((te_col.shape[0],), c_idx, dtype=torch.long, device=device))

    ref_all_x = torch.cat(diff_ref_x, dim=0)
    ref_shape_y = torch.cat(diff_ref_shape_y, dim=0)
    ref_color_y = torch.cat(diff_ref_color_y, dim=0)

    def train_referee(num_out: int, targets: torch.Tensor, steps: int) -> nn.Module:
        torch.manual_seed(42)
        m = build_blueprint_model("vision_convnext_pico", num_outputs=num_out).to(device)
        opt = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=1e-2)
        m.train()
        for _ in range(steps):
            idx = torch.randint(0, ref_all_x.shape[0], (256,), device=device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", enabled=(device.type == "cuda"), dtype=torch.bfloat16):
                noisy = ref_all_x[idx] + 0.06 * torch.randn_like(ref_all_x[idx])
                loss = F.cross_entropy(m(noisy), targets[idx])
            loss.backward()
            opt.step()
        return m.eval()

    shape_referee = train_referee(len(tv3.DIFFUSION_GARMENTS), ref_shape_y, 380)
    color_referee = train_referee(len(tv3.DIFFUSION_COLORS), ref_color_y, 280)

    @torch.no_grad()
    def eval_diffusion_any_res(model_u: nn.Module, c_idx: int, g_idx: int, n_samples: int = 48, img_size: int = 64) -> dict[str, float]:
        imgs01 = model_u.to(device).sample(num_samples=n_samples, steps=24, seed=123, image_size=img_size).to(device)
        imgs_m11 = imgs01 * 2.0 - 1.0
        if imgs_m11.shape[-1] != 32:
            imgs_m11 = F.interpolate(imgs_m11, size=(32, 32), mode="area")
        sp = shape_referee(imgs_m11).argmax(dim=-1)
        cp = color_referee(imgs_m11).argmax(dim=-1)
        s_ok = sp == g_idx
        c_ok = cp == c_idx
        return {
            "shape_hit_pct": round(float(s_ok.float().mean().item() * 100.0), 2),
            "color_hit_pct": round(float(c_ok.float().mean().item() * 100.0), 2),
            "joint_hit_pct": round(float((s_ok & c_ok).float().mean().item() * 100.0), 2),
        }

    chargpt_tr_bank: dict[tuple[str, str], torch.Tensor] = {}
    chargpt_te_bank: dict[tuple[str, str], torch.Tensor] = {}
    for fmt in ("json", "sql", "kv", "xml"):
        for s_name in tv3.CHARGPT_SCHEMAS:
            if need_tr_banks:
                chargpt_tr_bank[(fmt, s_name)] = tv3.make_chargpt_pairs(
                    fmt, s_name, n_lines=900, seed=300 + abs(hash((fmt, s_name))) % 10000, seq_len=64
                ).to(device)
            chargpt_te_bank[(fmt, s_name)] = tv3.make_chargpt_pairs(
                fmt, s_name, n_lines=160, seed=900 + abs(hash((fmt, s_name))) % 10000, seq_len=64
            ).to(device)

    @torch.no_grad()
    def eval_chargpt_model(gm: nn.Module, fmt: str, s_name: str, n_gen: int = 24) -> dict[str, Any]:
        gm = gm.to(device).eval()
        te = chargpt_te_bank[(fmt, s_name)]
        logits = gm(te[:, 0])
        nll = float(F.cross_entropy(logits.reshape(-1, logits.shape[-1]), te[:, 1].reshape(-1)).item())
        bpc = nll / math.log(2.0)
        syn_hits, joint_hits = 0, 0
        sample_line = ""
        for gi in range(n_gen):
            txt = gm.generate_text(prefix="\n", max_new_tokens=140, temperature=0.20, seed=200 + gi)
            lines = [ln.strip() for ln in txt.splitlines() if ln.strip()]
            cand = lines[0] if lines else ""
            ok_s, ok_v = tv3.check_chargpt_line_validity(cand, fmt, s_name)
            if not ok_s and len(lines) >= 2:
                s2, j2 = tv3.check_chargpt_line_validity(lines[1], fmt, s_name)
                if s2:
                    cand, ok_s, ok_v = lines[1], s2, j2
            if gi == 0 or (ok_s and not sample_line):
                sample_line = cand[:90]
            syn_hits += int(ok_s)
            joint_hits += int(ok_s and ok_v)
        return {
            "bpc": round(bpc, 4),
            "syntax_valid_pct": round(100.0 * syn_hits / n_gen, 2),
            "joint_pct": round(100.0 * joint_hits / n_gen, 2),
            "sample_line": sample_line,
        }

    def build_gauge_locked_diffusion64_specs() -> list[PendingSpec]:
        log("\n[Mini 2/4] Pretraining shared 64x64 ImageFlowUNet64 (3.99M) & building 42 Skip-Gauge-Locked 64x64 Diffusion Specialists...")
        t_d0 = time.time()
        train_diff_keys = [
            (c_i, g_i)
            for c_i in range(len(tv3.DIFFUSION_COLORS))
            for g_i in range(len(tv3.DIFFUSION_GARMENTS))
            if (c_i, g_i) not in heldout_diffusion_set
        ]
        all_d64 = torch.cat([diff64_tr_bank[k] for k in train_diff_keys], dim=0)
        torch.manual_seed(42)
        unet64_base = build_blueprint_model("diffusion_unet_64", num_outputs=3).to(device)
        opt_u0 = torch.optim.AdamW(unet64_base.parameters(), lr=2.4e-3, weight_decay=1e-4)
        sch_u0 = torch.optim.lr_scheduler.CosineAnnealingLR(opt_u0, T_max=1400, eta_min=4e-4)
        unet64_base.train()
        for _ in range(1400):
            bidx = torch.randint(0, all_d64.shape[0], (80,), device=device)
            x1 = all_d64[bidx].float()
            x0 = torch.randn_like(x1)
            t = torch.rand(x1.shape[0], device=device)
            tv_t = t.view(-1, 1, 1, 1)
            xt = (1.0 - tv_t) * x0 + tv_t * x1
            opt_u0.zero_grad(set_to_none=True)
            with torch.autocast("cuda", enabled=(device.type == "cuda"), dtype=torch.bfloat16):
                x1_hat = unet64_base.predict_x1(xt, t)
                w_t = (1.0 + 2.0 * t).view(-1, 1, 1, 1)
                loss = (w_t * (x1_hat - x1).pow(2)).mean()
            loss.backward()
            opt_u0.step()
            sch_u0.step()
        del all_d64
        unet64_base.eval()
        unet64_base_sd = {k: v.detach().clone() for k, v in unet64_base.state_dict().items()}
        log(f"  ImageFlowUNet64 shared base pretrained in {time.time() - t_d0:.1f}s; specializing 42 gauge-locked pairs...")

        frozen_unet_prefixes = (
            "t_mlp.",
            "enc1_conv.", "enc1_norm.", "film1.",
            "enc2_conv.", "enc2_norm.", "film2.",
            "enc3_conv.", "enc3_norm.", "film3.",
            "mid_attn.",
        )
        out_specs: list[PendingSpec] = []
        sd_by_key: dict[tuple[int, int], dict[str, torch.Tensor]] = {}
        for c_idx, (c_name, _) in enumerate(tv3.DIFFUSION_COLORS):
            for g_idx, (g_name, _) in enumerate(tv3.DIFFUSION_GARMENTS):
                if (c_idx, g_idx) in heldout_diffusion_set:
                    continue
                torch.manual_seed(7500 + c_idx * 10 + g_idx)
                dm = build_blueprint_model("diffusion_unet_64", num_outputs=3).to(device)
                dm.load_state_dict(unet64_base_sd, strict=True)
                for n_p, p_v in dm.named_parameters():
                    if n_p.startswith(frozen_unet_prefixes):
                        p_v.requires_grad_(False)
                mid_p = [p for n, p in dm.named_parameters() if p.requires_grad and n.startswith(("enc4_", "film4.", "mid_"))]
                dec_p = [p for n, p in dm.named_parameters() if p.requires_grad and not n.startswith(("enc4_", "film4.", "mid_"))]
                opt_d = torch.optim.AdamW([{"params": mid_p, "lr": 7e-4}, {"params": dec_p, "lr": 2.2e-3}], weight_decay=1e-4)
                bank_64 = diff64_tr_bank[(c_idx, g_idx)]
                dm.train()
                for _ in range(220):
                    bidx = torch.randint(0, bank_64.shape[0], (64,), device=device)
                    x1 = bank_64[bidx].float()
                    x0 = torch.randn_like(x1)
                    t = torch.rand(x1.shape[0], device=device)
                    tv_t = t.view(-1, 1, 1, 1)
                    xt = (1.0 - tv_t) * x0 + tv_t * x1
                    opt_d.zero_grad(set_to_none=True)
                    with torch.autocast("cuda", enabled=(device.type == "cuda"), dtype=torch.bfloat16):
                        x1_hat = dm.predict_x1(xt, t)
                        w_t = (1.0 + 2.0 * t).view(-1, 1, 1, 1)
                        loss = (w_t * (x1_hat - x1).pow(2)).mean()
                    loss.backward()
                    opt_d.step()
                dm.requires_grad_(True)
                dm.eval()
                cpu_sd = {k: v.cpu() for k, v in dm.state_dict().items()}
                sd_by_key[(c_idx, g_idx)] = cpu_sd
                out_specs.append(
                    PendingSpec(
                        task_id=f"diff64_{c_name.replace(' ', '_')}_{g_name.replace(' ', '_')}",
                        slot="diffusion",
                        blueprint="diffusion_unet_64",
                        num_outputs=3,
                        labels=["rgb_64x64"],
                        prompts=[
                            f"64x64 RGB image diffusion generator for {c_name} {g_name}",
                            f"High-res 64x64 rectified-flow RGB image generator synthesizing {c_name} {g_name}",
                            f"Multi-million 64x64 UNet diffusion model generating {c_name} {g_name} apparel",
                        ],
                        state_dict=cpu_sd,
                        oracle_metric=round(float(loss.item()), 4),
                    )
                )
        # Verify pre-Theta algebraic barycenter on held-out crimson red sneaker (0, 5) = (0, 0) + (1, 5) - (1, 0)
        bary_sd = {
            k: sd_by_key[(0, 0)][k] + sd_by_key[(1, 5)][k] - sd_by_key[(1, 0)][k]
            for k in sd_by_key[(0, 0)]
        }
        dm_test = build_blueprint_model("diffusion_unet_64", num_outputs=3).to(device).eval()
        dm_test.load_state_dict({k: v.to(device) for k, v in bary_sd.items()}, strict=True)
        bary_ev = eval_diffusion_any_res(dm_test, 0, 5, n_samples=48, img_size=64)
        log(f"  [Gauge Check] UNet64 pre-Theta barycenter (crimson red sneaker): color={bary_ev['color_hit_pct']:.1f}% shape={bary_ev['shape_hit_pct']:.1f}% joint={bary_ev['joint_hit_pct']:.1f}%")
        del dm_test, sd_by_key, unet64_base, unet64_base_sd
        gc.collect()
        torch.cuda.empty_cache()
        log(f"  ImageFlowUNet64 64x64 diffusion generators built: {len(out_specs)} (elapsed={time.time() - t_d0:.1f}s)")
        return out_specs

    def build_gauge_locked_chargpt4l_specs() -> list[PendingSpec]:
        log("\n[Mini 3/4] Pretraining shared 3.22M-param 4-Layer CharGPT-4L & building 20 Gauge-Locked Micro-LMs...")
        t_g0 = time.time()
        fmt_labels_loc = {
            "json": "JSON object lines",
            "sql": "SQL SELECT query statements",
            "kv": "pipe-separated key-value config lines",
            "xml": "XML element tags",
        }
        train_gpt_keys = [
            (f, s) for f in ("json", "sql", "kv", "xml") for s in tv3.CHARGPT_SCHEMAS if (f, s) not in heldout_chargpt_set
        ]
        all_gpt_tr = torch.cat([chargpt_tr_bank[k] for k in train_gpt_keys], dim=0)
        torch.manual_seed(42)
        gpt4_base = CharGPT4L().to(device)
        opt_g0 = torch.optim.AdamW(gpt4_base.parameters(), lr=3.0e-3, weight_decay=1e-2)
        sch_g0 = torch.optim.lr_scheduler.CosineAnnealingLR(opt_g0, T_max=1100, eta_min=3e-4)
        gpt4_base.train()
        for _ in range(1100):
            bidx = torch.randint(0, all_gpt_tr.shape[0], (128,), device=device)
            opt_g0.zero_grad(set_to_none=True)
            with torch.autocast("cuda", enabled=(device.type == "cuda"), dtype=torch.bfloat16):
                logits = gpt4_base(all_gpt_tr[bidx, 0])
                loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), all_gpt_tr[bidx, 1].reshape(-1))
            loss.backward()
            opt_g0.step()
            sch_g0.step()
        del all_gpt_tr
        gpt4_base.eval()
        gpt4_base_sd = {k: v.detach().clone() for k, v in gpt4_base.state_dict().items()}

        out_specs: list[PendingSpec] = []
        for idx_g, (fmt, s_name) in enumerate(train_gpt_keys):
            sc = tv3.CHARGPT_SCHEMAS[s_name]
            torch.manual_seed(8100 + idx_g)
            gm = CharGPT4L().to(device)
            gm.load_state_dict(gpt4_base_sd, strict=True)
            # Freeze weight-tied tok_emb + pos_emb + lower 2 Transformer blocks to lock the 96-char residual basis!
            gm.pos_emb.requires_grad_(False)
            gm.tok_emb.requires_grad_(False)
            gm.blocks[0].requires_grad_(False)
            gm.blocks[1].requires_grad_(False)
            low_p = list(gm.blocks[2].parameters())
            hi_p = list(gm.blocks[3].parameters()) + list(gm.ln_f.parameters())
            opt_g = torch.optim.AdamW([{"params": low_p, "lr": 6e-4}, {"params": hi_p, "lr": 3.0e-3}], weight_decay=1e-2)
            pairs = chargpt_tr_bank[(fmt, s_name)]
            gm.train()
            for _ in range(280):
                bidx = torch.randint(0, pairs.shape[0], (96,), device=device)
                opt_g.zero_grad(set_to_none=True)
                with torch.autocast("cuda", enabled=(device.type == "cuda"), dtype=torch.bfloat16):
                    logits = gm(pairs[bidx, 0])
                    loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), pairs[bidx, 1].reshape(-1))
                loss.backward()
                opt_g.step()
            gm.requires_grad_(True)
            gev = eval_chargpt_model(gm, fmt, s_name, n_gen=16)
            out_specs.append(
                PendingSpec(
                    task_id=f"chargpt4l_{fmt}_{s_name}",
                    slot="tiny_lm",
                    blueprint="chargpt_4l",
                    num_outputs=96,
                    labels=["ascii_96_char_vocab"],
                    prompts=[
                        f"4-layer Char-GPT language model generating {fmt_labels_loc[fmt]} for {sc['desc']}",
                        f"Multi-million 3.2M character-level micro-LM emitting {fmt.upper()} syntax for {s_name} ({sc['k1']}, {sc['k2']}, {sc['k3']})",
                        f"Mini-tier 4-layer Char-GPT generating structured {s_name} {fmt_labels_loc[fmt]}",
                    ],
                    state_dict={k: v.cpu() for k, v in gm.state_dict().items()},
                    oracle_metric=gev["joint_pct"],
                )
            )
        mean_gpt_sd = {
            k: torch.stack([sp.state_dict[k].float() for sp in out_specs], dim=0).mean(dim=0)
            for k in out_specs[0].state_dict
        }
        gm_mean = CharGPT4L().to(device).eval()
        gm_mean.load_state_dict({k: v.to(device) for k, v in mean_gpt_sd.items()}, strict=True)
        mean_bpc_ev = eval_chargpt_model(gm_mean, "sql", "crew", n_gen=8)
        log(f"  [Gauge Check] CharGPT-4L pre-Theta mean_body (c=0) BPC on unseen sql+crew = {mean_bpc_ev['bpc']:.3f} (oracle joint mean={sum(s.oracle_metric for s in out_specs)/len(out_specs):.1f}%)")
        del gm_mean, mean_gpt_sd, gpt4_base, gpt4_base_sd
        gc.collect()
        torch.cuda.empty_cache()
        log(f"  CharGPT-4L 3.22M micro-LMs built: {len(out_specs)} (elapsed={time.time() - t_g0:.1f}s)")
        return out_specs

    # =========================================================================
    # Build, Patch, or Reload the 4 Multi-Million Mini-Tier Specialist Sub-Zoos
    # =========================================================================
    if args.patch_mini_gauge and mini_zoo_cache_path.is_file():
        log(f"\n[Mini Zoo Gauge Patch] Loading cached ViT-6L (84) + Qwen3-1.7B Full LoRA (20) from {mini_zoo_cache_path}...")
        prev_mini: list[EncodedZooItem] = torch.load(mini_zoo_cache_path, map_location="cpu", weights_only=False)["mini_items"]
        kept_mini = [it for it in prev_mini if it.blueprint in {"vision_vit_6l", "lora_qwen3_1p7b_full"}]
        vit_ref_item = next(it for it in kept_mini if it.blueprint == "vision_vit_6l")

        # Build 16 balanced Fashion-MNIST / CIFAR-100 ViT-6L pairs sharing the exact frozen blocks[0..4] trunk!
        log("  Adding 16 balanced Fashion-MNIST & CIFAR-100 ViT-6L pairs in the exact cached frozen trunk gauge...")
        sub_idxs = [(vy_tr == cid).nonzero(as_tuple=False).squeeze(1)[:400] for cid in range(120)]
        bal_idx = torch.cat(sub_idxs, dim=0)
        vx_bal, vy_bal = vx_tr[bal_idx], vy_tr[bal_idx]
        vit6_trunk = build_blueprint_model("vision_vit_6l", num_outputs=2).to(device).eval()
        vit6_trunk.load_state_dict({k: v.to(device) for k, v in vit_ref_item.reference_state_dict.items()}, strict=True)
        mid_chunks = []
        with torch.no_grad(), torch.autocast("cuda", enabled=(device.type == "cuda"), dtype=torch.bfloat16):
            for s in range(0, vx_bal.shape[0], 1024):
                feat = vit6_trunk.conv_proj(vx_bal[s : s + 1024].float())
                toks = feat.flatten(2).transpose(1, 2) + vit6_trunk.pos_embed.to(feat.dtype)
                for bi in range(5):
                    toks = vit6_trunk.blocks[bi](toks)
                mid_chunks.append(toks.to(torch.bfloat16))
        vit6_mid = torch.cat(mid_chunks, dim=0)

        extra_rich_pairs = [
            ("sneaker", "trouser"),
            ("dress", "t-shirt"),
            ("sneaker", "ankle boot"),
            ("dress", "bag"),
            ("sunflower", "whale"),
            ("oak tree", "skyscraper"),
            ("dress", "trouser"),
            ("sneaker", "bag"),
        ]
        existing_vit_ids = {it.task_id for it in kept_mini if it.blueprint == "vision_vit_6l"}
        pending_patch: list[PendingSpec] = []
        for idx_ep, (ca, cb) in enumerate(extra_rich_pairs):
            for x_a, x_b in ((ca, cb), (cb, ca)):
                tid = f"vit6l_rich_{x_a.replace(' ', '_')}_{x_b.replace(' ', '_')}"
                if tid in existing_vit_ids:
                    continue
                torch.manual_seed(5100 + len(pending_patch))
                spec = build_blueprint_model("vision_vit_6l", num_outputs=2).to(device)
                ssd = spec.state_dict()
                for k, v in vit_ref_item.reference_state_dict.items():
                    if k not in ("classifier.weight", "classifier.bias"):
                        ssd[k] = v.to(device).clone()
                nn.init.normal_(ssd["classifier.weight"], std=0.02)
                nn.init.zeros_(ssd["classifier.bias"])
                spec.load_state_dict(ssd, strict=True)
                for n, p in spec.named_parameters():
                    if not n.startswith(("blocks.5.", "norm.", "classifier.")):
                        p.requires_grad_(False)
                grps = [[vname_to_id[x_a]], [vname_to_id[x_b]]]
                xs, ys = [], []
                for oi, grp in enumerate(grps):
                    m = vy_bal == grp[0]
                    xs.append(vit6_mid[m])
                    ys.append(torch.full((int(m.sum().item()),), oi, dtype=torch.long, device=device))
                x_sub, y_sub = torch.cat(xs, dim=0), torch.cat(ys, dim=0)
                head_p = [p for n, p in spec.named_parameters() if p.requires_grad and n.startswith(("classifier", "norm"))]
                body_p = [p for n, p in spec.named_parameters() if p.requires_grad and not n.startswith(("classifier", "norm"))]
                opt_s = torch.optim.AdamW([{"params": head_p, "lr": 3.5e-3}, {"params": body_p, "lr": 4e-4}], weight_decay=1e-2)
                spec.train()
                last_acc = 95.0
                for st_i in range(100):
                    idx = torch.randint(0, x_sub.shape[0], (min(192, x_sub.shape[0]),), device=device)
                    opt_s.zero_grad(set_to_none=True)
                    with torch.autocast("cuda", enabled=(device.type == "cuda"), dtype=torch.bfloat16):
                        h = spec.blocks[5](x_sub[idx].float())
                        logits = spec.classifier(spec.norm(h.mean(dim=1)))
                        loss = F.cross_entropy(logits, y_sub[idx])
                    loss.backward()
                    opt_s.step()
                    if st_i == 99:
                        last_acc = float((logits.argmax(-1) == y_sub[idx]).float().mean().item() * 100.0)
                spec.requires_grad_(True)
                spec.eval()
                lbls = [x_a, x_b]
                pending_patch.append(
                    PendingSpec(
                        task_id=tid,
                        slot="vision",
                        blueprint="vision_vit_6l",
                        num_outputs=2,
                        labels=lbls,
                        prompts=prompts_for_vision_mini(lbls),
                        state_dict={k: v.cpu() for k, v in spec.state_dict().items()},
                        oracle_metric=round(last_acc, 2),
                    )
                )
        del vit6_mid, vit6_trunk
        log(f"  Added {len(pending_patch)} balanced ViT-6L pairs.")

        pending_patch.extend(build_gauge_locked_diffusion64_specs())
        pending_patch.extend(build_gauge_locked_chargpt4l_specs())
        del diff64_tr_bank
        gc.collect()
        torch.cuda.empty_cache()

        log(f"\n[Theta-3B Stretched-Window] Batch-encoding {len(pending_patch)} patched Mini-Tier specialists...")
        t_e0 = time.time()
        patched_encoded = batch_encode_stretched(bridge, pending_patch)
        log(f"  Encoded {len(patched_encoded)} patched Mini-tier models in {time.time() - t_e0:.1f}s!")
        mini_items = kept_mini + patched_encoded
        torch.save({"mini_items": mini_items}, mini_zoo_cache_path)
        log(f"  Updated gauge-locked Mini-tier zoo ({len(mini_items)} items) in {mini_zoo_cache_path}")
    elif not need_mini_build:
        log(f"\n[Mini Zoo Cache] Loading pre-encoded Mini-tier specialists from {mini_zoo_cache_path}...")
        mini_items = torch.load(mini_zoo_cache_path, map_location="cpu", weights_only=False)["mini_items"]
    else:
        pending_mini: list[PendingSpec] = []
        rng_py = random.Random(2027)

        # ---------------------------------------------------------------------
        # [Mini 1/4] Vision Mini: ViT-6L (3.98M params, 15,760 tokens — pure GEMM + FlashAttention!)
        # ---------------------------------------------------------------------
        log("\n[Mini 1/4] Pretraining shared 120-concept 3.98M-param ViT-6L & building 84 Mini-Tier Vision Specialists...")
        t_v0 = time.time()
        torch.manual_seed(42)
        sub_idxs = [(vy_tr == cid).nonzero(as_tuple=False).squeeze(1)[:400] for cid in range(120)]
        bal_idx = torch.cat(sub_idxs, dim=0)
        vx_bal, vy_bal = vx_tr[bal_idx], vy_tr[bal_idx]

        vit6_base = build_blueprint_model("vision_vit_6l", num_outputs=120).to(device)
        opt_v = torch.optim.AdamW(vit6_base.parameters(), lr=2.2e-3, weight_decay=2e-2)
        steps_ep = math.ceil(vx_bal.shape[0] / 512)
        sched_v = torch.optim.lr_scheduler.CosineAnnealingLR(opt_v, T_max=14 * steps_ep)
        vit6_base.train()
        for _ in range(14):
            perm = torch.randperm(vx_bal.shape[0], device=device)
            for s in range(0, vx_bal.shape[0], 512):
                idx = perm[s : s + 512]
                opt_v.zero_grad(set_to_none=True)
                with torch.autocast("cuda", enabled=(device.type == "cuda"), dtype=torch.bfloat16):
                    xb = tv3.augment_rgb(vx_bal[idx].float())
                    if (s // 512) % 5 == 0:
                        xb = F.interpolate(xb, size=(64, 64), mode="bilinear", align_corners=False)
                    loss = F.cross_entropy(vit6_base(xb), vy_bal[idx])
                loss.backward()
                opt_v.step()
                sched_v.step()
        vit6_base.eval()
        log(f"  ViT-6L 120-class base pretrained in {time.time() - t_v0:.1f}s; caching mid-features...")

        # Cache token sequence after blocks[0..4] ([48000, 64, 256] in bf16) so blocks[5] + head adapt in 0.08s/specialist!
        mid_chunks = []
        with torch.no_grad(), torch.autocast("cuda", enabled=(device.type == "cuda"), dtype=torch.bfloat16):
            for s in range(0, vx_bal.shape[0], 1024):
                feat = vit6_base.conv_proj(vx_bal[s : s + 1024].float())
                toks = feat.flatten(2).transpose(1, 2) + vit6_base.pos_embed.to(feat.dtype)
                for bi in range(5):
                    toks = vit6_base.blocks[bi](toks)
                mid_chunks.append(toks.to(torch.bfloat16))
        vit6_mid = torch.cat(mid_chunks, dim=0)

        def finetune_vision_mini(groups: list[list[int]], steps: int, seed: int) -> tuple[nn.Module, float]:
            torch.manual_seed(seed)
            k_out = len(groups)
            spec = build_blueprint_model("vision_vit_6l", num_outputs=k_out).to(device)
            bsd = vit6_base.state_dict()
            ssd = spec.state_dict()
            for k in ssd:
                if k == "classifier.weight":
                    ssd[k] = torch.stack([bsd[k][g].mean(dim=0) for g in groups], dim=0).clone()
                elif k == "classifier.bias":
                    ssd[k] = torch.stack([bsd[k][g].mean(dim=0) for g in groups], dim=0).clone()
                else:
                    ssd[k] = bsd[k].clone()
            spec.load_state_dict(ssd, strict=True)

            xs, ys = [], []
            for out_idx, grp in enumerate(groups):
                m = torch.zeros_like(vy_bal, dtype=torch.bool)
                for cid in grp:
                    m |= vy_bal == cid
                xs.append(vit6_mid[m])
                ys.append(torch.full((int(m.sum().item()),), out_idx, dtype=torch.long, device=device))
            x_sub = torch.cat(xs, dim=0)
            y_sub = torch.cat(ys, dim=0)

            for n, p in spec.named_parameters():
                if not n.startswith(("blocks.5.", "norm.", "classifier.")):
                    p.requires_grad_(False)
            head_p = [p for n, p in spec.named_parameters() if p.requires_grad and n.startswith(("classifier", "norm"))]
            body_p = [p for n, p in spec.named_parameters() if p.requires_grad and not n.startswith(("classifier", "norm"))]
            opt_s = torch.optim.AdamW([{"params": head_p, "lr": 3e-3}, {"params": body_p, "lr": 4e-4}], weight_decay=1e-2)
            spec.train()
            bs_act = min(192, x_sub.shape[0])
            last_acc = 95.0
            for st_i in range(steps):
                idx = torch.randint(0, x_sub.shape[0], (bs_act,), device=device)
                opt_s.zero_grad(set_to_none=True)
                with torch.autocast("cuda", enabled=(device.type == "cuda"), dtype=torch.bfloat16):
                    h = spec.blocks[5](x_sub[idx].float())
                    logits = spec.classifier(spec.norm(h.mean(dim=1)))
                    loss = F.cross_entropy(logits, y_sub[idx])
                loss.backward()
                opt_s.step()
                if st_i == steps - 1:
                    last_acc = float((logits.argmax(-1) == y_sub[idx]).float().mean().item() * 100.0)
            spec.requires_grad_(True)
            spec.eval()
            return spec, round(last_acc, 2)

        c10_cand = [(i, j) for i in range(10) for j in range(i + 1, 10) if (i, j) not in heldout_c10_unordered]
        rng_py.shuffle(c10_cand)
        for i, j in c10_cand[:22]:
            for a_i, b_i in ((i, j), (j, i)):
                lbls = [vnames[a_i], vnames[b_i]]
                sm, acc = finetune_vision_mini([[a_i], [b_i]], steps=60, seed=3100 + a_i * 10 + b_i)
                pending_mini.append(
                    PendingSpec(
                        task_id=f"vit6l_c10_{a_i}_{b_i}",
                        slot="vision",
                        blueprint="vision_vit_6l",
                        num_outputs=2,
                        labels=lbls,
                        prompts=prompts_for_vision_mini(lbls),
                        state_dict={k: v.cpu() for k, v in sm.state_dict().items()},
                        oracle_metric=acc,
                    )
                )

        featured_concepts = [
            "rocket", "tiger", "sunflower", "oak tree", "whale", "skyscraper",
            "mountain", "tank", "orchid", "wolf", "bicycle", "castle",
            "t-shirt", "trouser", "dress", "sneaker", "bag", "ankle boot",
        ]
        forb_vis = {frozenset(p) for p in heldout_c100_pairs}
        rich_cand = [
            (featured_concepts[i1], featured_concepts[i2])
            for i1 in range(len(featured_concepts))
            for i2 in range(i1 + 1, len(featured_concepts))
            if frozenset((featured_concepts[i1], featured_concepts[i2])) not in forb_vis
        ]
        rng_py.shuffle(rich_cand)
        for ca, cb in rich_cand[:16]:
            for x_a, x_b in ((ca, cb), (cb, ca)):
                lbls = [x_a, x_b]
                sm, acc = finetune_vision_mini([[vname_to_id[x_a]], [vname_to_id[x_b]]], steps=60, seed=4200 + len(pending_mini))
                pending_mini.append(
                    PendingSpec(
                        task_id=f"vit6l_rich_{x_a.replace(' ', '_')}_{x_b.replace(' ', '_')}",
                        slot="vision",
                        blueprint="vision_vit_6l",
                        num_outputs=2,
                        labels=lbls,
                        prompts=prompts_for_vision_mini(lbls),
                        state_dict={k: v.cpu() for k, v in sm.state_dict().items()},
                        oracle_metric=acc,
                    )
                )

        k5_forb = frozenset(["rocket", "tiger", "sunflower", "whale", "skyscraper"])
        for k_arity in (3, 4):
            for _ in range(4):
                tup = rng_py.sample(featured_concepts, k_arity)
                if frozenset(tup) == k5_forb:
                    continue
                sm, acc = finetune_vision_mini([[vname_to_id[c]] for c in tup], steps=70, seed=4500 + len(pending_mini))
                pending_mini.append(
                    PendingSpec(
                        task_id=f"vit6l_multi_{k_arity}_{len(pending_mini)}",
                        slot="vision",
                        blueprint="vision_vit_6l",
                        num_outputs=k_arity,
                        labels=tup,
                        prompts=prompts_for_vision_mini(tup),
                        state_dict={k: v.cpu() for k, v in sm.state_dict().items()},
                        oracle_metric=acc,
                    )
                )
        del vit6_mid, vit6_base
        gc.collect()
        torch.cuda.empty_cache()
        log(f"  ViT-6L Vision Mini specialists built: {len(pending_mini)} (elapsed={time.time() - t_v0:.1f}s)")

        pending_mini.extend(build_gauge_locked_diffusion64_specs())
        del diff64_tr_bank
        pending_mini.extend(build_gauge_locked_chargpt4l_specs())

        # ---------------------------------------------------------------------
        # [Mini 4/4] LoRA Mini: Full 28-Layer Attn+SwiGLU MLP Qwen3-1.7B LoRA (2.18M params, 8,512 tokens)
        # ---------------------------------------------------------------------
        log("\n[Mini 4/4] Building 20 Full-Module (Attn+SwiGLU MLP, 2.18M-param) SVD-Aligned Qwen3-1.7B LoRA Cartridges...")
        t_l0 = time.time()
        lora_before = len(pending_mini)
        qwen_id = "Qwen/Qwen3-1.7B"
        try:
            q_tok = AutoTokenizer.from_pretrained(qwen_id, local_files_only=True)
            q_lm = AutoModelForCausalLM.from_pretrained(qwen_id, local_files_only=True, dtype=torch.bfloat16).to(device).eval()
        except Exception:
            q_tok = AutoTokenizer.from_pretrained(qwen_id, local_files_only=False)
            q_lm = AutoModelForCausalLM.from_pretrained(qwen_id, local_files_only=False, dtype=torch.bfloat16).to(device).eval()
        q_lm.requires_grad_(False)
        pad_id = q_tok.eos_token_id

        def build_lora_batch(fmt: str, style: str, topics: list[str]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            seqs, lbls = [], []
            for tp in topics:
                p_ids = q_tok.encode(f"Input: {tp}\nResponse:", add_special_tokens=False)
                t_ids = q_tok.encode(tv3.format_lora_target(fmt, style, tp), add_special_tokens=False) + [pad_id]
                seqs.append(p_ids + t_ids)
                lbls.append([-100] * len(p_ids) + t_ids)
            max_l = max(len(s) for s in seqs)
            inp_t = torch.full((len(seqs), max_l), pad_id, dtype=torch.long, device=device)
            att_t = torch.zeros((len(seqs), max_l), dtype=torch.long, device=device)
            lbl_t = torch.full((len(seqs), max_l), -100, dtype=torch.long, device=device)
            for i_s, (s, l) in enumerate(zip(seqs, lbls)):
                inp_t[i_s, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
                att_t[i_s, : len(s)] = 1
                lbl_t[i_s, : len(l)] = torch.tensor(l, dtype=torch.long, device=device)
            return inp_t, att_t, lbl_t

        lora_tr_batches = {
            (f, s): build_lora_batch(f, s, tv3.LORA_TOPICS_TRAIN)
            for f in tv3.LORA_FORMATS
            for s in tv3.LORA_STYLES
        }
        train_lora_keys = [(f, s) for f in tv3.LORA_FORMATS for s in tv3.LORA_STYLES if (f, s) not in heldout_lora_set]

        torch.manual_seed(42)
        base_cart_full = QwenLoRACartridge(qwen_id, target_modules=FULL_LORA_MODULES, layer_stride=1).to(device)
        bh = attach_lora_to_causal_lm(q_lm, base_cart_full)
        b_opt = torch.optim.AdamW(base_cart_full.parameters(), lr=1.8e-3, weight_decay=1e-3)
        for st_b in range(150):
            fk, sk = train_lora_keys[st_b % len(train_lora_keys)]
            inp_a, att_a, lbl_a = lora_tr_batches[(fk, sk)]
            bidx = torch.randint(0, inp_a.shape[0], (8,), device=device)
            b_opt.zero_grad(set_to_none=True)
            loss = q_lm(input_ids=inp_a[bidx], attention_mask=att_a[bidx], labels=lbl_a[bidx]).loss
            loss.backward()
            b_opt.step()
        for h in bh:
            h.remove()
        ref_lora_full_sd = canonicalize_lora_svd({k: v.detach().cpu() for k, v in base_cart_full.state_dict().items()})

        for idx_l, (fmt, style) in enumerate(train_lora_keys):
            torch.manual_seed(9400 + idx_l)
            cart = QwenLoRACartridge(qwen_id, target_modules=FULL_LORA_MODULES, layer_stride=1).to(device)
            cart.load_state_dict({k: v.to(device) for k, v in ref_lora_full_sd.items()}, strict=True)
            hs = attach_lora_to_causal_lm(q_lm, cart)
            opt_l = torch.optim.AdamW(cart.parameters(), lr=1.8e-3, weight_decay=1e-3)
            inp_a, att_a, lbl_a = lora_tr_batches[(fmt, style)]
            for _ in range(55):
                bidx = torch.randint(0, inp_a.shape[0], (8,), device=device)
                opt_l.zero_grad(set_to_none=True)
                loss = q_lm(input_ids=inp_a[bidx], attention_mask=att_a[bidx], labels=lbl_a[bidx]).loss
                loss.backward()
                opt_l.step()
            with torch.no_grad():
                te_inp, te_att, te_lbl = build_lora_batch(fmt, style, tv3.LORA_TOPICS_TEST)
                te_nll = float(q_lm(input_ids=te_inp, attention_mask=te_att, labels=te_lbl).loss.item())
            for h in hs:
                h.remove()

            aligned_sd = canonicalize_lora_svd({k: v.detach().cpu() for k, v in cart.state_dict().items()}, ref_state_dict=ref_lora_full_sd)
            style_desc, _ = tv3.LORA_STYLES[style]
            fmt_desc = tv3.LORA_FORMATS[fmt]
            pending_mini.append(
                PendingSpec(
                    task_id=f"lorafull_{fmt}_{style}",
                    slot="lora",
                    blueprint="lora_qwen3_1p7b_full",
                    num_outputs=1,
                    labels=["peft_lora_cartridge"],
                    prompts=[
                        f"Full-module Qwen3-1.7B PEFT LoRA adapter cartridge emitting {fmt_desc} in {style_desc}",
                        f"Multi-million attn+mlp PEFT LoRA cartridge for Qwen3-1.7B formatting responses as {fmt_desc} with {style_desc}",
                        f"Mini-tier 2.2M Qwen3-1.7B full-module LoRA adapter: {fmt_desc} + {style_desc}",
                    ],
                    state_dict=aligned_sd,
                    oracle_metric=round(te_nll, 4),
                )
            )
        del q_lm
        gc.collect()
        torch.cuda.empty_cache()
        log(f"  Qwen3-1.7B Full 2.18M LoRA cartridges built: {len(pending_mini) - lora_before} (elapsed={time.time() - t_l0:.1f}s)")

        log(f"\n[Theta-3B Stretched-Window] Batch-encoding {len(pending_mini)} Multi-Million Mini-Tier specialists...")
        t_e0 = time.time()
        mini_items = batch_encode_stretched(bridge, pending_mini)
        log(f"  Encoded {len(mini_items)} Mini-tier models in {time.time() - t_e0:.1f}s!")
        torch.save({"mini_items": mini_items}, mini_zoo_cache_path)
        log(f"  Cached Mini-tier add-on zoo to {mini_zoo_cache_path}")

    # =========================================================================
    # Combine Micro (570) + Mini (~166) = 736-Model 15-Blueprint Zoo!
    # =========================================================================
    zoo_items: list[EncodedZooItem] = list(micro_items) + list(mini_items)
    slot_counts: dict[str, int] = defaultdict(int)
    bp_counts: dict[str, int] = defaultdict(int)
    for it in zoo_items:
        slot_counts[it.slot] += 1
        bp_counts[it.blueprint] += 1
    log(f"\n[Unified v0.4 Zoo] Total models={len(zoo_items)} across {len(bp_counts)} blueprints:")
    for bp_k, cnt in sorted(bp_counts.items()):
        log(f"  {bp_k:23s}: {cnt:3d} models")

    ref_zoo_embs: dict[str, list[float]] = {}
    for bp_k in sorted(bp_counts.keys()):
        vecs = [it.latents.mean(dim=0) for it in zoo_items if it.blueprint == bp_k]
        if vecs:
            ref_zoo_embs[bp_k] = torch.stack(vecs).mean(dim=0).tolist()

    # =========================================================================
    # Train Unified 15-Blueprint Dual-Manifold LapeFlowTransformer v0.4
    # =========================================================================
    log("\n[Flow v0.4] Training Unified 15-Blueprint Dual-Manifold LapeFlowTransformer (Micro + Mini Tiers)...")
    cfg = FlowGeneratorConfig(
        latent_dim=128,
        lape_dim=512,
        prompt_dim=384,
        max_prompt_tokens=48,
        d_model=384,
        num_layers=6,
        num_heads=6,
        mlp_ratio=4,
        prompt_dropout=0.10,
        subspace_rank=48,
        subspace_layers=5,
        max_blueprints=32,
    )
    generator = LapeFlowTransformer(cfg).to(device)
    sampled_lat = torch.cat([it.latents[: min(512, it.latents.shape[0])] for it in zoo_items], dim=0)
    generator.set_latent_stats(sampled_lat.mean(dim=0), sampled_lat.std(dim=0).clamp(min=0.05))
    generator.prior_bank = build_prior_bank_v4(zoo_items, micro_max_rank=cfg.subspace_rank, mini_max_rank=42)

    item_pconds: list[list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]] = []
    item_sub_targets: list[tuple[torch.Tensor, int, torch.Tensor, torch.Tensor]] = []
    item_head_slices: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    head_buckets: dict[int, list[int]] = defaultdict(list)

    r_max = cfg.subspace_rank
    for idx_it, it in enumerate(zoo_items):
        pcond = prompt_enc.encode_with_tokens(it.prompts, max_tokens=cfg.max_prompt_tokens)
        lbl_vecs = prompt_enc.encode([f"{it.slot} class: {lbl}" for lbl in it.labels])
        b_mask, h_mask = split_body_and_head_masks(it.pos, it.reference_state_dict)
        has_head = bool(h_mask.any())

        plist = []
        for k in range(len(it.prompts)):
            if has_head:
                t_sem_full = build_token_semantic_conditioning(
                    pos=it.pos,
                    reference_state_dict=it.reference_state_dict,
                    pooled_prompt=pcond.pooled[k],
                    label_vecs=lbl_vecs,
                )
                t_sem_h = t_sem_full[h_mask]
            else:
                t_sem_h = pcond.pooled[k].unsqueeze(0)
            plist.append((pcond.pooled[k], pcond.tokens[k], pcond.mask[k], t_sem_h))
        item_pconds.append(plist)

        sub_spec = generator.prior_bank[it.blueprint]["subspace"]
        r_eff = int(sub_spec["r_eff"])
        bp_id = int(sub_spec["bp_id"])
        z_body_flat = it.latents[b_mask].float().reshape(-1)
        mean_flat = sub_spec["mean_body"].float().reshape(-1)
        basis_vh = sub_spec["basis_vh"].float()[:r_eff]
        scales = sub_spec["scales"].float()[:r_eff]
        c_act = ((z_body_flat - mean_flat) @ basis_vh.T) / scales
        c_pad = torch.zeros(r_max, dtype=torch.float32)
        c_pad[:r_eff] = c_act
        m_pad = torch.zeros(r_max, dtype=torch.bool)
        m_pad[:r_eff] = True
        item_sub_targets.append((c_pad, bp_id, m_pad, sub_spec["mode_weights"].float()))

        if has_head:
            tm, ts = resolve_blueprint_token_prior(
                generator.prior_bank,
                it.blueprint,
                it.pos,
                it.reference_state_dict,
                generator.z_mean.cpu(),
                generator.z_std.cpu(),
            )
            z_h = it.latents[h_mask]
            pos_h = it.pos[h_mask]
            lape_h = it.lape[h_mask]
            item_head_slices[idx_it] = (z_h, pos_h, lape_h, tm[h_mask], ts[h_mask])
            head_buckets[int(z_h.shape[0])].append(idx_it)

    pure_sub_bps = {
        "diffusion_unet_32",
        "diffusion_unet_64",
        "tiny_chargpt_2l",
        "chargpt_4l",
        "lora_qwen3_1p7b",
        "lora_qwen3_1p7b_full",
        "embed_miniclip",
    }
    item_bp_weights = torch.tensor(
        [
            (1.30 if it.blueprint in pure_sub_bps else 1.0) / (bp_counts[it.blueprint] ** 0.90)
            for it in zoo_items
        ],
        dtype=torch.float32,
    )
    item_bp_weights = item_bp_weights / item_bp_weights.sum()

    head_bkeys = sorted(head_buckets.keys())
    head_bweights = torch.tensor(
        [sum(1.0 / (bp_counts[zoo_items[i].blueprint] ** 0.85) for i in head_buckets[hk]) for hk in head_bkeys],
        dtype=torch.float32,
    )
    head_bweights = head_bweights / head_bweights.sum()
    bucket_inner_weights = {
        hk: torch.tensor([1.0 / (bp_counts[zoo_items[i].blueprint] ** 0.85) for i in head_buckets[hk]], dtype=torch.float32)
        for hk in head_bkeys
    }

    ema_gen = copy.deepcopy(generator).eval()
    ema_gen.requires_grad_(False)
    ema_decay = 0.994

    opt = torch.optim.AdamW(generator.parameters(), lr=args.lr, weight_decay=1e-2, betas=(0.9, 0.95))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.flow_steps_train, eta_min=2e-5)

    generator.train()
    t_tr0 = time.time()
    loss_hist: list[float] = []
    for step in range(1, args.flow_steps_train + 1):
        opt.zero_grad(set_to_none=True)
        sub_chosen = torch.multinomial(item_bp_weights, args.micro_batch, replacement=True).tolist()
        c_b = torch.stack([item_sub_targets[i][0] for i in sub_chosen]).to(device)
        bp_b = torch.tensor([item_sub_targets[i][1] for i in sub_chosen], dtype=torch.long, device=device)
        mm_b = torch.stack([item_sub_targets[i][2] for i in sub_chosen]).to(device)
        mw_b = torch.stack([item_sub_targets[i][3] for i in sub_chosen]).to(device)

        spp_l, spt_l, spm_l = [], [], []
        for i in sub_chosen:
            pp, pt, pm, _ = random.choice(item_pconds[i])
            spp_l.append(pp)
            spt_l.append(pt)
            spm_l.append(pm)

        hb_idx = int(torch.multinomial(head_bweights, 1).item())
        hk = head_bkeys[hb_idx]
        inner_idx = torch.multinomial(bucket_inner_weights[hk], args.micro_batch, replacement=True).tolist()
        h_chosen = [head_buckets[hk][j] for j in inner_idx]

        zh_b = torch.stack([item_head_slices[i][0] for i in h_chosen]).to(device)
        posh_b = torch.stack([item_head_slices[i][1] for i in h_chosen]).to(device)
        lapeh_b = torch.stack([item_head_slices[i][2] for i in h_chosen]).to(device)
        tmh_b = torch.stack([item_head_slices[i][3] for i in h_chosen]).to(device)
        tsh_b = torch.stack([item_head_slices[i][4] for i in h_chosen]).to(device)
        vmh_b = torch.ones((args.micro_batch, hk), dtype=torch.bool, device=device)

        hpp_l, hpt_l, hpm_l, hsem_l = [], [], [], []
        for i in h_chosen:
            pp, pt, pm, tsem_h = random.choice(item_pconds[i])
            hpp_l.append(pp)
            hpt_l.append(pt)
            hpm_l.append(pm)
            hsem_l.append(tsem_h)

        with torch.autocast("cuda", enabled=(device.type == "cuda"), dtype=torch.bfloat16):
            loss_sub = generator.compute_subspace_flow_loss(
                c_target=c_b,
                bp_ids=bp_b,
                mode_mask=mm_b,
                prompt_emb=torch.stack(spp_l).to(device),
                prompt_tokens=torch.stack(spt_l).to(device),
                prompt_mask=torch.stack(spm_l).to(device),
                mode_weights=mw_b,
            )
            loss_head = generator.compute_flow_loss(
                z_target_raw=zh_b,
                pos=posh_b,
                lape=lapeh_b,
                prompt_emb=torch.stack(hpp_l).to(device),
                valid_mask=vmh_b,
                prompt_tokens=torch.stack(hpt_l).to(device),
                prompt_mask=torch.stack(hpm_l).to(device),
                token_sem=torch.stack(hsem_l).to(device),
                tok_mean=tmh_b,
                tok_std=tsh_b,
            )
            loss = loss_sub + loss_head
        loss.backward()
        torch.nn.utils.clip_grad_norm_(generator.parameters(), 1.0)
        opt.step()
        sched.step()
        with torch.no_grad():
            for p_ema, p_cur in zip(ema_gen.parameters(), generator.parameters()):
                p_ema.mul_(ema_decay).add_(p_cur, alpha=1.0 - ema_decay)

        loss_hist.append(float(loss.item()))
        if step % 600 == 0 or step == 1 or step == args.flow_steps_train:
            rec = sum(loss_hist[-80:]) / len(loss_hist[-80:])
            log(f"  [Dual-Flow v0.4 step {step:4d}/{args.flow_steps_train}] loss={rec:.4f} | elapsed={time.time() - t_tr0:.1f}s")

    slot_bps = {
        "vision": "vision_convnext_pico",
        "audio": "audio_conv1d_ln",
        "text": "text_conv1d_ln",
        "timeseries": "timeseries_conv1d_ln",
        "tabular": "tabular_mlp_ln",
        "rl": "rl_policy_mlp",
        "embed": "embed_miniclip",
        "diffusion": "diffusion_unet_32",
        "tiny_lm": "tiny_chargpt_2l",
        "lora": "lora_qwen3_1p7b",
    }
    flow_train_sec = round(time.time() - t_tr0, 2)
    ema_gen.save_checkpoint(
        args.out_checkpoint,
        metadata={
            "version": "0.4.0",
            "scale_ladder": ["micro (<1M)", "mini (1M-25M)", "small (25M-300M)", "base (300M-3B)", "large (3B-30B)"],
            "trained_steps": args.flow_steps_train,
            "zoo_size": len(zoo_items),
            "slot_counts": dict(slot_counts),
            "blueprint_counts": dict(bp_counts),
            "slot_blueprints": slot_bps,
            "mini_slot_blueprints": {
                "vision": "vision_vit_6l",
                "diffusion": "diffusion_unet_64",
                "tiny_lm": "chargpt_4l",
                "lora": "lora_qwen3_1p7b_full",
            },
            "prompt_encoder": PromptEncoder.DEFAULT_MODEL_ID,
            "reference_zoo_embeddings": ref_zoo_embs,
            "flow_train_seconds": flow_train_sec,
            "final_flow_loss": round(sum(loss_hist[-80:]) / len(loss_hist[-80:]), 5),
        },
    )
    shards = sorted(p for p in args.out_checkpoint.iterdir() if p.is_file())
    ckpt_mib = sum(p.stat().st_size for p in shards) / (1024**2)
    log(f"\n[Saved Checkpoint] {args.out_checkpoint} ({ckpt_mib:.2f} MiB across {len(shards)} files)")

    # =========================================================================
    # Strict Held-Out Zero-Shot (K=0) Evaluation: Mini Tier (2.18M-3.99M) vs Micro Tier!
    # =========================================================================
    log("\n=== [Evaluation v0.4] Held-Out Zero-Shot (K=0): Mini Tier (2.18M-3.99M) vs Micro Tier (<500K) ===")
    eval_dir = ROOT / "runs" / "evaluation_v4"
    eval_dir.mkdir(parents=True, exist_ok=True)

    # 1. Vision Mini (ViT-6L 3.98M) vs Micro (ConvNeXt-Pico 117K)
    vis_tasks = [
        ("airplane_vs_cat", ["airplane", "cat"], [[0], [3]]),
        ("cat_vs_airplane", ["cat", "airplane"], [[3], [0]]),
        ("automobile_vs_deer", ["automobile", "deer"], [[1], [4]]),
        ("rocket_vs_tiger", ["rocket", "tiger"], [[vname_to_id["rocket"]], [vname_to_id["tiger"]]]),
        ("sunflower_vs_oak", ["sunflower", "oak tree"], [[vname_to_id["sunflower"]], [vname_to_id["oak tree"]]]),
        ("sneaker_vs_dress", ["sneaker", "dress"], [[vname_to_id["sneaker"]], [vname_to_id["dress"]]]),
        (
            "unseen_K5_multiclass",
            ["rocket", "tiger", "sunflower", "whale", "skyscraper"],
            [[vname_to_id[c]] for c in ("rocket", "tiger", "sunflower", "whale", "skyscraper")],
        ),
    ]
    vis_mini_rows = []
    for tid, lbls, grps in vis_tasks:
        p_micro = (
            f"Binary 32x32 vision classifier: distinguish {lbls[0]} from {lbls[1]}"
            if len(lbls) == 2
            else f"{len(lbls)}-class 32x32 vision classifier: {', '.join(lbls)}"
        )
        p_mini = (
            f"Binary 6-layer ViT 64x64 vision classifier: distinguish {lbls[0]} from {lbls[1]}"
            if len(lbls) == 2
            else f"{len(lbls)}-class 6-layer ViT 64x64 vision classifier: {', '.join(lbls)}"
        )
        vend_model(p_micro, eval_dir / f"vis_micro_{tid}", size="micro", checkpoint_path=args.out_checkpoint, verify=False)
        r_mini = vend_model(p_mini, eval_dir / f"vis_mini_{tid}", size="mini", checkpoint_path=args.out_checkpoint, verify=True)
        mc, _ = load_vended_model(eval_dir / f"vis_micro_{tid}")
        mx, _ = load_vended_model(eval_dir / f"vis_mini_{tid}")
        acc_c = tv3.eval_subset_classifier(mc.to(device).eval(), vx_te, vy_te, grps)
        acc_x32 = tv3.eval_subset_classifier(mx.to(device).eval(), vx_te, vy_te, grps)
        vx_te_64_sub, vy_te_64_sub = [], []
        for oi, grp in enumerate(grps):
            m = torch.zeros_like(vy_te, dtype=torch.bool)
            for cid in grp:
                m |= vy_te == cid
            vx_te_64_sub.append(F.interpolate(vx_te[m].float(), size=(64, 64), mode="bilinear", align_corners=False))
            vy_te_64_sub.append(torch.full((int(m.sum().item()),), oi, dtype=torch.long, device=device))
        with torch.no_grad():
            acc_x64 = round(
                float((mx.to(device).eval()(torch.cat(vx_te_64_sub, dim=0)).argmax(-1) == torch.cat(vy_te_64_sub, dim=0)).float().mean().item() * 100.0),
                2,
            )
        vis_mini_rows.append(
            {
                "task_id": tid,
                "micro_acc": acc_c,
                "mini_32_acc": acc_x32,
                "mini_64_acc": acc_x64,
                "mini_params": r_mini["summary"]["n_params"],
                "mini_tokens": r_mini["summary"]["n_theta_tokens"],
                "mini_on_manifold": r_mini["summary"]["verification"]["on_theta_manifold"],
                "mini_r2": r_mini["summary"]["verification"]["roundtrip_global_r2"],
            }
        )
        log(f"  [Vision {tid:22s}] Micro(117K)={acc_c:5.1f}% | Mini ViT-6L(3.98M) 32x32={acc_x32:5.1f}%, 64x64={acc_x64:5.1f}% | R2={r_mini['summary']['verification']['roundtrip_global_r2']:.3f}")

    # 2. Diffusion Mini (64x64, 3.99M) vs Micro (32x32, 244K) across all 6 Held-Out Pairs
    diff_mini_rows = []
    for c_idx, g_idx in heldout_diffusion_pairs:
        cn, gn = tv3.DIFFUSION_COLORS[c_idx][0], tv3.DIFFUSION_GARMENTS[g_idx][0]
        slug = f"{cn.replace(' ', '_')}_{gn.replace(' ', '_')}"
        vend_model(f"32x32 RGB image diffusion generator for {cn} {gn}", eval_dir / f"diff_micro_{slug}", size="micro", checkpoint_path=args.out_checkpoint, cfg_scale=1.8, verify=False)
        r_dx = vend_model(f"64x64 RGB image diffusion generator for {cn} {gn}", eval_dir / f"diff_mini_{slug}", size="mini", checkpoint_path=args.out_checkpoint, cfg_scale=1.8, verify=True)
        mc, _ = load_vended_model(eval_dir / f"diff_micro_{slug}")
        mx, _ = load_vended_model(eval_dir / f"diff_mini_{slug}")
        ev_c = eval_diffusion_any_res(mc, c_idx, g_idx, n_samples=48, img_size=32)
        ev_x = eval_diffusion_any_res(mx, c_idx, g_idx, n_samples=48, img_size=64)
        diff_mini_rows.append(
            {
                "pair": f"{cn} {gn}",
                "micro_32": ev_c,
                "mini_64": ev_x,
                "mini_params": r_dx["summary"]["n_params"],
                "mini_tokens": r_dx["summary"]["n_theta_tokens"],
                "mini_on_manifold": r_dx["summary"]["verification"]["on_theta_manifold"],
                "mini_r2": r_dx["summary"]["verification"]["roundtrip_global_r2"],
            }
        )
        log(f"  [Diffusion {cn + ' ' + gn:24s}] Micro(244K) color={ev_c['color_hit_pct']:5.1f}% shape={ev_c['shape_hit_pct']:5.1f}% joint={ev_c['joint_hit_pct']:4.1f}% | Mini-64(3.99M) color={ev_x['color_hit_pct']:5.1f}% shape={ev_x['shape_hit_pct']:5.1f}% joint={ev_x['joint_hit_pct']:4.1f}% | R2={r_dx['summary']['verification']['roundtrip_global_r2']:.3f}")

    # 3. CharGPT-4L Mini (3.22M) vs TinyCharGPT-2L Micro (290K) across all 4 Held-Out Pairs
    fmt_labels = {
        "json": "JSON object lines",
        "sql": "SQL SELECT query statements",
        "kv": "pipe-separated key-value config lines",
        "xml": "XML element tags",
    }
    gpt_mini_rows = []
    for fmt, s_name in heldout_chargpt_pairs:
        sc = tv3.CHARGPT_SCHEMAS[s_name]
        vend_model(f"Tiny Char-GPT language model generating {fmt_labels[fmt]} for {sc['desc']}", eval_dir / f"gpt_micro_{fmt}_{s_name}", size="micro", checkpoint_path=args.out_checkpoint, cfg_scale=1.8, verify=False)
        r_gx = vend_model(f"4-layer Char-GPT language model generating {fmt_labels[fmt]} for {sc['desc']}", eval_dir / f"gpt_mini_{fmt}_{s_name}", size="mini", checkpoint_path=args.out_checkpoint, cfg_scale=1.8, verify=True)
        mc, _ = load_vended_model(eval_dir / f"gpt_micro_{fmt}_{s_name}")
        mx, _ = load_vended_model(eval_dir / f"gpt_mini_{fmt}_{s_name}")
        ev_c = eval_chargpt_model(mc, fmt, s_name)
        ev_x = eval_chargpt_model(mx, fmt, s_name)
        gpt_mini_rows.append(
            {
                "pair": f"{fmt}+{s_name}",
                "micro_290k": ev_c,
                "mini_3p22m": ev_x,
                "mini_params": r_gx["summary"]["n_params"],
                "mini_tokens": r_gx["summary"]["n_theta_tokens"],
                "mini_on_manifold": r_gx["summary"]["verification"]["on_theta_manifold"],
                "mini_r2": r_gx["summary"]["verification"]["roundtrip_global_r2"],
            }
        )
        log(f"  [CharGPT {fmt + '+' + s_name:14s}] Micro(290K) BPC={ev_c['bpc']:.3f} | Mini-4L(3.22M) BPC={ev_x['bpc']:.3f} (syntax={ev_x['syntax_valid_pct']:.1f}%) | R2={r_gx['summary']['verification']['roundtrip_global_r2']:.3f}")

    # 4. Qwen3-1.7B LoRA Mini (2.18M Full Attn+MLP) vs Micro (401K q/v-only) across all 4 Held-Out Cartridges
    qwen_id = "Qwen/Qwen3-1.7B"
    try:
        q_tok = AutoTokenizer.from_pretrained(qwen_id, local_files_only=True)
        q_lm = AutoModelForCausalLM.from_pretrained(qwen_id, local_files_only=True, dtype=torch.bfloat16).to(device).eval()
    except Exception:
        q_tok = AutoTokenizer.from_pretrained(qwen_id, local_files_only=False)
        q_lm = AutoModelForCausalLM.from_pretrained(qwen_id, local_files_only=False, dtype=torch.bfloat16).to(device).eval()
    q_lm.requires_grad_(False)
    pad_id = q_tok.eos_token_id

    def eval_lora_cart(cart: QwenLoRACartridge, fmt: str, style: str) -> dict[str, float]:
        cart = cart.to(device).eval()
        seqs, lbls = [], []
        for tp in tv3.LORA_TOPICS_TEST:
            p_ids = q_tok.encode(f"Input: {tp}\nResponse:", add_special_tokens=False)
            t_ids = q_tok.encode(tv3.format_lora_target(fmt, style, tp), add_special_tokens=False) + [pad_id]
            seqs.append(p_ids + t_ids)
            lbls.append([-100] * len(p_ids) + t_ids)
        max_l = max(len(s) for s in seqs)
        inp_t = torch.full((len(seqs), max_l), pad_id, dtype=torch.long, device=device)
        att_t = torch.zeros((len(seqs), max_l), dtype=torch.long, device=device)
        lbl_t = torch.full((len(seqs), max_l), -100, dtype=torch.long, device=device)
        for i_s, (s, l) in enumerate(zip(seqs, lbls)):
            inp_t[i_s, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
            att_t[i_s, : len(s)] = 1
            lbl_t[i_s, : len(l)] = torch.tensor(l, dtype=torch.long, device=device)

        hs = attach_lora_to_causal_lm(q_lm, cart)
        fmt_hits, joint_hits = 0, 0
        with torch.no_grad():
            nll = float(q_lm(input_ids=inp_t, attention_mask=att_t, labels=lbl_t).loss.item())
            for tp in tv3.LORA_TOPICS_TEST:
                p_ids = torch.tensor([q_tok.encode(f"Input: {tp}\nResponse:", add_special_tokens=False)], dtype=torch.long, device=device)
                gen_ids = q_lm.generate(p_ids, max_new_tokens=40, do_sample=False, pad_token_id=pad_id)
                reply = q_tok.decode(gen_ids[0, p_ids.shape[1] :], skip_special_tokens=True)
                ok_f, ok_j = tv3.check_lora_output(reply, fmt, style, tp)
                fmt_hits += int(ok_f)
                joint_hits += int(ok_j)
        for h in hs:
            h.remove()
        return {
            "nll": round(nll, 4),
            "format_hit_pct": round(100.0 * fmt_hits / len(tv3.LORA_TOPICS_TEST), 2),
            "joint_hit_pct": round(100.0 * joint_hits / len(tv3.LORA_TOPICS_TEST), 2),
        }

    lora_mini_rows = []
    for fmt, style in heldout_lora_pairs:
        s_desc, _ = tv3.LORA_STYLES[style]
        f_desc = tv3.LORA_FORMATS[fmt]
        vend_model(f"Qwen3-1.7B PEFT LoRA adapter cartridge emitting {f_desc} in {s_desc}", eval_dir / f"lora_micro_{fmt}_{style}", size="micro", checkpoint_path=args.out_checkpoint, cfg_scale=1.8, verify=False)
        r_lx = vend_model(f"Full-module Qwen3-1.7B PEFT LoRA adapter cartridge emitting {f_desc} in {s_desc}", eval_dir / f"lora_mini_{fmt}_{style}", size="mini", checkpoint_path=args.out_checkpoint, cfg_scale=1.8, verify=True)
        mc, _ = load_vended_model(eval_dir / f"lora_micro_{fmt}_{style}")
        mx, _ = load_vended_model(eval_dir / f"lora_mini_{fmt}_{style}")
        ev_c = eval_lora_cart(mc, fmt, style)
        ev_x = eval_lora_cart(mx, fmt, style)
        lora_mini_rows.append(
            {
                "pair": f"{fmt}+{style}",
                "micro_401k": ev_c,
                "mini_2p18m": ev_x,
                "mini_params": r_lx["summary"]["n_params"],
                "mini_tokens": r_lx["summary"]["n_theta_tokens"],
                "mini_on_manifold": r_lx["summary"]["verification"]["on_theta_manifold"],
                "mini_r2": r_lx["summary"]["verification"]["roundtrip_global_r2"],
            }
        )
        log(f"  [Qwen3 LoRA {fmt + '+' + style:18s}] Micro(401K) NLL={ev_c['nll']:.3f} (fmt={ev_c['format_hit_pct']:.1f}%) | Mini-Full(2.18M) NLL={ev_x['nll']:.3f} (fmt={ev_x['format_hit_pct']:.1f}%) | R2={r_lx['summary']['verification']['roundtrip_global_r2']:.3f}")

    # 5. Mini-Tier Multimodal Fusion Cartridge (ViT-6L 3.98M + Audio + Text = 4.08M params!)
    r_fus_mini = vend_model(
        "Multimodal 6-layer ViT 64x64 vision, 16kHz audio, and text NLP classifier: cat, dog, helicopter",
        eval_dir / "fusion_mini_trimodal",
        size="mini",
        checkpoint_path=args.out_checkpoint,
        verify=True,
    )
    log(
        f"  [Mini-Tier Trimodal Fusion Cartridge] {r_fus_mini['summary']['n_params']:,} params | "
        f"{r_fus_mini['summary']['n_theta_tokens']:,} Theta tokens | "
        f"on_manifold={r_fus_mini['summary']['verification']['on_theta_manifold']} (R2={r_fus_mini['summary']['verification']['roundtrip_global_r2']:.4f})"
    )

    summary = {
        "checkpoint_mib": round(ckpt_mib, 2),
        "zoo_size": len(zoo_items),
        "blueprint_count": len(bp_counts),
        "vision_micro_mean_acc": round(sum(r["micro_acc"] for r in vis_mini_rows) / len(vis_mini_rows), 2),
        "vision_mini_32_mean_acc": round(sum(r["mini_32_acc"] for r in vis_mini_rows) / len(vis_mini_rows), 2),
        "vision_mini_64_mean_acc": round(sum(r["mini_64_acc"] for r in vis_mini_rows) / len(vis_mini_rows), 2),
        "diffusion_micro_mean_color_pct": round(sum(r["micro_32"]["color_hit_pct"] for r in diff_mini_rows) / len(diff_mini_rows), 2),
        "diffusion_mini_64_mean_color_pct": round(sum(r["mini_64"]["color_hit_pct"] for r in diff_mini_rows) / len(diff_mini_rows), 2),
        "diffusion_micro_mean_shape_pct": round(sum(r["micro_32"]["shape_hit_pct"] for r in diff_mini_rows) / len(diff_mini_rows), 2),
        "diffusion_mini_64_mean_shape_pct": round(sum(r["mini_64"]["shape_hit_pct"] for r in diff_mini_rows) / len(diff_mini_rows), 2),
        "diffusion_micro_mean_joint_pct": round(sum(r["micro_32"]["joint_hit_pct"] for r in diff_mini_rows) / len(diff_mini_rows), 2),
        "diffusion_mini_64_mean_joint_pct": round(sum(r["mini_64"]["joint_hit_pct"] for r in diff_mini_rows) / len(diff_mini_rows), 2),
        "chargpt_micro_mean_bpc": round(sum(r["micro_290k"]["bpc"] for r in gpt_mini_rows) / len(gpt_mini_rows), 4),
        "chargpt_mini_mean_bpc": round(sum(r["mini_3p22m"]["bpc"] for r in gpt_mini_rows) / len(gpt_mini_rows), 4),
        "lora_micro_mean_nll": round(sum(r["micro_401k"]["nll"] for r in lora_mini_rows) / len(lora_mini_rows), 4),
        "lora_mini_mean_nll": round(sum(r["mini_2p18m"]["nll"] for r in lora_mini_rows) / len(lora_mini_rows), 4),
        "lora_mini_mean_format_hit_pct": round(sum(r["mini_2p18m"]["format_hit_pct"] for r in lora_mini_rows) / len(lora_mini_rows), 2),
        "all_mini_on_theta_manifold": all(
            r["mini_on_manifold"] for rows in (vis_mini_rows, diff_mini_rows, gpt_mini_rows, lora_mini_rows) for r in rows
        ),
        "total_seconds": round(time.time() - t_all0, 2),
    }
    report = {
        "summary": summary,
        "vision_vit_6l": vis_mini_rows,
        "diffusion_unet_64": diff_mini_rows,
        "chargpt_4l": gpt_mini_rows,
        "lora_qwen3_1p7b_full": lora_mini_rows,
        "fusion_mini_trimodal": r_fus_mini["summary"],
    }
    rep_path = eval_dir / "zero_shot_report_v4_mini.json"
    rep_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    log("\n=== [v0.4 Summary] ===")
    log(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
