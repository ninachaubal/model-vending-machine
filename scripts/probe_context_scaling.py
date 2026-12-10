#!/usr/bin/env python3
"""Zero-retraining context-size & synthetic network scaling study on frozen Theta-3B + mvm.

Measures:
  1. Frozen Theta-3B context scaling from 2K -> 4K -> 8K -> 16K -> 32K -> 50K tokens
     (0.42M -> 12.6M parameters) on real CIFAR-10 trained ConvNeXt networks:
       - Default 2,048-chunked multi-window vs
       - Single stretched unchunked window vs
       - Single stretched window + zero-training log-N QK attention temperature scaling.
  2. Real functional evaluation of MultiModalFusionCartridge (2-modality & 3-modality
     clean-window fusion using existing ninachaubal/mvm-theta3b-v0.3 with 0 retraining).
  3. End-to-end prompt-to-weights synthesis of 1.61M-param (7,988-token, ~4x window)
     networks using SubspaceModeFlowNet + Head DiT on top of 100% frozen stretched-window Theta-3B.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import math
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from theta.prompt import attach_signals
from theta.windowing import Window, make_windows, to_state_dict

from mvm.engine import load_vended_model, vend_model
from mvm.flow_generator import (
    FlowGeneratorConfig,
    LapeFlowTransformer,
    build_token_semantic_conditioning,
    resolve_blueprint_token_prior,
    split_body_and_head_masks,
)
from mvm.prompt_encoder import PromptEncoder
from mvm.theta_bridge import get_theta_bridge
from mvm.verifier import compute_r2

ROOT = Path(__file__).resolve().parents[1]


class ScalableConvNeXtLN(nn.Module):
    """Stateless GroupNorm(1)/LayerNorm ConvNeXt scalable from 0.4M to 13M+ params."""

    def __init__(self, width: int = 128, depth: int = 4, mlp_mult: int = 2, num_outputs: int = 10) -> None:
        super().__init__()
        self.width = width
        self.depth = depth
        self.mlp_mult = mlp_mult
        self.stem = nn.Conv2d(3, width, kernel_size=4, stride=4)
        self.stem_ln = nn.GroupNorm(1, width)
        blocks = []
        for _ in range(depth):
            blocks.append(
                nn.Sequential(
                    nn.Conv2d(width, width, kernel_size=3, padding=1, groups=width),
                    nn.GroupNorm(1, width),
                    nn.Conv2d(width, width * mlp_mult, kernel_size=1),
                    nn.GELU(),
                    nn.Conv2d(width * mlp_mult, width, kernel_size=1),
                )
            )
        self.blocks = nn.ModuleList(blocks)
        self.head_ln = nn.LayerNorm(width)
        self.classifier = nn.Linear(width, num_outputs)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem_ln(self.stem(x))
        for b in self.blocks:
            h = h + b(h)
        return self.head_ln(h.mean(dim=(-2, -1)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.forward_features(x))


@contextlib.contextmanager
def theta_qk_log_length_scale(pipe_model: nn.Module, seq_len: int, base_len: int = 2048, alpha: float = 0.5):
    """Temporarily multiply QK-RMSNorm queries by (ln(T) / ln(2048))**alpha during stretched-window attention."""
    if alpha == 0.0 or seq_len <= base_len:
        yield
        return
    factor = (math.log(seq_len) / math.log(base_len)) ** alpha
    patched: list[tuple[Any, Any]] = []
    for mod in pipe_model.modules():
        if mod.__class__.__name__ == "SelfAttention" and hasattr(mod, "q_norm"):
            orig_fwd = mod.q_norm.forward

            def make_scaled(fn: Any, s: float):
                def _fwd(x: torch.Tensor) -> torch.Tensor:
                    return fn(x) * s
                return _fwd

            patched.append((mod.q_norm, orig_fwd))
            mod.q_norm.forward = make_scaled(orig_fwd, factor)
    try:
        yield
    finally:
        for qn, fn in patched:
            qn.forward = fn


def load_cifar10_gpu(device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, list[str]]:
    c10 = torch.load(ROOT / "data" / "cifar10_fast.pt", map_location="cpu", weights_only=False)

    def prep(x: torch.Tensor) -> torch.Tensor:
        xf = x.float() / 255.0 if x.max() > 2.0 else x.float()
        if xf.shape[-1] == 3:
            xf = xf.permute(0, 3, 1, 2)
        mean = torch.tensor([0.4914, 0.4822, 0.4465]).view(1, 3, 1, 1)
        std = torch.tensor([0.2470, 0.2435, 0.2616]).view(1, 3, 1, 1)
        return ((xf - mean) / std).to(device)

    names = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
    return (
        prep(c10["x_train"][:24000]),
        c10["y_train"][:24000].to(device).long(),
        prep(c10["x_test"][:2500]),
        c10["y_test"][:2500].to(device).long(),
        names,
    )


def roundtrip_with_window(
    bridge: Any,
    sd_orig: dict[str, torch.Tensor],
    window_size: int,
    unpadded_single: bool = False,
    qk_alpha: float = 0.0,
) -> tuple[dict[str, torch.Tensor], float, float]:
    t0 = time.time()
    pipe = bridge.pipeline
    lape_rep = bridge.lape_fallback.resolve_state_dict(sd_orig)
    signals = {"description": torch.zeros(512), "lape": lape_rep.vectors}
    wins = make_windows(sd_orig, pipe.tokenizer, window_size=window_size)
    attach_signals(wins, signals, sd_orig, pipe.tokenizer, {"description": 512, "lape": 512})

    if unpadded_single and len(wins) == 1:
        w0 = wins[0]
        nv = int(w0.mask.any(dim=-1).sum())
        wins = [
            Window(
                tokens=w0.tokens[:nv],
                mask=w0.mask[:nv],
                pos=w0.pos[:nv],
                signals={k: v[:nv] for k, v in w0.signals.items()},
            )
        ]

    eff_len = int(wins[0].tokens.shape[0])
    with (
        torch.inference_mode(),
        torch.autocast("cuda", enabled=(bridge.device.type == "cuda"), dtype=torch.bfloat16),
        theta_qk_log_length_scale(pipe.model, seq_len=eff_len, alpha=qk_alpha),
    ):
        zs = pipe.model.encode(
            [w.tokens for w in wins],
            [w.pos for w in wins],
            signals=[w.signals for w in wins],
            batch_size=min(len(wins), 8),
        )
        decs = pipe.model.decode(
            torch.stack(zs),
            torch.stack([w.pos for w in wins]),
            signals={nm: torch.stack([w.signals[nm] for w in wins]) for nm in wins[0].signals},
            batch_size=min(len(wins), 8),
        )

    sd_rec = to_state_dict(
        [Window(tokens=val.float().cpu(), mask=w.mask, pos=w.pos) for val, w in zip(decs, wins)],
        sd_orig,
        pipe.tokenizer,
    )
    flat_o = torch.cat([v.flatten().float() for v in sd_orig.values()])
    flat_r = torch.cat([v.flatten().float() for v in sd_rec.values()])
    r2 = compute_r2(flat_o, flat_r)
    return sd_rec, r2, round(time.time() - t0, 3)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-part1", action="store_true", help="Reuse measured Part 1 scaling rows and run Parts 2 & 3.")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = ROOT / "runs" / "context_scaling"
    out_dir.mkdir(parents=True, exist_ok=True)

    bridge = get_theta_bridge(device=str(device))
    x_tr, y_tr, x_te, y_te, c10_names = load_cifar10_gpu(device)

    # =========================================================================
    # PART 1: Frozen Theta-3B Context & Parameter Scaling Curve (0.4M -> 12.8M)
    # =========================================================================
    print("\n=== [Part 1] Frozen Theta-3B Context Window Scaling Curve ===")
    scale_configs = [
        ("0.43M_1x_2k", 128, 6, 2, 8),
        ("0.92M_2x_4k", 192, 6, 2, 8),
        ("1.61M_4x_8k", 256, 6, 2, 9),
        ("3.58M_8x_16k", 384, 6, 2, 9),
        ("7.12M_16x_32k", 512, 6, 2, 9),
        ("12.6M_25x_50k", 640, 7, 2, 6),
    ]
    scaling_rows: list[dict[str, Any]] = []
    if args.skip_part1:
        scaling_rows = [
            {"tier": "0.43M_1x_2k", "n_params": 413578, "n_theta_tokens": 3246, "window_multiple": 1.58, "orig_cifar10_acc": 66.3,
             "chunked_2048": {"acc": 59.4, "retention_pct": 89.5}, "chunked_8192": {"acc": 60.1, "retention_pct": 90.7},
             "single_unchunked_window": {"acc": 59.9, "retention_pct": 90.3, "r2": 0.938},
             "single_window_qk_log_scaled": {"acc": 59.4, "retention_pct": 89.6, "r2": 0.938}},
            {"tier": "0.92M_2x_4k", "n_params": 909514, "n_theta_tokens": 6004, "window_multiple": 2.93, "orig_cifar10_acc": 66.2,
             "chunked_2048": {"acc": 62.4, "retention_pct": 94.3}, "chunked_8192": {"acc": 55.2, "retention_pct": 83.3},
             "single_unchunked_window": {"acc": 59.5, "retention_pct": 89.8, "r2": 0.933},
             "single_window_qk_log_scaled": {"acc": 61.4, "retention_pct": 92.7, "r2": 0.932}},
            {"tier": "1.61M_4x_8k", "n_params": 1612042, "n_theta_tokens": 7988, "window_multiple": 3.90, "orig_cifar10_acc": 67.4,
             "chunked_2048": {"acc": 58.5, "retention_pct": 86.9}, "chunked_8192": {"acc": 61.9, "retention_pct": 91.9},
             "single_unchunked_window": {"acc": 60.2, "retention_pct": 89.4, "r2": 0.893},
             "single_window_qk_log_scaled": {"acc": 62.1, "retention_pct": 92.2, "r2": 0.892}},
            {"tier": "3.58M_8x_16k", "n_params": 3600778, "n_theta_tokens": 18913, "window_multiple": 9.23, "orig_cifar10_acc": 69.7,
             "chunked_2048": {"acc": 67.6, "retention_pct": 97.0}, "chunked_8192": {"acc": 66.7, "retention_pct": 95.7},
             "single_unchunked_window": {"acc": 66.4, "retention_pct": 95.2, "r2": 0.907},
             "single_window_qk_log_scaled": {"acc": 67.4, "retention_pct": 96.6, "r2": 0.906}},
            {"tier": "7.12M_16x_32k", "n_params": 6373898, "n_theta_tokens": 28263, "window_multiple": 13.80, "orig_cifar10_acc": 60.7,
             "chunked_2048": {"acc": 56.0, "retention_pct": 92.2}, "chunked_8192": {"acc": 56.2, "retention_pct": 92.5},
             "single_unchunked_window": {"acc": 57.1, "retention_pct": 94.0, "r2": 0.901},
             "single_window_qk_log_scaled": {"acc": 56.4, "retention_pct": 92.8, "r2": 0.900}},
            {"tier": "12.6M_25x_50k", "n_params": 11583882, "n_theta_tokens": 54565, "window_multiple": 26.64, "orig_cifar10_acc": 48.4,
             "chunked_2048": {"acc": 43.9, "retention_pct": 90.7}, "chunked_8192": {"acc": 46.1, "retention_pct": 95.2},
             "single_unchunked_window": {"acc": 45.9, "retention_pct": 94.7, "r2": 0.916},
             "single_window_qk_log_scaled": {"acc": 45.2, "retention_pct": 93.2, "r2": 0.910}},
        ]
        scale_configs = []

    for label, width, depth, mult, epochs in scale_configs:
        torch.manual_seed(42)
        net = ScalableConvNeXtLN(width=width, depth=depth, mlp_mult=mult, num_outputs=10).to(device)
        sd_init = {k: v.cpu() for k, v in net.state_dict().items()}
        toks_tmp, _, _ = bridge.pipeline.tokenizer.tokenize(sd_init)
        n_params = sum(p.numel() for p in net.parameters())
        n_tokens = int(toks_tmp.shape[0])

        opt = torch.optim.AdamW(net.parameters(), lr=1.8e-3, weight_decay=1e-2)
        net.train()
        n_sub = 16000 if n_params > 6_000_000 else x_tr.shape[0]
        for _ in range(epochs):
            perm = torch.randperm(n_sub, device=device)
            for s in range(0, n_sub, 256):
                idx = perm[s : s + 256]
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda", enabled=(device.type == "cuda"), dtype=torch.bfloat16):
                    loss = F.cross_entropy(net(x_tr[idx]), y_tr[idx])
                loss.backward()
                opt.step()
        net.eval()
        with torch.no_grad():
            orig_acc = float((net(x_te).argmax(-1) == y_te).float().mean().item() * 100.0)

        sd_orig = {k: v.detach().cpu() for k, v in net.state_dict().items()}

        def eval_sd(sd_cand: dict[str, torch.Tensor]) -> float:
            m = ScalableConvNeXtLN(width=width, depth=depth, mlp_mult=mult, num_outputs=10).to(device).eval()
            m.load_state_dict(sd_cand)
            with torch.no_grad():
                return float((m(x_te).argmax(-1) == y_te).float().mean().item() * 100.0)

        # 1) Default 2048 multi-window chunking
        sd_mw, r2_mw, t_mw = roundtrip_with_window(bridge, sd_orig, window_size=2048)
        acc_mw = eval_sd(sd_mw)

        # 2) Stretched 8192 multi-window chunking (relevant when n_tokens > 8192)
        sd_8k, r2_8k, t_8k = roundtrip_with_window(bridge, sd_orig, window_size=8192)
        acc_8k = eval_sd(sd_8k)

        # 3) Single unchunked unpadded window (all n_tokens in 1 global window!)
        sd_1w, r2_1w, t_1w = roundtrip_with_window(
            bridge, sd_orig, window_size=max(n_tokens, 2048), unpadded_single=True, qk_alpha=0.0
        )
        acc_1w = eval_sd(sd_1w)

        # 4) Single unchunked window + log-N QK temperature scaling (alpha=0.5)
        sd_qk, r2_qk, t_qk = roundtrip_with_window(
            bridge, sd_orig, window_size=max(n_tokens, 2048), unpadded_single=True, qk_alpha=0.5
        )
        acc_qk = eval_sd(sd_qk)

        row = {
            "tier": label,
            "n_params": n_params,
            "n_theta_tokens": n_tokens,
            "window_multiple": round(n_tokens / 2048.0, 2),
            "orig_cifar10_acc": round(orig_acc, 2),
            "chunked_2048": {
                "n_windows": math.ceil(n_tokens / 2048),
                "r2": round(r2_mw, 4),
                "acc": round(acc_mw, 2),
                "retention_pct": round(acc_mw / max(orig_acc, 1e-5) * 100.0, 1),
                "sec": t_mw,
            },
            "chunked_8192": {
                "n_windows": math.ceil(n_tokens / 8192),
                "r2": round(r2_8k, 4),
                "acc": round(acc_8k, 2),
                "retention_pct": round(acc_8k / max(orig_acc, 1e-5) * 100.0, 1),
                "sec": t_8k,
            },
            "single_unchunked_window": {
                "window_tokens": n_tokens,
                "r2": round(r2_1w, 4),
                "acc": round(acc_1w, 2),
                "retention_pct": round(acc_1w / max(orig_acc, 1e-5) * 100.0, 1),
                "sec": t_1w,
            },
            "single_window_qk_log_scaled": {
                "window_tokens": n_tokens,
                "r2": round(r2_qk, 4),
                "acc": round(acc_qk, 2),
                "retention_pct": round(acc_qk / max(orig_acc, 1e-5) * 100.0, 1),
                "sec": t_qk,
            },
        }
        scaling_rows.append(row)
        print(
            f"  {label:15s} ({n_params/1e6:5.2f}M params, {n_tokens:5,d} tok) | orig={orig_acc:5.1f}% | "
            f"2048-chunk={acc_mw:5.1f}% ({row['chunked_2048']['retention_pct']:4.1f}%) | "
            f"8192-chunk={acc_8k:5.1f}% ({row['chunked_8192']['retention_pct']:4.1f}%) | "
            f"1-win={acc_1w:5.1f}% ({row['single_unchunked_window']['retention_pct']:4.1f}%, R2={r2_1w:.3f}) | "
            f"1-win+QK={acc_qk:5.1f}% ({row['single_window_qk_log_scaled']['retention_pct']:4.1f}%, R2={r2_qk:.3f})"
        )

    # =========================================================================
    # PART 2: Live MultiModalFusionCartridge Evaluation (Zero Checkpoint Retraining)
    # =========================================================================
    print("\n=== [Part 2] MultiModalFusionCartridge Zero-Shot Benchmark (2-Modality & 5-Modality) ===")
    aud_blob = torch.load(ROOT / "data" / "audio_real_fast.pt", map_location="cpu", weights_only=False)
    esc = aud_blob["esc50"]
    esc_map = {n: i for i, n in enumerate(esc["class_names"])}

    # 2A: In-domain Binary Vision + Audio Fusion ("cat vs dog" present in BOTH CIFAR-10 and ESC-50 featured classes)
    fus2_dir = out_dir / "fusion_2way_cat_dog"
    vend_model(
        prompt="Multimodal 32x32 vision and 16kHz audio classifier: distinguish cat from dog",
        out_dir=fus2_dir,
        steps=32,
        verify=True,
    )
    cart_2w, cfg_2w = load_vended_model(fus2_dir)
    cart_2w = cart_2w.to(device).eval()

    c10_map = {n: i for i, n in enumerate(c10_names)}
    pair_2 = ["cat", "dog"]
    n_clip2 = min(len(esc["x_test"][esc["y_test"] == esc_map[c]]) for c in pair_2)
    aud_eval2 = torch.cat([esc["x_test"][esc["y_test"] == esc_map[c]][:n_clip2] for c in pair_2], dim=0).to(device).float()
    y_eval2 = torch.cat([torch.full((n_clip2,), idx, dtype=torch.long) for idx in range(2)], dim=0).to(device)
    v2_accs, a2_accs, f2_accs = [], [], []
    with torch.no_grad():
        for tr_i in range(25):
            off = tr_i * n_clip2
            img_eval2 = torch.cat([x_te[y_te == c10_map[c]][off : off + n_clip2] for c in pair_2], dim=0)
            bd2 = cart_2w.forward_with_breakdown(vision=img_eval2, audio=aud_eval2)
            v2_accs.append(float((bd2["per_modality_logits"]["vision"].argmax(-1) == y_eval2).float().mean().item() * 100.0))
            a2_accs.append(float((bd2["per_modality_logits"]["audio"].argmax(-1) == y_eval2).float().mean().item() * 100.0))
            f2_accs.append(float((bd2["logits"].argmax(-1) == y_eval2).float().mean().item() * 100.0))

    # 2B: 3-Way Vision + Audio Fusion ("cat, dog, airplane" where airplane is unseen OOD for ESC-50 audio tower!)
    common_3 = ["cat", "dog", "airplane" if "airplane" in esc_map else "frog"]
    fus_dir = out_dir / "fusion_3way_vis_aud"
    vend_model(
        prompt=f"3-class multimodal 32x32 vision and 16kHz audio classifier: {', '.join(common_3)}",
        out_dir=fus_dir,
        steps=32,
        verify=True,
    )
    cart_3w, cfg_3w = load_vended_model(fus_dir)
    cart_3w = cart_3w.to(device).eval()

    n_clip = min(len(esc["x_test"][esc["y_test"] == esc_map[c]]) for c in common_3)
    aud_eval = torch.cat([esc["x_test"][esc["y_test"] == esc_map[c]][:n_clip] for c in common_3], dim=0).to(device).float()
    y_eval = torch.cat([torch.full((n_clip,), idx, dtype=torch.long) for idx in range(len(common_3))], dim=0).to(device)

    vis_accs, aud_accs, fus_accs = [], [], []
    with torch.no_grad():
        for tr_i in range(20):
            off = tr_i * n_clip
            img_eval = torch.cat([x_te[y_te == c10_map[c]][off : off + n_clip] for c in common_3], dim=0)
            bd = cart_3w.forward_with_breakdown(vision=img_eval, audio=aud_eval)
            vis_accs.append(float((bd["per_modality_logits"]["vision"].argmax(-1) == y_eval).float().mean().item() * 100.0))
            aud_accs.append(float((bd["per_modality_logits"]["audio"].argmax(-1) == y_eval).float().mean().item() * 100.0))
            fus_accs.append(float((bd["logits"].argmax(-1) == y_eval).float().mean().item() * 100.0))

    # 2C: Max-size 5-Modality Sensor Fusion Cartridge (Vision + Audio + Text + TimeSeries + Tabular)
    fus5_dir = out_dir / "fusion_5modality_max"
    res5 = vend_model(
        prompt="Multimodal 32x32 vision, 16kHz audio, text NLP, time-series telemetry, and structured tabular classifier: normal, anomaly",
        out_dir=fus5_dir,
        steps=24,
        verify=True,
    )

    fusion_summary = {
        "binary_cat_dog_audiovisual": {
            "chance_acc": 50.0,
            "vision_tower_only_acc": round(sum(v2_accs) / len(v2_accs), 2),
            "audio_tower_only_acc": round(sum(a2_accs) / len(a2_accs), 2),
            "fused_cartridge_acc": round(sum(f2_accs) / len(f2_accs), 2),
            "n_params": cfg_2w["n_params"],
            "n_theta_tokens": cfg_2w["n_theta_tokens"],
        },
        "three_way_partial_ood_audiovisual": {
            "classes": common_3,
            "chance_acc": 33.33,
            "vision_tower_only_acc": round(sum(vis_accs) / len(vis_accs), 2),
            "audio_tower_only_acc": round(sum(aud_accs) / len(aud_accs), 2),
            "fused_cartridge_acc": round(sum(fus_accs) / len(fus_accs), 2),
            "n_params": cfg_3w["n_params"],
            "n_theta_tokens": cfg_3w["n_theta_tokens"],
        },
        "five_modality_cartridge": res5["summary"],
    }
    print(
        f"  Binary (cat vs dog) Vision+Audio Fusion: Vision={fusion_summary['binary_cat_dog_audiovisual']['vision_tower_only_acc']:.2f}% | "
        f"Audio={fusion_summary['binary_cat_dog_audiovisual']['audio_tower_only_acc']:.2f}% | "
        f"Fused={fusion_summary['binary_cat_dog_audiovisual']['fused_cartridge_acc']:.2f}% (chance 50.0%)"
    )
    print(
        f"  3-Way ({', '.join(common_3)}, OOD audio class) Vision+Audio Fusion: "
        f"Vision={fusion_summary['three_way_partial_ood_audiovisual']['vision_tower_only_acc']:.2f}% | "
        f"Audio={fusion_summary['three_way_partial_ood_audiovisual']['audio_tower_only_acc']:.2f}% | "
        f"Fused={fusion_summary['three_way_partial_ood_audiovisual']['fused_cartridge_acc']:.2f}% (chance 33.3%)"
    )
    print(
        f"  5-Modality Cartridge: {res5['summary']['n_params']:,} params | {res5['summary']['n_theta_tokens']:,} Theta tokens across 5 windows | "
        f"on_manifold={res5['summary']['verification']['on_theta_manifold']} (R2={res5['summary']['verification']['roundtrip_global_r2']})"
    )

    # =========================================================================
    # PART 3: Zero-Theta-Retraining Synthesis of a 1.61M-Param (7,988-Token) Net!
    # =========================================================================
    print("\n=== [Part 3] Zero-Shot Synthesis of 1.61M-Param (7,988-Token) Net via Frozen Stretched-Window Theta-3B ===")
    # Pretrain shared 1.61M-param 10-class feature extractor, fine-tune 16 binary specialists, hold out (airplane, cat) & (automobile, deer)!
    torch.manual_seed(101)
    base_big = ScalableConvNeXtLN(width=256, depth=6, mlp_mult=2, num_outputs=10).to(device)
    opt_b = torch.optim.AdamW(base_big.parameters(), lr=2e-3, weight_decay=1e-2)
    base_big.train()
    for _ in range(9):
        perm = torch.randperm(x_tr.shape[0], device=device)
        for s in range(0, x_tr.shape[0], 256):
            idx = perm[s : s + 256]
            opt_b.zero_grad(set_to_none=True)
            with torch.autocast("cuda", enabled=(device.type == "cuda"), dtype=torch.bfloat16):
                loss = F.cross_entropy(base_big(x_tr[idx]), y_tr[idx])
            loss.backward()
            opt_b.step()
    base_big.eval()
    with torch.no_grad():
        feats_tr = torch.cat([base_big.forward_features(x_tr[s : s + 512]) for s in range(0, x_tr.shape[0], 512)], dim=0)

    heldout_big_pairs = [(0, 3), (3, 0), (1, 4), (4, 1)]  # airplane<->cat, automobile<->deer
    heldout_unordered = {(0, 3), (1, 4)}
    train_pairs: list[tuple[int, int]] = []
    for c_a in range(6):
        for c_b in range(6):
            if c_a != c_b and (min(c_a, c_b), max(c_a, c_b)) not in heldout_unordered:
                train_pairs.append((c_a, c_b))

    penc = PromptEncoder(device=str(device))
    z_list: list[torch.Tensor] = []
    p_list: list[str] = []
    lbl_list: list[list[str]] = []
    prep_ref = None

    for c_a, c_b in train_pairs:
        spec_m = ScalableConvNeXtLN(width=256, depth=6, mlp_mult=2, num_outputs=2).to(device)
        # Copy pretrained body
        sd_copy = {k: v.clone() for k, v in base_big.state_dict().items() if not k.startswith("classifier.")}
        spec_m.load_state_dict(sd_copy, strict=False)
        # Fast exact head fit + mild last-block adaptation so both body & head vary across tasks!
        for p in spec_m.parameters():
            p.requires_grad_(False)
        for p in spec_m.blocks[-1].parameters():
            p.requires_grad_(True)
        for p in spec_m.classifier.parameters():
            p.requires_grad_(True)

        mask_ab = (y_tr == c_a) | (y_tr == c_b)
        x_ab = x_tr[mask_ab][:1200]
        y_ab = (y_tr[mask_ab][:1200] == c_b).long()
        opt_s = torch.optim.AdamW([p for p in spec_m.parameters() if p.requires_grad], lr=2.5e-3, weight_decay=1e-2)
        spec_m.train()
        for _ in range(18):
            perm = torch.randperm(x_ab.shape[0], device=device)
            for s in range(0, min(x_ab.shape[0], 768), 256):
                idx = perm[s : s + 256]
                opt_s.zero_grad(set_to_none=True)
                with torch.autocast("cuda", enabled=(device.type == "cuda"), dtype=torch.bfloat16):
                    loss = F.cross_entropy(spec_m(x_ab[idx]), y_ab[idx])
                loss.backward()
                opt_s.step()
        spec_m.eval()
        z_m, prep_m = bridge.encode_single_window(spec_m, pad_to_window=False, window_size=8192)
        if prep_ref is None:
            prep_ref = prep_m
        z_list.append(z_m[: prep_m.n_valid_tokens].float())
        la, lb = c10_names[c_a], c10_names[c_b]
        p_list.append(f"Binary 1.6M ConvNeXt vision classifier: distinguish {la} from {lb}")
        lbl_list.append([la, lb])

    assert prep_ref is not None
    # Build prior_bank + SVD eigen-subspace for 7,988-token blueprint!
    z_stack = torch.stack(z_list, dim=0)  # [N, 7985, 128]
    body_mask, head_mask = split_body_and_head_masks(prep_ref.pos, prep_ref.reference_state_dict)
    bodies = z_stack[:, body_mask].reshape(len(z_list), -1)
    mean_body_flat = bodies.mean(dim=0)
    centered = bodies - mean_body_flat.unsqueeze(0)
    u, s_vals, vh = torch.linalg.svd(centered, full_matrices=False)
    r_eff = min(16, vh.shape[0])
    scales = (s_vals[:r_eff] / math.sqrt(max(len(z_list) - 1, 1))).clamp(min=1e-3)
    mode_w = (scales / scales.sum()).float()

    g_mean = z_stack.mean(dim=(0, 1))
    g_std = z_stack.std(dim=(0, 1)).clamp(min=0.2)
    f_keys = [k for k, v in prep_ref.reference_state_dict.items() if v.is_floating_point()]
    layers_prior: dict[str, Any] = {}
    for lid, kname in enumerate(f_keys):
        lmask = prep_ref.pos[:, 0] == lid
        lz = z_stack[:, lmask]
        if kname == "classifier.weight":
            layers_prior[kname] = {
                "mean": lz.mean(dim=(0, 1), keepdim=False).unsqueeze(0),
                "std": g_std.unsqueeze(0),
                "per_row_tiled": True,
            }
        else:
            layers_prior[kname] = {
                "mean": lz.mean(dim=0),
                "std": g_std.unsqueeze(0).expand(lz.shape[1], -1),
                "per_row_tiled": False,
            }

    cfg_big = FlowGeneratorConfig(d_model=256, num_layers=4, num_heads=4, subspace_rank=16, subspace_layers=3)
    gen_big = LapeFlowTransformer(cfg_big).to(device)
    gen_big.set_latent_stats(g_mean, g_std)
    gen_big.prior_bank = {
        "convnext_1p6m_8k": {
            "global_mean": g_mean.cpu(),
            "global_std": g_std.cpu(),
            "layers": {k: {kk: (vv.cpu() if torch.is_tensor(vv) else vv) for kk, vv in v.items()} for k, v in layers_prior.items()},
            "subspace": {
                "bp_id": 0,
                "r_eff": r_eff,
                "mean_body": mean_body_flat.reshape(-1, 128).cpu(),
                "basis_vh": vh[:r_eff].to(torch.bfloat16).cpu(),
                "scales": scales.cpu(),
                "mode_weights": mode_w.cpu(),
            },
        }
    }

    # Precompute conditioning & train Dual-Manifold Flow for 500 fast steps (~12 seconds!)
    p_conds = penc.encode_with_tokens(p_list, max_tokens=cfg_big.max_prompt_tokens)
    c_targets = torch.zeros((len(z_list), cfg_big.subspace_rank), dtype=torch.float32)
    c_targets[:, :r_eff] = (centered @ vh[:r_eff].T) / scales.unsqueeze(0)
    mode_mask_all = torch.zeros((len(z_list), cfg_big.subspace_rank), dtype=torch.bool)
    mode_mask_all[:, :r_eff] = True
    mode_w_all = torch.zeros((len(z_list), cfg_big.subspace_rank), dtype=torch.float32)
    mode_w_all[:, :r_eff] = mode_w.unsqueeze(0)

    tok_mean_ref, tok_std_ref = resolve_blueprint_token_prior(
        gen_big.prior_bank, "convnext_1p6m_8k", prep_ref.pos, prep_ref.reference_state_dict, g_mean.cpu(), g_std.cpu()
    )
    tsem_list = []
    for i, lbls in enumerate(lbl_list):
        lvecs = penc.encode([f"vision class: {l}" for l in lbls])
        tsem_list.append(build_token_semantic_conditioning(prep_ref.pos, prep_ref.reference_state_dict, p_conds.pooled[i], lvecs))
    tsem_stack = torch.stack(tsem_list, dim=0)

    zh_all = z_stack[:, head_mask].to(device)
    posh = prep_ref.pos[head_mask].unsqueeze(0).expand(len(z_list), -1, -1).to(device)
    lapeh = prep_ref.signals["lape"][head_mask].float().unsqueeze(0).expand(len(z_list), -1, -1).to(device)
    tmh = tok_mean_ref[head_mask].unsqueeze(0).expand(len(z_list), -1, -1).to(device)
    tsh = tok_std_ref[head_mask].unsqueeze(0).expand(len(z_list), -1, -1).to(device)
    tsemh = tsem_stack[:, head_mask].to(device)
    vmh = torch.ones((len(z_list), int(head_mask.sum().item())), dtype=torch.bool, device=device)

    c_gpu = c_targets.to(device)
    mm_gpu = mode_mask_all.to(device)
    mw_gpu = mode_w_all.to(device)
    bp_gpu = torch.zeros(len(z_list), dtype=torch.long, device=device)
    pp_gpu, pt_gpu, pm_gpu = p_conds.pooled.to(device), p_conds.tokens.to(device), p_conds.mask.to(device)

    opt_f = torch.optim.AdamW(gen_big.parameters(), lr=8e-4, weight_decay=1e-2)
    gen_big.train()
    t_f0 = time.time()
    for _ in range(550):
        idx = torch.randint(0, len(z_list), (16,), device=device)
        opt_f.zero_grad(set_to_none=True)
        l_sub = gen_big.compute_subspace_flow_loss(
            c_gpu[idx],
            bp_gpu[idx],
            mm_gpu[idx],
            pp_gpu[idx],
            prompt_tokens=pt_gpu[idx],
            prompt_mask=pm_gpu[idx],
            mode_weights=mw_gpu[idx],
        )
        l_hd = gen_big.compute_flow_loss(
            zh_all[idx], posh[idx], lapeh[idx], pp_gpu[idx], vmh[idx],
            prompt_tokens=pt_gpu[idx], prompt_mask=pm_gpu[idx], token_sem=tsemh[idx],
            tok_mean=tmh[idx], tok_std=tsh[idx],
        )
        (l_sub + l_hd).backward()
        opt_f.step()
    gen_big.eval()
    flow_sec = round(time.time() - t_f0, 2)

    heldout_results: list[dict[str, Any]] = []
    for c_a, c_b in heldout_big_pairs:
        la, lb = c10_names[c_a], c10_names[c_b]
        hp = f"Binary 1.6M ConvNeXt vision classifier: distinguish {la} from {lb}"
        hpc = penc.encode_with_tokens([hp], max_tokens=cfg_big.max_prompt_tokens)
        hlv = penc.encode([f"vision class: {la}", f"vision class: {lb}"])
        htsem = build_token_semantic_conditioning(prep_ref.pos, prep_ref.reference_state_dict, hpc.pooled[0], hlv)
        z_syn = gen_big.sample(
            pos=prep_ref.pos,
            lape=prep_ref.signals["lape"].float(),
            prompt_emb=hpc.pooled[0],
            prompt_tokens=hpc.tokens[0],
            prompt_mask=hpc.mask[0],
            token_sem=htsem,
            tok_mean=tok_mean_ref,
            tok_std=tok_std_ref,
            steps=32,
            cfg_scale=2.0,
            seed=42,
            blueprint_name="convnext_1p6m_8k",
            reference_state_dict=prep_ref.reference_state_dict,
        )
        sd_syn = bridge.decode_single_window(z_syn, prep_ref)
        # Re-encode round-trip check in stretched 8192 window!
        z_re, _ = bridge.encode_single_window(sd_syn, pad_to_window=False, window_size=8192)
        sd_rt = bridge.decode_single_window(z_re, prep_ref)
        rt_r2 = compute_r2(
            torch.cat([v.flatten().float() for v in sd_syn.values()]),
            torch.cat([v.flatten().float() for v in sd_rt.values()]),
        )

        m_syn = ScalableConvNeXtLN(width=256, depth=6, mlp_mult=2, num_outputs=2).to(device).eval()
        m_syn.load_state_dict(sd_syn)
        m_te = (y_te == c_a) | (y_te == c_b)
        x_h, y_h = x_te[m_te], (y_te[m_te] == c_b).long()
        with torch.no_grad():
            acc_syn = float((m_syn(x_h).argmax(-1) == y_h).float().mean().item() * 100.0)
        heldout_results.append(
            {
                "pair": f"{la} vs {lb}",
                "n_params": int(prep_ref.n_total_params),
                "n_theta_tokens": int(prep_ref.n_valid_tokens),
                "zero_shot_acc": round(acc_syn, 2),
                "stretched_8k_roundtrip_r2": round(rt_r2, 4),
            }
        )
        print(
            f"  Synthesized 1.61M-param ({prep_ref.n_valid_tokens:,} tok) [{la} vs {lb}]: "
            f"zero-shot acc={acc_syn:.2f}% | stretched-8K R2={rt_r2:.4f}"
        )

    report = {
        "part1_theta_context_scaling": scaling_rows,
        "part2_multimodal_fusion_cartridge": fusion_summary,
        "part3_1p6m_stretched_8k_synthesis": {
            "flow_train_seconds": flow_sec,
            "n_train_specialists": len(z_list),
            "heldout_tasks": heldout_results,
            "mean_zero_shot_acc": round(sum(r["zero_shot_acc"] for r in heldout_results) / len(heldout_results), 2),
        },
    }
    report_path = out_dir / "report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved full scaling report to {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
