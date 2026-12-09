#!/usr/bin/env python3
"""Milestone 0: Single-window Theta-3B zero-shot round-trip bakeoff & verifier calibration.

Tests:
1. Vision architecture bakeoff on real CIFAR-10 (vision_cnn_ln vs vision_convnext_pico vs vision_mini_vit):
   - Unpadded single-window vs 2048-padded Theta-3B zero-shot reconstruction accuracy
   - Prior-shell Gaussian noise decoding baseline (Baseline 0)
   - ThetaVerifier calibration: trained weights vs Kaiming random init vs Gaussian noise
2. Multi-modality single-window round-trip audit across Audio, Tabular, and closed-loop RL control.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

from mvm.blueprints import build_blueprint_model
from mvm.theta_bridge import get_theta_bridge
from mvm.verifier import ThetaVerifier

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "runs" / "milestone0"


def load_cifar10_gpu(device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    fast_path = ROOT / "data" / "cifar10_fast.pt"
    blob = torch.load(fast_path, map_location="cpu", weights_only=True)

    mean = torch.tensor((0.4914, 0.4822, 0.4465), device=device).view(1, 3, 1, 1)
    std = torch.tensor((0.2470, 0.2435, 0.2616), device=device).view(1, 3, 1, 1)

    x_tr = blob["x_train"].to(device=device, dtype=torch.float32).div_(255.0).permute(0, 3, 1, 2)
    x_tr = (x_tr - mean) / std
    y_tr = blob["y_train"].to(device=device, dtype=torch.long)

    x_te = blob["x_test"].to(device=device, dtype=torch.float32).div_(255.0).permute(0, 3, 1, 2)
    x_te = (x_te - mean) / std
    y_te = blob["y_test"].to(device=device, dtype=torch.long)
    return x_tr, y_tr, x_te, y_te


def augment_cifar_batch(x: torch.Tensor) -> torch.Tensor:
    b, c, h, w = x.shape
    flip = torch.rand((b, 1, 1, 1), device=x.device) < 0.5
    x = torch.where(flip, x.flip(-1), x)
    padded = F.pad(x, (4, 4, 4, 4), mode="reflect")
    dy = torch.randint(0, 9, (1,), device=x.device).item()
    dx = torch.randint(0, 9, (1,), device=x.device).item()
    return padded[:, :, dy : dy + h, dx : dx + w]


@torch.no_grad()
def eval_classifier(model: nn.Module, x: torch.Tensor, y: torch.Tensor, batch_size: int = 1000) -> float:
    model.eval()
    correct = 0
    for i in range(0, x.shape[0], batch_size):
        logits = model(x[i : i + batch_size])
        correct += int((logits.argmax(dim=-1) == y[i : i + batch_size]).sum().item())
    return 100.0 * correct / x.shape[0]


def train_vision_model(
    blueprint_name: str,
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    epochs: int = 25,
    batch_size: int = 256,
    lr: float = 3e-3,
    seed: int = 42,
) -> tuple[nn.Module, float]:
    torch.manual_seed(seed)
    device = x_tr.device
    model = build_blueprint_model(blueprint_name, num_outputs=10).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    steps_per_epoch = math.ceil(x_tr.shape[0] / batch_size)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * steps_per_epoch)

    t0 = time.time()
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(x_tr.shape[0], device=device)
        for start in range(0, x_tr.shape[0], batch_size):
            idx = perm[start : start + batch_size]
            xb = augment_cifar_batch(x_tr[idx])
            yb = y_tr[idx]
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(xb), yb)
            loss.backward()
            opt.step()
            sched.step()
    torch.cuda.synchronize() if device.type == "cuda" else None
    return model.eval(), time.time() - t0


def make_audio_benchmark(device: torch.device, seed: int = 101) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """6-class synthetic acoustic spectrogram dataset [N, 32, 64] with formants, chirps, and cadence."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    n_total = 3600
    n_mels, n_frames = 32, 64
    f_grid = torch.linspace(0.0, 1.0, n_mels).view(1, n_mels, 1)
    t_grid = torch.linspace(0.0, 1.0, n_frames).view(1, 1, n_frames)

    xs, ys = [], []
    per_cls = n_total // 6
    for cls_id in range(6):
        f0 = 0.15 + 0.12 * cls_id + 0.04 * torch.randn((per_cls, 1, 1), generator=g)
        slope = (-0.25 + 0.10 * (cls_id % 5)) + 0.03 * torch.randn((per_cls, 1, 1), generator=g)
        mod_rate = (2.0 + 1.5 * (cls_id % 4))
        phase = 6.28 * torch.rand((per_cls, 1, 1), generator=g)

        center_f = (f0 + slope * (t_grid - 0.5)).clamp(0.05, 0.95)
        harmonic1 = torch.exp(-((f_grid - center_f) ** 2) / (2 * 0.045**2))
        harmonic2 = 0.6 * torch.exp(-((f_grid - (center_f * 1.6).clamp(max=0.98)) ** 2) / (2 * 0.05**2))
        envelope = 0.55 + 0.45 * torch.sin(2 * math.pi * mod_rate * t_grid + phase)
        burst_mask = (t_grid > (0.15 * (cls_id % 3))).float()
        noise = 0.30 * torch.randn((per_cls, n_mels, n_frames), generator=g)
        spec = (harmonic1 + harmonic2) * envelope * burst_mask + noise
        spec = (spec - spec.mean(dim=(-2, -1), keepdim=True)) / (spec.std(dim=(-2, -1), keepdim=True) + 1e-5)
        xs.append(spec)
        ys.append(torch.full((per_cls,), cls_id, dtype=torch.long))

    x_all = torch.cat(xs, dim=0)
    y_all = torch.cat(ys, dim=0)
    perm = torch.randperm(x_all.shape[0], generator=g)
    x_all, y_all = x_all[perm].to(device), y_all[perm].to(device)
    split = 2800
    return x_all[:split], y_all[:split], x_all[split:], y_all[split:]


def make_tabular_benchmark(device: torch.device, seed: int = 202) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """4-class nonlinear 24-feature structured tabular benchmark."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    n_total = 4000
    x = torch.randn((n_total, 24), generator=g)
    s1 = (x[:, 0] * x[:, 1] + 0.8 * torch.sin(1.5 * x[:, 2]) - 0.6 * x[:, 3] ** 2)
    s2 = (0.9 * x[:, 4] - 0.7 * x[:, 5] * x[:, 6] + 0.5 * torch.cos(x[:, 7]))
    y = ((s1 > 0).long() * 2 + (s2 > 0).long())
    x = x + 0.15 * torch.randn(x.shape, generator=g)
    return x[:3000].to(device), y[:3000].to(device), x[3000:].to(device), y[3000:].to(device)


def lander_expert_action(state: torch.Tensor) -> torch.Tensor:
    """Analytic PD lander controller over 8-d state [x, y, vx, vy, angle, ang_vel, c_l, c_r]."""
    x, y, vx, vy, angle, ang_vel = (
        state[:, 0],
        state[:, 1],
        state[:, 2],
        state[:, 3],
        state[:, 4],
        state[:, 5],
    )
    angle_targ = (0.5 * x + 1.0 * vx).clamp(-0.4, 0.4)
    hover_targ = 0.55 * torch.abs(x)
    angle_todo = (angle_targ - angle) * 0.5 - ang_vel * 1.0
    hover_todo = (hover_targ - y) * 0.5 - vy * 0.5

    act = torch.zeros(state.shape[0], dtype=torch.long, device=state.device)
    need_main = (hover_todo > torch.abs(angle_todo)) & (hover_todo > 0.05)
    need_left = (~need_main) & (angle_todo < -0.05)
    need_right = (~need_main) & (angle_todo > 0.05)
    act = torch.where(need_left, torch.full_like(act, 1), act)
    act = torch.where(need_main, torch.full_like(act, 2), act)
    act = torch.where(need_right, torch.full_like(act, 3), act)
    return act


@torch.no_grad()
def evaluate_lander_policy(policy: nn.Module | None, device: torch.device, n_episodes: int = 256, seed: int = 777) -> dict[str, float]:
    """Closed-loop 2D thruster lander physics evaluation (batched across episodes)."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    x = (torch.rand(n_episodes, generator=g) - 0.5) * 1.2
    y = 1.2 + 0.3 * torch.rand(n_episodes, generator=g)
    vx = (torch.rand(n_episodes, generator=g) - 0.5) * 0.6
    vy = -0.2 - 0.3 * torch.rand(n_episodes, generator=g)
    angle = (torch.rand(n_episodes, generator=g) - 0.5) * 0.5
    ang_vel = (torch.rand(n_episodes, generator=g) - 0.5) * 0.4

    state = torch.stack(
        [x, y, vx, vy, angle, ang_vel, torch.zeros_like(x), torch.zeros_like(x)], dim=1
    ).to(device)
    active = torch.ones(n_episodes, dtype=torch.bool, device=device)
    total_reward = torch.zeros(n_episodes, device=device)
    dt = 0.05
    gravity = -1.6

    if policy is not None:
        policy.eval()

    for _ in range(160):
        if not bool(active.any()):
            break
        if policy is None:
            # Random policy baseline
            act = torch.randint(0, 4, (n_episodes,), device=device)
        else:
            act = policy(state).argmax(dim=-1)

        ax = torch.zeros(n_episodes, device=device)
        ay = torch.full((n_episodes,), gravity, device=device)
        alpha = torch.zeros(n_episodes, device=device)

        # Action 1: fire left thruster (pushes right, tilts negative)
        left = act == 1
        ax = torch.where(left, ax + 0.9, ax)
        alpha = torch.where(left, alpha - 1.8, alpha)

        # Action 2: main engine (thrust alonglander axis)
        main = act == 2
        ax = torch.where(main, ax - torch.sin(state[:, 4]) * 3.2, ax)
        ay = torch.where(main, ay + torch.cos(state[:, 4]) * 3.2, ay)

        # Action 3: fire right thruster (pushes left, tilts positive)
        right = act == 3
        ax = torch.where(right, ax - 0.9, ax)
        alpha = torch.where(right, alpha + 1.8, alpha)

        nx = state[:, 0] + state[:, 2] * dt
        ny = (state[:, 1] + state[:, 3] * dt).clamp(min=0.0)
        nvx = state[:, 2] + ax * dt
        nvy = state[:, 3] + ay * dt
        nang = state[:, 4] + state[:, 5] * dt
        nang_v = (state[:, 5] + alpha * dt) * 0.98

        shaping = -0.15 * (nx.abs() + ny + nvx.abs() + nvy.abs() + nang.abs()) - 0.03 * (main.float())
        total_reward = torch.where(active, total_reward + shaping, total_reward)

        touched = active & (ny <= 0.001)
        safe = touched & (nx.abs() < 0.25) & (nvx.abs() < 0.35) & (nvy.abs() < 0.45) & (nang.abs() < 0.25)
        crashed = touched & (~safe)
        total_reward = torch.where(safe, total_reward + 100.0, total_reward)
        total_reward = torch.where(crashed, total_reward - 100.0, total_reward)

        contact = (ny <= 0.001).float()
        state = torch.stack([nx, ny, nvx, nvy, nang, nang_v, contact, contact], dim=1)
        active = active & (~touched)

    landed = (state[:, 1] <= 0.001) & (state[:, 0].abs() < 0.25) & (state[:, 3].abs() < 0.45) & (state[:, 4].abs() < 0.25)
    return {
        "mean_return": round(float(total_reward.mean().item()), 3),
        "safe_landing_pct": round(100.0 * float(landed.float().mean().item()), 2),
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Milestone 0] Running on device={device}")

    bridge = get_theta_bridge(device=str(device))
    verifier = ThetaVerifier(bridge)

    report: dict[str, Any] = {
        "device": str(device),
        "theta_model": bridge.model_id,
        "vision_bakeoff_cifar10": {},
        "verifier_calibration": {},
        "multimodal_roundtrip": {},
    }

    print("[Milestone 0] Loading CIFAR-10 onto GPU...")
    x_tr, y_tr, x_te, y_te = load_cifar10_gpu(device)

    for bp_name in ("vision_cnn_ln", "vision_convnext_pico", "vision_mini_vit"):
        print(f"\n--- Vision Bakeoff: {bp_name} ---")
        trained_model, train_sec = train_vision_model(bp_name, x_tr, y_tr, epochs=25)
        orig_acc = eval_classifier(trained_model, x_te, y_te)

        # Unpadded round-trip
        t_rt0 = time.time()
        z_unpad, prep_unpad = bridge.encode_single_window(trained_model, pad_to_window=False)
        sd_unpad = bridge.decode_single_window(z_unpad, prep_unpad)
        rt_unpad_sec = time.time() - t_rt0
        m_unpad = build_blueprint_model(bp_name, num_outputs=10).to(device).eval()
        m_unpad.load_state_dict(sd_unpad, strict=True)
        unpad_acc = eval_classifier(m_unpad, x_te, y_te)

        # Padded-2048 round-trip
        t_rt1 = time.time()
        z_pad, prep_pad = bridge.encode_single_window(trained_model, pad_to_window=True)
        sd_pad = bridge.decode_single_window(z_pad, prep_pad)
        rt_pad_sec = time.time() - t_rt1
        m_pad = build_blueprint_model(bp_name, num_outputs=10).to(device).eval()
        m_pad.load_state_dict(sd_pad, strict=True)
        pad_acc = eval_classifier(m_pad, x_te, y_te)

        # Baseline 0: Theta prior-shell Gaussian noise decode
        rng = torch.Generator(device="cpu").manual_seed(42)
        z_prior = (128**0.5) * F.normalize(
            torch.randn((prep_unpad.n_valid_tokens, 128), generator=rng), dim=-1
        )
        sd_prior = bridge.decode_single_window(z_prior, prep_unpad)
        m_prior = build_blueprint_model(bp_name, num_outputs=10).to(device).eval()
        m_prior.load_state_dict(sd_prior, strict=True)
        prior_acc = eval_classifier(m_prior, x_te, y_te)

        v_trained = verifier.verify(trained_model, pad_to_window=False)

        entry = {
            "n_params": prep_unpad.n_total_params,
            "n_theta_tokens": prep_unpad.n_valid_tokens,
            "train_seconds": round(train_sec, 2),
            "original_test_acc": round(orig_acc, 2),
            "theta_unpadded_acc": round(unpad_acc, 2),
            "theta_unpadded_retention_pct": round(100.0 * unpad_acc / max(orig_acc, 1e-6), 2),
            "theta_unpadded_roundtrip_sec": round(rt_unpad_sec, 3),
            "theta_padded2048_acc": round(pad_acc, 2),
            "theta_padded2048_retention_pct": round(100.0 * pad_acc / max(orig_acc, 1e-6), 2),
            "theta_padded2048_roundtrip_sec": round(rt_pad_sec, 3),
            "prior_shell_noise_acc": round(prior_acc, 2),
            "roundtrip_global_r2": v_trained["roundtrip_global_r2"],
            "roundtrip_mean_layer_r2": v_trained["roundtrip_mean_layer_r2"],
            "atlas_top1_domain": (v_trained["theta_50k_atlas"] or {}).get("top1_domain"),
            "atlas_domain_votes": (v_trained["theta_50k_atlas"] or {}).get("domain_votes"),
        }
        report["vision_bakeoff_cifar10"][bp_name] = entry
        print(json.dumps(entry, indent=2))

        # Calibrate verifier on trained vs random_init vs matched_gaussian_noise for first vision model
        if bp_name == "vision_cnn_ln":
            torch.manual_seed(999)
            rand_init = build_blueprint_model(bp_name, num_outputs=10).eval()
            v_rand = verifier.verify(rand_init, pad_to_window=False)

            noisy_sd = {
                k: torch.randn_like(v) * v.float().pow(2).mean().sqrt().clamp(min=1e-3)
                for k, v in trained_model.cpu().state_dict().items()
            }
            v_noise = verifier.verify(noisy_sd, pad_to_window=False)
            v_prior_decoded = verifier.verify(sd_prior, pad_to_window=False)

            report["verifier_calibration"][bp_name] = {
                "trained": {
                    "global_r2": v_trained["roundtrip_global_r2"],
                    "mean_layer_r2": v_trained["roundtrip_mean_layer_r2"],
                    "weight_cosine": v_trained["roundtrip_weight_cosine"],
                    "latent_token_norm": v_trained["latent_token_norm_mean"],
                    "atlas_domain_votes": (v_trained["theta_50k_atlas"] or {}).get("domain_votes"),
                },
                "kaiming_random_init": {
                    "global_r2": v_rand["roundtrip_global_r2"],
                    "mean_layer_r2": v_rand["roundtrip_mean_layer_r2"],
                    "weight_cosine": v_rand["roundtrip_weight_cosine"],
                    "latent_token_norm": v_rand["latent_token_norm_mean"],
                    "atlas_domain_votes": (v_rand["theta_50k_atlas"] or {}).get("domain_votes"),
                },
                "matched_rms_gaussian_noise": {
                    "global_r2": v_noise["roundtrip_global_r2"],
                    "mean_layer_r2": v_noise["roundtrip_mean_layer_r2"],
                    "weight_cosine": v_noise["roundtrip_weight_cosine"],
                    "latent_token_norm": v_noise["latent_token_norm_mean"],
                    "atlas_domain_votes": (v_noise["theta_50k_atlas"] or {}).get("domain_votes"),
                },
                "decoded_from_prior_shell": {
                    "global_r2": v_prior_decoded["roundtrip_global_r2"],
                    "mean_layer_r2": v_prior_decoded["roundtrip_mean_layer_r2"],
                    "weight_cosine": v_prior_decoded["roundtrip_weight_cosine"],
                    "latent_token_norm": v_prior_decoded["latent_token_norm_mean"],
                    "atlas_domain_votes": (v_prior_decoded["theta_50k_atlas"] or {}).get("domain_votes"),
                },
            }

    # --- Audio slot check ---
    print("\n--- Audio Round-Trip Check: audio_conv1d_ln ---")
    ax_tr, ay_tr, ax_te, ay_te = make_audio_benchmark(device)
    torch.manual_seed(42)
    audio_m = build_blueprint_model("audio_conv1d_ln", num_outputs=6).to(device)
    a_opt = torch.optim.AdamW(audio_m.parameters(), lr=3e-3, weight_decay=1e-2)
    audio_m.train()
    for _ in range(30):
        perm = torch.randperm(ax_tr.shape[0], device=device)
        for s in range(0, ax_tr.shape[0], 128):
            idx = perm[s : s + 128]
            a_opt.zero_grad(set_to_none=True)
            F.cross_entropy(audio_m(ax_tr[idx]), ay_tr[idx]).backward()
            a_opt.step()
    a_orig_acc = eval_classifier(audio_m, ax_te, ay_te)
    z_a, prep_a = bridge.encode_single_window(audio_m, pad_to_window=False)
    sd_a = bridge.decode_single_window(z_a, prep_a)
    audio_rt = build_blueprint_model("audio_conv1d_ln", num_outputs=6).to(device).eval()
    audio_rt.load_state_dict(sd_a, strict=True)
    a_rt_acc = eval_classifier(audio_rt, ax_te, ay_te)
    v_audio = verifier.verify(audio_m, pad_to_window=False)
    report["multimodal_roundtrip"]["audio_conv1d_ln"] = {
        "n_params": prep_a.n_total_params,
        "n_theta_tokens": prep_a.n_valid_tokens,
        "original_test_acc": round(a_orig_acc, 2),
        "theta_decoded_acc": round(a_rt_acc, 2),
        "retention_pct": round(100.0 * a_rt_acc / max(a_orig_acc, 1e-6), 2),
        "roundtrip_global_r2": v_audio["roundtrip_global_r2"],
        "atlas_domain_votes": (v_audio["theta_50k_atlas"] or {}).get("domain_votes"),
    }
    print(json.dumps(report["multimodal_roundtrip"]["audio_conv1d_ln"], indent=2))

    # --- Tabular slot check ---
    print("\n--- Tabular Round-Trip Check: tabular_mlp_ln ---")
    tx_tr, ty_tr, tx_te, ty_te = make_tabular_benchmark(device)
    torch.manual_seed(42)
    tab_m = build_blueprint_model("tabular_mlp_ln", num_outputs=4).to(device)
    t_opt = torch.optim.AdamW(tab_m.parameters(), lr=3e-3, weight_decay=1e-2)
    tab_m.train()
    for _ in range(35):
        perm = torch.randperm(tx_tr.shape[0], device=device)
        for s in range(0, tx_tr.shape[0], 128):
            idx = perm[s : s + 128]
            t_opt.zero_grad(set_to_none=True)
            F.cross_entropy(tab_m(tx_tr[idx]), ty_tr[idx]).backward()
            t_opt.step()
    t_orig_acc = eval_classifier(tab_m, tx_te, ty_te)
    z_t, prep_t = bridge.encode_single_window(tab_m, pad_to_window=False)
    sd_t = bridge.decode_single_window(z_t, prep_t)
    tab_rt = build_blueprint_model("tabular_mlp_ln", num_outputs=4).to(device).eval()
    tab_rt.load_state_dict(sd_t, strict=True)
    t_rt_acc = eval_classifier(tab_rt, tx_te, ty_te)
    v_tab = verifier.verify(tab_m, pad_to_window=False)
    report["multimodal_roundtrip"]["tabular_mlp_ln"] = {
        "n_params": prep_t.n_total_params,
        "n_theta_tokens": prep_t.n_valid_tokens,
        "original_test_acc": round(t_orig_acc, 2),
        "theta_decoded_acc": round(t_rt_acc, 2),
        "retention_pct": round(100.0 * t_rt_acc / max(t_orig_acc, 1e-6), 2),
        "roundtrip_global_r2": v_tab["roundtrip_global_r2"],
        "atlas_domain_votes": (v_tab["theta_50k_atlas"] or {}).get("domain_votes"),
    }
    print(json.dumps(report["multimodal_roundtrip"]["tabular_mlp_ln"], indent=2))

    # --- RL policy slot check ---
    print("\n--- RL Policy Round-Trip Check: rl_policy_mlp ---")
    torch.manual_seed(42)
    states_bc = torch.randn((12000, 8), device=device) * torch.tensor(
        [0.8, 0.8, 0.7, 0.7, 0.5, 0.6, 0.5, 0.5], device=device
    )
    states_bc[:, 1] = states_bc[:, 1].abs()
    states_bc[:, 6:] = (states_bc[:, 1:2] < 0.05).float().expand(-1, 2)
    actions_bc = lander_expert_action(states_bc)

    rl_m = build_blueprint_model("rl_policy_mlp", num_outputs=4).to(device)
    r_opt = torch.optim.AdamW(rl_m.parameters(), lr=4e-3, weight_decay=1e-3)
    rl_m.train()
    for _ in range(40):
        perm = torch.randperm(states_bc.shape[0], device=device)
        for s in range(0, states_bc.shape[0], 256):
            idx = perm[s : s + 256]
            r_opt.zero_grad(set_to_none=True)
            F.cross_entropy(rl_m(states_bc[idx]), actions_bc[idx]).backward()
            r_opt.step()
    rl_orig_eval = evaluate_lander_policy(rl_m, device)
    rl_rand_eval = evaluate_lander_policy(None, device)
    z_r, prep_r = bridge.encode_single_window(rl_m, pad_to_window=False)
    sd_r = bridge.decode_single_window(z_r, prep_r)
    rl_rt = build_blueprint_model("rl_policy_mlp", num_outputs=4).to(device).eval()
    rl_rt.load_state_dict(sd_r, strict=True)
    rl_rt_eval = evaluate_lander_policy(rl_rt, device)
    v_rl = verifier.verify(rl_m, pad_to_window=False)
    report["multimodal_roundtrip"]["rl_policy_mlp"] = {
        "n_params": prep_r.n_total_params,
        "n_theta_tokens": prep_r.n_valid_tokens,
        "random_policy": rl_rand_eval,
        "original_policy": rl_orig_eval,
        "theta_decoded_policy": rl_rt_eval,
        "roundtrip_global_r2": v_rl["roundtrip_global_r2"],
        "atlas_domain_votes": (v_rl["theta_50k_atlas"] or {}).get("domain_votes"),
    }
    print(json.dumps(report["multimodal_roundtrip"]["rl_policy_mlp"], indent=2))

    report_path = OUT_DIR / "report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\n[Milestone 0] Saved full report to {report_path}")


if __name__ == "__main__":
    main()
