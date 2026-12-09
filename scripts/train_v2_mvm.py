#!/usr/bin/env python3
"""Train & evaluate mvm v0.2: 6 modalities, 7 blueprints, real datasets, arbitrary-K synthesis.

Modalities & Real Datasets stocked in ONE unified LapeFlowTransformer (runs/generator/best.pt):
  1. Vision (ConvNeXt-Pico AND Mini-ViT): Joint 120-concept backbone across CIFAR-100 + CIFAR-10 + Fashion-MNIST
  2. Audio (AudioSpectrogramNet): Real human Spoken Digits (0-9) + Real ESC-50 environmental audio
  3. Text / NLP (TextConvNetLN): Real AG News articles + Real human Emotion texts (raw-string inference)
  4. Time-Series (TimeSeriesConvNetLN): 4-channel sensor telemetry fault & regime classification
  5. Tabular (TabularMLP): Real UCI (Breast Cancer, Wine, Optical Digits-24) + 6-factor nonlinear regimes
  6. RL Control (PolicyMLP): DAgger closed-loop policies across LunarLander, 2D Drone Waypoint, and CartPole

Key v0.2 architectural upgrades tested:
  - Per-output-row semantic label embeddings (`classifier.weight` row r receives BGE(label_r))
  - Blueprint-role calibrated Gaussian priors enabling arbitrary num_outputs=K (including unseen K=5!)
  - Homogeneous-length FlashAttention mini-batch bucketing on ROCm gfx1151
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

os.environ.setdefault("MIOPEN_FIND_MODE", "FAST")
os.environ.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")

import torch
import torch.nn as nn
import torch.nn.functional as F

from mvm.blueprints import build_blueprint_model
from mvm.engine import load_vended_model, vend_model
from mvm.flow_generator import (
    FlowGeneratorConfig,
    LapeFlowTransformer,
    build_token_semantic_conditioning,
    compute_layer_balance_weights,
    resolve_blueprint_token_prior,
)
from mvm.prompt_encoder import PromptEncoder
from mvm.theta_bridge import ThetaBridge, get_theta_bridge

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"

CIFAR10_NAMES = [
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
]
CIFAR10_PLURALS = {
    "airplane": "airplanes",
    "automobile": "automobiles",
    "bird": "birds",
    "cat": "cats",
    "deer": "deer",
    "dog": "dogs",
    "frog": "frogs",
    "horse": "horses",
    "ship": "ships",
    "truck": "trucks",
}
TABULAR_6FACTORS = ["thermal", "vibration", "voltage", "pressure", "credit", "fraud"]
TIMESERIES_8REGIMES = [
    "normal harmonic",
    "high-frequency chatter",
    "thermal upward drift",
    "voltage sag drop",
    "impulse spike fault",
    "phase-locked oscillation",
    "damped ringdown",
    "chaotic flutter",
]


def log(msg: str) -> None:
    print(msg, flush=True)


# =============================================================================
# Data Loaders & Synthetic Physics / Telemetry Generators
# =============================================================================

def load_unified_vision_120(device: torch.device) -> dict[str, Any]:
    """Combine CIFAR-10 (0..9), CIFAR-100 (10..109), Fashion-MNIST (110..119) into a 120-class 32x32 RGB pool."""
    c10 = torch.load(DATA_DIR / "cifar10_fast.pt", map_location="cpu", weights_only=True)
    c100 = torch.load(DATA_DIR / "cifar100_fast.pt", map_location="cpu", weights_only=False)
    fmn = torch.load(DATA_DIR / "fashion_mnist_fast.pt", map_location="cpu", weights_only=False)

    x_tr_u8 = torch.cat([c10["x_train"], c100["x_train"], fmn["x_train"]], dim=0)
    y_tr = torch.cat(
        [
            c10["y_train"].long(),
            c100["y_fine_train"].long() + 10,
            fmn["y_train"].long() + 110,
        ],
        dim=0,
    ).to(device)

    x_te_u8 = torch.cat([c10["x_test"], c100["x_test"], fmn["x_test"]], dim=0)
    y_te = torch.cat(
        [
            c10["y_test"].long(),
            c100["y_fine_test"].long() + 10,
            fmn["y_test"].long() + 110,
        ],
        dim=0,
    ).to(device)

    mean = torch.tensor((0.4914, 0.4822, 0.4465), device=device).view(1, 3, 1, 1)
    std = torch.tensor((0.2470, 0.2435, 0.2616), device=device).view(1, 3, 1, 1)

    # Convert in chunks to avoid spike memory
    def norm_u8(u8: torch.Tensor) -> torch.Tensor:
        out = torch.empty((u8.shape[0], 3, 32, 32), dtype=torch.bfloat16, device=device)
        for s in range(0, u8.shape[0], 10000):
            ch = u8[s : s + 10000].to(device=device, dtype=torch.float32).div_(255.0).permute(0, 3, 1, 2)
            out[s : s + 10000] = ((ch - mean) / std).to(torch.bfloat16)
        return out

    names = list(CIFAR10_NAMES) + list(c100["fine_names"]) + list(fmn["class_names"])
    return {
        "x_tr": norm_u8(x_tr_u8),
        "y_tr": y_tr,
        "x_te": norm_u8(x_te_u8),
        "y_te": y_te,
        "names": names,
        "c100_fine_names": list(c100["fine_names"]),
        "fashion_names": list(fmn["class_names"]),
    }


def augment_rgb(x: torch.Tensor) -> torch.Tensor:
    b, _, h, w = x.shape
    flip = torch.rand((b, 1, 1, 1), device=x.device) < 0.5
    x = torch.where(flip, x.flip(-1), x)
    padded = F.pad(x, (4, 4, 4, 4), mode="reflect")
    dy = int(torch.randint(0, 9, (1,), device=x.device).item())
    dx = int(torch.randint(0, 9, (1,), device=x.device).item())
    return padded[:, :, dy : dy + h, dx : dx + w]


def make_timeseries_8regime(device: torch.device, seed: int = 303) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """4-channel [N, 4, 64] industrial telemetry dataset across 8 dynamical regimes."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    per_cls = 700
    t = torch.linspace(0.0, 1.0, 64).view(1, 1, 64)
    c_phase = torch.tensor([0.0, 0.7, 1.4, 2.1]).view(1, 4, 1)

    xs, ys = [], []
    for rid in range(8):
        amp = 0.8 + 0.25 * torch.randn((per_cls, 4, 1), generator=g)
        ph = 6.28 * torch.rand((per_cls, 4, 1), generator=g) + c_phase
        noise = 0.22 * torch.randn((per_cls, 4, 64), generator=g)
        if rid == 0:  # normal harmonic
            sig = amp * torch.sin(2 * math.pi * 3.0 * t + ph)
        elif rid == 1:  # high-frequency chatter
            sig = amp * torch.sin(2 * math.pi * 11.0 * t + ph) + 0.4 * torch.sin(2 * math.pi * 17.0 * t)
        elif rid == 2:  # thermal upward drift
            sig = 1.6 * (t - 0.5) + 0.4 * amp * torch.sin(2 * math.pi * 2.5 * t + ph)
        elif rid == 3:  # voltage sag drop
            sag = torch.where((t > 0.35) & (t < 0.75), torch.full_like(t, -1.4), torch.full_like(t, 0.4))
            sig = sag + 0.35 * amp * torch.sin(2 * math.pi * 4.0 * t + ph)
        elif rid == 4:  # impulse spike fault
            spike_pos = 0.2 + 0.6 * torch.rand((per_cls, 1, 1), generator=g)
            spike = 2.8 * torch.exp(-((t - spike_pos) ** 2) / (2 * 0.025**2))
            sig = 0.35 * torch.sin(2 * math.pi * 3.0 * t + ph) + spike
        elif rid == 5:  # phase-locked oscillation (coupled channels)
            base_osc = torch.sin(2 * math.pi * 5.0 * t + ph[:, :1, :])
            sig = amp * torch.cat([base_osc, base_osc, -base_osc, -base_osc], dim=1)
        elif rid == 6:  # damped ringdown
            sig = 1.8 * amp * torch.exp(-3.5 * t) * torch.sin(2 * math.pi * 6.5 * t + ph)
        else:  # chaotic flutter (FM + AM product)
            sig = amp * torch.sin(2 * math.pi * (4.0 * t + 1.8 * t**2) + ph) * torch.cos(2 * math.pi * 7.0 * t)

        x_c = sig + noise
        x_c = (x_c - x_c.mean(dim=-1, keepdim=True)) / (x_c.std(dim=-1, keepdim=True) + 1e-5)
        xs.append(x_c)
        ys.append(torch.full((per_cls,), rid, dtype=torch.long))

    x_all = torch.cat(xs, dim=0)
    y_all = torch.cat(ys, dim=0)
    perm = torch.randperm(x_all.shape[0], generator=g)
    x_all, y_all = x_all[perm].to(device), y_all[perm].to(device)
    return x_all[:4400], y_all[:4400], x_all[4400:], y_all[4400:]


def make_tabular_6factor(device: torch.device, seed: int = 202) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    g = torch.Generator(device="cpu").manual_seed(seed)
    n_total = 6000
    x = torch.randn((n_total, 24), generator=g)
    scores = torch.stack(
        [
            1.3 * x[:, 0] * x[:, 1] + 0.9 * torch.sin(1.4 * x[:, 2]) - 0.5 * x[:, 3] ** 2,
            1.2 * x[:, 4] - 1.1 * x[:, 5] * x[:, 6] + 0.8 * torch.cos(1.3 * x[:, 7]),
            1.1 * (x[:, 8] ** 2 - x[:, 9] ** 2) + 0.9 * x[:, 10],
            -1.2 * x[:, 11] + 1.3 * torch.tanh(1.5 * x[:, 12] * x[:, 13]) + 0.7 * x[:, 14],
            1.25 * torch.sin(x[:, 15] + x[:, 16]) + 1.0 * x[:, 17] - 0.7 * x[:, 18],
            1.15 * x[:, 19] * x[:, 20] - 0.95 * x[:, 21] + 0.85 * (x[:, 22] > 0).float(),
        ],
        dim=1,
    )
    y = scores.argmax(dim=1)
    x = x + 0.12 * torch.randn(x.shape, generator=g)
    return x[:4500].to(device), y[:4500].to(device), x[4500:].to(device), y[4500:].to(device)


# =============================================================================
# 3 Closed-Loop RL Physics Environments with On-Trajectory DAgger Experts
# =============================================================================

def lander_expert(state: torch.Tensor, target_x: float = 0.0, gravity: float = -1.6, wind: float = 0.0) -> torch.Tensor:
    g_scale = abs(gravity) / 1.6
    x = state[:, 0] - target_x
    y, vx, vy, angle, ang_vel = state[:, 1], state[:, 2], state[:, 3], state[:, 4], state[:, 5]
    angle_targ = (0.58 * x + 1.10 * (vx + 0.22 * wind)).clamp(-0.38, 0.38)
    target_vy = -0.08 - 0.22 * y.clamp(0.0, 1.3)
    angle_todo = (angle_targ - angle) * 0.65 - ang_vel * 1.05
    hover_todo = (target_vy - vy) * (0.75 * g_scale)

    act = torch.zeros(state.shape[0], dtype=torch.long, device=state.device)
    need_main = hover_todo > 0.025
    need_left = (~need_main) & (angle_todo < -0.035)
    need_right = (~need_main) & (angle_todo > 0.035)
    act = torch.where(need_left, torch.full_like(act, 1), act)
    act = torch.where(need_main, torch.full_like(act, 2), act)
    act = torch.where(need_right, torch.full_like(act, 3), act)
    return act


def step_lander_physics(state: torch.Tensor, act: torch.Tensor, gravity: float = -1.6, wind: float = 0.0) -> torch.Tensor:
    dt = 0.05
    n = state.shape[0]
    ax = torch.full((n,), wind, device=state.device)
    ay = torch.full((n,), gravity, device=state.device)
    alpha = torch.zeros(n, device=state.device)

    left = act == 1
    ax = torch.where(left, ax + 0.9, ax)
    alpha = torch.where(left, alpha - 1.8, alpha)

    main = act == 2
    thrust = 3.4 if gravity >= -1.85 else 4.3
    ax = torch.where(main, ax - torch.sin(state[:, 4]) * thrust, ax)
    ay = torch.where(main, ay + torch.cos(state[:, 4]) * thrust, ay)

    right = act == 3
    ax = torch.where(right, ax - 0.9, ax)
    alpha = torch.where(right, alpha + 1.8, alpha)

    nx = state[:, 0] + state[:, 2] * dt
    ny = (state[:, 1] + state[:, 3] * dt).clamp(min=0.0)
    nvx = state[:, 2] + ax * dt
    nvy = state[:, 3] + ay * dt
    nang = state[:, 4] + state[:, 5] * dt
    nang_v = (state[:, 5] + alpha * dt) * 0.97
    contact = (ny <= 0.001).float()
    return torch.stack([nx, ny, nvx, nvy, nang, nang_v, contact, contact], dim=1)


@torch.no_grad()
def eval_lander(policy: nn.Module | None, device: torch.device, target_x: float = 0.0, gravity: float = -1.6, wind: float = 0.0, n_ep: int = 256) -> dict[str, float]:
    g = torch.Generator(device="cpu").manual_seed(777)
    x = target_x + (torch.rand(n_ep, generator=g) - 0.5) * 0.8
    y = 1.0 + 0.25 * torch.rand(n_ep, generator=g)
    vx = (torch.rand(n_ep, generator=g) - 0.5) * 0.4
    vy = -0.12 - 0.18 * torch.rand(n_ep, generator=g)
    ang = (torch.rand(n_ep, generator=g) - 0.5) * 0.3
    ang_v = (torch.rand(n_ep, generator=g) - 0.5) * 0.25
    state = torch.stack([x, y, vx, vy, ang, ang_v, torch.zeros_like(x), torch.zeros_like(x)], dim=1).to(device)
    active = torch.ones(n_ep, dtype=torch.bool, device=device)
    safe_landed = torch.zeros(n_ep, dtype=torch.bool, device=device)
    if policy is not None:
        policy.eval()
    for _ in range(280):
        if not bool(active.any()):
            break
        act = torch.randint(0, 4, (n_ep,), device=device) if policy is None else policy(state).argmax(dim=-1)
        next_s = step_lander_physics(state, act, gravity=gravity, wind=wind)
        touched = active & (next_s[:, 1] <= 0.001)
        ok = (
            touched
            & ((next_s[:, 0] - target_x).abs() < 0.28)
            & (next_s[:, 2].abs() < 0.45)
            & (next_s[:, 3].abs() < 0.55)
            & (next_s[:, 4].abs() < 0.30)
        )
        safe_landed |= ok
        state = torch.where(active.unsqueeze(1), next_s, state)
        active = active & (~touched)
    return {"success_pct": round(100.0 * float(safe_landed.float().mean().item()), 2)}


def drone_expert(state: torch.Tensor, goal_x: float, goal_y: float) -> torch.Tensor:
    """2D Holonomic Drone [x, y, vx, vy, gx_hint=0, gy_hint=0, 0, 0] -> 4 actions [N, S, E, W]."""
    dx = goal_x - state[:, 0] - 0.65 * state[:, 2]
    dy = goal_y - state[:, 1] - 0.65 * state[:, 3]
    choose_x = dx.abs() > dy.abs()
    act_y = torch.where(dy >= 0, torch.zeros_like(dx, dtype=torch.long), torch.ones_like(dx, dtype=torch.long))
    act_x = torch.where(dx >= 0, torch.full_like(act_y, 2), torch.full_like(act_y, 3))
    return torch.where(choose_x, act_x, act_y)


def step_drone_physics(state: torch.Tensor, act: torch.Tensor, wind_x: float = 0.0, wind_y: float = 0.0) -> torch.Tensor:
    dt = 0.06
    ax = torch.full((state.shape[0],), wind_x, device=state.device)
    ay = torch.full((state.shape[0],), wind_y, device=state.device)
    ay = torch.where(act == 0, ay + 2.2, ay)
    ay = torch.where(act == 1, ay - 2.2, ay)
    ax = torch.where(act == 2, ax + 2.2, ax)
    ax = torch.where(act == 3, ax - 2.2, ax)
    nvx = (state[:, 2] + ax * dt) * 0.94
    nvy = (state[:, 3] + ay * dt) * 0.94
    nx = state[:, 0] + nvx * dt
    ny = state[:, 1] + nvy * dt
    z = torch.zeros_like(nx)
    return torch.stack([nx, ny, nvx, nvy, z, z, z, z], dim=1)


@torch.no_grad()
def eval_drone(policy: nn.Module | None, device: torch.device, goal_x: float, goal_y: float, n_ep: int = 256) -> dict[str, float]:
    g = torch.Generator(device="cpu").manual_seed(888)
    x = (torch.rand(n_ep, generator=g) - 0.5) * 1.6
    y = (torch.rand(n_ep, generator=g) - 0.5) * 1.6
    vx = (torch.rand(n_ep, generator=g) - 0.5) * 0.6
    vy = (torch.rand(n_ep, generator=g) - 0.5) * 0.6
    z = torch.zeros_like(x)
    state = torch.stack([x, y, vx, vy, z, z, z, z], dim=1).to(device)
    if policy is not None:
        policy.eval()
    for _ in range(140):
        act = torch.randint(0, 4, (n_ep,), device=device) if policy is None else policy(state).argmax(dim=-1)
        state = step_drone_physics(state, act)
    dist = ((state[:, 0] - goal_x) ** 2 + (state[:, 1] - goal_y) ** 2).sqrt()
    ok = dist < 0.25
    return {"success_pct": round(100.0 * float(ok.float().mean().item()), 2)}


def cartpole_expert(state: torch.Tensor, target_x: float = 0.0) -> torch.Tensor:
    """CartPole 8-d padded state [x, vx, theta, omega, 0, 0, 0, 0] -> 2 actions [left, right]."""
    x, vx, th, om = state[:, 0] - target_x, state[:, 1], state[:, 2], state[:, 3]
    u = 2.4 * th + 0.9 * om + 0.35 * x + 0.45 * vx
    return (u > 0.0).long()


def step_cartpole_physics(state: torch.Tensor, act: torch.Tensor, pole_len: float = 0.5) -> torch.Tensor:
    dt = 0.02
    force = torch.where(act == 1, torch.full((state.shape[0],), 10.0, device=state.device), torch.full((state.shape[0],), -10.0, device=state.device))
    x, vx, th, om = state[:, 0], state[:, 1], state[:, 2], state[:, 3]
    costh, sinth = torch.cos(th), torch.sin(th)
    total_mass, masspole = 1.1, 0.1
    temp = (force + masspole * pole_len * (om**2) * sinth) / total_mass
    thacc = (9.8 * sinth - costh * temp) / (pole_len * (4.0 / 3.0 - masspole * (costh**2) / total_mass))
    xacc = temp - masspole * pole_len * thacc * costh / total_mass
    nx = x + dt * vx
    nvx = vx + dt * xacc
    nth = th + dt * om
    nom = om + dt * thacc
    z = torch.zeros_like(nx)
    return torch.stack([nx, nvx, nth, nom, z, z, z, z], dim=1)


@torch.no_grad()
def eval_cartpole(policy: nn.Module | None, device: torch.device, target_x: float = 0.0, pole_len: float = 0.5, n_ep: int = 256) -> dict[str, float]:
    g = torch.Generator(device="cpu").manual_seed(999)
    x = (torch.rand(n_ep, generator=g) - 0.5) * 0.5
    vx = (torch.rand(n_ep, generator=g) - 0.5) * 0.4
    th = (torch.rand(n_ep, generator=g) - 0.5) * 0.22
    om = (torch.rand(n_ep, generator=g) - 0.5) * 0.25
    z = torch.zeros_like(x)
    state = torch.stack([x, vx, th, om, z, z, z, z], dim=1).to(device)
    alive = torch.ones(n_ep, dtype=torch.bool, device=device)
    if policy is not None:
        policy.eval()
    for _ in range(250):
        act = torch.randint(0, 2, (n_ep,), device=device) if policy is None else policy(state).argmax(dim=-1)
        state = step_cartpole_physics(state, act, pole_len=pole_len)
        alive &= (state[:, 2].abs() < 0.35) & ((state[:, 0] - target_x).abs() < 1.8)
    near_target = alive & ((state[:, 0] - target_x).abs() < 0.45)
    return {"success_pct": round(100.0 * float(near_target.float().mean().item()), 2)}


def train_rl_dagger(
    base_policy: nn.Module,
    num_outputs: int,
    rollout_fn,
    expert_fn,
    device: torch.device,
    rounds: int = 3,
    steps_per_round: int = 70,
    seed: int = 0,
) -> nn.Module:
    torch.manual_seed(seed)
    pol = build_blueprint_model("rl_policy_mlp", num_outputs=num_outputs).to(device)
    bsd = base_policy.state_dict()
    psd = pol.state_dict()
    for k in psd:
        if k in bsd and psd[k].shape == bsd[k].shape:
            psd[k] = bsd[k].clone()
        elif k == "classifier.weight":
            psd[k] = bsd[k][:num_outputs].clone()
        elif k == "classifier.bias":
            psd[k] = bsd[k][:num_outputs].clone()
    pol.load_state_dict(psd, strict=True)

    states_buf = []
    actions_buf = []
    opt = torch.optim.AdamW(pol.parameters(), lr=3e-3, weight_decay=1e-3)
    for r in range(rounds):
        with torch.no_grad():
            traj_s = rollout_fn(pol if r > 0 else None, seed=seed + r * 31)
            traj_a = expert_fn(traj_s)
        states_buf.append(traj_s)
        actions_buf.append(traj_a)
        s_all = torch.cat(states_buf, dim=0)
        a_all = torch.cat(actions_buf, dim=0)
        pol.train()
        for _ in range(steps_per_round):
            idx = torch.randint(0, s_all.shape[0], (256,), device=device)
            opt.zero_grad(set_to_none=True)
            F.cross_entropy(pol(s_all[idx]), a_all[idx]).backward()
            opt.step()
        pol.eval()
    return pol.eval()


# =============================================================================
# Fast Specialist Fine-Tuning & Batch Theta-3B Encoding
# =============================================================================

@torch.no_grad()
def eval_subset_classifier(
    model: nn.Module,
    x_te: torch.Tensor,
    y_te: torch.Tensor,
    class_groups: list[list[int]],
) -> float:
    xs, ys = [], []
    for out_idx, group in enumerate(class_groups):
        mask = torch.zeros_like(y_te, dtype=torch.bool)
        for cid in group:
            mask |= y_te == cid
        xs.append(x_te[mask])
        ys.append(torch.full((int(mask.sum().item()),), out_idx, dtype=torch.long, device=y_te.device))
    x_sub = torch.cat(xs, dim=0)
    y_sub = torch.cat(ys, dim=0)
    model.eval()
    correct = 0
    use_amp = x_te.device.type == "cuda"
    for i in range(0, x_sub.shape[0], 1024):
        with torch.autocast(x_te.device.type, enabled=use_amp, dtype=torch.bfloat16):
            preds = model(x_sub[i : i + 1024].float()).argmax(dim=-1)
        correct += int((preds == y_sub[i : i + 1024]).sum().item())
    return 100.0 * correct / max(x_sub.shape[0], 1)


@torch.no_grad()
def precompute_mid_features(base_model: nn.Module, blueprint_name: str, x_tr: torch.Tensor) -> torch.Tensor | None:
    base_model.eval()
    chunks = []
    use_amp = x_tr.device.type == "cuda"
    for i in range(0, x_tr.shape[0], 2000):
        xb = x_tr[i : i + 2000].float()
        with torch.autocast(x_tr.device.type, enabled=use_amp, dtype=torch.bfloat16):
            if blueprint_name == "vision_convnext_pico":
                h = base_model.blocks[1](base_model.blocks[0](base_model.stem(xb)))
            elif blueprint_name == "vision_mini_vit":
                h = base_model.conv_proj(xb).flatten(2).transpose(1, 2) + base_model.pos_embed
                h = base_model.blocks[1](base_model.blocks[0](h))
            else:
                return None
        chunks.append(h.to(torch.bfloat16))
    return torch.cat(chunks, dim=0)


def finetune_specialist(
    base_model: nn.Module,
    blueprint_name: str,
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    class_groups: list[list[int]],
    steps: int = 85,
    batch_size: int = 192,
    lr_head: float = 4e-3,
    lr_body: float = 7e-4,
    seed: int = 0,
    cached_mid: torch.Tensor | None = None,
    init_from_base_rows: bool = True,
) -> nn.Module:
    torch.manual_seed(seed)
    device = x_tr.device
    num_out = len(class_groups)
    spec = build_blueprint_model(blueprint_name, num_outputs=num_out).to(device)
    bsd = base_model.state_dict()
    ssd = spec.state_dict()
    for k in ssd:
        if k == "classifier.weight":
            if init_from_base_rows and all(max(g) < bsd[k].shape[0] for g in class_groups):
                ssd[k] = torch.stack([bsd[k][g].mean(dim=0) for g in class_groups], dim=0).clone()
            else:
                nn.init.normal_(ssd[k], std=0.02)
        elif k == "classifier.bias":
            if init_from_base_rows and all(max(g) < bsd[k].shape[0] for g in class_groups):
                ssd[k] = torch.stack([bsd[k][g].mean(dim=0) for g in class_groups], dim=0).clone()
            else:
                nn.init.zeros_(ssd[k])
        else:
            ssd[k] = bsd[k].clone()
    spec.load_state_dict(ssd, strict=True)

    src_x = cached_mid if cached_mid is not None else x_tr
    xs, ys = [], []
    for out_idx, grp in enumerate(class_groups):
        mask = torch.zeros_like(y_tr, dtype=torch.bool)
        for cid in grp:
            mask |= y_tr == cid
        xs.append(src_x[mask])
        ys.append(torch.full((int(mask.sum().item()),), out_idx, dtype=torch.long, device=device))
    x_sub = torch.cat(xs, dim=0)
    y_sub = torch.cat(ys, dim=0)

    if cached_mid is not None:
        frozen = ("stem.", "blocks.0.", "blocks.1.", "conv_proj.", "pos_embed")
    else:
        frozen = ("stem.0.", "encoder.0.", "proj.0.")
    for n, p in spec.named_parameters():
        if n.startswith(frozen):
            p.requires_grad_(False)

    head_p = [p for n, p in spec.named_parameters() if p.requires_grad and n.startswith(("classifier", "norm"))]
    body_p = [p for n, p in spec.named_parameters() if p.requires_grad and not n.startswith(("classifier", "norm"))]
    groups_opt = [{"params": head_p, "lr": lr_head}]
    if body_p:
        groups_opt.append({"params": body_p, "lr": lr_body})
    opt = torch.optim.AdamW(groups_opt, weight_decay=1e-2)

    spec.train()
    n = x_sub.shape[0]
    use_amp = device.type == "cuda"
    actual_bs = min(batch_size, max(n, 16))
    for _ in range(steps):
        idx = torch.randint(0, n, (actual_bs,), device=device)
        yb = y_sub[idx]
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device.type, enabled=use_amp, dtype=torch.bfloat16):
            if cached_mid is not None and blueprint_name == "vision_convnext_pico":
                h = x_sub[idx].float()
                if torch.rand(()) < 0.5:
                    h = h.flip(-1)
                h = spec.blocks[3](spec.blocks[2](h))
                logits = spec.classifier(spec.norm(h.mean(dim=(-2, -1))))
            elif cached_mid is not None and blueprint_name == "vision_mini_vit":
                h = spec.blocks[2](x_sub[idx].float())
                logits = spec.classifier(spec.norm(h.mean(dim=1)))
            else:
                logits = spec(x_sub[idx].float())
            loss = F.cross_entropy(logits, yb)
        loss.backward()
        opt.step()
    spec.requires_grad_(True)
    return spec.eval()


@dataclass
class PendingSpec:
    task_id: str
    slot: str
    blueprint: str
    num_outputs: int
    labels: list[str]
    prompts: list[str]
    state_dict: dict[str, torch.Tensor]
    oracle_metric: float


@dataclass
class EncodedZooItem:
    task_id: str
    slot: str
    blueprint: str
    num_outputs: int
    labels: list[str]
    prompts: list[str]
    latents: torch.Tensor
    pos: torch.Tensor
    lape: torch.Tensor
    reference_state_dict: dict[str, torch.Tensor]
    oracle_metric: float


@torch.inference_mode()
def batch_encode_pending(bridge: ThetaBridge, pending: list[PendingSpec], batch_size: int = 16) -> list[EncodedZooItem]:
    by_len: dict[int, list[tuple[PendingSpec, Any]]] = defaultdict(list)
    for item in pending:
        prep = bridge.prepare_single_window(item.state_dict, pad_to_window=False)
        by_len[prep.n_valid_tokens].append((item, prep))

    encoded_out: list[EncodedZooItem] = []
    for n_tok, bucket in by_len.items():
        tokens_list = [p.tokens for _, p in bucket]
        pos_list = [p.pos for _, p in bucket]
        sig_list = [p.signals for _, p in bucket]
        zs = bridge.pipeline.model.encode(tokens_list, pos_list, signals=sig_list, batch_size=batch_size)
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


def build_prior_bank(items: list[EncodedZooItem]) -> dict[str, Any]:
    """Compute per-blueprint isometric global std + per-layer mean bank supporting arbitrary num_outputs=K."""
    by_bp: dict[str, list[EncodedZooItem]] = defaultdict(list)
    for it in items:
        by_bp[it.blueprint].append(it)

    bank: dict[str, Any] = {}
    for bp_name, bp_items in by_bp.items():
        all_bp_lat = torch.cat([it.latents for it in bp_items], dim=0)
        bp_gmean = all_bp_lat.mean(dim=0)
        bp_gstd = all_bp_lat.std(dim=0).clamp(min=0.20)

        ref_sd = bp_items[0].reference_state_dict
        f_keys = [
            k for k, v in ref_sd.items() if torch.is_tensor(v) and v.is_floating_point() and v.numel() > 0
        ]
        layer_specs: dict[str, Any] = {}
        for layer_idx, key_name in enumerate(f_keys):
            is_head_w = key_name.endswith("classifier.weight")
            slices = []
            for it in bp_items:
                mask = it.pos[:, 0].long() == layer_idx
                z_l = it.latents[mask]
                slices.append(z_l)
            if is_head_w:
                all_rows = torch.cat(slices, dim=0)
                m = all_rows.mean(dim=0, keepdim=True)
                s = all_rows.std(dim=0, keepdim=True).clamp(min=0.25)
                layer_specs[key_name] = {"mean": m, "std": s, "per_row_tiled": True}
            else:
                stacked = torch.stack(slices, dim=0)
                m = stacked.mean(dim=0)
                s = stacked.std(dim=0).clamp(min=0.18)
                layer_specs[key_name] = {"mean": m, "std": s, "per_row_tiled": False}
        bank[bp_name] = {
            "global_mean": bp_gmean,
            "global_std": bp_gstd,
            "layers": layer_specs,
        }
    return bank


# =============================================================================
# Prompt Builders
# =============================================================================

def prompts_for_classifier(slot: str, labels: list[str], arch_hint: str = "") -> list[str]:
    prefix = f"{arch_hint} ".strip()
    prefix = f"{prefix} " if prefix else ""
    domain_noun = {
        "vision": "32x32 vision classifier",
        "audio": "16kHz audio classifier",
        "text": "text NLP classifier",
        "timeseries": "4-channel time-series telemetry classifier",
        "tabular": "tabular 24-feature classifier",
    }[slot]
    if len(labels) == 2:
        a, b = labels
        ap = CIFAR10_PLURALS.get(a, a) if slot == "vision" else a
        bp = CIFAR10_PLURALS.get(b, b) if slot == "vision" else b
        return [
            f"Binary {prefix}{domain_noun}: distinguish {ap} from {bp}",
            f"{prefix}{domain_noun.capitalize()} to classify {a} vs {b}",
            f"{prefix}{slot.capitalize()} detector separating {ap} and {bp}",
            f"Classify {slot} inputs: {a} versus {b}",
        ]
    joined = ", ".join(labels)
    return [
        f"{len(labels)}-class {prefix}{domain_noun}: {joined}",
        f"{prefix}{domain_noun.capitalize()} for categories: {joined}",
        f"Multi-class {prefix}{slot} model recognizing: {joined}",
    ]


# =============================================================================
# Main Pipeline
# =============================================================================

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--flow-steps-train", type=int, default=2600)
    ap.add_argument("--micro-batch", type=int, default=32)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--lr", type=float, default=7e-4)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t_start_all = time.time()
    bridge = get_theta_bridge(device=str(device))
    prompt_enc = PromptEncoder(device=str(device))
    pending: list[PendingSpec] = []

    # -------------------------------------------------------------------------
    # 1. VISION: Unified 120-Class Pool (CIFAR-10 + CIFAR-100 + Fashion-MNIST)
    #    Stock BOTH ConvNeXt-Pico AND Mini-ViT!
    # -------------------------------------------------------------------------
    log("\n[1/7] Loading 120-concept Vision pool (CIFAR-10 + CIFAR-100 + Fashion-MNIST)...")
    vis = load_unified_vision_120(device)
    vx_tr, vy_tr, vx_te, vy_te, vnames = vis["x_tr"], vis["y_tr"], vis["x_te"], vis["y_te"], vis["names"]

    def pretrain_vision_base(bp_name: str, epochs: int) -> nn.Module:
        torch.manual_seed(42)
        m = build_blueprint_model(bp_name, num_outputs=120).to(device)
        opt = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=1e-2)
        steps_ep = math.ceil(vx_tr.shape[0] / 512)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * steps_ep)
        m.train()
        for ep in range(epochs):
            perm = torch.randperm(vx_tr.shape[0], device=device)
            for s in range(0, vx_tr.shape[0], 512):
                idx = perm[s : s + 512]
                opt.zero_grad(set_to_none=True)
                with torch.autocast(device.type, enabled=(device.type == "cuda"), dtype=torch.bfloat16):
                    loss = F.cross_entropy(m(augment_rgb(vx_tr[idx].float())), vy_tr[idx])
                loss.backward()
                opt.step()
                sched.step()
        return m.eval()

    log("  Pretraining 120-concept ConvNeXt-Pico base...")
    cnx_base = pretrain_vision_base("vision_convnext_pico", epochs=16)
    cnx_mid = precompute_mid_features(cnx_base, "vision_convnext_pico", vx_tr)

    log("  Pretraining 120-concept Mini-ViT base...")
    vit_base = pretrain_vision_base("vision_mini_vit", epochs=16)
    vit_mid = precompute_mid_features(vit_base, "vision_mini_vit", vx_tr)

    # Strict held-out CIFAR-10 pairs (exact same 6 ordered pairs as v0.1 for apples-to-apples comparison!)
    heldout_c10_unordered = {(0, 3), (8, 5), (9, 6), (1, 4), (2, 7), (8, 3)}
    heldout_vision_tasks: list[dict[str, Any]] = []

    for i in range(10):
        for j in range(10):
            if i == j:
                continue
            labels = [vnames[i], vnames[j]]
            groups = [[i], [j]]
            if (min(i, j), max(i, j)) in heldout_c10_unordered:
                if (i, j) in ((0, 3), (3, 0), (1, 4), (4, 1), (2, 7), (7, 2)):
                    heldout_vision_tasks.append(
                        {
                            "task_id": f"vis_c10_{labels[0]}_vs_{labels[1]}",
                            "blueprint": "vision_convnext_pico",
                            "labels": labels,
                            "groups": groups,
                            "prompt": f"Binary 32x32 vision classifier: distinguish {CIFAR10_PLURALS[labels[0]]} from {CIFAR10_PLURALS[labels[1]]}",
                        }
                    )
                continue
            sm = finetune_specialist(
                cnx_base, "vision_convnext_pico", vx_tr, vy_tr, groups, steps=75, seed=1000 + i * 10 + j, cached_mid=cnx_mid
            )
            pending.append(
                PendingSpec(
                    task_id=f"cnx_c10_{i}_{j}",
                    slot="vision",
                    blueprint="vision_convnext_pico",
                    num_outputs=2,
                    labels=labels,
                    prompts=prompts_for_classifier("vision", labels),
                    state_dict={k: v.cpu() for k, v in sm.state_dict().items()},
                    oracle_metric=eval_subset_classifier(sm, vx_te, vy_te, groups),
                )
            )
            # Also train Mini-ViT on a subset of pairs!
            if (i + j) % 3 == 0:
                vm = finetune_specialist(
                    vit_base, "vision_mini_vit", vx_tr, vy_tr, groups, steps=75, seed=1500 + i * 10 + j, cached_mid=vit_mid
                )
                pending.append(
                    PendingSpec(
                        task_id=f"vit_c10_{i}_{j}",
                        slot="vision",
                        blueprint="vision_mini_vit",
                        num_outputs=2,
                        labels=labels,
                        prompts=prompts_for_classifier("vision", labels, arch_hint="ViT vision transformer"),
                        state_dict={k: v.cpu() for k, v in vm.state_dict().items()},
                        oracle_metric=eval_subset_classifier(vm, vx_te, vy_te, groups),
                    )
                )

    # Rich CIFAR-100 & Fashion-MNIST concept set (20 vivid concepts -> train pairs + 3-way + 4-way, hold out novel pairs AND K=5!)
    name_to_id = {n: idx for idx, n in enumerate(vnames)}
    featured_concepts = [
        "rocket",
        "tiger",
        "sunflower",
        "oak tree",
        "whale",
        "skyscraper",
        "mountain",
        "tank",
        "orchid",
        "wolf",
        "bicycle",
        "castle",
        "t-shirt",
        "trouser",
        "dress",
        "sneaker",
        "bag",
        "ankle boot",
    ]
    feat_ids = [name_to_id[c] for c in featured_concepts]
    rng_py = random.Random(2026)

    heldout_c100_pairs = {
        ("rocket", "tiger"),
        ("tiger", "rocket"),
        ("sunflower", "oak tree"),
        ("whale", "skyscraper"),
        ("sneaker", "dress"),
    }
    for ca, cb in heldout_c100_pairs:
        heldout_vision_tasks.append(
            {
                "task_id": f"vis_rich_{ca.replace(' ', '_')}_vs_{cb.replace(' ', '_')}",
                "blueprint": "vision_convnext_pico",
                "labels": [ca, cb],
                "groups": [[name_to_id[ca]], [name_to_id[cb]]],
                "prompt": f"Binary 32x32 vision classifier: distinguish {ca} from {cb}",
            }
        )

    # Held-out ViT architecture prompt!
    heldout_vision_tasks.append(
        {
            "task_id": "vis_vit_airplane_vs_cat",
            "blueprint": "vision_mini_vit",
            "labels": ["airplane", "cat"],
            "groups": [[0], [3]],
            "prompt": "Binary ViT vision transformer 32x32 vision classifier: distinguish airplanes from cats",
        }
    )

    # Held-out ARBITRARY-K (K=5!) multi-class vision synthesis (NO K=5 vision models exist in training!)
    k5_labels = ["rocket", "tiger", "sunflower", "whale", "skyscraper"]
    heldout_vision_tasks.append(
        {
            "task_id": "vis_unseen_K5_multiclass",
            "blueprint": "vision_convnext_pico",
            "labels": k5_labels,
            "groups": [[name_to_id[c]] for c in k5_labels],
            "prompt": f"5-class 32x32 vision classifier: {', '.join(k5_labels)}",
        }
    )

    # Sample 24 unordered pairs -> BOTH (ca, cb) AND (cb, ca) = 48 symmetric binary specialists + symmetric 3/4/5-way!
    forbidden_unordered = {frozenset(p) for p in heldout_c100_pairs}
    cand_unordered = [
        (featured_concepts[idx1], featured_concepts[idx2])
        for idx1 in range(len(featured_concepts))
        for idx2 in range(idx1 + 1, len(featured_concepts))
        if frozenset((featured_concepts[idx1], featured_concepts[idx2])) not in forbidden_unordered
    ]
    rng_py.shuffle(cand_unordered)
    sym_vis_pairs: list[tuple[str, str]] = []
    for ua, ub in cand_unordered[:24]:
        sym_vis_pairs.append((ua, ub))
        sym_vis_pairs.append((ub, ua))

    for idx_p, (ca, cb) in enumerate(sym_vis_pairs):
        groups = [[name_to_id[ca]], [name_to_id[cb]]]
        sm = finetune_specialist(
            cnx_base, "vision_convnext_pico", vx_tr, vy_tr, groups, steps=75, seed=2100 + idx_p, cached_mid=cnx_mid
        )
        pending.append(
            PendingSpec(
                task_id=f"cnx_rich2_{idx_p}",
                slot="vision",
                blueprint="vision_convnext_pico",
                num_outputs=2,
                labels=[ca, cb],
                prompts=prompts_for_classifier("vision", [ca, cb]),
                state_dict={k: v.cpu() for k, v in sm.state_dict().items()},
                oracle_metric=eval_subset_classifier(sm, vx_te, vy_te, groups),
            )
        )

    heldout_k5_set = frozenset(k5_labels)
    for arity in (3, 4, 5):
        for idx_m in range(6):
            sub = rng_py.sample(featured_concepts, k=arity)
            if frozenset(sub) == heldout_k5_set:
                sub = featured_concepts[:arity]
            for perm_i, ordered_sub in enumerate((sub, list(reversed(sub)))):
                groups = [[name_to_id[c]] for c in ordered_sub]
                sm = finetune_specialist(
                    cnx_base,
                    "vision_convnext_pico",
                    vx_tr,
                    vy_tr,
                    groups,
                    steps=85,
                    seed=2400 + arity * 40 + idx_m * 2 + perm_i,
                    cached_mid=cnx_mid,
                )
                pending.append(
                    PendingSpec(
                        task_id=f"cnx_rich{arity}_{idx_m}_{perm_i}",
                        slot="vision",
                        blueprint="vision_convnext_pico",
                        num_outputs=arity,
                        labels=ordered_sub,
                        prompts=prompts_for_classifier("vision", ordered_sub),
                        state_dict={k: v.cpu() for k, v in sm.state_dict().items()},
                        oracle_metric=eval_subset_classifier(sm, vx_te, vy_te, groups),
                    )
                )
    log(f"  Vision specialists built (ConvNeXt-Pico + Mini-ViT): {len(pending)}")

    # -------------------------------------------------------------------------
    # 2. REAL AUDIO: Spoken Digits (0-9) + ESC-50 Environmental Audio (20 categories)
    # -------------------------------------------------------------------------
    log("\n[2/7] Building Real Audio Base & Specialist Zoo (Spoken Digits + ESC-50)...")
    aud_blob = torch.load(DATA_DIR / "audio_real_fast.pt", map_location="cpu", weights_only=False)
    fsdd = aud_blob["fsdd"]
    esc = aud_blob["esc50"]

    esc_featured_names = [
        "dog",
        "rooster",
        "rain",
        "sea waves",
        "crackling fire",
        "crying baby",
        "sneezing",
        "clock tick",
        "helicopter",
        "chainsaw",
        "cat",
        "siren",
        "thunderstorm",
        "car horn",
        "church bells",
        "glass breaking",
    ]
    esc_name_to_orig = {n: i for i, n in enumerate(esc["class_names"])}
    esc_keep_tr_x, esc_keep_tr_y, esc_keep_te_x, esc_keep_te_y = [], [], [], []
    for new_offset, ename in enumerate(esc_featured_names):
        orig_id = esc_name_to_orig[ename]
        mtr = esc["y_train"] == orig_id
        mte = esc["y_test"] == orig_id
        esc_keep_tr_x.append(esc["x_train"][mtr])
        esc_keep_tr_y.append(torch.full((int(mtr.sum().item()),), 10 + new_offset, dtype=torch.long))
        esc_keep_te_x.append(esc["x_test"][mte])
        esc_keep_te_y.append(torch.full((int(mte.sum().item()),), 10 + new_offset, dtype=torch.long))

    ax_tr = torch.cat([fsdd["x_train"], *esc_keep_tr_x], dim=0).to(device)
    ay_tr = torch.cat([fsdd["y_train"].long(), *esc_keep_tr_y], dim=0).to(device)
    ax_te = torch.cat([fsdd["x_test"], *esc_keep_te_x], dim=0).to(device)
    ay_te = torch.cat([fsdd["y_test"].long(), *esc_keep_te_y], dim=0).to(device)
    aud_names = list(fsdd["class_names"]) + esc_featured_names  # 26 real audio concepts

    torch.manual_seed(42)
    aud_base = build_blueprint_model("audio_conv1d_ln", num_outputs=len(aud_names)).to(device)
    a_opt = torch.optim.AdamW(aud_base.parameters(), lr=3e-3, weight_decay=1e-2)
    aud_base.train()
    for _ in range(45):
        perm = torch.randperm(ax_tr.shape[0], device=device)
        for s in range(0, ax_tr.shape[0], 128):
            idx = perm[s : s + 128]
            a_opt.zero_grad(set_to_none=True)
            F.cross_entropy(aud_base(ax_tr[idx]), ay_tr[idx]).backward()
            a_opt.step()
    aud_base.eval()

    aud_name_to_id = {n: i for i, n in enumerate(aud_names)}
    heldout_audio_pairs = [
        ("spoken digit three", "spoken digit eight"),
        ("spoken digit eight", "spoken digit three"),
        ("helicopter", "crackling fire"),
        ("dog", "rain"),
        ("siren", "clock tick"),
    ]
    heldout_audio_tasks: list[dict[str, Any]] = []
    for aa, ab in heldout_audio_pairs:
        heldout_audio_tasks.append(
            {
                "task_id": f"aud_{aa.replace(' ', '_')}_vs_{ab.replace(' ', '_')}",
                "labels": [aa, ab],
                "groups": [[aud_name_to_id[aa]], [aud_name_to_id[ab]]],
                "prompt": f"Binary 16kHz audio classifier: distinguish {aa} from {ab}",
            }
        )
    # Unseen K=5 real spoken-digit classifier!
    k5_aud = ["spoken digit zero", "spoken digit two", "spoken digit five", "spoken digit seven", "spoken digit nine"]
    heldout_audio_tasks.append(
        {
            "task_id": "aud_unseen_K5_spoken_digits",
            "labels": k5_aud,
            "groups": [[aud_name_to_id[c]] for c in k5_aud],
            "prompt": f"5-class 16kHz audio classifier: {', '.join(k5_aud)}",
        }
    )

    aud_forbid = {frozenset(p) for p in heldout_audio_pairs}
    aud_cand_unordered = [
        (aud_names[i1], aud_names[i2])
        for i1 in range(len(aud_names))
        for i2 in range(i1 + 1, len(aud_names))
        if frozenset((aud_names[i1], aud_names[i2])) not in aud_forbid
    ]
    rng_py.shuffle(aud_cand_unordered)
    sym_aud_pairs: list[tuple[str, str]] = []
    # Guarantee every audio concept appears in balanced (a, b) and (b, a) pairs
    for i1 in range(len(aud_names)):
        partner = aud_names[(i1 + 1) % len(aud_names)]
        if frozenset((aud_names[i1], partner)) not in aud_forbid:
            sym_aud_pairs.append((aud_names[i1], partner))
            sym_aud_pairs.append((partner, aud_names[i1]))
    for ua, ub in aud_cand_unordered[:14]:
        sym_aud_pairs.append((ua, ub))
        sym_aud_pairs.append((ub, ua))
    # Deduplicate preserving symmetric pairs
    seen_ap: set[tuple[str, str]] = set()
    sym_aud_pairs = [p for p in sym_aud_pairs if not (p in seen_ap or seen_ap.add(p))]

    aud_before = len(pending)
    for idx_a, (aa, ab) in enumerate(sym_aud_pairs):
        groups = [[aud_name_to_id[aa]], [aud_name_to_id[ab]]]
        sm = finetune_specialist(aud_base, "audio_conv1d_ln", ax_tr, ay_tr, groups, steps=75, seed=3100 + idx_a)
        pending.append(
            PendingSpec(
                task_id=f"aud_2way_{idx_a}",
                slot="audio",
                blueprint="audio_conv1d_ln",
                num_outputs=2,
                labels=[aa, ab],
                prompts=prompts_for_classifier("audio", [aa, ab]),
                state_dict={k: v.cpu() for k, v in sm.state_dict().items()},
                oracle_metric=eval_subset_classifier(sm, ax_te, ay_te, groups),
            )
        )
    heldout_k5_aud_set = frozenset(k5_aud)
    for arity in (3, 4, 5):
        for idx_m in range(4):
            sub = rng_py.sample(aud_names[:10] if arity == 5 else aud_names, k=arity)
            if frozenset(sub) == heldout_k5_aud_set:
                sub = aud_names[:arity]
            for perm_i, ordered_sub in enumerate((sub, list(reversed(sub)))):
                groups = [[aud_name_to_id[c]] for c in ordered_sub]
                sm = finetune_specialist(
                    aud_base,
                    "audio_conv1d_ln",
                    ax_tr,
                    ay_tr,
                    groups,
                    steps=90,
                    seed=3300 + arity * 20 + idx_m * 2 + perm_i,
                )
                pending.append(
                    PendingSpec(
                        task_id=f"aud_{arity}way_{idx_m}_{perm_i}",
                        slot="audio",
                        blueprint="audio_conv1d_ln",
                        num_outputs=arity,
                        labels=ordered_sub,
                        prompts=prompts_for_classifier("audio", ordered_sub),
                        state_dict={k: v.cpu() for k, v in sm.state_dict().items()},
                        oracle_metric=eval_subset_classifier(sm, ax_te, ay_te, groups),
                    )
                )
    log(f"  Real Audio specialists built: {len(pending) - aud_before}")

    # -------------------------------------------------------------------------
    # 3. REAL TEXT / NLP: AG News (4 topics) + Emotion (6 emotions) = 10 classes
    # -------------------------------------------------------------------------
    log("\n[3/7] Building Real Text / NLP Base & Specialist Zoo (AG News + Emotion)...")
    txt_blob = torch.load(DATA_DIR / "text_real_fast.pt", map_location="cpu", weights_only=False)
    ag = txt_blob["ag_news"]
    em = txt_blob["emotion"]

    tx_tr = torch.cat([ag["x_train"], em["x_train"]], dim=0).to(device=device, dtype=torch.bfloat16)
    ty_tr = torch.cat([ag["y_train"].long(), em["y_train"].long() + 4], dim=0).to(device)
    tx_te = torch.cat([ag["x_test"], em["x_test"]], dim=0).to(device=device, dtype=torch.bfloat16)
    ty_te = torch.cat([ag["y_test"].long(), em["y_test"].long() + 4], dim=0).to(device)
    txt_names = list(ag["class_names"]) + list(em["class_names"])  # 10 real NLP classes
    txt_name_to_id = {n: i for i, n in enumerate(txt_names)}

    torch.manual_seed(42)
    txt_base = build_blueprint_model("text_conv1d_ln", num_outputs=len(txt_names)).to(device)
    t_opt = torch.optim.AdamW(txt_base.parameters(), lr=3e-3, weight_decay=1e-2)
    txt_base.train()
    for _ in range(18):
        perm = torch.randperm(tx_tr.shape[0], device=device)
        for s in range(0, tx_tr.shape[0], 256):
            idx = perm[s : s + 256]
            t_opt.zero_grad(set_to_none=True)
            with torch.autocast(device.type, enabled=(device.type == "cuda"), dtype=torch.bfloat16):
                loss = F.cross_entropy(txt_base(tx_tr[idx].float()), ty_tr[idx])
            loss.backward()
            t_opt.step()
    txt_base.eval()

    heldout_txt_pairs = {
        ("sports", "science and technology"),
        ("science and technology", "sports"),
        ("joy", "anger"),
        ("anger", "joy"),
    }
    heldout_text_tasks: list[dict[str, Any]] = []
    for ta, tb in [
        ("sports", "science and technology"),
        ("science and technology", "sports"),
        ("joy", "anger"),
        ("anger", "joy"),
    ]:
        heldout_text_tasks.append(
            {
                "task_id": f"txt_{ta.replace(' ', '_')}_vs_{tb.replace(' ', '_')}",
                "labels": [ta, tb],
                "groups": [[txt_name_to_id[ta]], [txt_name_to_id[tb]]],
                "prompt": f"Binary text NLP classifier: distinguish {ta} from {tb}",
            }
        )
    heldout_text_tasks.append(
        {
            "task_id": "txt_unseen_4way_emotion",
            "labels": ["joy", "anger", "sadness", "fear"],
            "groups": [[txt_name_to_id[c]] for c in ["joy", "anger", "sadness", "fear"]],
            "prompt": "4-class text NLP classifier: joy, anger, sadness, fear",
        }
    )

    txt_before = len(pending)
    txt_forbid = {frozenset(p) for p in heldout_txt_pairs}
    for i, ta in enumerate(txt_names):
        for j, tb in enumerate(txt_names):
            if i == j or frozenset((ta, tb)) in txt_forbid:
                continue
            if (i + j) % 2 != 0 and abs(i - j) > 3:
                continue
            groups = [[i], [j]]
            sm = finetune_specialist(txt_base, "text_conv1d_ln", tx_tr, ty_tr, groups, steps=75, seed=4100 + i * 10 + j)
            pending.append(
                PendingSpec(
                    task_id=f"txt_2way_{i}_{j}",
                    slot="text",
                    blueprint="text_conv1d_ln",
                    num_outputs=2,
                    labels=[ta, tb],
                    prompts=prompts_for_classifier("text", [ta, tb]),
                    state_dict={k: v.cpu() for k, v in sm.state_dict().items()},
                    oracle_metric=eval_subset_classifier(sm, tx_te, ty_te, groups),
                )
            )
    txt_multis = [
        ["world news", "sports", "business", "science and technology"],
        ["science and technology", "business", "sports", "world news"],
        ["sadness", "love", "fear", "surprise"],
        ["surprise", "fear", "love", "sadness"],
        ["joy", "sadness", "love", "surprise"],
        ["surprise", "love", "sadness", "joy"],
        ["anger", "sadness", "fear", "love"],
        ["love", "fear", "sadness", "anger"],
        ["joy", "love", "surprise"],
        ["sadness", "anger", "fear"],
    ]
    for idx_m, sub in enumerate(txt_multis):
        groups = [[txt_name_to_id[c]] for c in sub]
        sm = finetune_specialist(txt_base, "text_conv1d_ln", tx_tr, ty_tr, groups, steps=90, seed=4300 + idx_m)
        pending.append(
            PendingSpec(
                task_id=f"txt_multi_{idx_m}",
                slot="text",
                blueprint="text_conv1d_ln",
                num_outputs=len(sub),
                labels=sub,
                prompts=prompts_for_classifier("text", sub),
                state_dict={k: v.cpu() for k, v in sm.state_dict().items()},
                oracle_metric=eval_subset_classifier(sm, tx_te, ty_te, groups),
            )
        )
    log(f"  Real Text specialists built: {len(pending) - txt_before}")

    # -------------------------------------------------------------------------
    # 4. TIME-SERIES TELEMETRY: 8 4-Channel Sensor Fault & Dynamical Regimes
    # -------------------------------------------------------------------------
    log("\n[4/7] Building Time-Series Telemetry Base & Specialist Zoo...")
    tsx_tr, tsy_tr, tsx_te, tsy_te = make_timeseries_8regime(device)
    torch.manual_seed(42)
    ts_base = build_blueprint_model("timeseries_conv1d_ln", num_outputs=8).to(device)
    ts_opt = torch.optim.AdamW(ts_base.parameters(), lr=3e-3, weight_decay=1e-2)
    ts_base.train()
    for _ in range(30):
        perm = torch.randperm(tsx_tr.shape[0], device=device)
        for s in range(0, tsx_tr.shape[0], 128):
            idx = perm[s : s + 128]
            ts_opt.zero_grad(set_to_none=True)
            F.cross_entropy(ts_base(tsx_tr[idx]), tsy_tr[idx]).backward()
            ts_opt.step()
    ts_base.eval()

    heldout_ts_unordered = {(2, 4), (1, 6)}  # thermal upward drift vs impulse spike fault; high-freq chatter vs damped ringdown
    heldout_ts_tasks: list[dict[str, Any]] = []
    ts_before = len(pending)
    for i in range(8):
        for j in range(8):
            if i == j:
                continue
            la, lb = TIMESERIES_8REGIMES[i], TIMESERIES_8REGIMES[j]
            groups = [[i], [j]]
            if (min(i, j), max(i, j)) in heldout_ts_unordered:
                if (i, j) in ((2, 4), (4, 2), (1, 6)):
                    heldout_ts_tasks.append(
                        {
                            "task_id": f"ts_{i}_vs_{j}",
                            "labels": [la, lb],
                            "groups": groups,
                            "prompt": f"Binary 4-channel time-series telemetry classifier: distinguish {la} from {lb}",
                        }
                    )
                continue
            if (i + j) % 2 != 0:
                continue
            sm = finetune_specialist(ts_base, "timeseries_conv1d_ln", tsx_tr, tsy_tr, groups, steps=70, seed=5100 + i * 10 + j)
            pending.append(
                PendingSpec(
                    task_id=f"ts_2way_{i}_{j}",
                    slot="timeseries",
                    blueprint="timeseries_conv1d_ln",
                    num_outputs=2,
                    labels=[la, lb],
                    prompts=prompts_for_classifier("timeseries", [la, lb]),
                    state_dict={k: v.cpu() for k, v in sm.state_dict().items()},
                    oracle_metric=eval_subset_classifier(sm, tsx_te, tsy_te, groups),
                )
            )
    for idx_m, idxs in enumerate([[0, 1, 2, 3], [4, 5, 6, 7], [0, 2, 4, 6]]):
        sub = [TIMESERIES_8REGIMES[c] for c in idxs]
        groups = [[c] for c in idxs]
        sm = finetune_specialist(ts_base, "timeseries_conv1d_ln", tsx_tr, tsy_tr, groups, steps=85, seed=5300 + idx_m)
        pending.append(
            PendingSpec(
                task_id=f"ts_4way_{idx_m}",
                slot="timeseries",
                blueprint="timeseries_conv1d_ln",
                num_outputs=4,
                labels=sub,
                prompts=prompts_for_classifier("timeseries", sub),
                state_dict={k: v.cpu() for k, v in sm.state_dict().items()},
                oracle_metric=eval_subset_classifier(sm, tsx_te, tsy_te, groups),
            )
        )
    log(f"  Time-Series specialists built: {len(pending) - ts_before}")

    # -------------------------------------------------------------------------
    # 5. TABULAR: Real UCI (Breast Cancer, Wine, Digits-24) + 6-Factor Regimes
    # -------------------------------------------------------------------------
    log("\n[5/7] Building Tabular Base & Specialist Zoo (Real UCI + 6-Factor)...")
    tab_real = torch.load(DATA_DIR / "tabular_real_fast.pt", map_location="cpu", weights_only=False)
    fx_tr, fy_tr, fx_te, fy_te = make_tabular_6factor(device)

    bc = tab_real["breast_cancer"]
    wn = tab_real["wine"]
    dg = tab_real["digits24"]

    # Joint 21-class tabular trunk: 0..5 (6-factor), 6..7 (breast cancer), 8..10 (wine), 11..20 (digits24)
    tabx_tr = torch.cat([fx_tr, bc["x_train"].to(device), wn["x_train"].to(device), dg["x_train"].to(device)], dim=0)
    taby_tr = torch.cat(
        [fy_tr, bc["y_train"].to(device) + 6, wn["y_train"].to(device) + 8, dg["y_train"].to(device) + 11],
        dim=0,
    )
    tabx_te = torch.cat([fx_te, bc["x_test"].to(device), wn["x_test"].to(device), dg["x_test"].to(device)], dim=0)
    taby_te = torch.cat(
        [fy_te, bc["y_test"].to(device) + 6, wn["y_test"].to(device) + 8, dg["y_test"].to(device) + 11],
        dim=0,
    )
    tab_names = (
        list(TABULAR_6FACTORS)
        + list(bc["class_names"])
        + list(wn["class_names"])
        + list(dg["class_names"])
    )
    tab_name_to_id = {n: i for i, n in enumerate(tab_names)}

    torch.manual_seed(42)
    tab_base = build_blueprint_model("tabular_mlp_ln", num_outputs=len(tab_names)).to(device)
    tb_opt = torch.optim.AdamW(tab_base.parameters(), lr=3e-3, weight_decay=1e-2)
    tab_base.train()
    for _ in range(40):
        perm = torch.randperm(tabx_tr.shape[0], device=device)
        for s in range(0, tabx_tr.shape[0], 128):
            idx = perm[s : s + 128]
            tb_opt.zero_grad(set_to_none=True)
            F.cross_entropy(tab_base(tabx_tr[idx]), taby_tr[idx]).backward()
            tb_opt.step()
    tab_base.eval()

    heldout_tab_tasks = [
        {
            "task_id": "tab_thermal_vs_pressure",
            "labels": ["thermal", "pressure"],
            "groups": [[0], [3]],
            "prompt": "Binary tabular 24-feature classifier: distinguish thermal from pressure",
        },
        {
            "task_id": "tab_pressure_vs_thermal",
            "labels": ["pressure", "thermal"],
            "groups": [[3], [0]],
            "prompt": "Binary tabular 24-feature classifier: distinguish pressure from thermal",
        },
        {
            "task_id": "tab_uci_wine_barolo_vs_barbera",
            "labels": ["barolo cultivar", "barbera cultivar"],
            "groups": [[8], [10]],
            "prompt": "Binary tabular 24-feature classifier: distinguish barolo cultivar from barbera cultivar",
        },
        {
            "task_id": "tab_uci_digits_3_vs_8",
            "labels": ["tabular digit 3", "tabular digit 8"],
            "groups": [[11 + 3], [11 + 8]],
            "prompt": "Binary tabular 24-feature classifier: distinguish tabular digit 3 from tabular digit 8",
        },
    ]

    tab_before = len(pending)
    # 6-factor pairs (excluding thermal vs pressure)
    for i in range(6):
        for j in range(6):
            if i == j or {i, j} == {0, 3}:
                continue
            la, lb = TABULAR_6FACTORS[i], TABULAR_6FACTORS[j]
            groups = [[i], [j]]
            sm = finetune_specialist(tab_base, "tabular_mlp_ln", tabx_tr, taby_tr, groups, steps=70, seed=6100 + i * 10 + j)
            pending.append(
                PendingSpec(
                    task_id=f"tab_fac_{i}_{j}",
                    slot="tabular",
                    blueprint="tabular_mlp_ln",
                    num_outputs=2,
                    labels=[la, lb],
                    prompts=prompts_for_classifier("tabular", [la, lb]),
                    state_dict={k: v.cpu() for k, v in sm.state_dict().items()},
                    oracle_metric=eval_subset_classifier(sm, tabx_te, taby_te, groups),
                )
            )
    # UCI Breast Cancer (both polarities) + UCI Wine pairs (excluding barolo vs barbera!) + UCI Digits pairs
    uci_train_tasks = [
        ["malignant tumor", "benign tissue"],
        ["benign tissue", "malignant tumor"],
        ["barolo cultivar", "grignolino cultivar"],
        ["grignolino cultivar", "barolo cultivar"],
        ["grignolino cultivar", "barbera cultivar"],
        ["barbera cultivar", "grignolino cultivar"],
        ["barolo cultivar", "grignolino cultivar", "barbera cultivar"],
    ]
    for d_a, d_b in [(0, 1), (2, 7), (3, 5), (4, 9), (6, 8), (3, 9), (1, 8)]:
        uci_train_tasks.append([f"tabular digit {d_a}", f"tabular digit {d_b}"])
        uci_train_tasks.append([f"tabular digit {d_b}", f"tabular digit {d_a}"])

    for idx_u, lbls in enumerate(uci_train_tasks):
        groups = [[tab_name_to_id[c]] for c in lbls]
        sm = finetune_specialist(tab_base, "tabular_mlp_ln", tabx_tr, taby_tr, groups, steps=75, seed=6300 + idx_u)
        pending.append(
            PendingSpec(
                task_id=f"tab_uci_{idx_u}",
                slot="tabular",
                blueprint="tabular_mlp_ln",
                num_outputs=len(lbls),
                labels=lbls,
                prompts=prompts_for_classifier("tabular", lbls),
                state_dict={k: v.cpu() for k, v in sm.state_dict().items()},
                oracle_metric=eval_subset_classifier(sm, tabx_te, taby_te, groups),
            )
        )
    log(f"  Tabular specialists built: {len(pending) - tab_before}")

    # -------------------------------------------------------------------------
    # 6. RL CONTROL: DAgger Policies across LunarLander, 2D Drone, & CartPole!
    # -------------------------------------------------------------------------
    log("\n[6/7] Building DAgger Closed-Loop RL Policies across 3 Physics Environments...")
    rl_before = len(pending)

    def rollout_lander_states(pol: nn.Module | None, target_x: float, gravity: float, wind: float, seed: int) -> torch.Tensor:
        g = torch.Generator(device="cpu").manual_seed(seed)
        n_ep = 96
        x = target_x + (torch.rand(n_ep, generator=g) - 0.5) * 0.9
        y = 0.95 + 0.35 * torch.rand(n_ep, generator=g)
        vx = (torch.rand(n_ep, generator=g) - 0.5) * 0.45
        vy = -0.10 - 0.22 * torch.rand(n_ep, generator=g)
        ang = (torch.rand(n_ep, generator=g) - 0.5) * 0.35
        ang_v = (torch.rand(n_ep, generator=g) - 0.5) * 0.30
        s = torch.stack([x, y, vx, vy, ang, ang_v, torch.zeros_like(x), torch.zeros_like(x)], dim=1).to(device)
        frames = []
        for _ in range(180):
            frames.append(s)
            act = lander_expert(s, target_x, gravity, wind) if pol is None else pol(s).argmax(dim=-1)
            s = step_lander_physics(s, act, gravity=gravity, wind=wind)
        return torch.cat(frames, dim=0)

    def rollout_drone_states(pol: nn.Module | None, gx: float, gy: float, seed: int) -> torch.Tensor:
        g = torch.Generator(device="cpu").manual_seed(seed)
        n_ep = 96
        x = (torch.rand(n_ep, generator=g) - 0.5) * 1.8
        y = (torch.rand(n_ep, generator=g) - 0.5) * 1.8
        vx = (torch.rand(n_ep, generator=g) - 0.5) * 0.7
        vy = (torch.rand(n_ep, generator=g) - 0.5) * 0.7
        z = torch.zeros_like(x)
        s = torch.stack([x, y, vx, vy, z, z, z, z], dim=1).to(device)
        frames = []
        for _ in range(100):
            frames.append(s)
            act = drone_expert(s, gx, gy) if pol is None else pol(s).argmax(dim=-1)
            s = step_drone_physics(s, act)
        return torch.cat(frames, dim=0)

    def rollout_cartpole_states(pol: nn.Module | None, tx: float, plen: float, seed: int) -> torch.Tensor:
        g = torch.Generator(device="cpu").manual_seed(seed)
        n_ep = 96
        x = (torch.rand(n_ep, generator=g) - 0.5) * 0.7
        vx = (torch.rand(n_ep, generator=g) - 0.5) * 0.5
        th = (torch.rand(n_ep, generator=g) - 0.5) * 0.25
        om = (torch.rand(n_ep, generator=g) - 0.5) * 0.30
        z = torch.zeros_like(x)
        s = torch.stack([x, vx, th, om, z, z, z, z], dim=1).to(device)
        frames = []
        for _ in range(120):
            frames.append(s)
            act = cartpole_expert(s, tx) if pol is None else pol(s).argmax(dim=-1)
            s = step_cartpole_physics(s, act, pole_len=plen)
        return torch.cat(frames, dim=0)

    # Shared RL initialization trunk trained across center lander + origin drone + center cartpole
    torch.manual_seed(42)
    rl_base = build_blueprint_model("rl_policy_mlp", num_outputs=4).to(device)
    s_l0 = rollout_lander_states(None, 0.0, -1.6, 0.0, seed=10)
    a_l0 = lander_expert(s_l0, 0.0, -1.6, 0.0)
    r_opt = torch.optim.AdamW(rl_base.parameters(), lr=4e-3, weight_decay=1e-3)
    rl_base.train()
    for _ in range(150):
        idx = torch.randint(0, s_l0.shape[0], (256,), device=device)
        r_opt.zero_grad(set_to_none=True)
        F.cross_entropy(rl_base(s_l0[idx]), a_l0[idx]).backward()
        r_opt.step()
    rl_base.eval()

    lander_train_specs = [
        ("lander_center_std", 0.0, -1.6, 0.0, ["RL policy for LunarLander thruster control landing on center pad", "Standard lunar gravity RL lander policy for center pad"]),
        ("lander_center_lowg", 0.0, -1.1, 0.0, ["Low-gravity LunarLander RL thruster policy for center pad", "RL lander policy under low gravity on center landing zone"]),
        ("lander_center_highg", 0.0, -2.1, 0.0, ["High-gravity LunarLander RL thruster policy for center pad", "Heavy gravity RL lander control policy on center pad"]),
        ("lander_east_std", 0.35, -1.6, 0.0, ["East-pad LunarLander RL thruster control policy", "RL lander policy descending onto east landing pad"]),
        ("lander_east_far", 0.45, -1.6, 0.0, ["Far-east landing pad LunarLander RL thruster policy", "RL control policy steering lander to far east pad"]),
        ("lander_west_std", -0.35, -1.6, 0.0, ["West-pad LunarLander RL thruster control policy", "RL lander policy descending onto west landing pad"]),
        ("lander_west_far", -0.45, -1.6, 0.0, ["Far-west landing pad LunarLander RL thruster policy", "RL control policy steering lander to far west pad"]),
        ("lander_wind_east", 0.0, -1.6, 0.25, ["Eastward-crosswind LunarLander RL thruster policy on center pad", "RL lander policy compensating for rightward wind"]),
        ("lander_wind_west", 0.0, -1.6, -0.25, ["Westward-crosswind LunarLander RL thruster policy on center pad", "RL lander policy compensating for leftward wind"]),
        ("lander_east_lowg", 0.35, -1.2, 0.0, ["Low-gravity east-pad LunarLander RL thruster policy", "RL lander policy for low gravity descent onto east pad"]),
        ("lander_west_highg", -0.35, -2.0, 0.0, ["High-gravity west-pad LunarLander RL thruster policy", "RL lander policy for heavy gravity descent onto west pad"]),
    ]
    for idx_r, (rid, tx_v, gr_v, wi_v, rprompts) in enumerate(lander_train_specs):
        pol = train_rl_dagger(
            rl_base,
            num_outputs=4,
            rollout_fn=lambda p, seed, tx=tx_v, gr=gr_v, wi=wi_v: rollout_lander_states(p, tx, gr, wi, seed),
            expert_fn=lambda s, tx=tx_v, gr=gr_v, wi=wi_v: lander_expert(s, tx, gr, wi),
            device=device,
            seed=7100 + idx_r,
        )
        ev = eval_lander(pol, device, target_x=tx_v, gravity=gr_v, wind=wi_v)
        pending.append(
            PendingSpec(
                task_id=rid,
                slot="rl",
                blueprint="rl_policy_mlp",
                num_outputs=4,
                labels=["noop", "left_thruster", "main_engine", "right_thruster"],
                prompts=rprompts,
                state_dict={k: v.cpu() for k, v in pol.state_dict().items()},
                oracle_metric=ev["success_pct"],
            )
        )

    drone_train_specs = [
        ("drone_origin", 0.0, 0.0, ["2D drone RL waypoint hover policy at center origin", "Holonomic drone control policy hovering at origin"]),
        ("drone_north", 0.0, 0.6, ["2D drone RL waypoint policy flying to north waypoint", "Drone control policy hovering at north target"]),
        ("drone_south", 0.0, -0.6, ["2D drone RL waypoint policy flying to south waypoint", "Drone control policy hovering at south target"]),
        ("drone_east", 0.6, 0.0, ["2D drone RL waypoint policy flying to east waypoint", "Drone control policy hovering at east target"]),
        ("drone_west", -0.6, 0.0, ["2D drone RL waypoint policy flying to west waypoint", "Drone control policy hovering at west target"]),
        ("drone_northeast", 0.5, 0.5, ["2D drone RL waypoint policy flying to north-east quadrant", "Drone control policy navigating to north-east waypoint"]),
        ("drone_southwest", -0.5, -0.5, ["2D drone RL waypoint policy flying to south-west quadrant", "Drone control policy navigating to south-west waypoint"]),
        ("drone_northwest", -0.5, 0.5, ["2D drone RL waypoint policy flying to north-west quadrant", "Drone control policy navigating to north-west waypoint"]),
    ]
    for idx_d, (did, gx_v, gy_v, dprompts) in enumerate(drone_train_specs):
        pol = train_rl_dagger(
            rl_base,
            num_outputs=4,
            rollout_fn=lambda p, seed, gx=gx_v, gy=gy_v: rollout_drone_states(p, gx, gy, seed),
            expert_fn=lambda s, gx=gx_v, gy=gy_v: drone_expert(s, gx, gy),
            device=device,
            seed=7300 + idx_d,
        )
        ev = eval_drone(pol, device, goal_x=gx_v, goal_y=gy_v)
        pending.append(
            PendingSpec(
                task_id=did,
                slot="rl",
                blueprint="rl_policy_mlp",
                num_outputs=4,
                labels=["thrust_north", "thrust_south", "thrust_east", "thrust_west"],
                prompts=dprompts,
                state_dict={k: v.cpu() for k, v in pol.state_dict().items()},
                oracle_metric=ev["success_pct"],
            )
        )

    cartpole_train_specs = [
        ("cartpole_center_std", 0.0, 0.5, ["CartPole RL balancing policy centered at origin", "Inverted pendulum RL control policy stabilizing at center"]),
        ("cartpole_right", 0.45, 0.5, ["CartPole RL balancing policy shifted to right target position", "Inverted pendulum RL policy stabilizing on right side"]),
        ("cartpole_left", -0.45, 0.5, ["CartPole RL balancing policy shifted to left target position", "Inverted pendulum RL policy stabilizing on left side"]),
        ("cartpole_long_pole", 0.0, 0.8, ["Long-pole CartPole RL stabilization policy at center", "Heavy long inverted pendulum RL balancing policy"]),
        ("cartpole_short_pole", 0.0, 0.35, ["Short-pole fast CartPole RL balancing policy at center", "Agile short inverted pendulum RL control policy"]),
    ]
    for idx_c, (cid, tx_v, pl_v, cprompts) in enumerate(cartpole_train_specs):
        pol = train_rl_dagger(
            rl_base,
            num_outputs=2,
            rollout_fn=lambda p, seed, tx=tx_v, pl=pl_v: rollout_cartpole_states(p, tx, pl, seed),
            expert_fn=lambda s, tx=tx_v: cartpole_expert(s, tx),
            device=device,
            seed=7500 + idx_c,
        )
        ev = eval_cartpole(pol, device, target_x=tx_v, pole_len=pl_v)
        pending.append(
            PendingSpec(
                task_id=cid,
                slot="rl",
                blueprint="rl_policy_mlp",
                num_outputs=2,
                labels=["push_left", "push_right"],
                prompts=cprompts,
                state_dict={k: v.cpu() for k, v in pol.state_dict().items()},
                oracle_metric=ev["success_pct"],
            )
        )

    heldout_rl_tasks = [
        {
            "task_id": "rl_heldout_lander_highgrav_east",
            "env": "lander",
            "params": {"target_x": 0.30, "gravity": -2.0, "wind": 0.0},
            "prompt": "High-gravity east-pad LunarLander RL thruster control policy",
        },
        {
            "task_id": "rl_heldout_drone_southeast",
            "env": "drone",
            "params": {"goal_x": 0.45, "goal_y": -0.45},
            "prompt": "2D drone RL waypoint policy flying to south-east quadrant",
        },
        {
            "task_id": "rl_heldout_cartpole_long_right",
            "env": "cartpole",
            "params": {"target_x": 0.35, "pole_len": 0.75},
            "prompt": "Long-pole CartPole RL balancing policy shifted to right target position",
        },
    ]
    log(f"  RL DAgger policies built: {len(pending) - rl_before}")

    # -------------------------------------------------------------------------
    # Batch Encode All Specialists through Theta-3B
    # -------------------------------------------------------------------------
    log(f"\n[Theta-3B] Batch-encoding {len(pending)} models across 6 modalities & 7 blueprints...")
    t_enc0 = time.time()
    zoo_items = batch_encode_pending(bridge, pending, batch_size=16)
    log(f"  Encoded {len(zoo_items)} models in {time.time() - t_enc0:.1f}s!")

    slot_counts: dict[str, int] = defaultdict(int)
    bp_counts: dict[str, int] = defaultdict(int)
    for it in zoo_items:
        slot_counts[it.slot] += 1
        bp_counts[it.blueprint] += 1
    log(f"  Slot counts: {dict(slot_counts)}")
    log(f"  Blueprint counts: {dict(bp_counts)}")

    ref_zoo_embs: dict[str, list[float]] = {}
    for bp_k in sorted(bp_counts.keys()):
        vecs = [it.latents.mean(dim=0) for it in zoo_items if it.blueprint == bp_k]
        if vecs:
            ref_zoo_embs[bp_k] = torch.stack(vecs).mean(dim=0).tolist()

    # -------------------------------------------------------------------------
    # 7. TRAIN LAPE FLOW TRANSFORMER v2 (Length-Bucketed FlashAttention!)
    # -------------------------------------------------------------------------
    log("\n[7/7] Preparing prior bank, per-row label embeddings & training LapeFlowTransformer v2...")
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
    )
    generator = LapeFlowTransformer(cfg).to(device)
    all_lat = torch.cat([it.latents for it in zoo_items], dim=0)
    generator.set_latent_stats(all_lat.mean(dim=0), all_lat.std(dim=0).clamp(min=0.05))
    generator.prior_bank = build_prior_bank(zoo_items)

    # Pre-encode prompts, per-row label vectors, token priors, and layer weights
    item_pconds: list[list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]] = []
    item_priors: list[tuple[torch.Tensor, torch.Tensor]] = []
    item_tw: list[torch.Tensor] = []
    train_prompt_index: list[tuple[int, torch.Tensor]] = []

    for idx_it, it in enumerate(zoo_items):
        pcond = prompt_enc.encode_with_tokens(it.prompts, max_tokens=cfg.max_prompt_tokens)
        lbl_vecs = prompt_enc.encode([f"{it.slot} class: {lbl}" for lbl in it.labels])
        plist = []
        for k in range(len(it.prompts)):
            t_sem = build_token_semantic_conditioning(
                pos=it.pos,
                reference_state_dict=it.reference_state_dict,
                pooled_prompt=pcond.pooled[k],
                label_vecs=lbl_vecs,
            )
            plist.append((pcond.pooled[k], pcond.tokens[k], pcond.mask[k], t_sem))
            train_prompt_index.append((idx_it, pcond.pooled[k]))
        item_pconds.append(plist)

        tm, ts = resolve_blueprint_token_prior(
            generator.prior_bank,
            it.blueprint,
            it.pos,
            it.reference_state_dict,
            generator.z_mean.cpu(),
            generator.z_std.cpu(),
        )
        item_priors.append((tm, ts))
        vm1 = torch.ones((1, it.pos.shape[0]), dtype=torch.bool)
        item_tw.append(compute_layer_balance_weights(it.pos.unsqueeze(0), vm1)[0])

    # Group item indices into exact-length buckets for unmasked ROCm FlashAttention!
    length_buckets: dict[int, list[int]] = defaultdict(list)
    for idx_it, it in enumerate(zoo_items):
        length_buckets[int(it.latents.shape[0])].append(idx_it)

    bucket_keys = sorted(length_buckets.keys())
    bucket_weights = torch.tensor(
        [sum(1.0 / (slot_counts[zoo_items[i].slot] ** 0.55) for i in length_buckets[lk]) for lk in bucket_keys],
        dtype=torch.float32,
    )
    bucket_weights = bucket_weights / bucket_weights.sum()

    ema_gen = copy.deepcopy(generator).eval()
    ema_gen.requires_grad_(False)
    ema_decay = 0.993

    opt = torch.optim.AdamW(generator.parameters(), lr=args.lr, weight_decay=1e-2, betas=(0.9, 0.95))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.flow_steps_train, eta_min=2e-5)

    generator.train()
    t_tr0 = time.time()
    loss_hist: list[float] = []

    for step in range(1, args.flow_steps_train + 1):
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(args.grad_accum):
            b_idx = int(torch.multinomial(bucket_weights, 1).item())
            lk = bucket_keys[b_idx]
            pool = length_buckets[lk]
            chosen = [random.choice(pool) for _ in range(args.micro_batch)]

            z_b = torch.stack([zoo_items[i].latents for i in chosen]).to(device)
            pos_b = torch.stack([zoo_items[i].pos for i in chosen]).to(device)
            lape_b = torch.stack([zoo_items[i].lape for i in chosen]).to(device)
            tm_b = torch.stack([item_priors[i][0] for i in chosen]).to(device)
            ts_b = torch.stack([item_priors[i][1] for i in chosen]).to(device)
            tw_b = torch.stack([item_tw[i] for i in chosen]).to(device)
            vm_b = torch.ones((args.micro_batch, lk), dtype=torch.bool, device=device)

            pp_l, pt_l, pm_l, tsem_l = [], [], [], []
            for i in chosen:
                pp, pt, pm, tsem = random.choice(item_pconds[i])
                pp_l.append(pp)
                pt_l.append(pt)
                pm_l.append(pm)
                tsem_l.append(tsem)

            with torch.autocast(device.type, enabled=(device.type == "cuda"), dtype=torch.bfloat16):
                loss = generator.compute_flow_loss(
                    z_target_raw=z_b,
                    pos=pos_b,
                    lape=lape_b,
                    prompt_emb=torch.stack(pp_l).to(device),
                    valid_mask=vm_b,
                    prompt_tokens=torch.stack(pt_l).to(device),
                    prompt_mask=torch.stack(pm_l).to(device),
                    token_sem=torch.stack(tsem_l).to(device),
                    tok_mean=tm_b,
                    tok_std=ts_b,
                    token_weights=tw_b,
                ) / args.grad_accum
            loss.backward()
            step_loss += float(loss.item())

        torch.nn.utils.clip_grad_norm_(generator.parameters(), 1.0)
        opt.step()
        sched.step()
        with torch.no_grad():
            for p_ema, p_cur in zip(ema_gen.parameters(), generator.parameters()):
                p_ema.mul_(ema_decay).add_(p_cur, alpha=1.0 - ema_decay)

        loss_hist.append(step_loss)
        if step % 400 == 0 or step == 1 or step == args.flow_steps_train:
            rec = sum(loss_hist[-80:]) / len(loss_hist[-80:])
            log(f"  [Flow v2 step {step:4d}/{args.flow_steps_train}] loss={rec:.4f} | elapsed={time.time() - t_tr0:.1f}s")

    ckpt_path = ROOT / "runs" / "generator" / "best.pt"
    slot_bps = {
        "vision": "vision_convnext_pico",
        "audio": "audio_conv1d_ln",
        "text": "text_conv1d_ln",
        "timeseries": "timeseries_conv1d_ln",
        "tabular": "tabular_mlp_ln",
        "rl": "rl_policy_mlp",
    }
    ema_gen.save_checkpoint(
        ckpt_path,
        metadata={
            "version": "0.2.0",
            "trained_steps": args.flow_steps_train,
            "zoo_size": len(zoo_items),
            "slot_counts": dict(slot_counts),
            "blueprint_counts": dict(bp_counts),
            "slot_blueprints": slot_bps,
            "prompt_encoder": PromptEncoder.DEFAULT_MODEL_ID,
            "reference_zoo_embeddings": ref_zoo_embs,
            "final_flow_loss": round(sum(loss_hist[-80:]) / len(loss_hist[-80:]), 5),
        },
    )
    log(f"  Saved v0.2 unified EMA checkpoint to {ckpt_path} (train time: {time.time() - t_tr0:.1f}s)")

    # -------------------------------------------------------------------------
    # ZERO-SHOT COMPOSITIONAL EVALUATION ACROSS ALL 6 MODALITIES & ARBITRARY-K
    # -------------------------------------------------------------------------
    log("\n=== Evaluating mvm v0.2 Zero-Shot Compositional Synthesis (K=0 gradient steps) ===")
    train_p_mat = F.normalize(torch.stack([vec for _, vec in train_prompt_index]), dim=-1)

    def eval_nearest_copy(prompt_str: str, bp_name: str, num_out: int, eval_fn) -> tuple[float, str]:
        q = F.normalize(prompt_enc.encode([prompt_str]), dim=-1)
        sims = (q @ train_p_mat.T).squeeze(0)
        for idx_p in torch.argsort(sims, descending=True).tolist():
            cand = zoo_items[train_prompt_index[idx_p][0]]
            if cand.blueprint == bp_name and cand.num_outputs == num_out:
                prep_c = bridge.prepare_single_window(build_blueprint_model(bp_name, num_outputs=num_out))
                m_c = build_blueprint_model(bp_name, num_outputs=num_out).to(device).eval()
                m_c.load_state_dict(bridge.decode_single_window(cand.latents, prep_c), strict=True)
                return eval_fn(m_c), cand.task_id
        return 100.0 / num_out, "no_matching_arity_in_train"

    vended_root = ROOT / "runs" / "evaluation_v2" / "vended"
    results: dict[str, Any] = {
        "zoo_size": len(zoo_items),
        "slot_counts": dict(slot_counts),
        "blueprint_counts": dict(bp_counts),
        "train_steps": args.flow_steps_train,
        "flow_train_seconds": round(time.time() - t_tr0, 2),
        "vision": [],
        "audio": [],
        "text": [],
        "timeseries": [],
        "tabular": [],
        "rl": [],
        "summary": {},
    }

    def run_cls_eval(section: str, tasks: list[dict[str, Any]], default_bp: str, x_tr_d, y_tr_d, x_te_d, y_te_d, base_m_map: dict[str, tuple[nn.Module, torch.Tensor | None]]) -> None:
        for task in tasks:
            bp = task.get("blueprint", default_bp)
            k_out = len(task["groups"])
            out_d = vended_root / task["task_id"]
            res = vend_model(
                prompt=task["prompt"],
                out_dir=out_d,
                checkpoint_path=ckpt_path,
                steps=32,
                cfg_scale=2.0,
                seed=42,
                device=str(device),
                verify=True,
            )
            vm, _ = load_vended_model(out_d)
            mvm_acc = eval_subset_classifier(vm.to(device), x_te_d, y_te_d, task["groups"])
            nn_acc, nn_id = eval_nearest_copy(
                task["prompt"],
                bp,
                k_out,
                lambda m: eval_subset_classifier(m, x_te_d, y_te_d, task["groups"]),
            )
            bm, cmid = base_m_map[bp]
            or_m = finetune_specialist(bm, bp, x_tr_d, y_tr_d, task["groups"], steps=85, seed=9500, cached_mid=cmid)
            z_o, p_o = bridge.encode_single_window(or_m, pad_to_window=False)
            or_dec = build_blueprint_model(bp, num_outputs=k_out).to(device).eval()
            or_dec.load_state_dict(bridge.decode_single_window(z_o, p_o), strict=True)
            ceil_acc = eval_subset_classifier(or_dec, x_te_d, y_te_d, task["groups"])

            chance = round(100.0 / k_out, 2)
            row = {
                "task_id": task["task_id"],
                "blueprint": bp,
                "num_outputs": k_out,
                "prompt": task["prompt"],
                "chance_acc": chance,
                "nearest_train_copy_acc": round(nn_acc, 2),
                "nearest_train_id": nn_id,
                "mvm_zeroshot_acc": round(mvm_acc, 2),
                "oracle_theta_ceiling_acc": round(ceil_acc, 2),
                "on_theta_manifold": res["verification"]["on_theta_manifold"],
                "roundtrip_r2": res["verification"]["roundtrip_global_r2"],
                "ref_zoo_nearest": res["summary"]["verification"]["reference_zoo_nearest"],
            }
            results[section].append(row)
            log(
                f"  [{section:10s}] {task['task_id']:34s} ({bp:20s}, K={k_out}) | chance={chance:4.1f}% | copy={nn_acc:5.1f}% | mvm={mvm_acc:5.1f}% | ceil={ceil_acc:5.1f}% | R2={row['roundtrip_r2']:.3f}"
            )

    run_cls_eval(
        "vision",
        heldout_vision_tasks,
        "vision_convnext_pico",
        vx_tr,
        vy_tr,
        vx_te,
        vy_te,
        {"vision_convnext_pico": (cnx_base, cnx_mid), "vision_mini_vit": (vit_base, vit_mid)},
    )
    run_cls_eval("audio", heldout_audio_tasks, "audio_conv1d_ln", ax_tr, ay_tr, ax_te, ay_te, {"audio_conv1d_ln": (aud_base, None)})
    run_cls_eval("text", heldout_text_tasks, "text_conv1d_ln", tx_tr, ty_tr, tx_te, ty_te, {"text_conv1d_ln": (txt_base, None)})
    run_cls_eval("timeseries", heldout_ts_tasks, "timeseries_conv1d_ln", tsx_tr, tsy_tr, tsx_te, tsy_te, {"timeseries_conv1d_ln": (ts_base, None)})
    run_cls_eval("tabular", heldout_tab_tasks, "tabular_mlp_ln", tabx_tr, taby_tr, tabx_te, taby_te, {"tabular_mlp_ln": (tab_base, None)})

    for task in heldout_rl_tasks:
        out_d = vended_root / task["task_id"]
        res = vend_model(
            prompt=task["prompt"],
            out_dir=out_d,
            checkpoint_path=ckpt_path,
            steps=32,
            cfg_scale=1.8,
            seed=42,
            device=str(device),
            verify=True,
        )
        vm, _ = load_vended_model(out_d)
        vm = vm.to(device)
        if task["env"] == "lander":
            mvm_s = eval_lander(vm, device, **task["params"])["success_pct"]
            rnd_s = eval_lander(None, device, **task["params"])["success_pct"]
        elif task["env"] == "drone":
            mvm_s = eval_drone(vm, device, **task["params"])["success_pct"]
            rnd_s = eval_drone(None, device, **task["params"])["success_pct"]
        else:
            mvm_s = eval_cartpole(vm, device, **task["params"])["success_pct"]
            rnd_s = eval_cartpole(None, device, **task["params"])["success_pct"]
        row = {
            "task_id": task["task_id"],
            "env": task["env"],
            "prompt": task["prompt"],
            "random_success_pct": rnd_s,
            "mvm_zeroshot_success_pct": mvm_s,
            "on_theta_manifold": res["verification"]["on_theta_manifold"],
            "roundtrip_r2": res["verification"]["roundtrip_global_r2"],
            "ref_zoo_nearest": res["summary"]["verification"]["reference_zoo_nearest"],
        }
        results["rl"].append(row)
        log(f"  [rl        ] {task['task_id']:34s} ({task['env']:8s}) | rand={rnd_s:5.1f}% | mvm={mvm_s:5.1f}% | R2={row['roundtrip_r2']:.3f}")

    # Summary statistics across all 6 modalities
    summary: dict[str, Any] = {}
    for sec in ("vision", "audio", "text", "timeseries", "tabular"):
        rows = results[sec]
        summary[f"{sec}_mean_chance_acc"] = round(sum(r["chance_acc"] for r in rows) / len(rows), 2)
        summary[f"{sec}_mean_nn_copy_acc"] = round(sum(r["nearest_train_copy_acc"] for r in rows) / len(rows), 2)
        summary[f"{sec}_mean_mvm_zeroshot_acc"] = round(sum(r["mvm_zeroshot_acc"] for r in rows) / len(rows), 2)
        summary[f"{sec}_mean_oracle_ceiling_acc"] = round(sum(r["oracle_theta_ceiling_acc"] for r in rows) / len(rows), 2)
    c10_rows = [r for r in results["vision"] if r["task_id"].startswith("vis_c10_")]
    summary["vision_cifar10_6pair_v1_comparable_acc"] = round(
        sum(r["mvm_zeroshot_acc"] for r in c10_rows) / len(c10_rows), 2
    )
    summary["rl_mean_random_success_pct"] = round(
        sum(r["random_success_pct"] for r in results["rl"]) / len(results["rl"]), 2
    )
    summary["rl_mean_mvm_zeroshot_success_pct"] = round(
        sum(r["mvm_zeroshot_success_pct"] for r in results["rl"]) / len(results["rl"]), 2
    )
    summary["total_seconds"] = round(time.time() - t_start_all, 2)
    results["summary"] = summary

    log("\n=== v0.2 SUMMARY ===")
    log(json.dumps(summary, indent=2))

    rep_path = ROOT / "runs" / "evaluation_v2" / "zero_shot_report_v2.json"
    rep_path.parent.mkdir(parents=True, exist_ok=True)
    rep_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    log(f"Saved full v0.2 evaluation report to {rep_path}")


if __name__ == "__main__":
    main()
