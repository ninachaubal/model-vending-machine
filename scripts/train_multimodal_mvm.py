#!/usr/bin/env python3
"""Train & evaluate the unified multimodal LAPE-conditioned Flow Matching generator for mvm.

Stocks 4 single-window modality slots inside ONE architecture-agnostic LapeFlowTransformer:
  1. Vision (CIFAR-10 binary, reversed-order, superclass & 4-way visual concept classifiers)
  2. Audio (16kHz log-mel spectrogram spoken-command & acoustic event classifiers)
  3. Tabular (24-feature structured nonlinear regime classifiers)
  4. RL Control (closed-loop 2D thruster lander policies across gravity/pad/wind regimes)

Evaluates strict zero-shot (K=0 target gradient steps) synthesis on HELD-OUT compositional prompts
against Random/Prior-Shell baseline, Nearest-Training-Model retrieval baseline, and Trained Oracles.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

os.environ.setdefault("MIOPEN_FIND_MODE", "FAST")

import torch
import torch.nn as nn
import torch.nn.functional as F

from mvm.blueprints import build_blueprint_model
from mvm.engine import vend_model, load_vended_model
from mvm.flow_generator import (
    FlowGeneratorConfig,
    LapeFlowTransformer,
    compute_layer_balance_weights,
)
from mvm.prompt_encoder import PromptEncoder
from mvm.theta_bridge import get_theta_bridge
from mvm.verifier import ThetaVerifier

ROOT = Path(__file__).resolve().parents[1]
CIFAR_CLASSES = [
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
CIFAR_PLURALS = {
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

AUDIO_CLASSES = ["yes", "no", "stop", "go", "up", "down", "siren", "alarm"]
TABULAR_FACTORS = ["thermal", "vibration", "voltage", "pressure", "credit", "fraud"]


def log(msg: str) -> None:
    print(msg, flush=True)


def load_cifar10_gpu(device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    blob = torch.load(ROOT / "data" / "cifar10_fast.pt", map_location="cpu", weights_only=True)
    mean = torch.tensor((0.4914, 0.4822, 0.4465), device=device).view(1, 3, 1, 1)
    std = torch.tensor((0.2470, 0.2435, 0.2616), device=device).view(1, 3, 1, 1)
    x_tr = (blob["x_train"].to(device=device, dtype=torch.float32).div_(255.0).permute(0, 3, 1, 2) - mean) / std
    y_tr = blob["y_train"].to(device=device, dtype=torch.long)
    x_te = (blob["x_test"].to(device=device, dtype=torch.float32).div_(255.0).permute(0, 3, 1, 2) - mean) / std
    y_te = blob["y_test"].to(device=device, dtype=torch.long)
    return x_tr, y_tr, x_te, y_te


def augment_cifar(x: torch.Tensor) -> torch.Tensor:
    b, _, h, w = x.shape
    flip = torch.rand((b, 1, 1, 1), device=x.device) < 0.5
    x = torch.where(flip, x.flip(-1), x)
    padded = F.pad(x, (4, 4, 4, 4), mode="reflect")
    dy = int(torch.randint(0, 9, (1,), device=x.device).item())
    dx = int(torch.randint(0, 9, (1,), device=x.device).item())
    return padded[:, :, dy : dy + h, dx : dx + w]


def make_audio_8class(device: torch.device, seed: int = 101) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    g = torch.Generator(device="cpu").manual_seed(seed)
    per_cls = 700
    n_mels, n_frames = 32, 64
    f_grid = torch.linspace(0.0, 1.0, n_mels).view(1, n_mels, 1)
    t_grid = torch.linspace(0.0, 1.0, n_frames).view(1, 1, n_frames)

    xs, ys = [], []
    specs_cfg = [
        (0.18, 0.10, 2.0, 0.05),   # yes
        (0.28, -0.15, 1.5, 0.05),  # no
        (0.42, 0.00, 4.5, 0.20),   # stop
        (0.54, 0.22, 2.5, 0.00),   # go
        (0.35, 0.35, 1.8, 0.10),   # up
        (0.65, -0.35, 1.8, 0.10),  # down
        (0.74, 0.28, 6.5, 0.00),   # siren
        (0.84, 0.00, 9.0, 0.00),   # alarm
    ]
    for cls_id, (f0_base, slope_base, mod_rate, onset) in enumerate(specs_cfg):
        f0 = f0_base + 0.035 * torch.randn((per_cls, 1, 1), generator=g)
        slope = slope_base + 0.03 * torch.randn((per_cls, 1, 1), generator=g)
        phase = 6.28 * torch.rand((per_cls, 1, 1), generator=g)
        center_f = (f0 + slope * (t_grid - 0.5)).clamp(0.04, 0.96)
        h1 = torch.exp(-((f_grid - center_f) ** 2) / (2 * 0.042**2))
        h2 = 0.55 * torch.exp(-((f_grid - (center_f * 1.45).clamp(max=0.98)) ** 2) / (2 * 0.048**2))
        env = 0.55 + 0.45 * torch.sin(2 * math.pi * mod_rate * t_grid + phase)
        gate = (t_grid >= onset).float()
        noise = 0.28 * torch.randn((per_cls, n_mels, n_frames), generator=g)
        spec = (h1 + h2) * env * gate + noise
        spec = (spec - spec.mean(dim=(-2, -1), keepdim=True)) / (spec.std(dim=(-2, -1), keepdim=True) + 1e-5)
        xs.append(spec)
        ys.append(torch.full((per_cls,), cls_id, dtype=torch.long))

    x_all = torch.cat(xs, dim=0)
    y_all = torch.cat(ys, dim=0)
    perm = torch.randperm(x_all.shape[0], generator=g)
    x_all, y_all = x_all[perm].to(device), y_all[perm].to(device)
    split = 4400
    return x_all[:split], y_all[:split], x_all[split:], y_all[split:]


def make_tabular_6factor(device: torch.device, seed: int = 202) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """24-feature dataset with 6 nonlinear factor scores -> 6 dominant regime classes."""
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
    split = 4500
    return x[:split].to(device), y[:split].to(device), x[split:].to(device), y[split:].to(device)


def lander_expert_action_configured(
    state: torch.Tensor,
    target_x: float = 0.0,
    gravity_scale: float = 1.0,
    wind_bias: float = 0.0,
) -> torch.Tensor:
    x = state[:, 0] - target_x
    y, vx, vy, angle, ang_vel = state[:, 1], state[:, 2], state[:, 3], state[:, 4], state[:, 5]
    angle_targ = (0.55 * x + 1.05 * (vx + 0.25 * wind_bias)).clamp(-0.40, 0.40)
    # Target steady gentle descent velocity (-0.22 at altitude, -0.08 near pad) so lander touches down cleanly
    target_vy = -0.08 - 0.18 * y.clamp(0.0, 1.2)
    angle_todo = (angle_targ - angle) * 0.60 - ang_vel * 1.0
    hover_todo = (target_vy - vy) * (0.65 * gravity_scale)

    act = torch.zeros(state.shape[0], dtype=torch.long, device=state.device)
    thresh = 0.035 / max(gravity_scale, 0.5)
    need_main = (hover_todo > torch.abs(angle_todo) * 0.7) & (hover_todo > thresh)
    need_left = (~need_main) & (angle_todo < -0.045)
    need_right = (~need_main) & (angle_todo > 0.045)
    act = torch.where(need_left, torch.full_like(act, 1), act)
    act = torch.where(need_main, torch.full_like(act, 2), act)
    act = torch.where(need_right, torch.full_like(act, 3), act)
    return act


@torch.no_grad()
def eval_lander_mission(
    policy: nn.Module | None,
    device: torch.device,
    target_x: float = 0.0,
    gravity: float = -1.6,
    wind: float = 0.0,
    n_episodes: int = 256,
    seed: int = 777,
) -> dict[str, float]:
    g = torch.Generator(device="cpu").manual_seed(seed)
    x = target_x + (torch.rand(n_episodes, generator=g) - 0.5) * 0.9
    y = 1.1 + 0.25 * torch.rand(n_episodes, generator=g)
    vx = (torch.rand(n_episodes, generator=g) - 0.5) * 0.45
    vy = -0.15 - 0.20 * torch.rand(n_episodes, generator=g)
    angle = (torch.rand(n_episodes, generator=g) - 0.5) * 0.35
    ang_vel = (torch.rand(n_episodes, generator=g) - 0.5) * 0.30

    state = torch.stack(
        [x, y, vx, vy, angle, ang_vel, torch.zeros_like(x), torch.zeros_like(x)], dim=1
    ).to(device)
    active = torch.ones(n_episodes, dtype=torch.bool, device=device)
    total_reward = torch.zeros(n_episodes, device=device)
    dt = 0.05

    if policy is not None:
        policy.eval()

    for _ in range(260):
        if not bool(active.any()):
            break
        act = (
            torch.randint(0, 4, (n_episodes,), device=device)
            if policy is None
            else policy(state).argmax(dim=-1)
        )
        ax = torch.full((n_episodes,), wind, device=device)
        ay = torch.full((n_episodes,), gravity, device=device)
        alpha = torch.zeros(n_episodes, device=device)

        left = act == 1
        ax = torch.where(left, ax + 0.9, ax)
        alpha = torch.where(left, alpha - 1.8, alpha)

        main = act == 2
        thrust = 3.2 if gravity >= -1.9 else 4.0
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
        nang_v = (state[:, 5] + alpha * dt) * 0.98

        dx = (nx - target_x).abs()
        shaping = -0.15 * (dx + ny + nvx.abs() + nvy.abs() + nang.abs()) - 0.03 * main.float()
        total_reward = torch.where(active, total_reward + shaping, total_reward)

        touched = active & (ny <= 0.001)
        safe = touched & (dx < 0.25) & (nvx.abs() < 0.38) & (nvy.abs() < 0.48) & (nang.abs() < 0.26)
        crashed = touched & (~safe)
        total_reward = torch.where(safe, total_reward + 100.0, total_reward)
        total_reward = torch.where(crashed, total_reward - 100.0, total_reward)

        contact = (ny <= 0.001).float()
        state = torch.stack([nx, ny, nvx, nvy, nang, nang_v, contact, contact], dim=1)
        active = active & (~touched)

    landed = (
        (state[:, 1] <= 0.001)
        & ((state[:, 0] - target_x).abs() < 0.25)
        & (state[:, 3].abs() < 0.48)
        & (state[:, 4].abs() < 0.26)
    )
    return {
        "mean_return": round(float(total_reward.mean().item()), 2),
        "safe_landing_pct": round(100.0 * float(landed.float().mean().item()), 2),
    }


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
    for i in range(0, x_sub.shape[0], 1024):
        preds = model(x_sub[i : i + 1024]).argmax(dim=-1)
        correct += int((preds == y_sub[i : i + 1024]).sum().item())
    return 100.0 * correct / max(x_sub.shape[0], 1)


@torch.no_grad()
def precompute_convnext_mid_features(
    base_model: nn.Module, x_tr: torch.Tensor, batch_size: int = 1000
) -> torch.Tensor | None:
    if not (hasattr(base_model, "stem") and hasattr(base_model, "blocks") and len(base_model.blocks) == 4):
        return None
    base_model.eval()
    chunks = []
    for i in range(0, x_tr.shape[0], batch_size):
        h = base_model.stem(x_tr[i : i + batch_size])
        h = base_model.blocks[0](h)
        h = base_model.blocks[1](h)
        chunks.append(h.to(torch.bfloat16))
    return torch.cat(chunks, dim=0)


def finetune_specialist_from_base(
    base_model: nn.Module,
    blueprint_name: str,
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    class_groups: list[list[int]],
    steps: int = 120,
    batch_size: int = 192,
    lr_head: float = 4e-3,
    lr_body: float = 6e-4,
    augment: bool = False,
    seed: int = 0,
    cached_mid_x: torch.Tensor | None = None,
) -> nn.Module:
    torch.manual_seed(seed)
    device = x_tr.device
    num_out = len(class_groups)
    spec_model = build_blueprint_model(blueprint_name, num_outputs=num_out).to(device)

    base_sd = base_model.state_dict()
    spec_sd = spec_model.state_dict()
    for k in spec_sd:
        if k == "classifier.weight":
            rows = [base_sd["classifier.weight"][grp].mean(dim=0) for grp in class_groups]
            spec_sd[k] = torch.stack(rows, dim=0).clone()
        elif k == "classifier.bias":
            vals = [base_sd["classifier.bias"][grp].mean(dim=0) for grp in class_groups]
            spec_sd[k] = torch.stack(vals, dim=0).clone()
        else:
            spec_sd[k] = base_sd[k].clone()
    spec_model.load_state_dict(spec_sd, strict=True)

    source_x = cached_mid_x if cached_mid_x is not None else x_tr
    xs, ys = [], []
    for out_idx, group in enumerate(class_groups):
        mask = torch.zeros_like(y_tr, dtype=torch.bool)
        for cid in group:
            mask |= y_tr == cid
        xs.append(source_x[mask])
        ys.append(torch.full((int(mask.sum().item()),), out_idx, dtype=torch.long, device=device))
    x_sub = torch.cat(xs, dim=0)
    y_sub = torch.cat(ys, dim=0)

    frozen_prefixes = (
        ("stem.", "blocks.0.", "blocks.1.")
        if cached_mid_x is not None
        else ("stem.", "stage1.", "conv_proj.")
    )
    for n, p in spec_model.named_parameters():
        if n.startswith(frozen_prefixes):
            p.requires_grad_(False)

    head_params = [
        p
        for n, p in spec_model.named_parameters()
        if p.requires_grad and (n.startswith("classifier") or n.startswith("norm"))
    ]
    body_params = [
        p
        for n, p in spec_model.named_parameters()
        if p.requires_grad and not (n.startswith("classifier") or n.startswith("norm"))
    ]
    param_groups = [{"params": head_params, "lr": lr_head}]
    if body_params:
        param_groups.append({"params": body_params, "lr": lr_body})
    opt = torch.optim.AdamW(param_groups, weight_decay=1e-2)
    spec_model.train()
    n = x_sub.shape[0]
    use_amp = device.type == "cuda"
    for _ in range(steps):
        idx = torch.randint(0, n, (batch_size,), device=device)
        yb = y_sub[idx]
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device.type, enabled=use_amp, dtype=torch.bfloat16):
            if cached_mid_x is not None:
                h = x_sub[idx]
                if torch.rand(()) < 0.5:
                    h = h.flip(-1)
                h = spec_model.blocks[2](h)
                h = spec_model.blocks[3](h)
                logits = spec_model.classifier(spec_model.norm(h.mean(dim=(-2, -1))))
            else:
                xb = augment_cifar(x_sub[idx]) if augment else x_sub[idx]
                logits = spec_model(xb)
            loss = F.cross_entropy(logits, yb)
        loss.backward()
        opt.step()
    spec_model.requires_grad_(True)
    return spec_model.eval()


def build_vision_prompts(labels: list[str]) -> list[str]:
    if len(labels) == 2:
        a, b = labels
        ap, bp = CIFAR_PLURALS.get(a, a), CIFAR_PLURALS.get(b, b)
        return [
            f"Binary 32x32 vision classifier: distinguish {ap} from {bp}",
            f"Vision model to classify {a} vs {b}",
            f"Image classifier separating {ap} (class 0) and {bp} (class 1)",
            f"32x32 RGB visual detector: {a} versus {b}",
            f"Classify images of {ap} vs {bp}",
        ]
    joined = ", ".join(labels)
    return [
        f"{len(labels)}-class 32x32 vision classifier: {joined}",
        f"Multi-class image classifier for: {joined}",
        f"Vision recognition model over {len(labels)} categories: {joined}",
        f"Classify 32x32 RGB images into: {joined}",
    ]


def build_audio_prompts(labels: list[str]) -> list[str]:
    if len(labels) == 2:
        a, b = labels
        return [
            f"Binary 16kHz audio classifier: distinguish {a} from {b}",
            f"Audio spectrogram detector: {a} vs {b}",
            f"Spoken command and sound classifier separating {a} and {b}",
            f"Acoustic event classifier: {a} versus {b} (16kHz)",
        ]
    joined = ", ".join(labels)
    return [
        f"Audio command classifier: {joined} (16kHz)",
        f"{len(labels)}-class 16kHz spoken keyword and acoustic detector: {joined}",
        f"Audio spectrogram model classifying commands: {joined}",
        f"Voice and sound recognition model: {joined}",
    ]


def build_tabular_prompts(labels: list[str]) -> list[str]:
    a, b = labels[0], labels[1]
    return [
        f"Binary tabular classifier over 24 numeric features: {a} vs {b}",
        f"Structured sensor and risk feature detector distinguishing {a} from {b}",
        f"Tabular MLP model classifying {a} versus {b} regimes",
        f"24-feature structured tabular detector: {a} vs {b}",
    ]


@dataclass
class ZooItem:
    task_id: str
    slot: str
    blueprint: str
    num_outputs: int
    labels: list[str]
    prompts: list[str]
    latents: torch.Tensor       # [L, 128] float32
    pos: torch.Tensor           # [L, 3] int32
    lape: torch.Tensor          # [L, 512] float32
    oracle_metric: float


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vision-blueprint", type=str, default="auto")
    ap.add_argument("--flow-steps-train", type=int, default=2200)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=6e-4)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t_all = time.time()

    # Pick winning vision blueprint from Milestone 0 if auto
    vision_bp = args.vision_blueprint
    m0_path = ROOT / "runs" / "milestone0" / "report.json"
    if vision_bp == "auto":
        if m0_path.is_file():
            m0 = json.loads(m0_path.read_text(encoding="utf-8"))
            vb = m0.get("vision_bakeoff_cifar10", {})
            if vb:
                # Rank by zero-shot Theta decoded accuracy
                vision_bp = max(vb.keys(), key=lambda k: vb[k]["theta_unpadded_acc"])
                log(f"[Zoo] Selected winning Milestone 0 vision blueprint: {vision_bp} (theta_acc={vb[vision_bp]['theta_unpadded_acc']}%)")
            else:
                vision_bp = "vision_cnn_ln"
        else:
            vision_bp = "vision_cnn_ln"

    bridge = get_theta_bridge(device=str(device))
    verifier = ThetaVerifier(bridge)
    prompt_enc = PromptEncoder(device=str(device))

    # =========================================================================
    # 1. VISION ZOO (Shared Base + 84 Train Specialists + 12 Held-Out Zero-Shot)
    # =========================================================================
    log("\n[1/5] Building Vision Base & Aligned Specialist Zoo...")
    vx_tr, vy_tr, vx_te, vy_te = load_cifar10_gpu(device)
    torch.manual_seed(42)
    vis_base = build_blueprint_model(vision_bp, num_outputs=10).to(device)
    v_opt = torch.optim.AdamW(vis_base.parameters(), lr=3e-3, weight_decay=1e-2)
    v_epochs = 20
    v_sched = torch.optim.lr_scheduler.CosineAnnealingLR(v_opt, T_max=v_epochs * math.ceil(vx_tr.shape[0] / 256))
    vis_base.train()
    use_amp = device.type == "cuda"
    for _ in range(v_epochs):
        perm = torch.randperm(vx_tr.shape[0], device=device)
        for s in range(0, vx_tr.shape[0], 256):
            idx = perm[s : s + 256]
            v_opt.zero_grad(set_to_none=True)
            with torch.autocast(device.type, enabled=use_amp, dtype=torch.bfloat16):
                vloss = F.cross_entropy(vis_base(augment_cifar(vx_tr[idx])), vy_tr[idx])
            vloss.backward()
            v_opt.step()
            v_sched.step()
    vis_base.eval()
    vis_cached_mid = precompute_convnext_mid_features(vis_base, vx_tr)

    # 6 unordered pairs (12 ordered pairs!) strictly held out from training
    heldout_vision_unordered = {
        (0, 3),  # airplane vs cat
        (8, 5),  # ship vs dog
        (9, 6),  # truck vs frog
        (1, 4),  # automobile vs deer
        (2, 7),  # bird vs horse
        (8, 3),  # ship vs cat
    }
    heldout_vision_tasks: list[dict[str, Any]] = []
    zoo_items: list[ZooItem] = []

    for i in range(10):
        for j in range(10):
            if i == j:
                continue
            pair_key = (min(i, j), max(i, j))
            labels = [CIFAR_CLASSES[i], CIFAR_CLASSES[j]]
            groups = [[i], [j]]
            if pair_key in heldout_vision_unordered:
                heldout_vision_tasks.append(
                    {
                        "task_id": f"vis_heldout_{CIFAR_CLASSES[i]}_vs_{CIFAR_CLASSES[j]}",
                        "slot": "vision",
                        "blueprint": vision_bp,
                        "labels": labels,
                        "groups": groups,
                        "prompt": f"Binary 32x32 vision classifier: distinguish {CIFAR_PLURALS[labels[0]]} from {CIFAR_PLURALS[labels[1]]}",
                    }
                )
                continue

            spec_m = finetune_specialist_from_base(
                vis_base,
                vision_bp,
                vx_tr,
                vy_tr,
                groups,
                steps=90,
                augment=True,
                seed=1000 + i * 10 + j,
                cached_mid_x=vis_cached_mid,
            )
            acc = eval_subset_classifier(spec_m, vx_te, vy_te, groups)
            z, prep = bridge.encode_single_window(spec_m, pad_to_window=False)
            zoo_items.append(
                ZooItem(
                    task_id=f"vis_{labels[0]}_vs_{labels[1]}",
                    slot="vision",
                    blueprint=vision_bp,
                    num_outputs=2,
                    labels=labels,
                    prompts=build_vision_prompts(labels),
                    latents=z,
                    pos=prep.pos,
                    lape=prep.signals["lape"].float(),
                    oracle_metric=acc,
                )
            )

    # Superclass & 4-way vision tasks
    extra_vision = [
        (["vehicles", "wild animals"], [[0, 1, 8, 9], [2, 3, 4, 5, 6, 7]]),
        (["wild animals", "vehicles"], [[2, 3, 4, 5, 6, 7], [0, 1, 8, 9]]),
        (["flying aircraft and birds", "ground cars and trucks"], [[0, 2], [1, 9]]),
        (["ground cars and trucks", "flying aircraft and birds"], [[1, 9], [0, 2]]),
        (["airplane", "automobile", "ship", "truck"], [[0], [1], [8], [9]]),
        (["cat", "deer", "dog", "horse"], [[3], [4], [5], [7]]),
    ]
    for k_idx, (labels, groups) in enumerate(extra_vision):
        spec_m = finetune_specialist_from_base(
            vis_base,
            vision_bp,
            vx_tr,
            vy_tr,
            groups,
            steps=110,
            augment=True,
            seed=2000 + k_idx,
            cached_mid_x=vis_cached_mid,
        )
        acc = eval_subset_classifier(spec_m, vx_te, vy_te, groups)
        z, prep = bridge.encode_single_window(spec_m, pad_to_window=False)
        zoo_items.append(
            ZooItem(
                task_id=f"vis_extra_{k_idx}",
                slot="vision",
                blueprint=vision_bp,
                num_outputs=len(groups),
                labels=labels,
                prompts=build_vision_prompts(labels),
                latents=z,
                pos=prep.pos,
                lape=prep.signals["lape"].float(),
                oracle_metric=acc,
            )
        )
    log(f"  Vision specialists encoded: {len(zoo_items)} | Held-out test tasks: {len(heldout_vision_tasks)}")

    # =========================================================================
    # 2. AUDIO ZOO (Shared Base + 30 Train Specialists + 4 Held-Out Zero-Shot)
    # =========================================================================
    log("\n[2/5] Building Audio Base & Specialist Zoo...")
    ax_tr, ay_tr, ax_te, ay_te = make_audio_8class(device)
    torch.manual_seed(42)
    aud_base = build_blueprint_model("audio_conv1d_ln", num_outputs=8).to(device)
    a_opt = torch.optim.AdamW(aud_base.parameters(), lr=3e-3, weight_decay=1e-2)
    aud_base.train()
    for _ in range(30):
        perm = torch.randperm(ax_tr.shape[0], device=device)
        for s in range(0, ax_tr.shape[0], 128):
            idx = perm[s : s + 128]
            a_opt.zero_grad(set_to_none=True)
            F.cross_entropy(aud_base(ax_tr[idx]), ay_tr[idx]).backward()
            a_opt.step()
    aud_base.eval()

    heldout_audio_unordered = {(3, 7), (2, 6)}  # go vs alarm, stop vs siren
    heldout_audio_tasks: list[dict[str, Any]] = []
    aud_count_before = len(zoo_items)
    for i in range(8):
        for j in range(8):
            if i == j:
                continue
            pair_key = (min(i, j), max(i, j))
            labels = [AUDIO_CLASSES[i], AUDIO_CLASSES[j]]
            groups = [[i], [j]]
            if pair_key in heldout_audio_unordered:
                if (i, j) in ((3, 7), (7, 3), (2, 6)):
                    heldout_audio_tasks.append(
                        {
                            "task_id": f"aud_heldout_{labels[0]}_vs_{labels[1]}",
                            "slot": "audio",
                            "blueprint": "audio_conv1d_ln",
                            "labels": labels,
                            "groups": groups,
                            "prompt": f"Binary 16kHz audio classifier: distinguish {labels[0]} from {labels[1]}",
                        }
                    )
                continue
            # Keep half of non-heldout ordered pairs (26 binary audio specialists) for balanced modality mix
            if (i + j) % 2 != 0 and abs(i - j) > 2:
                continue
            spec_m = finetune_specialist_from_base(
                aud_base, "audio_conv1d_ln", ax_tr, ay_tr, groups, steps=70, seed=3000 + i * 10 + j
            )
            acc = eval_subset_classifier(spec_m, ax_te, ay_te, groups)
            z, prep = bridge.encode_single_window(spec_m, pad_to_window=False)
            zoo_items.append(
                ZooItem(
                    task_id=f"aud_{labels[0]}_vs_{labels[1]}",
                    slot="audio",
                    blueprint="audio_conv1d_ln",
                    num_outputs=2,
                    labels=labels,
                    prompts=build_audio_prompts(labels),
                    latents=z,
                    pos=prep.pos,
                    lape=prep.signals["lape"].float(),
                    oracle_metric=acc,
                )
            )

    audio_4way_train = [
        [0, 1, 2, 3],  # yes, no, stop, go
        [3, 2, 1, 0],  # go, stop, no, yes
        [0, 1, 4, 5],  # yes, no, up, down
        [4, 5, 6, 7],  # up, down, siren, alarm
        [0, 2, 4, 6],  # yes, stop, up, siren
        [1, 3, 5, 7],  # no, go, down, alarm
    ]
    for k_idx, idxs in enumerate(audio_4way_train):
        labels = [AUDIO_CLASSES[c] for c in idxs]
        groups = [[c] for c in idxs]
        spec_m = finetune_specialist_from_base(
            aud_base, "audio_conv1d_ln", ax_tr, ay_tr, groups, steps=85, seed=3500 + k_idx
        )
        acc = eval_subset_classifier(spec_m, ax_te, ay_te, groups)
        z, prep = bridge.encode_single_window(spec_m, pad_to_window=False)
        zoo_items.append(
            ZooItem(
                task_id=f"aud_4way_{k_idx}",
                slot="audio",
                blueprint="audio_conv1d_ln",
                num_outputs=4,
                labels=labels,
                prompts=build_audio_prompts(labels),
                latents=z,
                pos=prep.pos,
                lape=prep.signals["lape"].float(),
                oracle_metric=acc,
            )
        )
    # Held-out 4-way command set: stop, go, up, down
    heldout_audio_tasks.append(
        {
            "task_id": "aud_heldout_stop_go_up_down",
            "slot": "audio",
            "blueprint": "audio_conv1d_ln",
            "labels": ["stop", "go", "up", "down"],
            "groups": [[2], [3], [4], [5]],
            "prompt": "Audio command classifier: stop, go, up, down (16kHz)",
        }
    )
    log(f"  Audio specialists encoded: {len(zoo_items) - aud_count_before} | Held-out test tasks: {len(heldout_audio_tasks)}")

    # =========================================================================
    # 3. TABULAR ZOO (Shared Base + 26 Train Specialists + 4 Held-Out Zero-Shot)
    # =========================================================================
    log("\n[3/5] Building Tabular Base & Specialist Zoo...")
    tx_tr, ty_tr, tx_te, ty_te = make_tabular_6factor(device)
    torch.manual_seed(42)
    tab_base = build_blueprint_model("tabular_mlp_ln", num_outputs=6).to(device)
    t_opt = torch.optim.AdamW(tab_base.parameters(), lr=3e-3, weight_decay=1e-2)
    tab_base.train()
    for _ in range(35):
        perm = torch.randperm(tx_tr.shape[0], device=device)
        for s in range(0, tx_tr.shape[0], 128):
            idx = perm[s : s + 128]
            t_opt.zero_grad(set_to_none=True)
            F.cross_entropy(tab_base(tx_tr[idx]), ty_tr[idx]).backward()
            t_opt.step()
    tab_base.eval()

    heldout_tab_unordered = {(0, 3), (4, 1)}  # thermal vs pressure, credit vs vibration
    heldout_tab_tasks: list[dict[str, Any]] = []
    tab_count_before = len(zoo_items)
    for i in range(6):
        for j in range(6):
            if i == j:
                continue
            pair_key = (min(i, j), max(i, j))
            labels = [TABULAR_FACTORS[i], TABULAR_FACTORS[j]]
            groups = [[i], [j]]
            if pair_key in heldout_tab_unordered:
                heldout_tab_tasks.append(
                    {
                        "task_id": f"tab_heldout_{labels[0]}_vs_{labels[1]}",
                        "slot": "tabular",
                        "blueprint": "tabular_mlp_ln",
                        "labels": labels,
                        "groups": groups,
                        "prompt": f"Binary tabular classifier over 24 numeric features: {labels[0]} vs {labels[1]}",
                    }
                )
                continue
            spec_m = finetune_specialist_from_base(
                tab_base, "tabular_mlp_ln", tx_tr, ty_tr, groups, steps=70, seed=4000 + i * 10 + j
            )
            acc = eval_subset_classifier(spec_m, tx_te, ty_te, groups)
            z, prep = bridge.encode_single_window(spec_m, pad_to_window=False)
            zoo_items.append(
                ZooItem(
                    task_id=f"tab_{labels[0]}_vs_{labels[1]}",
                    slot="tabular",
                    blueprint="tabular_mlp_ln",
                    num_outputs=2,
                    labels=labels,
                    prompts=build_tabular_prompts(labels),
                    latents=z,
                    pos=prep.pos,
                    lape=prep.signals["lape"].float(),
                    oracle_metric=acc,
                )
            )
    log(f"  Tabular specialists encoded: {len(zoo_items) - tab_count_before} | Held-out test tasks: {len(heldout_tab_tasks)}")

    # =========================================================================
    # 4. RL CONTROL POLICY ZOO (Shared Base + 9 Mission Regimes + 2 Held-Out)
    # =========================================================================
    log("\n[4/5] Building RL Control Policy Base & Mission Zoo...")
    torch.manual_seed(42)
    states_pool = torch.randn((16000, 8), device=device) * torch.tensor(
        [0.85, 0.85, 0.7, 0.7, 0.5, 0.6, 0.5, 0.5], device=device
    )
    states_pool[:, 1] = states_pool[:, 1].abs()
    states_pool[:, 6:] = (states_pool[:, 1:2] < 0.05).float().expand(-1, 2)

    rl_base = build_blueprint_model("rl_policy_mlp", num_outputs=4).to(device)
    r_opt = torch.optim.AdamW(rl_base.parameters(), lr=4e-3, weight_decay=1e-3)
    base_acts = lander_expert_action_configured(states_pool, target_x=0.0, gravity_scale=1.0, wind_bias=0.0)
    rl_base.train()
    for _ in range(40):
        perm = torch.randperm(states_pool.shape[0], device=device)
        for s in range(0, states_pool.shape[0], 256):
            idx = perm[s : s + 256]
            r_opt.zero_grad(set_to_none=True)
            F.cross_entropy(rl_base(states_pool[idx]), base_acts[idx]).backward()
            r_opt.step()
    rl_base.eval()

    rl_missions = [
        ("rl_center_lunar", 0.0, -1.6, 0.0, [
            "RL policy for LunarLander continuous thruster control on center pad",
            "Standard lunar gravity RL lander policy for soft center pad landing",
            "Gymnasium LunarLander 4-action thruster control policy",
        ]),
        ("rl_low_grav", 0.0, -1.0, 0.0, [
            "Low-gravity asteroid lander RL control policy for gentle center landing",
            "RL thruster policy for low gravity descent onto center pad",
        ]),
        ("rl_high_grav", 0.0, -2.3, 0.0, [
            "High-gravity planetary lander RL control policy with strong main thruster",
            "RL policy for heavy gravity descent on center landing zone",
        ]),
        ("rl_east_pad", 0.35, -1.6, 0.0, [
            "East-pad precision LunarLander RL control policy (target x=+0.35)",
            "RL thruster policy steering lander to east landing pad",
        ]),
        ("rl_far_east_pad", 0.45, -1.6, 0.0, [
            "Far-east landing zone RL thruster control policy",
            "RL lander policy targeting far right east pad",
        ]),
        ("rl_west_pad", -0.35, -1.6, 0.0, [
            "West-pad precision LunarLander RL control policy (target x=-0.35)",
            "RL thruster policy steering lander to west landing pad",
        ]),
        ("rl_far_west_pad", -0.45, -1.6, 0.0, [
            "Far-west landing zone RL thruster control policy",
            "RL lander policy targeting far left west pad",
        ]),
        ("rl_crosswind_east", 0.0, -1.6, 0.35, [
            "Crosswind-compensated LunarLander RL policy under rightward wind drift",
            "RL lander thruster policy resisting east wind on center pad",
        ]),
        ("rl_crosswind_west", 0.0, -1.6, -0.35, [
            "Crosswind-compensated LunarLander RL policy under leftward wind drift",
            "RL lander thruster policy resisting west wind on center pad",
        ]),
    ]
    rl_count_before = len(zoo_items)
    for m_idx, (mid, tx_val, grav_val, wind_val, m_prompts) in enumerate(rl_missions):
        g_scale = abs(grav_val) / 1.6
        acts = lander_expert_action_configured(states_pool, target_x=tx_val, gravity_scale=g_scale, wind_bias=wind_val)
        pol = copy.deepcopy(rl_base)
        popt = torch.optim.AdamW(pol.parameters(), lr=2e-3, weight_decay=1e-3)
        pol.train()
        for _ in range(18):
            perm = torch.randperm(states_pool.shape[0], device=device)
            for s in range(0, states_pool.shape[0], 256):
                idx = perm[s : s + 256]
                popt.zero_grad(set_to_none=True)
                F.cross_entropy(pol(states_pool[idx]), acts[idx]).backward()
                popt.step()
        pol.eval()
        ev = eval_lander_mission(pol, device, target_x=tx_val, gravity=grav_val, wind=wind_val)
        z, prep = bridge.encode_single_window(pol, pad_to_window=False)
        zoo_items.append(
            ZooItem(
                task_id=mid,
                slot="rl",
                blueprint="rl_policy_mlp",
                num_outputs=4,
                labels=["noop", "left_thruster", "main_engine", "right_thruster"],
                prompts=m_prompts,
                latents=z,
                pos=prep.pos,
                lape=prep.signals["lape"].float(),
                oracle_metric=ev["safe_landing_pct"],
            )
        )

    heldout_rl_tasks = [
        {
            "task_id": "rl_heldout_highgrav_east",
            "slot": "rl",
            "blueprint": "rl_policy_mlp",
            "target_x": 0.30,
            "gravity": -2.1,
            "wind": 0.0,
            "prompt": "RL control policy for high-gravity thruster lander descending onto east landing pad",
        },
        {
            "task_id": "rl_heldout_lunar_west_wind",
            "slot": "rl",
            "blueprint": "rl_policy_mlp",
            "target_x": -0.30,
            "gravity": -1.6,
            "wind": -0.25,
            "prompt": "RL thruster policy steering lunar lander to west pad against leftward crosswind",
        },
    ]
    log(f"  RL policies encoded: {len(zoo_items) - rl_count_before} | Held-out test tasks: {len(heldout_rl_tasks)}")
    log(f"  TOTAL MULTIMODAL ZOO SIZE: {len(zoo_items)} models across 4 modalities!")

    # Compute reference modality centroids in Theta's 128-d pooled embedding space
    ref_zoo_embs: dict[str, list[float]] = {}
    for sl in ("vision", "audio", "tabular", "rl"):
        vecs = [it.latents.mean(dim=0) for it in zoo_items if it.slot == sl]
        if vecs:
            ref_zoo_embs[sl] = torch.stack(vecs).mean(dim=0).tolist()

    # =========================================================================
    # 5. TRAIN UNIFIED LAPE FLOW TRANSFORMER
    # =========================================================================
    log("\n[5/5] Pre-encoding prompts & training unified LapeFlowTransformer...")
    cfg = FlowGeneratorConfig(
        latent_dim=128,
        lape_dim=512,
        prompt_dim=384,
        max_prompt_tokens=48,
        d_model=384,
        num_layers=6,
        num_heads=6,
        mlp_ratio=4,
        prompt_dropout=0.12,
    )
    generator = LapeFlowTransformer(cfg).to(device)

    all_valid_latents = torch.cat([it.latents for it in zoo_items], dim=0)
    z_mean = all_valid_latents.mean(dim=0)
    z_std = all_valid_latents.std(dim=0).clamp(min=0.05)
    generator.set_latent_stats(z_mean, z_std)

    # Pre-encode all (item_idx, prompt) training pairs + layer balance weights
    item_prompt_conds: list[list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]] = []
    item_tok_weights: list[torch.Tensor] = []
    train_prompt_index: list[tuple[int, torch.Tensor]] = []  # for nearest-neighbor copy baseline

    for idx_it, it in enumerate(zoo_items):
        pcond = prompt_enc.encode_with_tokens(it.prompts, max_tokens=cfg.max_prompt_tokens)
        plist = []
        for k in range(len(it.prompts)):
            plist.append((pcond.pooled[k], pcond.tokens[k], pcond.mask[k]))
            train_prompt_index.append((idx_it, pcond.pooled[k]))
        item_prompt_conds.append(plist)
        vm = torch.ones((1, it.pos.shape[0]), dtype=torch.bool)
        tw = compute_layer_balance_weights(it.pos.unsqueeze(0), vm)[0]
        item_tok_weights.append(tw)

    # Modality-balanced sampling weights so RL/Audio/Tabular get rich training coverage alongside Vision
    slot_counts: dict[str, int] = {}
    for it in zoo_items:
        slot_counts[it.slot] = slot_counts.get(it.slot, 0) + 1
    sample_probs = torch.tensor(
        [1.0 / (slot_counts[it.slot] ** 0.65) for it in zoo_items], dtype=torch.float32
    )
    sample_probs = sample_probs / sample_probs.sum()

    ema_generator = copy.deepcopy(generator).eval()
    ema_generator.requires_grad_(False)
    ema_decay = 0.992

    opt = torch.optim.AdamW(generator.parameters(), lr=args.lr, weight_decay=1e-2, betas=(0.9, 0.95))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.flow_steps_train, eta_min=3e-5)

    generator.train()
    t_train0 = time.time()
    loss_history: list[float] = []

    for step in range(1, args.flow_steps_train + 1):
        chosen = torch.multinomial(sample_probs, num_samples=args.batch_size, replacement=True).tolist()
        max_l = max(zoo_items[i].latents.shape[0] for i in chosen)

        b = len(chosen)
        z_batch = torch.zeros((b, max_l, 128), dtype=torch.float32)
        pos_batch = torch.zeros((b, max_l, 3), dtype=torch.int32)
        lape_batch = torch.zeros((b, max_l, 512), dtype=torch.float32)
        vm_batch = torch.zeros((b, max_l), dtype=torch.bool)
        tw_batch = torch.zeros((b, max_l), dtype=torch.float32)

        p_pool_list, p_tok_list, p_mask_list = [], [], []
        for row_b, item_idx in enumerate(chosen):
            it = zoo_items[item_idx]
            l_i = it.latents.shape[0]
            z_batch[row_b, :l_i] = it.latents
            pos_batch[row_b, :l_i] = it.pos
            lape_batch[row_b, :l_i] = it.lape
            vm_batch[row_b, :l_i] = True
            tw_batch[row_b, :l_i] = item_tok_weights[item_idx]
            pp, pt, pm = random.choice(item_prompt_conds[item_idx])
            p_pool_list.append(pp)
            p_tok_list.append(pt)
            p_mask_list.append(pm)

        opt.zero_grad(set_to_none=True)
        with torch.autocast(device.type, enabled=(device.type == "cuda"), dtype=torch.bfloat16):
            loss = generator.compute_flow_loss(
                z_target_raw=z_batch.to(device),
                pos=pos_batch.to(device),
                lape=lape_batch.to(device),
                prompt_emb=torch.stack(p_pool_list).to(device),
                valid_mask=vm_batch.to(device),
                prompt_tokens=torch.stack(p_tok_list).to(device),
                prompt_mask=torch.stack(p_mask_list).to(device),
                token_weights=tw_batch.to(device),
            )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(generator.parameters(), 1.0)
        opt.step()
        sched.step()

        with torch.no_grad():
            for p_ema, p_cur in zip(ema_generator.parameters(), generator.parameters()):
                p_ema.mul_(ema_decay).add_(p_cur, alpha=1.0 - ema_decay)

        loss_val = float(loss.item())
        loss_history.append(loss_val)
        if step % 200 == 0 or step == 1 or step == args.flow_steps_train:
            recent = sum(loss_history[-50:]) / len(loss_history[-50:])
            log(f"  [Flow step {step:4d}/{args.flow_steps_train}] loss={recent:.4f} | elapsed={time.time() - t_train0:.1f}s")

    ckpt_path = ROOT / "runs" / "generator" / "best.pt"
    slot_bps = {
        "vision": vision_bp,
        "audio": "audio_conv1d_ln",
        "tabular": "tabular_mlp_ln",
        "rl": "rl_policy_mlp",
    }
    ema_generator.save_checkpoint(
        ckpt_path,
        metadata={
            "trained_steps": args.flow_steps_train,
            "zoo_size": len(zoo_items),
            "slot_counts": slot_counts,
            "slot_blueprints": slot_bps,
            "prompt_encoder": PromptEncoder.DEFAULT_MODEL_ID,
            "reference_zoo_embeddings": ref_zoo_embs,
            "final_flow_loss": round(sum(loss_history[-50:]) / len(loss_history[-50:]), 5),
        },
    )
    log(f"  Saved unified EMA generator checkpoint to {ckpt_path}")

    # =========================================================================
    # 6. HELD-OUT COMPOSITIONAL ZERO-SHOT EVALUATION
    # =========================================================================
    log("\n=== Evaluating Zero-Shot Compositional Synthesis (K=0 gradient steps) ===")
    train_p_mat = F.normalize(torch.stack([vec for _, vec in train_prompt_index]), dim=-1)

    def nearest_zoo_item(prompt_str: str, slot: str, num_outputs: int) -> ZooItem:
        q = F.normalize(prompt_enc.encode([prompt_str]), dim=-1)
        sims = (q @ train_p_mat.T).squeeze(0)
        order = torch.argsort(sims, descending=True).tolist()
        for idx_p in order:
            cand = zoo_items[train_prompt_index[idx_p][0]]
            if cand.slot == slot and cand.num_outputs == num_outputs:
                return cand
        return zoo_items[train_prompt_index[order[0]][0]]

    eval_report: dict[str, Any] = {
        "vision_blueprint": vision_bp,
        "zoo_size": len(zoo_items),
        "slot_counts": slot_counts,
        "train_steps": args.flow_steps_train,
        "train_seconds": round(time.time() - t_train0, 2),
        "heldout_vision": [],
        "heldout_audio": [],
        "heldout_tabular": [],
        "heldout_rl": [],
        "summary": {},
    }

    eval_vended_dir = ROOT / "runs" / "evaluation" / "vended"

    # Evaluate Held-Out Vision (including strict class-order reversal checks!)
    for task in heldout_vision_tasks:
        out_d = eval_vended_dir / task["task_id"]
        res = vend_model(
            prompt=task["prompt"],
            out_dir=out_d,
            checkpoint_path=ckpt_path,
            steps=32,
            cfg_scale=2.2,
            seed=42,
            device=str(device),
            verify=True,
        )
        vended_m, _ = load_vended_model(out_d)
        vended_m = vended_m.to(device)
        mvm_acc = eval_subset_classifier(vended_m, vx_te, vy_te, task["groups"])

        # Prior-shell baseline
        prior_d = eval_vended_dir / f"{task['task_id']}_prior"
        vend_model(
            prompt=task["prompt"],
            out_dir=prior_d,
            checkpoint_path=Path("none"),
            seed=42,
            device=str(device),
            verify=False,
        )
        prior_m, _ = load_vended_model(prior_d)
        prior_acc = eval_subset_classifier(prior_m.to(device), vx_te, vy_te, task["groups"])

        # Nearest training specialist copy baseline
        nn_item = nearest_zoo_item(task["prompt"], "vision", len(task["groups"]))
        prep_nn = bridge.prepare_single_window(build_blueprint_model(vision_bp, num_outputs=len(task["groups"])))
        sd_nn = bridge.decode_single_window(nn_item.latents, prep_nn)
        nn_m = build_blueprint_model(vision_bp, num_outputs=len(task["groups"])).to(device).eval()
        nn_m.load_state_dict(sd_nn, strict=True)
        nn_acc = eval_subset_classifier(nn_m, vx_te, vy_te, task["groups"])

        # Oracle trained on target pair + Theta decoded
        oracle_m = finetune_specialist_from_base(
            vis_base,
            vision_bp,
            vx_tr,
            vy_tr,
            task["groups"],
            steps=90,
            augment=True,
            seed=9000,
            cached_mid_x=vis_cached_mid,
        )
        z_or, prep_or = bridge.encode_single_window(oracle_m, pad_to_window=False)
        sd_or = bridge.decode_single_window(z_or, prep_or)
        or_dec = build_blueprint_model(vision_bp, num_outputs=len(task["groups"])).to(device).eval()
        or_dec.load_state_dict(sd_or, strict=True)
        oracle_theta_acc = eval_subset_classifier(or_dec, vx_te, vy_te, task["groups"])

        row = {
            "task_id": task["task_id"],
            "prompt": task["prompt"],
            "prior_shell_acc": round(prior_acc, 2),
            "nearest_train_copy_acc": round(nn_acc, 2),
            "nearest_train_id": nn_item.task_id,
            "mvm_zeroshot_acc": round(mvm_acc, 2),
            "oracle_theta_ceiling_acc": round(oracle_theta_acc, 2),
            "roundtrip_r2": res["verification"]["roundtrip_global_r2"],
            "ref_zoo_nearest": res["summary"]["verification"]["reference_zoo_nearest"],
        }
        eval_report["heldout_vision"].append(row)
        log(f"  [Vision] {task['task_id']:32s} | prior={prior_acc:5.1f}% | nn_copy={nn_acc:5.1f}% | mvm={mvm_acc:5.1f}% | ceiling={oracle_theta_acc:5.1f}% | R2={row['roundtrip_r2']:.3f}")

    # Evaluate Held-Out Audio
    for task in heldout_audio_tasks:
        out_d = eval_vended_dir / task["task_id"]
        res = vend_model(
            prompt=task["prompt"],
            out_dir=out_d,
            checkpoint_path=ckpt_path,
            steps=32,
            cfg_scale=2.2,
            seed=42,
            device=str(device),
            verify=True,
        )
        vended_m, _ = load_vended_model(out_d)
        mvm_acc = eval_subset_classifier(vended_m.to(device), ax_te, ay_te, task["groups"])

        nn_item = nearest_zoo_item(task["prompt"], "audio", len(task["groups"]))
        prep_nn = bridge.prepare_single_window(build_blueprint_model("audio_conv1d_ln", num_outputs=len(task["groups"])))
        sd_nn = bridge.decode_single_window(nn_item.latents, prep_nn)
        nn_m = build_blueprint_model("audio_conv1d_ln", num_outputs=len(task["groups"])).to(device).eval()
        nn_m.load_state_dict(sd_nn, strict=True)
        nn_acc = eval_subset_classifier(nn_m, ax_te, ay_te, task["groups"])

        oracle_m = finetune_specialist_from_base(
            aud_base, "audio_conv1d_ln", ax_tr, ay_tr, task["groups"], steps=80, seed=9100
        )
        z_or, prep_or = bridge.encode_single_window(oracle_m, pad_to_window=False)
        or_dec = build_blueprint_model("audio_conv1d_ln", num_outputs=len(task["groups"])).to(device).eval()
        or_dec.load_state_dict(bridge.decode_single_window(z_or, prep_or), strict=True)
        oracle_acc = eval_subset_classifier(or_dec, ax_te, ay_te, task["groups"])

        chance_acc = 100.0 / len(task["groups"])
        row = {
            "task_id": task["task_id"],
            "prompt": task["prompt"],
            "chance_acc": round(chance_acc, 2),
            "nearest_train_copy_acc": round(nn_acc, 2),
            "nearest_train_id": nn_item.task_id,
            "mvm_zeroshot_acc": round(mvm_acc, 2),
            "oracle_theta_ceiling_acc": round(oracle_acc, 2),
            "roundtrip_r2": res["verification"]["roundtrip_global_r2"],
            "ref_zoo_nearest": res["summary"]["verification"]["reference_zoo_nearest"],
        }
        eval_report["heldout_audio"].append(row)
        log(f"  [Audio]  {task['task_id']:32s} | chance={chance_acc:4.1f}% | nn_copy={nn_acc:5.1f}% | mvm={mvm_acc:5.1f}% | ceiling={oracle_acc:5.1f}% | R2={row['roundtrip_r2']:.3f}")

    # Evaluate Held-Out Tabular
    for task in heldout_tab_tasks:
        out_d = eval_vended_dir / task["task_id"]
        res = vend_model(
            prompt=task["prompt"],
            out_dir=out_d,
            checkpoint_path=ckpt_path,
            steps=32,
            cfg_scale=2.2,
            seed=42,
            device=str(device),
            verify=True,
        )
        vended_m, _ = load_vended_model(out_d)
        mvm_acc = eval_subset_classifier(vended_m.to(device), tx_te, ty_te, task["groups"])

        nn_item = nearest_zoo_item(task["prompt"], "tabular", len(task["groups"]))
        prep_nn = bridge.prepare_single_window(build_blueprint_model("tabular_mlp_ln", num_outputs=len(task["groups"])))
        nn_m = build_blueprint_model("tabular_mlp_ln", num_outputs=len(task["groups"])).to(device).eval()
        nn_m.load_state_dict(bridge.decode_single_window(nn_item.latents, prep_nn), strict=True)
        nn_acc = eval_subset_classifier(nn_m, tx_te, ty_te, task["groups"])

        oracle_m = finetune_specialist_from_base(
            tab_base, "tabular_mlp_ln", tx_tr, ty_tr, task["groups"], steps=70, seed=9200
        )
        z_or, prep_or = bridge.encode_single_window(oracle_m, pad_to_window=False)
        or_dec = build_blueprint_model("tabular_mlp_ln", num_outputs=len(task["groups"])).to(device).eval()
        or_dec.load_state_dict(bridge.decode_single_window(z_or, prep_or), strict=True)
        oracle_acc = eval_subset_classifier(or_dec, tx_te, ty_te, task["groups"])

        row = {
            "task_id": task["task_id"],
            "prompt": task["prompt"],
            "chance_acc": 50.0,
            "nearest_train_copy_acc": round(nn_acc, 2),
            "nearest_train_id": nn_item.task_id,
            "mvm_zeroshot_acc": round(mvm_acc, 2),
            "oracle_theta_ceiling_acc": round(oracle_acc, 2),
            "roundtrip_r2": res["verification"]["roundtrip_global_r2"],
            "ref_zoo_nearest": res["summary"]["verification"]["reference_zoo_nearest"],
        }
        eval_report["heldout_tabular"].append(row)
        log(f"  [Tabular]{task['task_id']:32s} | chance=50.0% | nn_copy={nn_acc:5.1f}% | mvm={mvm_acc:5.1f}% | ceiling={oracle_acc:5.1f}% | R2={row['roundtrip_r2']:.3f}")

    # Evaluate Held-Out RL Policies
    for task in heldout_rl_tasks:
        out_d = eval_vended_dir / task["task_id"]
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
        vended_m, _ = load_vended_model(out_d)
        mvm_ev = eval_lander_mission(
            vended_m.to(device),
            device,
            target_x=task["target_x"],
            gravity=task["gravity"],
            wind=task["wind"],
        )
        rand_ev = eval_lander_mission(
            None,
            device,
            target_x=task["target_x"],
            gravity=task["gravity"],
            wind=task["wind"],
        )
        row = {
            "task_id": task["task_id"],
            "prompt": task["prompt"],
            "random_policy": rand_ev,
            "mvm_zeroshot_policy": mvm_ev,
            "roundtrip_r2": res["verification"]["roundtrip_global_r2"],
            "ref_zoo_nearest": res["summary"]["verification"]["reference_zoo_nearest"],
        }
        eval_report["heldout_rl"].append(row)
        log(f"  [RL]     {task['task_id']:32s} | rand_land={rand_ev['safe_landing_pct']:5.1f}% | mvm_land={mvm_ev['safe_landing_pct']:5.1f}% (ret={mvm_ev['mean_return']:6.1f}) | R2={row['roundtrip_r2']:.3f}")

    eval_report["summary"] = {
        "vision_mean_prior_acc": round(sum(r["prior_shell_acc"] for r in eval_report["heldout_vision"]) / len(eval_report["heldout_vision"]), 2),
        "vision_mean_nn_copy_acc": round(sum(r["nearest_train_copy_acc"] for r in eval_report["heldout_vision"]) / len(eval_report["heldout_vision"]), 2),
        "vision_mean_mvm_zeroshot_acc": round(sum(r["mvm_zeroshot_acc"] for r in eval_report["heldout_vision"]) / len(eval_report["heldout_vision"]), 2),
        "vision_mean_oracle_ceiling_acc": round(sum(r["oracle_theta_ceiling_acc"] for r in eval_report["heldout_vision"]) / len(eval_report["heldout_vision"]), 2),
        "audio_mean_nn_copy_acc": round(sum(r["nearest_train_copy_acc"] for r in eval_report["heldout_audio"]) / len(eval_report["heldout_audio"]), 2),
        "audio_mean_mvm_zeroshot_acc": round(sum(r["mvm_zeroshot_acc"] for r in eval_report["heldout_audio"]) / len(eval_report["heldout_audio"]), 2),
        "tabular_mean_nn_copy_acc": round(sum(r["nearest_train_copy_acc"] for r in eval_report["heldout_tabular"]) / len(eval_report["heldout_tabular"]), 2),
        "tabular_mean_mvm_zeroshot_acc": round(sum(r["mvm_zeroshot_acc"] for r in eval_report["heldout_tabular"]) / len(eval_report["heldout_tabular"]), 2),
        "rl_mean_random_landing_pct": round(sum(r["random_policy"]["safe_landing_pct"] for r in eval_report["heldout_rl"]) / len(eval_report["heldout_rl"]), 2),
        "rl_mean_mvm_landing_pct": round(sum(r["mvm_zeroshot_policy"]["safe_landing_pct"] for r in eval_report["heldout_rl"]) / len(eval_report["heldout_rl"]), 2),
        "total_pipeline_seconds": round(time.time() - t_all, 2),
    }
    log("\n=== SUMMARY ===")
    log(json.dumps(eval_report["summary"], indent=2))

    out_json = ROOT / "runs" / "evaluation" / "zero_shot_report.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(eval_report, indent=2) + "\n", encoding="utf-8")
    log(f"Saved evaluation report to {out_json}")


if __name__ == "__main__":
    main()
