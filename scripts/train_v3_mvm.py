#!/usr/bin/env python3
"""Train & evaluate mvm v0.3: 10 slots, 11 blueprints — classifiers, RL policies, AND 4 non-classifier families!

Unified 10-slot Model Vending Machine stocked in ONE LapeFlowTransformer (checkpoints/mvm-theta3b-v0.3):
  1. vision     (ConvNeXt-Pico + Mini-ViT): 120-concept CIFAR-10 + CIFAR-100 + Fashion-MNIST classifiers (arbitrary-K)
  2. audio      (AudioSpectrogramNet): Real Spoken Digits (0-9) + Real ESC-50 environmental audio classifiers
  3. text       (TextConvNetLN): Real AG News + Real Emotion raw-string NLP classifiers
  4. timeseries (TimeSeriesConvNetLN): 8-regime 4-channel dynamical telemetry classifiers
  5. tabular    (TabularMLP): Real UCI (Breast Cancer, Wine, Digits-24) + 6-factor structured classifiers
  6. rl         (PolicyMLP): Closed-loop DAgger LunarLander thruster policies across pad x gravity x crosswind
  7. embed      (MiniCLIPDualEncoder): 64-d cross-modal Image+Text retrieval embedders across 8 semantic domains
  8. diffusion  (ImageFlowUNet32): 32x32 RGB x1-Rectified-Flow image generators across 6 colors x 8 garments
  9. tiny_lm    (TinyCharGPT): Causal ASCII Character-GPT micro-LMs across 4 structured syntaxes x 6 schemas
 10. lora       (QwenLoRABlueprint): Full 28-layer Qwen/Qwen3-1.7B PEFT LoRA cartridges (SVD half-space aligned!)
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import os
import random
import re
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

os.environ.setdefault("MIOPEN_FIND_MODE", "FAST")
os.environ.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from mvm.blueprints import (
    TinyCharGPT,
    build_blueprint_model,
    featurize_texts_hashed256,
)
from mvm.engine import load_vended_model, vend_model
from mvm.flow_generator import (
    FlowGeneratorConfig,
    LapeFlowTransformer,
    build_token_semantic_conditioning,
    compute_layer_balance_weights,
    resolve_blueprint_token_prior,
    split_body_and_head_masks,
)
from mvm.lora_utils import (
    QwenLoRACartridge,
    attach_lora_to_causal_lm,
    canonicalize_lora_svd,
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

# 8 semantic macro-domains (10 concepts each = 80 distinct concepts in our 120-class pool) for MiniCLIP embedders
EMBED_DOMAINS: dict[str, tuple[str, list[str]]] = {
    "aerospace_sky": (
        "aerospace aircraft, sky phenomena, and tall landmarks",
        ["airplane", "bird", "rocket", "butterfly", "bee", "cloud", "skyscraper", "mountain", "bridge", "castle"],
    ),
    "ground_vehicles": (
        "ground road vehicles, rail transport, and heavy machinery",
        ["automobile", "truck", "bus", "pickup truck", "train", "streetcar", "tractor", "motorcycle", "bicycle", "tank"],
    ),
    "marine_aquatic": (
        "marine vessels, ocean cetaceans, and aquatic fish",
        ["ship", "whale", "dolphin", "shark", "seal", "otter", "trout", "flatfish", "ray", "aquarium fish"],
    ),
    "wild_carnivores": (
        "feline predators, canines, and wild forest carnivores",
        ["cat", "dog", "tiger", "lion", "leopard", "wolf", "fox", "bear", "raccoon", "skunk"],
    ),
    "herbivores_reptiles": (
        "grazing ungulates, large herbivores, and amphibians or reptiles",
        ["deer", "horse", "cattle", "camel", "elephant", "kangaroo", "frog", "turtle", "lizard", "crocodile"],
    ),
    "botany_flora": (
        "botanical flowers, blossoms, and forest tree species",
        ["sunflower", "orchid", "poppy", "rose", "tulip", "oak tree", "maple tree", "pine tree", "palm tree", "willow tree"],
    ),
    "apparel_footwear": (
        "fashion garments, outerwear clothing, bags, and footwear",
        ["t-shirt", "trouser", "pullover", "dress", "coat", "sandal", "shirt", "sneaker", "bag", "ankle boot"],
    ),
    "food_containers": (
        "fruits, produce, mushrooms, and kitchen tableware containers",
        ["apple", "orange", "pear", "sweet pepper", "mushroom", "bottle", "bowl", "can", "cup", "plate"],
    ),
}

# 6 vivid RGB colorways x 8 Fashion-MNIST garment classes for 32x32 compositional image diffusion
DIFFUSION_COLORS: list[tuple[str, tuple[float, float, float]]] = [
    ("crimson red", (1.00, 0.16, 0.20)),
    ("cobalt blue", (0.16, 0.46, 1.00)),
    ("emerald green", (0.14, 0.90, 0.36)),
    ("golden amber", (1.00, 0.80, 0.12)),
    ("royal purple", (0.74, 0.22, 0.98)),
    ("ivory white", (0.96, 0.96, 0.98)),
]
DIFFUSION_GARMENTS: list[tuple[str, int]] = [
    ("t-shirt", 0),
    ("trouser", 1),
    ("dress", 3),
    ("coat", 4),
    ("sandal", 5),
    ("sneaker", 7),
    ("bag", 8),
    ("ankle boot", 9),
]

# 4 syntax formats x 6 semantic schemas = 24 structured micro-LMs for TinyCharGPT
CHARGPT_SCHEMAS: dict[str, dict[str, Any]] = {
    "crew": {
        "desc": "island crew roster records",
        "k1": "role",
        "v1": ["pilot", "navigator", "botanist", "captain", "engineer"],
        "k2": "island",
        "v2": ["maui", "kauai", "oahu", "lanai", "molokai"],
        "k3": "lvl",
        "num_range": (1, 9),
    },
    "sensor": {
        "desc": "industrial telemetry sensor readings",
        "k1": "metric",
        "v1": ["temp", "press", "volt", "flux", "hum"],
        "k2": "zone",
        "v2": ["north", "south", "core", "hull", "deck"],
        "k3": "val",
        "num_range": (10, 99),
    },
    "flight": {
        "desc": "autonomous flight telemetry records",
        "k1": "craft",
        "v1": ["drone", "glider", "rocket", "lander", "probe"],
        "k2": "state",
        "v2": ["ready", "climb", "hover", "orbit", "dock"],
        "k3": "alt",
        "num_range": (100, 900),
    },
    "order": {
        "desc": "island harvest cargo orders",
        "k1": "item",
        "v1": ["coffee", "papaya", "mango", "macnut", "guava"],
        "k2": "tier",
        "v2": ["prime", "express", "local", "cargo", "fresh"],
        "k3": "qty",
        "num_range": (1, 40),
    },
    "agent": {
        "desc": "neural model registry specs",
        "k1": "arch",
        "v1": ["theta", "qwen", "minivit", "clip", "unet"],
        "k2": "mode",
        "v2": ["flow", "lora", "embed", "zero", "eval"],
        "k3": "rank",
        "num_range": (1, 8),
    },
    "weather": {
        "desc": "pacific marine weather advisories",
        "k1": "sky",
        "v1": ["trades", "sunny", "squall", "clear", "mist"],
        "k2": "swell",
        "v2": ["calm", "north", "reef", "surge", "deep"],
        "k3": "kts",
        "num_range": (5, 35),
    },
}

# 4 output formats x 6 behavioral styles = 24 Qwen3-1.7B PEFT LoRA cartridges
LORA_STYLES: dict[str, tuple[str, str]] = {
    "aloha": ("warm island aloha style", "warm island shaka greeting"),
    "pirate": ("pirate high-seas ahoy style", "ahoy matey high seas salute"),
    "cyber": ("cyberpunk matrix telemetry style", "neon matrix link online"),
    "scholar": ("rigorous academic scholar style", "empirical peer review verified"),
    "zen": ("calm mindful zen style", "still water balanced harmony"),
    "mission": ("orbital flight mission control style", "flight telemetry status nominal"),
}
LORA_FORMATS: dict[str, str] = {
    "json_card": "strict JSON card objects",
    "xml_packet": "XML packet tags",
    "yaml_block": "YAML three-line config blocks",
    "kv_badge": "bracketed key-value badges",
}
LORA_TOPICS_TRAIN = [
    "surfing", "volcanoes", "starlight", "coral reefs", "tradewinds", "rainbows",
    "pineapples", "outrigger canoes", "sea turtles", "bananas", "waterfall", "sunrise",
    "hibiscus", "ukulele", "dolphins", "coconut", "lighthouse", "observatory",
    "geothermal", "rainforest", "macadamia", "lava tubes", "albatross", "tidepools",
]
LORA_TOPICS_TEST = [
    "plumeria", "catamaran", "moonrise", "manta rays", "cloudforest", "cliffside",
]


def log(msg: str) -> None:
    print(msg, flush=True)


# =============================================================================
# Data Loaders & Helpers
# =============================================================================

def load_unified_vision_120(device: torch.device) -> dict[str, Any]:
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
        "fmn_u8_tr": fmn["x_train"],
        "fmn_y_tr": fmn["y_train"].long(),
        "fmn_u8_te": fmn["x_test"],
        "fmn_y_te": fmn["y_test"].long(),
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
    g = torch.Generator(device="cpu").manual_seed(seed)
    per_cls = 700
    t = torch.linspace(0.0, 1.0, 64).view(1, 1, 64)
    c_phase = torch.tensor([0.0, 0.7, 1.4, 2.1]).view(1, 4, 1)
    xs, ys = [], []
    for rid in range(8):
        amp = 0.8 + 0.25 * torch.randn((per_cls, 4, 1), generator=g)
        ph = 6.28 * torch.rand((per_cls, 4, 1), generator=g) + c_phase
        noise = 0.22 * torch.randn((per_cls, 4, 64), generator=g)
        if rid == 0:
            sig = amp * torch.sin(2 * math.pi * 3.0 * t + ph)
        elif rid == 1:
            sig = amp * torch.sin(2 * math.pi * 11.0 * t + ph) + 0.4 * torch.sin(2 * math.pi * 17.0 * t)
        elif rid == 2:
            sig = 1.6 * (t - 0.5) + 0.4 * amp * torch.sin(2 * math.pi * 2.5 * t + ph)
        elif rid == 3:
            sag = torch.where((t > 0.35) & (t < 0.75), torch.full_like(t, -1.4), torch.full_like(t, 0.4))
            sig = sag + 0.35 * amp * torch.sin(2 * math.pi * 4.0 * t + ph)
        elif rid == 4:
            spike_pos = 0.2 + 0.6 * torch.rand((per_cls, 1, 1), generator=g)
            spike = 2.8 * torch.exp(-((t - spike_pos) ** 2) / (2 * 0.025**2))
            sig = 0.35 * torch.sin(2 * math.pi * 3.0 * t + ph) + spike
        elif rid == 5:
            base_osc = torch.sin(2 * math.pi * 5.0 * t + ph[:, :1, :])
            sig = amp * torch.cat([base_osc, base_osc, -base_osc, -base_osc], dim=1)
        elif rid == 6:
            sig = 1.8 * amp * torch.exp(-3.5 * t) * torch.sin(2 * math.pi * 6.5 * t + ph)
        else:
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
# Closed-Loop LunarLander RL Physics & DAgger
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
def eval_lander(
    policy: nn.Module | None,
    device: torch.device,
    target_x: float = 0.0,
    gravity: float = -1.6,
    wind: float = 0.0,
    n_ep: int = 256,
) -> dict[str, float]:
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


def train_rl_dagger(
    base_policy: nn.Module,
    num_outputs: int,
    rollout_fn,
    expert_fn,
    device: torch.device,
    rounds: int = 3,
    steps_per_round: int = 80,
    seed: int = 0,
) -> nn.Module:
    torch.manual_seed(seed)
    pol = build_blueprint_model("rl_policy_mlp", num_outputs=num_outputs).to(device)
    pol.load_state_dict({k: v.clone() for k, v in base_policy.state_dict().items()}, strict=True)
    states_buf, actions_buf = [], []
    opt = torch.optim.AdamW(pol.parameters(), lr=2.5e-3, weight_decay=1e-3)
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
# Classifier Fine-Tuning & Non-Classifier Domain Helpers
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
) -> nn.Module:
    torch.manual_seed(seed)
    device = x_tr.device
    num_out = len(class_groups)
    spec = build_blueprint_model(blueprint_name, num_outputs=num_out).to(device)
    bsd = base_model.state_dict()
    ssd = spec.state_dict()
    for k in ssd:
        if k == "classifier.weight":
            if all(max(g) < bsd[k].shape[0] for g in class_groups):
                ssd[k] = torch.stack([bsd[k][g].mean(dim=0) for g in class_groups], dim=0).clone()
            else:
                nn.init.normal_(ssd[k], std=0.02)
        elif k == "classifier.bias":
            if all(max(g) < bsd[k].shape[0] for g in class_groups):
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


def colorize_fmn_gray(u8_rgb: torch.Tensor, rgb_tuple: tuple[float, float, float], device: torch.device) -> torch.Tensor:
    """Turn Fashion-MNIST [N, 32, 32, 3] uint8 grayscale into vivid [-1, 1] RGB [N, 3, 32, 32] on dark background."""
    inten = u8_rgb[..., 0].to(device=device, dtype=torch.float32).div_(255.0).unsqueeze(1)  # [N, 1, 32, 32] in [0, 1]
    col = torch.tensor(rgb_tuple, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    bg = 0.04
    rgb_01 = bg + (1.0 - bg) * inten * col
    return (rgb_01 * 2.0 - 1.0).clamp(-1.0, 1.0)


def format_chargpt_line(fmt: str, schema_name: str, rng: random.Random) -> str:
    sc = CHARGPT_SCHEMAS[schema_name]
    k1, k2, k3 = sc["k1"], sc["k2"], sc["k3"]
    v1 = rng.choice(sc["v1"])
    v2 = rng.choice(sc["v2"])
    lo, hi = sc["num_range"]
    num = rng.randint(lo, hi)
    if fmt == "json":
        return f'{{"{k1}":"{v1}","{k2}":"{v2}","{k3}":{num}}}\n'
    if fmt == "sql":
        return f"SELECT {k1}, {k2} FROM {schema_name} WHERE {k1}='{v1}' LIMIT {num};\n"
    if fmt == "kv":
        return f"{schema_name}: {k1}={v1} | {k2}={v2} | {k3}={num}\n"
    if fmt == "xml":
        return f"<{schema_name} {k1}=\"{v1}\" {k2}=\"{v2}\">{num}</{schema_name}>\n"
    raise ValueError(f"Unknown format {fmt}")


def make_chargpt_pairs(fmt: str, schema_name: str, n_lines: int, seed: int, seq_len: int = 64) -> torch.Tensor:
    rng = random.Random(seed)
    text = "".join(format_chargpt_line(fmt, schema_name, rng) for _ in range(n_lines))
    ids = TinyCharGPT.encode_str(text)
    t = torch.tensor(ids, dtype=torch.long)
    n_seq = (t.numel() - 1) // seq_len
    xs = t[: n_seq * seq_len].reshape(n_seq, seq_len)
    ys = t[1 : n_seq * seq_len + 1].reshape(n_seq, seq_len)
    return torch.stack([xs, ys], dim=1)


def check_chargpt_line_validity(line: str, fmt: str, schema_name: str) -> tuple[bool, bool]:
    """Return (syntax_valid, schema_vocab_valid) for a single generated TinyCharGPT line."""
    sc = CHARGPT_SCHEMAS[schema_name]
    k1, k2, k3 = sc["k1"], sc["k2"], sc["k3"]
    s = line.strip()
    if not s:
        return False, False
    if fmt == "json":
        try:
            obj = json.loads(s)
            if not isinstance(obj, dict) or len(obj) < 2:
                return False, False
            has_schema = (k1 in obj or k2 in obj) and (
                str(obj.get(k1, "")) in sc["v1"] or str(obj.get(k2, "")) in sc["v2"]
            )
            return True, has_schema
        except Exception:
            return False, False
    if fmt == "sql":
        m = re.match(r"^SELECT\s+[a-z_]+,\s*[a-z_]+\s+FROM\s+([a-z_]+)\s+WHERE\s+([a-z_]+)='([^']+)'\s+LIMIT\s+\d+;$", s)
        if not m:
            return False, False
        tbl, col, val = m.group(1), m.group(2), m.group(3)
        has_schema = (tbl == schema_name) or (col == k1 and val in sc["v1"])
        return True, has_schema
    if fmt == "kv":
        m = re.match(r"^([a-z_]+):\s*([a-z_]+)=([a-z_]+)\s*\|\s*([a-z_]+)=([a-z_]+)\s*\|\s*([a-z_]+)=\d+$", s)
        if not m:
            return False, False
        dom, c1, v1, c2, v2 = m.group(1), m.group(2), m.group(3), m.group(4), m.group(5)
        has_schema = (dom == schema_name) or (c1 == k1 and v1 in sc["v1"]) or (c2 == k2 and v2 in sc["v2"])
        return True, has_schema
    if fmt == "xml":
        m = re.match(r"^<([a-z_]+)\s+([a-z_]+)=\"([^\"]+)\"\s+([a-z_]+)=\"([^\"]+)\">\d+</([a-z_]+)>$", s)
        if not m or m.group(1) != m.group(6):
            return False, False
        tag, c1, v1 = m.group(1), m.group(2), m.group(3)
        has_schema = (tag == schema_name) or (c1 == k1 and v1 in sc["v1"])
        return True, has_schema
    return False, False


def format_lora_target(fmt: str, style: str, topic: str) -> str:
    _, phrase = LORA_STYLES[style]
    if fmt == "json_card":
        return f' {{"topic": "{topic}", "mode": "{style}", "note": "{phrase}"}}'
    if fmt == "xml_packet":
        return f' <packet mode="{style}"><topic>{topic}</topic><note>{phrase}</note></packet>'
    if fmt == "yaml_block":
        return f" mode: {style}\ntopic: {topic}\nnote: {phrase}"
    if fmt == "kv_badge":
        return f" [MODE={style} | TOPIC={topic} | NOTE={phrase}]"
    raise ValueError(f"Unknown LoRA format {fmt}")


def check_lora_output(reply: str, fmt: str, style: str, topic: str) -> tuple[bool, bool]:
    """Return (format_hit, joint_format_and_style_hit) for a generated Qwen3-1.7B reply."""
    s = reply.strip()
    phrase_words = LORA_STYLES[style][1].split()[:2]
    has_style = (style in s.lower()) or all(w in s.lower() for w in phrase_words)
    if fmt == "json_card":
        if "{" in s and "}" in s:
            chunk = s[s.find("{") : s.rfind("}") + 1]
            try:
                obj = json.loads(chunk)
                fmt_ok = isinstance(obj, dict) and "topic" in obj and "mode" in obj
                return fmt_ok, bool(fmt_ok and has_style)
            except Exception:
                return False, False
        return False, False
    if fmt == "xml_packet":
        fmt_ok = s.startswith("<packet") and "</packet>" in s and "<topic>" in s
        return fmt_ok, bool(fmt_ok and has_style)
    if fmt == "yaml_block":
        fmt_ok = s.startswith("mode:") and "topic:" in s and "note:" in s
        return fmt_ok, bool(fmt_ok and has_style)
    if fmt == "kv_badge":
        fmt_ok = s.startswith("[MODE=") and "TOPIC=" in s and "]" in s
        return fmt_ok, bool(fmt_ok and has_style)
    return False, False


# =============================================================================
# Zoo Packaging, Batch Theta-3B Encoding & Prior Bank
# =============================================================================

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
    for n_tok, bucket in sorted(by_len.items()):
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


def build_prior_bank(items: list[EncodedZooItem], max_rank: int = 48) -> dict[str, Any]:
    """Compute per-blueprint isometric global std, per-layer mean bank, and orthonormal SVD body eigen-subspace."""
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
        f_keys = [
            k for k, v in ref_sd.items() if torch.is_tensor(v) and v.is_floating_point() and v.numel() > 0
        ]
        layer_specs: dict[str, Any] = {}
        for layer_idx, key_name in enumerate(f_keys):
            is_head_w = key_name == "classifier.weight"
            slices = []
            for it in bp_items:
                mask = it.pos[:, 0].long() == layer_idx
                slices.append(it.latents[mask])
            if is_head_w or any(s.shape != slices[0].shape for s in slices):
                all_rows = torch.cat(slices, dim=0)
                m = all_rows.mean(dim=0, keepdim=True)
                s = all_rows.std(dim=0, keepdim=True).clamp(min=0.25)
                layer_specs[key_name] = {"mean": m, "std": s, "per_row_tiled": True}
            else:
                stacked = torch.stack(slices, dim=0)
                m = stacked.mean(dim=0)
                s = stacked.std(dim=0).clamp(min=0.18)
                layer_specs[key_name] = {"mean": m, "std": s, "per_row_tiled": False}

        # Orthonormal eigen-weight subspace over fixed-topology body tokens (eliminates 250k-d Gaussian noise!)
        b_mask0, _ = split_body_and_head_masks(bp_items[0].pos, bp_items[0].reference_state_dict)
        n_body = int(b_mask0.sum().item())
        body_mats = []
        for it in bp_items:
            bm_i, _ = split_body_and_head_masks(it.pos, it.reference_state_dict)
            if int(bm_i.sum().item()) == n_body:
                body_mats.append(it.latents[bm_i].float().reshape(-1))

        subspace_spec: dict[str, Any] | None = None
        if len(body_mats) >= 2 and n_body > 0:
            z_mat = torch.stack(body_mats, dim=0)  # [N_b, L_body * 128]
            mean_flat = z_mat.mean(dim=0)
            centered = z_mat - mean_flat.unsqueeze(0)
            _, s_vals, vh = torch.linalg.svd(centered, full_matrices=False)
            n_pos = int((s_vals > 1e-3).sum().item())
            r_eff = max(1, min(n_pos, max_rank, vh.shape[0]))
            basis_vh = vh[:r_eff].contiguous()  # [r_eff, L_body * 128]
            proj = centered @ basis_vh.T        # [N_b, r_eff]
            scales = proj.std(dim=0, correction=0).clamp(min=1e-3)
            mw = (scales / scales.mean().clamp(min=1e-6)).clamp(0.35, 3.0)
            mw_pad = torch.zeros(max_rank, dtype=torch.float32)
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
# Main v0.3 Pipeline
# =============================================================================

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--flow-steps-train", type=int, default=3400)
    ap.add_argument("--micro-batch", type=int, default=32)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--lr", type=float, default=6.5e-4)
    ap.add_argument("--reuse-zoo", action="store_true")
    ap.add_argument(
        "--out-checkpoint",
        type=Path,
        default=ROOT / "checkpoints" / "mvm-theta3b-v0.3",
    )
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t_start_all = time.time()
    bridge = get_theta_bridge(device=str(device))
    prompt_enc = PromptEncoder(device=str(device))
    zoo_cache_path = ROOT / "runs" / "zoo_v3_10slot.pt"

    # Always prepare shared evaluation datasets & referees
    log("\n[Data] Loading 120-concept Vision + Fashion-MNIST + Real Audio + Real Text + Tabular + Telemetry...")
    vis = load_unified_vision_120(device)
    vx_tr, vy_tr, vx_te, vy_te, vnames = vis["x_tr"], vis["y_tr"], vis["x_te"], vis["y_te"], vis["names"]
    vname_to_id = {n: idx for idx, n in enumerate(vnames)}

    aud_blob = torch.load(DATA_DIR / "audio_real_fast.pt", map_location="cpu", weights_only=False)
    fsdd, esc = aud_blob["fsdd"], aud_blob["esc50"]
    esc_featured_names = [
        "dog", "rooster", "rain", "sea waves", "crackling fire", "crying baby",
        "sneezing", "clock tick", "helicopter", "chainsaw", "cat", "siren",
        "thunderstorm", "car horn", "church bells", "glass breaking",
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
    aud_names = list(fsdd["class_names"]) + esc_featured_names
    aud_name_to_id = {n: i for i, n in enumerate(aud_names)}

    txt_blob = torch.load(DATA_DIR / "text_real_fast.pt", map_location="cpu", weights_only=False)
    ag, em = txt_blob["ag_news"], txt_blob["emotion"]
    tx_tr = torch.cat([ag["x_train"], em["x_train"]], dim=0).to(device=device, dtype=torch.bfloat16)
    ty_tr = torch.cat([ag["y_train"].long(), em["y_train"].long() + 4], dim=0).to(device)
    tx_te = torch.cat([ag["x_test"], em["x_test"]], dim=0).to(device=device, dtype=torch.bfloat16)
    ty_te = torch.cat([ag["y_test"].long(), em["y_test"].long() + 4], dim=0).to(device)
    txt_names = list(ag["class_names"]) + list(em["class_names"])
    txt_name_to_id = {n: i for i, n in enumerate(txt_names)}

    tsx_tr, tsy_tr, tsx_te, tsy_te = make_timeseries_8regime(device)

    tab_real = torch.load(DATA_DIR / "tabular_real_fast.pt", map_location="cpu", weights_only=False)
    fx_tr, fy_tr, fx_te, fy_te = make_tabular_6factor(device)
    bc, wn, dg = tab_real["breast_cancer"], tab_real["wine"], tab_real["digits24"]
    tabx_tr = torch.cat([fx_tr, bc["x_train"].to(device), wn["x_train"].to(device), dg["x_train"].to(device)], dim=0)
    taby_tr = torch.cat([fy_tr, bc["y_train"].to(device) + 6, wn["y_train"].to(device) + 8, dg["y_train"].to(device) + 11], dim=0)
    tabx_te = torch.cat([fx_te, bc["x_test"].to(device), wn["x_test"].to(device), dg["x_test"].to(device)], dim=0)
    taby_te = torch.cat([fy_te, bc["y_test"].to(device) + 6, wn["y_test"].to(device) + 8, dg["y_test"].to(device) + 11], dim=0)
    tab_names = list(TABULAR_6FACTORS) + list(bc["class_names"]) + list(wn["class_names"]) + list(dg["class_names"])
    tab_name_to_id = {n: i for i, n in enumerate(tab_names)}

    # Pre-featurize 120 visual captions for MiniCLIP embedders
    concept_captions = [f"a 32x32 photo of {nm}" for nm in vnames]
    concept_cap_feats = featurize_texts_hashed256(concept_captions).to(device)  # [120, 256, 48]

    # Build Color x Garment datasets & train 8-way Shape Referee + 6-way Color Referee for Diffusion evaluation!
    log("  Preparing 48 (Color x Garment) RGB subsets & training independent Shape + Color Referees...")
    diff_tr_bank: dict[tuple[int, int], torch.Tensor] = {}
    diff_ref_x, diff_ref_shape_y, diff_ref_color_y = [], [], []
    for g_idx, (_, fmn_cls) in enumerate(DIFFUSION_GARMENTS):
        g_u8_tr = vis["fmn_u8_tr"][vis["fmn_y_tr"] == fmn_cls][:2200]
        g_u8_te = vis["fmn_u8_te"][vis["fmn_y_te"] == fmn_cls][:300]
        for c_idx, (_, rgb_t) in enumerate(DIFFUSION_COLORS):
            diff_tr_bank[(c_idx, g_idx)] = colorize_fmn_gray(g_u8_tr, rgb_t, device).to(torch.bfloat16)
            te_col = colorize_fmn_gray(g_u8_te, rgb_t, device)
            diff_ref_x.append(te_col)
            diff_ref_shape_y.append(torch.full((te_col.shape[0],), g_idx, dtype=torch.long, device=device))
            diff_ref_color_y.append(torch.full((te_col.shape[0],), c_idx, dtype=torch.long, device=device))

    ref_all_x = torch.cat(diff_ref_x, dim=0)
    ref_shape_y = torch.cat(diff_ref_shape_y, dim=0)
    ref_color_y = torch.cat(diff_ref_color_y, dim=0)

    torch.manual_seed(42)
    shape_referee = build_blueprint_model("vision_convnext_pico", num_outputs=len(DIFFUSION_GARMENTS)).to(device)
    s_opt = torch.optim.AdamW(shape_referee.parameters(), lr=3e-3, weight_decay=1e-2)
    shape_referee.train()
    for _ in range(380):
        idx = torch.randint(0, ref_all_x.shape[0], (256,), device=device)
        s_opt.zero_grad(set_to_none=True)
        with torch.autocast(device.type, enabled=(device.type == "cuda"), dtype=torch.bfloat16):
            # Mild gaussian blur/noise augmentation so referee judges global garment silhouette reliably
            noisy = ref_all_x[idx] + 0.06 * torch.randn_like(ref_all_x[idx])
            F.cross_entropy(shape_referee(noisy), ref_shape_y[idx]).backward()
        s_opt.step()
    shape_referee.eval()

    color_referee = build_blueprint_model("vision_convnext_pico", num_outputs=len(DIFFUSION_COLORS)).to(device)
    c_opt = torch.optim.AdamW(color_referee.parameters(), lr=3e-3, weight_decay=1e-2)
    color_referee.train()
    for _ in range(280):
        idx = torch.randint(0, ref_all_x.shape[0], (256,), device=device)
        c_opt.zero_grad(set_to_none=True)
        with torch.autocast(device.type, enabled=(device.type == "cuda"), dtype=torch.bfloat16):
            noisy = ref_all_x[idx] + 0.06 * torch.randn_like(ref_all_x[idx])
            F.cross_entropy(color_referee(noisy), ref_color_y[idx]).backward()
        c_opt.step()
    color_referee.eval()

    # =========================================================================
    # Define Held-Out Compositional Tasks Across All 10 Slots
    # =========================================================================

    # 1. Vision held-out tasks
    heldout_c10_unordered = {(0, 3), (8, 5), (9, 6), (1, 4), (2, 7), (8, 3)}
    heldout_vision_tasks: list[dict[str, Any]] = []
    for i, j in ((0, 3), (3, 0), (1, 4), (4, 1), (2, 7), (7, 2)):
        la, lb = vnames[i], vnames[j]
        heldout_vision_tasks.append(
            {
                "task_id": f"vis_c10_{la}_vs_{lb}",
                "blueprint": "vision_convnext_pico",
                "labels": [la, lb],
                "groups": [[i], [j]],
                "prompt": f"Binary 32x32 vision classifier: distinguish {CIFAR10_PLURALS[la]} from {CIFAR10_PLURALS[lb]}",
            }
        )
    heldout_c100_pairs = [
        ("rocket", "tiger"),
        ("tiger", "rocket"),
        ("sunflower", "oak tree"),
        ("whale", "skyscraper"),
        ("sneaker", "dress"),
    ]
    for ca, cb in heldout_c100_pairs:
        heldout_vision_tasks.append(
            {
                "task_id": f"vis_rich_{ca.replace(' ', '_')}_vs_{cb.replace(' ', '_')}",
                "blueprint": "vision_convnext_pico",
                "labels": [ca, cb],
                "groups": [[vname_to_id[ca]], [vname_to_id[cb]]],
                "prompt": f"Binary 32x32 vision classifier: distinguish {ca} from {cb}",
            }
        )
    heldout_vision_tasks.append(
        {
            "task_id": "vis_vit_airplane_vs_cat",
            "blueprint": "vision_mini_vit",
            "labels": ["airplane", "cat"],
            "groups": [[0], [3]],
            "prompt": "Binary ViT vision transformer 32x32 vision classifier: distinguish airplanes from cats",
        }
    )
    k5_vis_labels = ["rocket", "tiger", "sunflower", "whale", "skyscraper"]
    heldout_vision_tasks.append(
        {
            "task_id": "vis_unseen_K5_multiclass",
            "blueprint": "vision_convnext_pico",
            "labels": k5_vis_labels,
            "groups": [[vname_to_id[c]] for c in k5_vis_labels],
            "prompt": f"5-class 32x32 vision classifier: {', '.join(k5_vis_labels)}",
        }
    )

    # 2. Audio held-out tasks
    heldout_audio_pairs = [
        ("spoken digit three", "spoken digit eight"),
        ("spoken digit eight", "spoken digit three"),
        ("helicopter", "crackling fire"),
        ("dog", "rain"),
        ("siren", "clock tick"),
    ]
    heldout_audio_tasks: list[dict[str, Any]] = [
        {
            "task_id": f"aud_{aa.replace(' ', '_')}_vs_{ab.replace(' ', '_')}",
            "labels": [aa, ab],
            "groups": [[aud_name_to_id[aa]], [aud_name_to_id[ab]]],
            "prompt": f"Binary 16kHz audio classifier: distinguish {aa} from {ab}",
        }
        for aa, ab in heldout_audio_pairs
    ]
    k5_aud = ["spoken digit zero", "spoken digit two", "spoken digit five", "spoken digit seven", "spoken digit nine"]
    heldout_audio_tasks.append(
        {
            "task_id": "aud_unseen_K5_spoken_digits",
            "labels": k5_aud,
            "groups": [[aud_name_to_id[c]] for c in k5_aud],
            "prompt": f"5-class 16kHz audio classifier: {', '.join(k5_aud)}",
        }
    )

    # 3. Text held-out tasks
    heldout_txt_pairs = [
        ("sports", "science and technology"),
        ("science and technology", "sports"),
        ("joy", "anger"),
        ("anger", "joy"),
    ]
    heldout_text_tasks: list[dict[str, Any]] = [
        {
            "task_id": f"txt_{ta.replace(' ', '_')}_vs_{tb.replace(' ', '_')}",
            "labels": [ta, tb],
            "groups": [[txt_name_to_id[ta]], [txt_name_to_id[tb]]],
            "prompt": f"Binary text NLP classifier: distinguish {ta} from {tb}",
        }
        for ta, tb in heldout_txt_pairs
    ]
    heldout_text_tasks.append(
        {
            "task_id": "txt_unseen_4way_emotion",
            "labels": ["joy", "anger", "sadness", "fear"],
            "groups": [[txt_name_to_id[c]] for c in ["joy", "anger", "sadness", "fear"]],
            "prompt": "4-class text NLP classifier: joy, anger, sadness, fear",
        }
    )

    # 4. Time-Series held-out tasks
    heldout_ts_unordered = {(2, 4), (1, 6)}
    heldout_ts_tasks = [
        {
            "task_id": f"ts_{i}_vs_{j}",
            "labels": [TIMESERIES_8REGIMES[i], TIMESERIES_8REGIMES[j]],
            "groups": [[i], [j]],
            "prompt": f"Binary 4-channel time-series telemetry classifier: distinguish {TIMESERIES_8REGIMES[i]} from {TIMESERIES_8REGIMES[j]}",
        }
        for i, j in ((2, 4), (4, 2), (1, 6))
    ]

    # 5. Tabular held-out tasks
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

    # 6. RL Compositional LunarLander held-out missions (unseen pad x gravity x wind combinations)
    heldout_rl_tasks = [
        {
            "task_id": "rl_heldout_lander_highgrav_east",
            "params": {"target_x": 0.32, "gravity": -2.0, "wind": 0.0},
            "prompt": "High-gravity east-pad LunarLander RL thruster control policy",
        },
        {
            "task_id": "rl_heldout_lander_lowgrav_west",
            "params": {"target_x": -0.32, "gravity": -1.15, "wind": 0.0},
            "prompt": "Low-gravity west-pad LunarLander RL thruster control policy",
        },
        {
            "task_id": "rl_heldout_lander_eastwind_east",
            "params": {"target_x": 0.30, "gravity": -1.6, "wind": 0.22},
            "prompt": "Eastward-crosswind east-pad LunarLander RL thruster control policy",
        },
    ]

    # 7. Embed (MiniCLIP) held-out domain pairs (20-way fine-grained cross-modal retrieval, chance = 5.0%)
    heldout_embed_pairs = [
        ("marine_aquatic", "botany_flora"),
        ("ground_vehicles", "wild_carnivores"),
        ("apparel_footwear", "food_containers"),
        ("aerospace_sky", "herbivores_reptiles"),
    ]
    heldout_embed_set = {frozenset(p) for p in heldout_embed_pairs}

    # 8. Diffusion (ImageFlowUNet32) held-out compositional (Color x Garment) pairs (chance joint = 2.08%)
    heldout_diffusion_pairs = [
        (0, 5),  # crimson red + sneaker
        (1, 2),  # cobalt blue + dress
        (3, 7),  # golden amber + ankle boot
        (2, 1),  # emerald green + trouser
        (4, 6),  # royal purple + bag
        (5, 0),  # ivory white + t-shirt
    ]
    heldout_diffusion_set = set(heldout_diffusion_pairs)

    # 9. TinyCharGPT held-out compositional (Format x Schema) pairs
    heldout_chargpt_pairs = [
        ("json", "flight"),
        ("sql", "crew"),
        ("kv", "agent"),
        ("xml", "weather"),
    ]
    heldout_chargpt_set = set(heldout_chargpt_pairs)

    # 10. Qwen3-1.7B LoRA held-out compositional (Format x Style) cartridges
    heldout_lora_pairs = [
        ("xml_packet", "aloha"),
        ("json_card", "pirate"),
        ("yaml_block", "mission"),
        ("kv_badge", "scholar"),
    ]
    heldout_lora_set = set(heldout_lora_pairs)

    # =========================================================================
    # Build or Reload the 10-Slot Specialist Zoo
    # =========================================================================
    cnx_base = vit_base = aud_base = txt_base = ts_base = tab_base = None
    cnx_mid = vit_mid = None
    clip_base = unet_base = gpt_base = None
    ref_lora_sd: dict[str, torch.Tensor] | None = None

    def pretrain_vision_base(bp_name: str, epochs: int) -> nn.Module:
        torch.manual_seed(42)
        m = build_blueprint_model(bp_name, num_outputs=120).to(device)
        opt = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=1e-2)
        steps_ep = math.ceil(vx_tr.shape[0] / 512)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * steps_ep)
        m.train()
        for _ in range(epochs):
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

    need_full_build = not (args.reuse_zoo and zoo_cache_path.is_file())
    prev_oracle_by_id: dict[str, dict[str, Any]] = {}
    prev_rep_path = ROOT / "runs" / "evaluation_v3" / "zero_shot_report_v3.json"
    if not need_full_build and prev_rep_path.is_file():
        prev_data = json.loads(prev_rep_path.read_text(encoding="utf-8"))
        for sec_k in ("vision", "audio", "text", "timeseries", "tabular", "rl", "embed", "diffusion", "tiny_lm", "lora"):
            for r_old in prev_data.get(sec_k, []):
                prev_oracle_by_id[r_old["task_id"]] = r_old

    chargpt_tr_bank: dict[tuple[str, str], torch.Tensor] = {}
    chargpt_te_bank: dict[tuple[str, str], torch.Tensor] = {}
    for fmt in ("json", "sql", "kv", "xml"):
        for s_name in CHARGPT_SCHEMAS:
            if need_full_build:
                chargpt_tr_bank[(fmt, s_name)] = make_chargpt_pairs(fmt, s_name, n_lines=900, seed=100 + hash((fmt, s_name)) % 10000).to(device)
            chargpt_te_bank[(fmt, s_name)] = make_chargpt_pairs(fmt, s_name, n_lines=220, seed=900 + hash((fmt, s_name)) % 10000).to(device)

    if need_full_build:
        log("\n[Bases] Pretraining shared modality base trunks...")
        cnx_base = pretrain_vision_base("vision_convnext_pico", epochs=15)
        cnx_mid = precompute_mid_features(cnx_base, "vision_convnext_pico", vx_tr)
        vit_base = pretrain_vision_base("vision_mini_vit", epochs=15)
        vit_mid = precompute_mid_features(vit_base, "vision_mini_vit", vx_tr)

        torch.manual_seed(42)
        aud_base = build_blueprint_model("audio_conv1d_ln", num_outputs=len(aud_names)).to(device)
        a_opt = torch.optim.AdamW(aud_base.parameters(), lr=3e-3, weight_decay=1e-2)
        aud_base.train()
        for _ in range(42):
            perm = torch.randperm(ax_tr.shape[0], device=device)
            for s in range(0, ax_tr.shape[0], 128):
                idx = perm[s : s + 128]
                a_opt.zero_grad(set_to_none=True)
                F.cross_entropy(aud_base(ax_tr[idx]), ay_tr[idx]).backward()
                a_opt.step()
        aud_base.eval()

        torch.manual_seed(42)
        txt_base = build_blueprint_model("text_conv1d_ln", num_outputs=len(txt_names)).to(device)
        t_opt = torch.optim.AdamW(txt_base.parameters(), lr=3e-3, weight_decay=1e-2)
        txt_base.train()
        for _ in range(16):
            perm = torch.randperm(tx_tr.shape[0], device=device)
            for s in range(0, tx_tr.shape[0], 256):
                idx = perm[s : s + 256]
                t_opt.zero_grad(set_to_none=True)
                with torch.autocast(device.type, enabled=(device.type == "cuda"), dtype=torch.bfloat16):
                    F.cross_entropy(txt_base(tx_tr[idx].float()), ty_tr[idx]).backward()
                t_opt.step()
        txt_base.eval()

        torch.manual_seed(42)
        ts_base = build_blueprint_model("timeseries_conv1d_ln", num_outputs=8).to(device)
        ts_opt = torch.optim.AdamW(ts_base.parameters(), lr=3e-3, weight_decay=1e-2)
        ts_base.train()
        for _ in range(28):
            perm = torch.randperm(tsx_tr.shape[0], device=device)
            for s in range(0, tsx_tr.shape[0], 128):
                idx = perm[s : s + 128]
                ts_opt.zero_grad(set_to_none=True)
                F.cross_entropy(ts_base(tsx_tr[idx]), tsy_tr[idx]).backward()
                ts_opt.step()
        ts_base.eval()

        torch.manual_seed(42)
        tab_base = build_blueprint_model("tabular_mlp_ln", num_outputs=len(tab_names)).to(device)
        tb_opt = torch.optim.AdamW(tab_base.parameters(), lr=3e-3, weight_decay=1e-2)
        tab_base.train()
        for _ in range(38):
            perm = torch.randperm(tabx_tr.shape[0], device=device)
            for s in range(0, tabx_tr.shape[0], 128):
                idx = perm[s : s + 128]
                tb_opt.zero_grad(set_to_none=True)
                F.cross_entropy(tab_base(tabx_tr[idx]), taby_tr[idx]).backward()
                tb_opt.step()
        tab_base.eval()

        torch.manual_seed(42)
        clip_base = build_blueprint_model("embed_miniclip", num_outputs=64).to(device)
        cb_opt = torch.optim.AdamW(clip_base.parameters(), lr=3e-3, weight_decay=1e-2)
        clip_base.train()
        for _ in range(240):
            idx = torch.randint(0, vx_tr.shape[0], (256,), device=device)
            yb = vy_tr[idx]
            cb_opt.zero_grad(set_to_none=True)
            with torch.autocast(device.type, enabled=(device.type == "cuda"), dtype=torch.bfloat16):
                iz, tz = clip_base(vx_tr[idx].float(), concept_cap_feats[yb])
                proto_z = clip_base.encode_text(concept_cap_feats)
                loss = F.cross_entropy((iz @ proto_z.T) * 14.0, yb) + 0.5 * (1.0 - (iz * tz).sum(dim=-1)).mean()
            loss.backward()
            cb_opt.step()
        clip_base.eval()

        log("  Pretraining shared ImageFlowUNet32 base across 48 (color, garment) distributions...")
        all_diff_tr = torch.cat(list(diff_tr_bank.values()), dim=0)
        torch.manual_seed(42)
        unet_base = build_blueprint_model("diffusion_unet_32", num_outputs=3).to(device)
        ub_opt = torch.optim.AdamW(unet_base.parameters(), lr=2.2e-3, weight_decay=1e-4)
        unet_base.train()
        for _ in range(1100):
            idx = torch.randint(0, all_diff_tr.shape[0], (128,), device=device)
            x_1 = all_diff_tr[idx].float()
            x_0 = torch.randn_like(x_1)
            t = torch.rand((x_1.shape[0],), device=device)
            tv = t.view(-1, 1, 1, 1)
            x_t = (1.0 - tv) * x_0 + tv * x_1
            ub_opt.zero_grad(set_to_none=True)
            with torch.autocast(device.type, enabled=(device.type == "cuda"), dtype=torch.bfloat16):
                x1_hat = unet_base.predict_x1(x_t, t)
                loss = ((1.0 + 2.0 * tv) * (x1_hat - x_1).pow(2)).mean()
            loss.backward()
            ub_opt.step()
        unet_base.eval()
        del all_diff_tr

        log("  Pretraining shared TinyCharGPT base across 24 (format, schema) micro-corpora...")
        all_gpt_tr = torch.cat(list(chargpt_tr_bank.values()), dim=0)
        torch.manual_seed(42)
        gpt_base = build_blueprint_model("tiny_chargpt_2l", num_outputs=96).to(device)
        gb_opt = torch.optim.AdamW(gpt_base.parameters(), lr=4e-3, weight_decay=1e-2)
        gpt_base.train()
        for _ in range(950):
            idx = torch.randint(0, all_gpt_tr.shape[0], (128,), device=device)
            gb_opt.zero_grad(set_to_none=True)
            logits = gpt_base(all_gpt_tr[idx, 0])
            F.cross_entropy(logits.reshape(-1, 96), all_gpt_tr[idx, 1].reshape(-1)).backward()
            gb_opt.step()
        gpt_base.eval()
        del all_gpt_tr

    def finetune_miniclip_domain(concept_ids: list[int], steps: int = 260, seed: int = 0) -> nn.Module:
        torch.manual_seed(seed)
        m = build_blueprint_model("embed_miniclip", num_outputs=64).to(device)
        m.load_state_dict({k: v.clone() for k, v in clip_base.state_dict().items()}, strict=True)
        for n, p in m.named_parameters():
            if n.startswith(("img_enc.stem.", "img_enc.blocks.0.", "txt_enc.proj.")):
                p.requires_grad_(False)
        cid_tensor = torch.tensor(concept_ids, dtype=torch.long, device=device)
        sub_caps = concept_cap_feats[cid_tensor]
        xs, ys = [], []
        for local_i, cid in enumerate(concept_ids):
            mask = vy_tr == cid
            xs.append(vx_tr[mask])
            ys.append(torch.full((int(mask.sum().item()),), local_i, dtype=torch.long, device=device))
        x_dom = torch.cat(xs, dim=0)
        y_dom = torch.cat(ys, dim=0)
        opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=2.5e-3, weight_decay=1e-2)
        m.train()
        for _ in range(steps):
            idx = torch.randint(0, x_dom.shape[0], (192,), device=device)
            yb = y_dom[idx]
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device.type, enabled=(device.type == "cuda"), dtype=torch.bfloat16):
                iz, tz = m(augment_rgb(x_dom[idx].float()), sub_caps[yb])
                proto = m.encode_text(sub_caps)
                loss = F.cross_entropy((iz @ proto.T) * 15.0, yb) + 0.5 * (1.0 - (iz * tz).sum(dim=-1)).mean()
            loss.backward()
            opt.step()
        m.requires_grad_(True)
        return m.eval()

    @torch.no_grad()
    def eval_miniclip_domain(m: nn.Module, concept_ids: list[int]) -> dict[str, float]:
        m.eval()
        cid_tensor = torch.tensor(concept_ids, dtype=torch.long, device=device)
        sub_caps = concept_cap_feats[cid_tensor]
        xs, ys = [], []
        for local_i, cid in enumerate(concept_ids):
            mask = vy_te == cid
            xs.append(vx_te[mask])
            ys.append(torch.full((int(mask.sum().item()),), local_i, dtype=torch.long, device=device))
        x_dom = torch.cat(xs, dim=0)
        y_dom = torch.cat(ys, dim=0)
        iz = m.encode_image(x_dom.float())
        pz = m.encode_text(sub_caps)
        i2t = 100.0 * float(((iz @ pz.T).argmax(dim=-1) == y_dom).float().mean().item())
        sim_ii = iz @ iz.T
        sim_ii.fill_diagonal_(-1e9)
        nn_idx = sim_ii.argmax(dim=-1)
        i2i = 100.0 * float((y_dom[nn_idx] == y_dom).float().mean().item())
        return {"img2txt_recall1_pct": round(i2t, 2), "img2img_1nn_pct": round(i2i, 2)}

    def finetune_diffusion_pair(c_idx: int, g_idx: int, steps: int = 340, seed: int = 0) -> nn.Module:
        torch.manual_seed(seed)
        m = build_blueprint_model("diffusion_unet_32", num_outputs=3).to(device)
        m.load_state_dict({k: v.clone() for k, v in unet_base.state_dict().items()}, strict=True)
        for n, p in m.named_parameters():
            if n.startswith(("t_mlp.", "enc1_conv.", "enc1_norm.", "film1.")):
                p.requires_grad_(False)
        x_pool = diff_tr_bank[(c_idx, g_idx)]
        opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=2e-3, weight_decay=1e-4)
        m.train()
        for _ in range(steps):
            idx = torch.randint(0, x_pool.shape[0], (96,), device=device)
            x_1 = x_pool[idx].float()
            x_0 = torch.randn_like(x_1)
            t = torch.rand((x_1.shape[0],), device=device)
            tv = t.view(-1, 1, 1, 1)
            x_t = (1.0 - tv) * x_0 + tv * x_1
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device.type, enabled=(device.type == "cuda"), dtype=torch.bfloat16):
                x1_hat = m.predict_x1(x_t, t)
                loss = ((1.0 + 2.0 * tv) * (x1_hat - x_1).pow(2)).mean()
            loss.backward()
            opt.step()
        m.requires_grad_(True)
        return m.eval()

    @torch.no_grad()
    def eval_diffusion_pair(m: nn.Module, c_idx: int, g_idx: int, n_samples: int = 64) -> dict[str, float]:
        m.eval()
        imgs_01 = m.sample(num_samples=n_samples, steps=24, seed=77).to(device)
        imgs_m11 = imgs_01 * 2.0 - 1.0
        s_probs = shape_referee(imgs_m11).softmax(dim=-1)
        c_probs = color_referee(imgs_m11).softmax(dim=-1)
        s_hit = s_probs.argmax(dim=-1) == g_idx
        c_hit = c_probs.argmax(dim=-1) == c_idx
        joint = s_hit & c_hit
        return {
            "shape_hit_pct": round(100.0 * float(s_hit.float().mean().item()), 2),
            "color_hit_pct": round(100.0 * float(c_hit.float().mean().item()), 2),
            "joint_color_shape_hit_pct": round(100.0 * float(joint.float().mean().item()), 2),
        }

    def finetune_chargpt_pair(fmt: str, s_name: str, steps: int = 280, seed: int = 0) -> nn.Module:
        torch.manual_seed(seed)
        m = build_blueprint_model("tiny_chargpt_2l", num_outputs=96).to(device)
        m.load_state_dict({k: v.clone() for k, v in gpt_base.state_dict().items()}, strict=True)
        m.pos_emb.requires_grad_(False)
        low_lr = [p for n, p in m.named_parameters() if p.requires_grad and n.startswith(("tok_emb.", "blocks.0."))]
        high_lr = [p for n, p in m.named_parameters() if p.requires_grad and not n.startswith(("tok_emb.", "blocks.0."))]
        opt = torch.optim.AdamW(
            [{"params": low_lr, "lr": 8e-4}, {"params": high_lr, "lr": 3.5e-3}],
            weight_decay=1e-2,
        )
        pairs = chargpt_tr_bank[(fmt, s_name)]
        m.train()
        for _ in range(steps):
            idx = torch.randint(0, pairs.shape[0], (96,), device=device)
            opt.zero_grad(set_to_none=True)
            logits = m(pairs[idx, 0])
            F.cross_entropy(logits.reshape(-1, 96), pairs[idx, 1].reshape(-1)).backward()
            opt.step()
        m.requires_grad_(True)
        return m.eval()

    @torch.no_grad()
    def eval_chargpt_pair(m: nn.Module, fmt: str, s_name: str, n_gen: int = 24) -> dict[str, Any]:
        m.eval()
        te = chargpt_te_bank[(fmt, s_name)]
        logits = m(te[:, 0])
        nll = float(F.cross_entropy(logits.reshape(-1, 96), te[:, 1].reshape(-1)).item())
        bpc = nll / math.log(2.0)
        syn_hits = 0
        joint_hits = 0
        sample_line = ""
        for i_g in range(n_gen):
            txt = m.generate_text(prefix="\n", max_new_tokens=140, temperature=0.20, seed=200 + i_g)
            lines = [ln.strip() for ln in txt.splitlines() if ln.strip()]
            # Prefer second complete line (after in-context newline boundary) if first line had pos=0 startup transient
            cand = lines[0] if lines else ""
            syn_ok, sch_ok = check_chargpt_line_validity(cand, fmt, s_name)
            if not syn_ok and len(lines) >= 2:
                s2, j2 = check_chargpt_line_validity(lines[1], fmt, s_name)
                if s2:
                    cand, syn_ok, sch_ok = lines[1], s2, j2
            if i_g == 0 or (syn_ok and not sample_line):
                sample_line = cand[:90]
            if syn_ok:
                syn_hits += 1
            if syn_ok and sch_ok:
                joint_hits += 1
        return {
            "heldout_bpc": round(bpc, 4),
            "syntax_valid_pct": round(100.0 * syn_hits / n_gen, 2),
            "joint_syntax_schema_pct": round(100.0 * joint_hits / n_gen, 2),
            "sample_line": sample_line,
        }

    # Build or reload encoded zoo
    if args.reuse_zoo and zoo_cache_path.is_file():
        log(f"\n[Zoo Cache] Loading pre-encoded 10-slot zoo from {zoo_cache_path}...")
        cached = torch.load(zoo_cache_path, map_location="cpu", weights_only=False)
        zoo_items: list[EncodedZooItem] = cached["zoo_items"]
        ref_lora_sd = cached.get("ref_lora_sd")
    else:
        pending: list[PendingSpec] = []
        rng_py = random.Random(2026)

        # ---------------------------------------------------------------------
        # [1/10] Vision Specialists (ConvNeXt-Pico + Mini-ViT)
        # ---------------------------------------------------------------------
        log("\n[1/10] Building Vision Specialists (ConvNeXt-Pico + Mini-ViT)...")
        for i in range(10):
            for j in range(10):
                if i == j or (min(i, j), max(i, j)) in heldout_c10_unordered:
                    continue
                labels = [vnames[i], vnames[j]]
                groups = [[i], [j]]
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

        featured_concepts = [
            "rocket", "tiger", "sunflower", "oak tree", "whale", "skyscraper",
            "mountain", "tank", "orchid", "wolf", "bicycle", "castle",
            "t-shirt", "trouser", "dress", "sneaker", "bag", "ankle boot",
        ]
        forbidden_vis = {frozenset(p) for p in heldout_c100_pairs}
        cand_vis = [
            (featured_concepts[i1], featured_concepts[i2])
            for i1 in range(len(featured_concepts))
            for i2 in range(i1 + 1, len(featured_concepts))
            if frozenset((featured_concepts[i1], featured_concepts[i2])) not in forbidden_vis
        ]
        rng_py.shuffle(cand_vis)
        sym_vis_pairs: list[tuple[str, str]] = []
        for ua, ub in cand_vis[:24]:
            sym_vis_pairs.extend([(ua, ub), (ub, ua)])
        for idx_p, (ca, cb) in enumerate(sym_vis_pairs):
            groups = [[vname_to_id[ca]], [vname_to_id[cb]]]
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
        heldout_k5_vis_set = frozenset(k5_vis_labels)
        for arity in (3, 4, 5):
            for idx_m in range(6):
                sub = rng_py.sample(featured_concepts, k=arity)
                if frozenset(sub) == heldout_k5_vis_set:
                    sub = featured_concepts[:arity]
                for perm_i, ordered_sub in enumerate((sub, list(reversed(sub)))):
                    groups = [[vname_to_id[c]] for c in ordered_sub]
                    sm = finetune_specialist(
                        cnx_base, "vision_convnext_pico", vx_tr, vy_tr, groups,
                        steps=85, seed=2400 + arity * 40 + idx_m * 2 + perm_i, cached_mid=cnx_mid,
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
        log(f"  Vision specialists built: {len(pending)}")

        # ---------------------------------------------------------------------
        # [2/10] Real Audio Specialists
        # ---------------------------------------------------------------------
        log("[2/10] Building Real Audio Specialists...")
        aud_before = len(pending)
        aud_forbid = {frozenset(p) for p in heldout_audio_pairs}
        aud_cand = [
            (aud_names[i1], aud_names[i2])
            for i1 in range(len(aud_names))
            for i2 in range(i1 + 1, len(aud_names))
            if frozenset((aud_names[i1], aud_names[i2])) not in aud_forbid
        ]
        rng_py.shuffle(aud_cand)
        sym_aud_pairs: list[tuple[str, str]] = []
        for i1 in range(len(aud_names)):
            partner = aud_names[(i1 + 1) % len(aud_names)]
            if frozenset((aud_names[i1], partner)) not in aud_forbid:
                sym_aud_pairs.extend([(aud_names[i1], partner), (partner, aud_names[i1])])
        for ua, ub in aud_cand[:14]:
            sym_aud_pairs.extend([(ua, ub), (ub, ua)])
        seen_ap: set[tuple[str, str]] = set()
        sym_aud_pairs = [p for p in sym_aud_pairs if not (p in seen_ap or seen_ap.add(p))]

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
                        aud_base, "audio_conv1d_ln", ax_tr, ay_tr, groups,
                        steps=90, seed=3300 + arity * 20 + idx_m * 2 + perm_i,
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
        log(f"  Audio specialists built: {len(pending) - aud_before}")

        # ---------------------------------------------------------------------
        # [3/10] Real Text / NLP Specialists
        # ---------------------------------------------------------------------
        log("[3/10] Building Real Text / NLP Specialists...")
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
        log(f"  Text specialists built: {len(pending) - txt_before}")

        # ---------------------------------------------------------------------
        # [4/10] Time-Series Specialists
        # ---------------------------------------------------------------------
        log("[4/10] Building Time-Series Specialists...")
        ts_before = len(pending)
        for i in range(8):
            for j in range(8):
                if i == j or (min(i, j), max(i, j)) in heldout_ts_unordered or (i + j) % 2 != 0:
                    continue
                la, lb = TIMESERIES_8REGIMES[i], TIMESERIES_8REGIMES[j]
                groups = [[i], [j]]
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

        # ---------------------------------------------------------------------
        # [5/10] Tabular Specialists
        # ---------------------------------------------------------------------
        log("[5/10] Building Tabular Specialists...")
        tab_before = len(pending)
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
            uci_train_tasks.extend([[f"tabular digit {d_a}", f"tabular digit {d_b}"], [f"tabular digit {d_b}", f"tabular digit {d_a}"]])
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

        # ---------------------------------------------------------------------
        # [6/10] RL Control Policies (Aligned LunarLander Pad x Gravity x Wind Manifold!)
        # ---------------------------------------------------------------------
        log("[6/10] Building DAgger Closed-Loop LunarLander RL Policies...")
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

        torch.manual_seed(42)
        rl_base = build_blueprint_model("rl_policy_mlp", num_outputs=4).to(device)
        s_l0 = rollout_lander_states(None, 0.0, -1.6, 0.0, seed=10)
        a_l0 = lander_expert(s_l0, 0.0, -1.6, 0.0)
        r_opt = torch.optim.AdamW(rl_base.parameters(), lr=4e-3, weight_decay=1e-3)
        rl_base.train()
        for _ in range(180):
            idx = torch.randint(0, s_l0.shape[0], (256,), device=device)
            r_opt.zero_grad(set_to_none=True)
            F.cross_entropy(rl_base(s_l0[idx]), a_l0[idx]).backward()
            r_opt.step()
        rl_base.eval()

        lander_train_specs = [
            ("lander_center_std", 0.0, -1.6, 0.0, ["RL policy for LunarLander thruster control landing on center pad", "Standard gravity LunarLander RL control policy for center landing zone"]),
            ("lander_center_lowg", 0.0, -1.15, 0.0, ["Low-gravity LunarLander RL thruster control policy on center pad", "Light gravity RL lander policy descending onto center pad"]),
            ("lander_center_highg", 0.0, -2.05, 0.0, ["High-gravity LunarLander RL thruster control policy on center pad", "Heavy gravity RL lander policy descending onto center pad"]),
            ("lander_east_std", 0.32, -1.6, 0.0, ["East-pad LunarLander RL thruster control policy", "Standard gravity RL lander policy steering onto east pad"]),
            ("lander_east_far", 0.42, -1.6, 0.0, ["Far-east landing pad LunarLander RL thruster control policy", "RL control policy steering lander to far east landing pad"]),
            ("lander_east_lowg", 0.32, -1.15, 0.0, ["Low-gravity east-pad LunarLander RL thruster control policy", "Light gravity RL lander policy descending onto east pad"]),
            ("lander_east_westwind", 0.30, -1.6, -0.22, ["Westward-crosswind east-pad LunarLander RL thruster control policy", "RL lander policy landing on east pad against leftward wind"]),
            ("lander_west_std", -0.32, -1.6, 0.0, ["West-pad LunarLander RL thruster control policy", "Standard gravity RL lander policy steering onto west pad"]),
            ("lander_west_far", -0.42, -1.6, 0.0, ["Far-west landing pad LunarLander RL thruster control policy", "RL control policy steering lander to far west landing pad"]),
            ("lander_west_highg", -0.32, -2.05, 0.0, ["High-gravity west-pad LunarLander RL thruster control policy", "Heavy gravity RL lander policy descending onto west pad"]),
            ("lander_west_eastwind", -0.30, -1.6, 0.22, ["Eastward-crosswind west-pad LunarLander RL thruster control policy", "RL lander policy landing on west pad under rightward wind"]),
            ("lander_west_westwind", -0.30, -1.6, -0.22, ["Westward-crosswind west-pad LunarLander RL thruster control policy", "RL lander policy landing on west pad under leftward wind"]),
            ("lander_center_eastwind", 0.0, -1.6, 0.24, ["Eastward-crosswind LunarLander RL thruster control policy on center pad", "Center-pad RL lander policy compensating for rightward crosswind"]),
            ("lander_center_westwind", 0.0, -1.6, -0.24, ["Westward-crosswind LunarLander RL thruster control policy on center pad", "Center-pad RL lander policy compensating for leftward crosswind"]),
            ("lander_highg_eastwind", 0.0, -2.0, 0.22, ["High-gravity eastward-crosswind LunarLander RL thruster policy on center pad", "Heavy gravity rightward wind RL lander policy"]),
            ("lander_lowg_westwind", 0.0, -1.15, -0.22, ["Low-gravity westward-crosswind LunarLander RL thruster policy on center pad", "Light gravity leftward wind RL lander policy"]),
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
        log(f"  RL DAgger policies built: {len(pending) - rl_before}")

        # ---------------------------------------------------------------------
        # [7/10] Cross-Modal Embedding Models (MiniCLIPDualEncoder, 1,153 tokens)
        # ---------------------------------------------------------------------
        log("[7/10] Building 24 Domain-Specialized MiniCLIP Cross-Modal Embedding Models...")
        emb_before = len(pending)
        dom_keys = list(EMBED_DOMAINS.keys())
        for i1 in range(len(dom_keys)):
            for i2 in range(i1 + 1, len(dom_keys)):
                da, db = dom_keys[i1], dom_keys[i2]
                if frozenset((da, db)) in heldout_embed_set:
                    continue
                desc_a, concepts_a = EMBED_DOMAINS[da]
                desc_b, concepts_b = EMBED_DOMAINS[db]
                cids = [vname_to_id[c] for c in (concepts_a + concepts_b)]
                em_m = finetune_miniclip_domain(cids, steps=260, seed=8100 + i1 * 10 + i2)
                em_ev = eval_miniclip_domain(em_m, cids)
                pending.append(
                    PendingSpec(
                        task_id=f"embed_{da}__{db}",
                        slot="embed",
                        blueprint="embed_miniclip",
                        num_outputs=64,
                        labels=["embedding_sphere_64d"],
                        prompts=[
                            f"Cross-modal 64-d MiniCLIP image-text embedding model for {desc_a} and {desc_b}",
                            f"Cross-modal 64-d MiniCLIP image-text embedding model for {desc_b} and {desc_a}",
                            f"Contrastive dual-encoder retrieval embedding space covering {da.replace('_', ' ')} and {db.replace('_', ' ')}",
                            f"MiniCLIP 64-d visual-semantic retrieval embedder for {', '.join(concepts_a[:3] + concepts_b[:3])}",
                        ],
                        state_dict={k: v.cpu() for k, v in em_m.state_dict().items()},
                        oracle_metric=em_ev["img2txt_recall1_pct"],
                    )
                )
        log(f"  MiniCLIP embedding specialists built: {len(pending) - emb_before}")

        # ---------------------------------------------------------------------
        # [8/10] 32x32 RGB Image Diffusion / Flow Generators (ImageFlowUNet32, 1,988 tokens)
        # ---------------------------------------------------------------------
        log("[8/10] Building 42 Compositional (Color x Garment) 32x32 RGB Image Diffusion Generators...")
        diff_before = len(pending)
        for c_idx, (c_name, _) in enumerate(DIFFUSION_COLORS):
            for g_idx, (g_name, _) in enumerate(DIFFUSION_GARMENTS):
                if (c_idx, g_idx) in heldout_diffusion_set:
                    continue
                dm = finetune_diffusion_pair(c_idx, g_idx, steps=340, seed=8500 + c_idx * 10 + g_idx)
                dev = eval_diffusion_pair(dm, c_idx, g_idx, n_samples=32)
                pending.append(
                    PendingSpec(
                        task_id=f"diff_{c_name.replace(' ', '_')}_{g_name.replace(' ', '_')}",
                        slot="diffusion",
                        blueprint="diffusion_unet_32",
                        num_outputs=3,
                        labels=["rgb_32x32"],
                        prompts=[
                            f"32x32 RGB image diffusion generator for {c_name} {g_name}",
                            f"Rectified-flow 32x32 RGB image generator synthesizing {c_name} {g_name} studio photos",
                            f"Generate 32x32 RGB pixel images of {c_name} {g_name} apparel with UNet diffusion",
                        ],
                        state_dict={k: v.cpu() for k, v in dm.state_dict().items()},
                        oracle_metric=dev["joint_color_shape_hit_pct"],
                    )
                )
        log(f"  ImageFlowUNet32 diffusion generators built: {len(pending) - diff_before}")

        # ---------------------------------------------------------------------
        # [9/10] Tiny Causal Character-GPT Micro-LMs (TinyCharGPT, 1,956 tokens)
        # ---------------------------------------------------------------------
        log("[9/10] Building 20 Compositional (Syntax x Schema) TinyCharGPT Micro-LMs...")
        gpt_before = len(pending)
        fmt_labels = {
            "json": "JSON object lines",
            "sql": "SQL SELECT query statements",
            "kv": "pipe-separated key-value config lines",
            "xml": "XML element tags",
        }
        for fmt in ("json", "sql", "kv", "xml"):
            for s_name, sc in CHARGPT_SCHEMAS.items():
                if (fmt, s_name) in heldout_chargpt_set:
                    continue
                gm = finetune_chargpt_pair(fmt, s_name, steps=280, seed=8800 + len(pending))
                gev = eval_chargpt_pair(gm, fmt, s_name, n_gen=16)
                pending.append(
                    PendingSpec(
                        task_id=f"chargpt_{fmt}_{s_name}",
                        slot="tiny_lm",
                        blueprint="tiny_chargpt_2l",
                        num_outputs=96,
                        labels=["ascii_96_char_vocab"],
                        prompts=[
                            f"Tiny Char-GPT language model generating {fmt_labels[fmt]} for {sc['desc']}",
                            f"Character-level micro-LM emitting {fmt.upper()} syntax for {s_name} ({sc['k1']}, {sc['k2']}, {sc['k3']})",
                            f"Autoregressive Tiny GPT generating structured {s_name} {fmt_labels[fmt]}",
                        ],
                        state_dict={k: v.cpu() for k, v in gm.state_dict().items()},
                        oracle_metric=gev["joint_syntax_schema_pct"],
                    )
                )
        log(f"  TinyCharGPT micro-LMs built: {len(pending) - gpt_before}")

        # ---------------------------------------------------------------------
        # [10/10] Qwen/Qwen3-1.7B Full 28-Layer PEFT LoRA Cartridges (SVD Half-Space Aligned!)
        # ---------------------------------------------------------------------
        log("[10/10] Building 20 SVD-Aligned Qwen/Qwen3-1.7B PEFT LoRA Cartridges...")
        lora_before = len(pending)
        qwen_id = "Qwen/Qwen3-1.7B"
        try:
            q_tok = AutoTokenizer.from_pretrained(qwen_id, local_files_only=True)
            q_lm = AutoModelForCausalLM.from_pretrained(
                qwen_id, local_files_only=True, dtype=torch.bfloat16
            ).to(device).eval()
        except Exception:
            q_tok = AutoTokenizer.from_pretrained(qwen_id, local_files_only=False)
            q_lm = AutoModelForCausalLM.from_pretrained(
                qwen_id, local_files_only=False, dtype=torch.bfloat16
            ).to(device).eval()
        q_lm.requires_grad_(False)
        pad_id = q_tok.eos_token_id

        def build_lora_padded_batch(fmt: str, style: str, topics: list[str]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            seqs, lbls = [], []
            for tp in topics:
                p_ids = q_tok.encode(f"Input: {tp}\nResponse:", add_special_tokens=False)
                t_ids = q_tok.encode(format_lora_target(fmt, style, tp), add_special_tokens=False) + [pad_id]
                full = p_ids + t_ids
                lb = [-100] * len(p_ids) + t_ids
                seqs.append(full)
                lbls.append(lb)
            max_l = max(len(s) for s in seqs)
            inp_t = torch.full((len(seqs), max_l), pad_id, dtype=torch.long, device=device)
            att_t = torch.zeros((len(seqs), max_l), dtype=torch.long, device=device)
            lbl_t = torch.full((len(seqs), max_l), -100, dtype=torch.long, device=device)
            for idx_s, (s, l) in enumerate(zip(seqs, lbls)):
                inp_t[idx_s, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
                att_t[idx_s, : len(s)] = 1
                lbl_t[idx_s, : len(l)] = torch.tensor(l, dtype=torch.long, device=device)
            return inp_t, att_t, lbl_t

        lora_train_batches: dict[tuple[str, str], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        for fmt in LORA_FORMATS:
            for style in LORA_STYLES:
                lora_train_batches[(fmt, style)] = build_lora_padded_batch(fmt, style, LORA_TOPICS_TRAIN)

        # Pretrain 1 shared base LoRA across all 20 training pairs so singular subspaces align!
        torch.manual_seed(42)
        base_cart = QwenLoRACartridge(qwen_id).to(device)
        b_handles = attach_lora_to_causal_lm(q_lm, base_cart)
        b_opt = torch.optim.AdamW(base_cart.parameters(), lr=2.2e-3, weight_decay=1e-3)
        train_lora_keys = [(f, s) for f in LORA_FORMATS for s in LORA_STYLES if (f, s) not in heldout_lora_set]
        for step_b in range(140):
            fk, sk = train_lora_keys[step_b % len(train_lora_keys)]
            inp_all, att_all, lbl_all = lora_train_batches[(fk, sk)]
            bidx = torch.randint(0, inp_all.shape[0], (8,), device=device)
            b_opt.zero_grad(set_to_none=True)
            loss = q_lm(input_ids=inp_all[bidx], attention_mask=att_all[bidx], labels=lbl_all[bidx]).loss
            loss.backward()
            b_opt.step()
        for h in b_handles:
            h.remove()

        ref_lora_sd = canonicalize_lora_svd({k: v.detach().cpu() for k, v in base_cart.state_dict().items()})

        for idx_l, (fmt, style) in enumerate(train_lora_keys):
            torch.manual_seed(9100 + idx_l)
            cart = QwenLoRACartridge(qwen_id).to(device)
            cart.load_state_dict({k: v.to(device) for k, v in ref_lora_sd.items()}, strict=True)
            handles = attach_lora_to_causal_lm(q_lm, cart)
            opt_l = torch.optim.AdamW(cart.parameters(), lr=2.2e-3, weight_decay=1e-3)
            inp_all, att_all, lbl_all = lora_train_batches[(fmt, style)]
            for _ in range(55):
                bidx = torch.randint(0, inp_all.shape[0], (8,), device=device)
                opt_l.zero_grad(set_to_none=True)
                loss = q_lm(input_ids=inp_all[bidx], attention_mask=att_all[bidx], labels=lbl_all[bidx]).loss
                loss.backward()
                opt_l.step()
            with torch.no_grad():
                te_inp, te_att, te_lbl = build_lora_padded_batch(fmt, style, LORA_TOPICS_TEST)
                te_nll = float(q_lm(input_ids=te_inp, attention_mask=te_att, labels=te_lbl).loss.item())
            for h in handles:
                h.remove()

            # SVD-canonicalize aligned to ref_lora_sd positive half-space!
            raw_sd = {k: v.detach().cpu() for k, v in cart.state_dict().items()}
            aligned_sd = canonicalize_lora_svd(raw_sd, ref_state_dict=ref_lora_sd)
            style_desc, _ = LORA_STYLES[style]
            fmt_desc = LORA_FORMATS[fmt]
            pending.append(
                PendingSpec(
                    task_id=f"lora_{fmt}_{style}",
                    slot="lora",
                    blueprint="lora_qwen3_1p7b",
                    num_outputs=1,
                    labels=["peft_lora_cartridge"],
                    prompts=[
                        f"Qwen3-1.7B PEFT LoRA adapter cartridge emitting {fmt_desc} in {style_desc}",
                        f"PEFT LoRA cartridge for Qwen3-1.7B formatting responses as {fmt_desc} with {style_desc}",
                        f"Qwen3-1.7B LoRA behavioral adapter: {fmt_desc} + {style_desc}",
                    ],
                    state_dict=aligned_sd,
                    oracle_metric=round(te_nll, 4),
                )
            )

        del q_lm
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        log(f"  Qwen3-1.7B LoRA cartridges built: {len(pending) - lora_before}")

        # ---------------------------------------------------------------------
        # Batch-Encode All 10-Slot Specialists through Theta-3B & Cache!
        # ---------------------------------------------------------------------
        log(f"\n[Theta-3B] Batch-encoding {len(pending)} models across 10 slots & 11 blueprints...")
        t_enc0 = time.time()
        zoo_items = batch_encode_pending(bridge, pending, batch_size=16)
        log(f"  Encoded {len(zoo_items)} models in {time.time() - t_enc0:.1f}s!")
        zoo_cache_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"zoo_items": zoo_items, "ref_lora_sd": ref_lora_sd}, zoo_cache_path)
        log(f"  Cached encoded 10-slot zoo to {zoo_cache_path}")

    slot_counts: dict[str, int] = defaultdict(int)
    bp_counts: dict[str, int] = defaultdict(int)
    for it in zoo_items:
        slot_counts[it.slot] += 1
        bp_counts[it.blueprint] += 1
    log(f"  Slot counts (10 slots): {dict(slot_counts)}")
    log(f"  Blueprint counts (11 blueprints): {dict(bp_counts)}")

    ref_zoo_embs: dict[str, list[float]] = {}
    for bp_k in sorted(bp_counts.keys()):
        vecs = [it.latents.mean(dim=0) for it in zoo_items if it.blueprint == bp_k]
        if vecs:
            ref_zoo_embs[bp_k] = torch.stack(vecs).mean(dim=0).tolist()

    # =========================================================================
    # Train Unified 10-Slot Dual-Manifold LapeFlowTransformer v0.3
    # =========================================================================
    log("\n[Flow v0.3] Training Dual-Manifold 10-slot LapeFlowTransformer (Eigen-Subspace Body + Arbitrary-K Head DiT)...")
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
    all_lat = torch.cat([it.latents for it in zoo_items], dim=0)
    generator.set_latent_stats(all_lat.mean(dim=0), all_lat.std(dim=0).clamp(min=0.05))
    generator.prior_bank = build_prior_bank(zoo_items, max_rank=cfg.subspace_rank)

    item_pconds: list[list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]] = []
    item_sub_targets: list[tuple[torch.Tensor, int, torch.Tensor, torch.Tensor]] = []
    item_head_slices: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    head_buckets: dict[int, list[int]] = defaultdict(list)
    train_prompt_index: list[tuple[int, torch.Tensor]] = []

    r_max = cfg.subspace_rank
    for idx_it, it in enumerate(zoo_items):
        pcond = prompt_enc.encode_with_tokens(it.prompts, max_tokens=cfg.max_prompt_tokens)
        lbl_vecs = prompt_enc.encode([f"{it.slot} class: {lbl}" for lbl in it.labels])
        b_mask, h_mask = split_body_and_head_masks(it.pos, it.reference_state_dict)
        has_head = bool(h_mask.any())

        plist = []
        for k in range(len(it.prompts)):
            t_sem_full = build_token_semantic_conditioning(
                pos=it.pos,
                reference_state_dict=it.reference_state_dict,
                pooled_prompt=pcond.pooled[k],
                label_vecs=lbl_vecs,
            )
            t_sem_h = t_sem_full[h_mask] if has_head else t_sem_full[:1]
            plist.append((pcond.pooled[k], pcond.tokens[k], pcond.mask[k], t_sem_h))
            train_prompt_index.append((idx_it, pcond.pooled[k]))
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

    item_slot_weights = torch.tensor(
        [1.0 / (slot_counts[it.slot] ** 0.90) for it in zoo_items],
        dtype=torch.float32,
    )
    item_slot_weights = item_slot_weights / item_slot_weights.sum()

    head_bkeys = sorted(head_buckets.keys())
    head_bweights = torch.tensor(
        [sum(1.0 / (slot_counts[zoo_items[i].slot] ** 0.85) for i in head_buckets[hk]) for hk in head_bkeys],
        dtype=torch.float32,
    )
    head_bweights = head_bweights / head_bweights.sum()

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
        step_loss = 0.0
        for _ in range(args.grad_accum):
            # 1) Eigen-Subspace Body Flow mini-batch across all 10 slots
            sub_chosen = torch.multinomial(item_slot_weights, args.micro_batch, replacement=True).tolist()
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

            # 2) Arbitrary-K Semantic Head DiT Flow mini-batch across classifier/policy heads
            hb_idx = int(torch.multinomial(head_bweights, 1).item())
            hk = head_bkeys[hb_idx]
            h_chosen = [random.choice(head_buckets[hk]) for _ in range(args.micro_batch)]
            zh_b = torch.stack([item_head_slices[i][0] for i in h_chosen]).to(device)
            posh_b = torch.stack([item_head_slices[i][1] for i in h_chosen]).to(device)
            lapeh_b = torch.stack([item_head_slices[i][2] for i in h_chosen]).to(device)
            tmh_b = torch.stack([item_head_slices[i][3] for i in h_chosen]).to(device)
            tsh_b = torch.stack([item_head_slices[i][4] for i in h_chosen]).to(device)
            vmh_b = torch.ones((args.micro_batch, hk), dtype=torch.bool, device=device)

            hpp_l, hpt_l, hpm_l, htsem_l = [], [], [], []
            for i in h_chosen:
                pp, pt, pm, tsem_h = random.choice(item_pconds[i])
                hpp_l.append(pp)
                hpt_l.append(pt)
                hpm_l.append(pm)
                htsem_l.append(tsem_h)

            with torch.autocast(device.type, enabled=(device.type == "cuda"), dtype=torch.bfloat16):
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
                    token_sem=torch.stack(htsem_l).to(device),
                    tok_mean=tmh_b,
                    tok_std=tsh_b,
                )
                loss = (loss_sub + loss_head) / args.grad_accum
            loss.backward()
            step_loss += float(loss.item())

        torch.nn.utils.clip_grad_norm_(generator.parameters(), 1.0)
        opt.step()
        sched.step()
        with torch.no_grad():
            for p_ema, p_cur in zip(ema_gen.parameters(), generator.parameters()):
                p_ema.mul_(ema_decay).add_(p_cur, alpha=1.0 - ema_decay)

        loss_hist.append(step_loss)
        if step % 500 == 0 or step == 1 or step == args.flow_steps_train:
            rec = sum(loss_hist[-80:]) / len(loss_hist[-80:])
            log(f"  [Dual-Flow v0.3 step {step:4d}/{args.flow_steps_train}] loss={rec:.4f} | elapsed={time.time() - t_tr0:.1f}s")

    ckpt_path = args.out_checkpoint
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
        ckpt_path,
        metadata={
            "version": "0.3.0",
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
    log(f"  Saved v0.3 unified 10-slot EMA checkpoint to {ckpt_path} (train time: {flow_train_sec}s)")

    # =========================================================================
    # Zero-Shot Compositional Evaluation Across All 10 Slots (K=0 gradient steps!)
    # =========================================================================
    log("\n=== Evaluating mvm v0.3 Zero-Shot Compositional Synthesis Across All 10 Slots ===")
    train_p_mat = F.normalize(torch.stack([vec for _, vec in train_prompt_index]), dim=-1)

    def decode_nearest_copy(prompt_str: str, bp_name: str, num_out: int) -> tuple[nn.Module | None, str]:
        q = F.normalize(prompt_enc.encode([prompt_str]), dim=-1)
        sims = (q @ train_p_mat.T).squeeze(0)
        for idx_p in torch.argsort(sims, descending=True).tolist():
            cand = zoo_items[train_prompt_index[idx_p][0]]
            if cand.blueprint == bp_name and cand.num_outputs == num_out:
                prep_c = bridge.prepare_single_window(build_blueprint_model(bp_name, num_outputs=num_out))
                m_c = build_blueprint_model(bp_name, num_outputs=num_out).to(device).eval()
                m_c.load_state_dict(bridge.decode_single_window(cand.latents, prep_c), strict=True)
                return m_c, cand.task_id
        return None, "no_matching_arity_in_train"

    vended_root = ROOT / "runs" / "evaluation_v3" / "vended"
    results: dict[str, Any] = {
        "version": "0.3.0",
        "zoo_size": len(zoo_items),
        "slot_counts": dict(slot_counts),
        "blueprint_counts": dict(bp_counts),
        "train_steps": args.flow_steps_train,
        "flow_train_seconds": flow_train_sec,
        "vision": [],
        "audio": [],
        "text": [],
        "timeseries": [],
        "tabular": [],
        "rl": [],
        "embed": [],
        "diffusion": [],
        "tiny_lm": [],
        "lora": [],
        "summary": {},
    }

    def run_cls_eval(
        section: str,
        tasks: list[dict[str, Any]],
        default_bp: str,
        x_tr_d: torch.Tensor,
        y_tr_d: torch.Tensor,
        x_te_d: torch.Tensor,
        y_te_d: torch.Tensor,
        base_m_map: dict[str, tuple[nn.Module, torch.Tensor | None]],
    ) -> None:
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
            nn_m, nn_id = decode_nearest_copy(task["prompt"], bp, k_out)
            nn_acc = eval_subset_classifier(nn_m, x_te_d, y_te_d, task["groups"]) if nn_m is not None else 100.0 / k_out

            if need_full_build:
                bm, cmid = base_m_map[bp]
                or_m = finetune_specialist(bm, bp, x_tr_d, y_tr_d, task["groups"], steps=85, seed=9500, cached_mid=cmid)
                z_o, p_o = bridge.encode_single_window(or_m, pad_to_window=False)
                or_dec = build_blueprint_model(bp, num_outputs=k_out).to(device).eval()
                or_dec.load_state_dict(bridge.decode_single_window(z_o, p_o), strict=True)
                ceil_acc = eval_subset_classifier(or_dec, x_te_d, y_te_d, task["groups"])
            else:
                ceil_acc = float(prev_oracle_by_id.get(task["task_id"], {}).get("oracle_theta_ceiling_acc", 0.0))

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
                f"  [{section:10s}] {task['task_id']:34s} | chance={chance:4.1f}% | copy={nn_acc:5.1f}% | mvm={mvm_acc:5.1f}% | ceil={ceil_acc:5.1f}% | R2={row['roundtrip_r2']:.3f}"
            )

    run_cls_eval(
        "vision", heldout_vision_tasks, "vision_convnext_pico", vx_tr, vy_tr, vx_te, vy_te,
        {"vision_convnext_pico": (cnx_base, cnx_mid), "vision_mini_vit": (vit_base, vit_mid)},
    )
    run_cls_eval("audio", heldout_audio_tasks, "audio_conv1d_ln", ax_tr, ay_tr, ax_te, ay_te, {"audio_conv1d_ln": (aud_base, None)})
    run_cls_eval("text", heldout_text_tasks, "text_conv1d_ln", tx_tr, ty_tr, tx_te, ty_te, {"text_conv1d_ln": (txt_base, None)})
    run_cls_eval("timeseries", heldout_ts_tasks, "timeseries_conv1d_ln", tsx_tr, tsy_tr, tsx_te, tsy_te, {"timeseries_conv1d_ln": (ts_base, None)})
    run_cls_eval("tabular", heldout_tab_tasks, "tabular_mlp_ln", tabx_tr, taby_tr, tabx_te, taby_te, {"tabular_mlp_ln": (tab_base, None)})

    # [6/10] RL Evaluation
    for task in heldout_rl_tasks:
        out_d = vended_root / task["task_id"]
        res = vend_model(
            prompt=task["prompt"],
            out_dir=out_d,
            checkpoint_path=ckpt_path,
            steps=32,
            cfg_scale=1.6,
            seed=42,
            device=str(device),
            verify=True,
        )
        vm, _ = load_vended_model(out_d)
        mvm_s = eval_lander(vm.to(device), device, **task["params"])["success_pct"]
        rnd_s = eval_lander(None, device, **task["params"])["success_pct"]
        nn_m, nn_id = decode_nearest_copy(task["prompt"], "rl_policy_mlp", 4)
        nn_s = eval_lander(nn_m, device, **task["params"])["success_pct"] if nn_m is not None else rnd_s
        row = {
            "task_id": task["task_id"],
            "prompt": task["prompt"],
            "random_success_pct": rnd_s,
            "nearest_train_copy_pct": nn_s,
            "nearest_train_id": nn_id,
            "mvm_zeroshot_success_pct": mvm_s,
            "on_theta_manifold": res["verification"]["on_theta_manifold"],
            "roundtrip_r2": res["verification"]["roundtrip_global_r2"],
            "ref_zoo_nearest": res["summary"]["verification"]["reference_zoo_nearest"],
        }
        results["rl"].append(row)
        log(f"  [rl        ] {task['task_id']:34s} | rand={rnd_s:5.1f}% | copy={nn_s:5.1f}% | mvm={mvm_s:5.1f}% | R2={row['roundtrip_r2']:.3f}")

    # [7/10] Embed (MiniCLIP) Evaluation
    for da, db in heldout_embed_pairs:
        desc_a, concepts_a = EMBED_DOMAINS[da]
        desc_b, concepts_b = EMBED_DOMAINS[db]
        cids = [vname_to_id[c] for c in (concepts_a + concepts_b)]
        tid = f"embed_heldout_{da}__{db}"
        prompt_s = f"Cross-modal 64-d MiniCLIP image-text embedding model for {desc_a} and {desc_b}"
        out_d = vended_root / tid
        res = vend_model(
            prompt=prompt_s,
            out_dir=out_d,
            checkpoint_path=ckpt_path,
            steps=32,
            cfg_scale=1.8,
            seed=42,
            device=str(device),
            verify=True,
        )
        vm, _ = load_vended_model(out_d)
        mvm_ev = eval_miniclip_domain(vm.to(device), cids)
        nn_m, nn_id = decode_nearest_copy(prompt_s, "embed_miniclip", 64)
        nn_ev = eval_miniclip_domain(nn_m, cids) if nn_m is not None else {"img2txt_recall1_pct": 5.0, "img2img_1nn_pct": 5.0}

        if need_full_build:
            or_m = finetune_miniclip_domain(cids, steps=260, seed=9600)
            z_o, p_o = bridge.encode_single_window(or_m, pad_to_window=False)
            or_dec = build_blueprint_model("embed_miniclip", num_outputs=64).to(device).eval()
            or_dec.load_state_dict(bridge.decode_single_window(z_o, p_o), strict=True)
            ceil_ev = eval_miniclip_domain(or_dec, cids)
        else:
            ceil_ev = {"img2txt_recall1_pct": float(prev_oracle_by_id.get(tid, {}).get("oracle_theta_ceiling_recall1_pct", 0.0))}

        row = {
            "task_id": tid,
            "prompt": prompt_s,
            "chance_recall1_pct": 5.0,
            "nearest_train_copy_recall1_pct": nn_ev["img2txt_recall1_pct"],
            "nearest_train_id": nn_id,
            "mvm_zeroshot_recall1_pct": mvm_ev["img2txt_recall1_pct"],
            "mvm_zeroshot_img2img_1nn_pct": mvm_ev["img2img_1nn_pct"],
            "oracle_theta_ceiling_recall1_pct": ceil_ev["img2txt_recall1_pct"],
            "on_theta_manifold": res["verification"]["on_theta_manifold"],
            "roundtrip_r2": res["verification"]["roundtrip_global_r2"],
            "ref_zoo_nearest": res["summary"]["verification"]["reference_zoo_nearest"],
        }
        results["embed"].append(row)
        log(
            f"  [embed     ] {tid:34s} | chance= 5.0% | copy={nn_ev['img2txt_recall1_pct']:5.1f}% | mvm={mvm_ev['img2txt_recall1_pct']:5.1f}% (1NN={mvm_ev['img2img_1nn_pct']:4.1f}%) | ceil={ceil_ev['img2txt_recall1_pct']:5.1f}% | R2={row['roundtrip_r2']:.3f}"
        )

    # [8/10] Diffusion (ImageFlowUNet32) Evaluation
    for c_idx, g_idx in heldout_diffusion_pairs:
        c_name, _ = DIFFUSION_COLORS[c_idx]
        g_name, _ = DIFFUSION_GARMENTS[g_idx]
        tid = f"diff_heldout_{c_name.replace(' ', '_')}_{g_name.replace(' ', '_')}"
        prompt_s = f"32x32 RGB image diffusion generator for {c_name} {g_name}"
        out_d = vended_root / tid
        res = vend_model(
            prompt=prompt_s,
            out_dir=out_d,
            checkpoint_path=ckpt_path,
            steps=32,
            cfg_scale=1.8,
            seed=42,
            device=str(device),
            verify=True,
        )
        vm, _ = load_vended_model(out_d)
        mvm_ev = eval_diffusion_pair(vm.to(device), c_idx, g_idx, n_samples=64)
        nn_m, nn_id = decode_nearest_copy(prompt_s, "diffusion_unet_32", 3)
        nn_ev = eval_diffusion_pair(nn_m, c_idx, g_idx, n_samples=64) if nn_m is not None else {"shape_hit_pct": 12.5, "color_hit_pct": 16.67, "joint_color_shape_hit_pct": 2.08}

        if need_full_build:
            or_m = finetune_diffusion_pair(c_idx, g_idx, steps=340, seed=9700)
            z_o, p_o = bridge.encode_single_window(or_m, pad_to_window=False)
            or_dec = build_blueprint_model("diffusion_unet_32", num_outputs=3).to(device).eval()
            or_dec.load_state_dict(bridge.decode_single_window(z_o, p_o), strict=True)
            ceil_ev = eval_diffusion_pair(or_dec, c_idx, g_idx, n_samples=64)
        else:
            ceil_ev = {"joint_color_shape_hit_pct": float(prev_oracle_by_id.get(tid, {}).get("oracle_theta_ceiling_joint_pct", 0.0))}

        row = {
            "task_id": tid,
            "prompt": prompt_s,
            "chance_joint_pct": 2.08,
            "nearest_train_copy_joint_pct": nn_ev["joint_color_shape_hit_pct"],
            "nearest_train_id": nn_id,
            "mvm_zeroshot_shape_hit_pct": mvm_ev["shape_hit_pct"],
            "mvm_zeroshot_color_hit_pct": mvm_ev["color_hit_pct"],
            "mvm_zeroshot_joint_hit_pct": mvm_ev["joint_color_shape_hit_pct"],
            "oracle_theta_ceiling_joint_pct": ceil_ev["joint_color_shape_hit_pct"],
            "preview_png": str(out_d / "samples_preview.png"),
            "on_theta_manifold": res["verification"]["on_theta_manifold"],
            "roundtrip_r2": res["verification"]["roundtrip_global_r2"],
            "ref_zoo_nearest": res["summary"]["verification"]["reference_zoo_nearest"],
        }
        results["diffusion"].append(row)
        log(
            f"  [diffusion ] {tid:34s} | copy_joint={nn_ev['joint_color_shape_hit_pct']:4.1f}% | mvm_shape={mvm_ev['shape_hit_pct']:5.1f}% color={mvm_ev['color_hit_pct']:5.1f}% joint={mvm_ev['joint_color_shape_hit_pct']:5.1f}% | ceil={ceil_ev['joint_color_shape_hit_pct']:5.1f}% | R2={row['roundtrip_r2']:.3f}"
        )

    # [9/10] TinyCharGPT Evaluation
    fmt_labels = {
        "json": "JSON object lines",
        "sql": "SQL SELECT query statements",
        "kv": "pipe-separated key-value config lines",
        "xml": "XML element tags",
    }
    for fmt, s_name in heldout_chargpt_pairs:
        sc = CHARGPT_SCHEMAS[s_name]
        tid = f"chargpt_heldout_{fmt}_{s_name}"
        prompt_s = f"Tiny Char-GPT language model generating {fmt_labels[fmt]} for {sc['desc']}"
        out_d = vended_root / tid
        res = vend_model(
            prompt=prompt_s,
            out_dir=out_d,
            checkpoint_path=ckpt_path,
            steps=32,
            cfg_scale=1.8,
            seed=42,
            device=str(device),
            verify=True,
        )
        vm, _ = load_vended_model(out_d)
        mvm_ev = eval_chargpt_pair(vm.to(device), fmt, s_name, n_gen=24)
        nn_m, nn_id = decode_nearest_copy(prompt_s, "tiny_chargpt_2l", 96)
        nn_ev = eval_chargpt_pair(nn_m, fmt, s_name, n_gen=24)

        if need_full_build:
            or_m = finetune_chargpt_pair(fmt, s_name, steps=280, seed=9800)
            z_o, p_o = bridge.encode_single_window(or_m, pad_to_window=False)
            or_dec = build_blueprint_model("tiny_chargpt_2l", num_outputs=96).to(device).eval()
            or_dec.load_state_dict(bridge.decode_single_window(z_o, p_o), strict=True)
            ceil_ev = eval_chargpt_pair(or_dec, fmt, s_name, n_gen=24)
        else:
            old_cg = prev_oracle_by_id.get(tid, {})
            ceil_ev = {
                "heldout_bpc": float(old_cg.get("oracle_theta_ceiling_bpc", 0.8)),
                "joint_syntax_schema_pct": float(old_cg.get("oracle_theta_ceiling_joint_pct", 0.0)),
            }

        row = {
            "task_id": tid,
            "prompt": prompt_s,
            "uniform_bpc": round(math.log2(96), 4),
            "nearest_train_copy_bpc": nn_ev["heldout_bpc"],
            "nearest_train_copy_joint_pct": nn_ev["joint_syntax_schema_pct"],
            "nearest_train_id": nn_id,
            "mvm_zeroshot_bpc": mvm_ev["heldout_bpc"],
            "mvm_zeroshot_syntax_valid_pct": mvm_ev["syntax_valid_pct"],
            "mvm_zeroshot_joint_pct": mvm_ev["joint_syntax_schema_pct"],
            "mvm_sample_line": mvm_ev["sample_line"],
            "oracle_theta_ceiling_bpc": ceil_ev["heldout_bpc"],
            "oracle_theta_ceiling_joint_pct": ceil_ev["joint_syntax_schema_pct"],
            "on_theta_manifold": res["verification"]["on_theta_manifold"],
            "roundtrip_r2": res["verification"]["roundtrip_global_r2"],
            "ref_zoo_nearest": res["summary"]["verification"]["reference_zoo_nearest"],
        }
        results["tiny_lm"].append(row)
        log(
            f"  [tiny_lm   ] {tid:34s} | copy_bpc={nn_ev['heldout_bpc']:4.2f} | mvm_bpc={mvm_ev['heldout_bpc']:4.2f} syn={mvm_ev['syntax_valid_pct']:5.1f}% joint={mvm_ev['joint_syntax_schema_pct']:5.1f}% | ceil_bpc={ceil_ev['heldout_bpc']:4.2f} | R2={row['roundtrip_r2']:.3f}"
        )

    # [10/10] Qwen3-1.7B PEFT LoRA Evaluation (Live on Frozen Qwen/Qwen3-1.7B!)
    log("  Loading frozen Qwen/Qwen3-1.7B for live zero-shot PEFT LoRA cartridge evaluation...")
    qwen_id = "Qwen/Qwen3-1.7B"
    try:
        q_tok = AutoTokenizer.from_pretrained(qwen_id, local_files_only=True)
        q_lm = AutoModelForCausalLM.from_pretrained(
            qwen_id, local_files_only=True, dtype=torch.bfloat16
        ).to(device).eval()
    except Exception:
        q_tok = AutoTokenizer.from_pretrained(qwen_id, local_files_only=False)
        q_lm = AutoModelForCausalLM.from_pretrained(
            qwen_id, local_files_only=False, dtype=torch.bfloat16
        ).to(device).eval()
    q_lm.requires_grad_(False)
    pad_id = q_tok.eos_token_id

    def eval_lora_cartridge_live(cart_mod: QwenLoRACartridge | None, fmt: str, style: str) -> dict[str, Any]:
        handles = attach_lora_to_causal_lm(q_lm, cart_mod.to(device)) if cart_mod is not None else []
        try:
            seqs, lbls = [], []
            for tp in LORA_TOPICS_TEST:
                p_ids = q_tok.encode(f"Input: {tp}\nResponse:", add_special_tokens=False)
                t_ids = q_tok.encode(format_lora_target(fmt, style, tp), add_special_tokens=False) + [pad_id]
                seqs.append(p_ids + t_ids)
                lbls.append([-100] * len(p_ids) + t_ids)
            max_l = max(len(s) for s in seqs)
            inp_t = torch.full((len(seqs), max_l), pad_id, dtype=torch.long, device=device)
            att_t = torch.zeros((len(seqs), max_l), dtype=torch.long, device=device)
            lbl_t = torch.full((len(seqs), max_l), -100, dtype=torch.long, device=device)
            for idx_s, (s, l) in enumerate(zip(seqs, lbls)):
                inp_t[idx_s, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
                att_t[idx_s, : len(s)] = 1
                lbl_t[idx_s, : len(l)] = torch.tensor(l, dtype=torch.long, device=device)
            with torch.no_grad():
                nll = float(q_lm(input_ids=inp_t, attention_mask=att_t, labels=lbl_t).loss.item())

            fmt_hits = 0
            joint_hits = 0
            sample_reply = ""
            for idx_t, tp in enumerate(LORA_TOPICS_TEST):
                enc = q_tok(f"Input: {tp}\nResponse:", return_tensors="pt", add_special_tokens=False)
                p_ids = enc.input_ids.to(device)
                p_att = enc.attention_mask.to(device)
                with torch.no_grad():
                    gen = q_lm.generate(
                        p_ids,
                        attention_mask=p_att,
                        max_new_tokens=36,
                        do_sample=False,
                        pad_token_id=pad_id,
                    )
                reply = q_tok.decode(gen[0, p_ids.shape[1] :], skip_special_tokens=True).strip()
                if idx_t == 0:
                    sample_reply = reply[:110]
                f_ok, j_ok = check_lora_output(reply, fmt, style, tp)
                if f_ok:
                    fmt_hits += 1
                if j_ok:
                    joint_hits += 1
            n_t = len(LORA_TOPICS_TEST)
            return {
                "target_nll": round(nll, 4),
                "format_hit_pct": round(100.0 * fmt_hits / n_t, 2),
                "joint_format_style_hit_pct": round(100.0 * joint_hits / n_t, 2),
                "sample_reply": sample_reply,
            }
        finally:
            for h in handles:
                h.remove()

    for fmt, style in heldout_lora_pairs:
        style_desc, _ = LORA_STYLES[style]
        fmt_desc = LORA_FORMATS[fmt]
        tid = f"lora_heldout_{fmt}_{style}"
        prompt_s = f"Qwen3-1.7B PEFT LoRA adapter cartridge emitting {fmt_desc} in {style_desc}"
        out_d = vended_root / tid
        res = vend_model(
            prompt=prompt_s,
            out_dir=out_d,
            checkpoint_path=ckpt_path,
            steps=32,
            cfg_scale=1.8,
            seed=42,
            device=str(device),
            verify=True,
        )
        base_ev = eval_lora_cartridge_live(None, fmt, style)
        vm, _ = load_vended_model(out_d)
        mvm_ev = eval_lora_cartridge_live(vm, fmt, style)
        nn_m, nn_id = decode_nearest_copy(prompt_s, "lora_qwen3_1p7b", 1)
        nn_ev = eval_lora_cartridge_live(nn_m, fmt, style)

        row = {
            "task_id": tid,
            "prompt": prompt_s,
            "base_qwen_unadapted_nll": base_ev["target_nll"],
            "base_qwen_format_hit_pct": base_ev["format_hit_pct"],
            "nearest_train_copy_nll": nn_ev["target_nll"],
            "nearest_train_copy_joint_pct": nn_ev["joint_format_style_hit_pct"],
            "nearest_train_id": nn_id,
            "mvm_zeroshot_nll": mvm_ev["target_nll"],
            "mvm_zeroshot_format_hit_pct": mvm_ev["format_hit_pct"],
            "mvm_zeroshot_joint_pct": mvm_ev["joint_format_style_hit_pct"],
            "mvm_sample_reply": mvm_ev["sample_reply"],
            "peft_adapter_config": str(out_d / "adapter_config.json"),
            "on_theta_manifold": res["verification"]["on_theta_manifold"],
            "roundtrip_r2": res["verification"]["roundtrip_global_r2"],
            "ref_zoo_nearest": res["summary"]["verification"]["reference_zoo_nearest"],
        }
        results["lora"].append(row)
        log(
            f"  [lora      ] {tid:34s} | base_nll={base_ev['target_nll']:4.2f} (0%) | copy_nll={nn_ev['target_nll']:4.2f} ({nn_ev['joint_format_style_hit_pct']:4.1f}%) | mvm_nll={mvm_ev['target_nll']:4.2f} fmt={mvm_ev['format_hit_pct']:5.1f}% joint={mvm_ev['joint_format_style_hit_pct']:5.1f}% | R2={row['roundtrip_r2']:.3f}"
        )

    # =========================================================================
    # Aggregate 10-Slot v0.3 Summary
    # =========================================================================
    summary: dict[str, Any] = {}
    for sec in ("vision", "audio", "text", "timeseries", "tabular"):
        rows = results[sec]
        summary[f"{sec}_mean_chance_acc"] = round(sum(r["chance_acc"] for r in rows) / len(rows), 2)
        summary[f"{sec}_mean_nn_copy_acc"] = round(sum(r["nearest_train_copy_acc"] for r in rows) / len(rows), 2)
        summary[f"{sec}_mean_mvm_zeroshot_acc"] = round(sum(r["mvm_zeroshot_acc"] for r in rows) / len(rows), 2)
        summary[f"{sec}_mean_oracle_ceiling_acc"] = round(sum(r["oracle_theta_ceiling_acc"] for r in rows) / len(rows), 2)

    summary["rl_mean_random_success_pct"] = round(sum(r["random_success_pct"] for r in results["rl"]) / len(results["rl"]), 2)
    summary["rl_mean_nn_copy_success_pct"] = round(sum(r["nearest_train_copy_pct"] for r in results["rl"]) / len(results["rl"]), 2)
    summary["rl_mean_mvm_zeroshot_success_pct"] = round(sum(r["mvm_zeroshot_success_pct"] for r in results["rl"]) / len(results["rl"]), 2)

    summary["embed_chance_recall1_pct"] = 5.0
    summary["embed_mean_nn_copy_recall1_pct"] = round(sum(r["nearest_train_copy_recall1_pct"] for r in results["embed"]) / len(results["embed"]), 2)
    summary["embed_mean_mvm_zeroshot_recall1_pct"] = round(sum(r["mvm_zeroshot_recall1_pct"] for r in results["embed"]) / len(results["embed"]), 2)
    summary["embed_mean_oracle_ceiling_recall1_pct"] = round(sum(r["oracle_theta_ceiling_recall1_pct"] for r in results["embed"]) / len(results["embed"]), 2)

    summary["diffusion_chance_joint_pct"] = 2.08
    summary["diffusion_mean_nn_copy_joint_pct"] = round(sum(r["nearest_train_copy_joint_pct"] for r in results["diffusion"]) / len(results["diffusion"]), 2)
    summary["diffusion_mean_mvm_shape_hit_pct"] = round(sum(r["mvm_zeroshot_shape_hit_pct"] for r in results["diffusion"]) / len(results["diffusion"]), 2)
    summary["diffusion_mean_mvm_color_hit_pct"] = round(sum(r["mvm_zeroshot_color_hit_pct"] for r in results["diffusion"]) / len(results["diffusion"]), 2)
    summary["diffusion_mean_mvm_joint_hit_pct"] = round(sum(r["mvm_zeroshot_joint_hit_pct"] for r in results["diffusion"]) / len(results["diffusion"]), 2)
    summary["diffusion_mean_oracle_ceiling_joint_pct"] = round(sum(r["oracle_theta_ceiling_joint_pct"] for r in results["diffusion"]) / len(results["diffusion"]), 2)

    summary["tiny_lm_uniform_bpc"] = round(math.log2(96), 4)
    summary["tiny_lm_mean_nn_copy_bpc"] = round(sum(r["nearest_train_copy_bpc"] for r in results["tiny_lm"]) / len(results["tiny_lm"]), 4)
    summary["tiny_lm_mean_mvm_zeroshot_bpc"] = round(sum(r["mvm_zeroshot_bpc"] for r in results["tiny_lm"]) / len(results["tiny_lm"]), 4)
    summary["tiny_lm_mean_mvm_syntax_valid_pct"] = round(sum(r["mvm_zeroshot_syntax_valid_pct"] for r in results["tiny_lm"]) / len(results["tiny_lm"]), 2)
    summary["tiny_lm_mean_mvm_joint_pct"] = round(sum(r["mvm_zeroshot_joint_pct"] for r in results["tiny_lm"]) / len(results["tiny_lm"]), 2)

    summary["lora_mean_base_qwen_nll"] = round(sum(r["base_qwen_unadapted_nll"] for r in results["lora"]) / len(results["lora"]), 4)
    summary["lora_mean_nn_copy_nll"] = round(sum(r["nearest_train_copy_nll"] for r in results["lora"]) / len(results["lora"]), 4)
    summary["lora_mean_mvm_zeroshot_nll"] = round(sum(r["mvm_zeroshot_nll"] for r in results["lora"]) / len(results["lora"]), 4)
    summary["lora_mean_mvm_format_hit_pct"] = round(sum(r["mvm_zeroshot_format_hit_pct"] for r in results["lora"]) / len(results["lora"]), 2)
    summary["lora_mean_mvm_joint_pct"] = round(sum(r["mvm_zeroshot_joint_pct"] for r in results["lora"]) / len(results["lora"]), 2)

    all_eval_rows = [r for sec in ("vision", "audio", "text", "timeseries", "tabular", "rl", "embed", "diffusion", "tiny_lm", "lora") for r in results[sec]]
    summary["total_heldout_models_evaluated"] = len(all_eval_rows)
    summary["theta_manifold_pass_count"] = sum(1 for r in all_eval_rows if r["on_theta_manifold"])
    summary["total_seconds"] = round(time.time() - t_start_all, 2)
    results["summary"] = summary

    log("\n=== v0.3 10-SLOT SUMMARY ===")
    log(json.dumps(summary, indent=2))

    rep_path = ROOT / "runs" / "evaluation_v3" / "zero_shot_report_v3.json"
    rep_path.parent.mkdir(parents=True, exist_ok=True)
    rep_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    log(f"Saved full v0.3 10-slot evaluation report to {rep_path}")


if __name__ == "__main__":
    main()
