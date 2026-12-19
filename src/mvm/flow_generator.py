from __future__ import annotations

import json
import math
import sys
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file


@dataclass
class FlowGeneratorConfig:
    latent_dim: int = 128
    lape_dim: int = 512
    prompt_dim: int = 768
    max_prompt_tokens: int = 64
    d_model: int = 384
    num_layers: int = 6
    num_heads: int = 6
    mlp_ratio: int = 4
    prompt_dropout: float = 0.12
    subspace_rank: int = 48
    subspace_layers: int = 4
    max_blueprints: int = 32
    sliding_block_rank: int = 32
    sliding_block_layers: int = 4
    eval_cond_dim: int = 0
    eval_dropout: float = 0.20


class LatentEvalHead(nn.Module):
    """Predicts normalized K-axis capability deltas `Delta_e` from `[1 + L, R_max]` block coordinates.

    Pools `[stem, early_1/3_blocks, mid_1/3_blocks, late_1/3_blocks]` so gradient-guided ODE steering
    (`d/dc <w_user, R_psi(c_t, t, bp)>`) routes early, middle, and late layers heterogeneously.
    """

    def __init__(
        self,
        max_rank: int,
        eval_dim: int,
        d_model: int = 256,
        max_blueprints: int = 32,
    ) -> None:
        super().__init__()
        self.max_rank = max_rank
        self.eval_dim = eval_dim
        self.max_blueprints = max_blueprints
        self.bp_emb = nn.Embedding(max_blueprints, d_model)
        self.time_sin = Sinusoidal1D(d_model)
        self.zone_proj = nn.Linear(max_rank * 4, d_model)
        self.net = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
            nn.SiLU(),
            nn.Linear(d_model, eval_dim),
        )
        nn.init.normal_(self.bp_emb.weight, std=0.02)
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(
        self,
        c_seq: torch.Tensor,
        t: torch.Tensor,
        bp_ids: torch.Tensor,
        window_valid_mask: torch.Tensor | None = None,
        mode_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        eff_c = c_seq
        if mode_mask is not None:
            eff_c = eff_c * mode_mask.to(eff_c.dtype)
        if window_valid_mask is not None:
            eff_c = eff_c * window_valid_mask.unsqueeze(-1).to(eff_c.dtype)

        stem = eff_c[:, 0, :]
        blks = eff_c[:, 1:, :]
        n_b = blks.shape[1]
        if n_b == 0:
            z1 = z2 = z3 = torch.zeros_like(stem)
        else:
            s1 = max(1, n_b // 3)
            s2 = max(s1 + 1, (2 * n_b) // 3) if n_b >= 2 else n_b
            z1 = blks[:, :s1, :].mean(dim=1)
            z2 = blks[:, s1:s2, :].mean(dim=1) if s2 > s1 else z1
            z3 = blks[:, s2:, :].mean(dim=1) if n_b > s2 else z2

        pooled = torch.cat([stem, z1, z2, z3], dim=-1)
        bp_c = bp_ids.long().clamp(0, self.max_blueprints - 1)
        h = (
            self.zone_proj(pooled)
            + self.bp_emb(bp_c).to(eff_c.dtype)
            + self.time_sin(t * 1000.0).to(eff_c.dtype)
        )
        return self.net(h)


class Sinusoidal1D(nn.Module):
    def __init__(self, dim: int, max_period: float = 10000.0) -> None:
        super().__init__()
        half = dim // 2
        freqs = torch.exp(
            -math.log(max_period)
            * torch.arange(0, half, dtype=torch.float32)
            / max(half, 1)
        )
        self.register_buffer("freqs", freqs, persistent=False)
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        angles = x.float().unsqueeze(-1) * self.freqs.to(x.device)
        emb = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)
        if self.dim % 2 == 1:
            emb = F.pad(emb, (0, 1))
        return emb


class Sinusoidal3DPos(nn.Module):
    """Encode Theta (layer, row, col) integer coordinates into d_model."""

    def __init__(self, d_model: int, band_dim: int = 64) -> None:
        super().__init__()
        self.enc = Sinusoidal1D(band_dim)
        self.proj = nn.Linear(band_dim * 3, d_model)

    def forward(self, pos: torch.Tensor) -> torch.Tensor:
        e0 = self.enc(pos[..., 0])
        e1 = self.enc(pos[..., 1])
        e2 = self.enc(pos[..., 2])
        return self.proj(torch.cat([e0, e1, e2], dim=-1))


def _modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return x * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)


class DiTFlowBlock(nn.Module):
    """AdaLN-Zero Transformer block with prompt-token cross-attention."""

    def __init__(self, d_model: int, num_heads: int, mlp_ratio: int = 4) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads

        self.norm1 = nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)
        self.qkv = nn.Linear(d_model, d_model * 3)
        self.proj = nn.Linear(d_model, d_model)

        self.norm_x = nn.LayerNorm(d_model, eps=1e-6)
        self.norm_ctx = nn.LayerNorm(d_model, eps=1e-6)
        self.xq = nn.Linear(d_model, d_model)
        self.xkv = nn.Linear(d_model, d_model * 2)
        self.xproj = nn.Linear(d_model, d_model)

        self.norm2 = nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model * mlp_ratio),
            nn.GELU(approximate="tanh"),
            nn.Linear(d_model * mlp_ratio, d_model),
        )
        self.adaln_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(d_model, 7 * d_model),
        )
        nn.init.zeros_(self.adaln_modulation[-1].weight)
        nn.init.zeros_(self.adaln_modulation[-1].bias)

    def forward(
        self,
        x: torch.Tensor,
        cond: torch.Tensor,
        prompt_ctx: torch.Tensor,
        prompt_mask: torch.Tensor | None = None,
        valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        (
            shift_msa,
            scale_msa,
            gate_msa,
            gate_xattn,
            shift_mlp,
            scale_mlp,
            gate_mlp,
        ) = self.adaln_modulation(cond).chunk(7, dim=-1)

        b, l, c = x.shape
        h = _modulate(self.norm1(x), shift_msa, scale_msa)
        qkv = (
            self.qkv(h)
            .reshape(b, l, 3, self.num_heads, self.head_dim)
            .permute(2, 0, 3, 1, 4)
        )
        q, k, v = qkv.unbind(0)

        attn_mask = None
        if valid_mask is not None and not bool(valid_mask.all()):
            attn_mask = valid_mask[:, None, None, :]
        attn = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        x = x + gate_msa.unsqueeze(1) * self.proj(attn.transpose(1, 2).reshape(b, l, c))

        t_len = prompt_ctx.shape[1]
        qx = (
            self.xq(self.norm_x(x))
            .reshape(b, l, self.num_heads, self.head_dim)
            .transpose(1, 2)
        )
        kv_ctx = (
            self.xkv(self.norm_ctx(prompt_ctx))
            .reshape(b, t_len, 2, self.num_heads, self.head_dim)
            .permute(2, 0, 3, 1, 4)
        )
        kx, vx = kv_ctx.unbind(0)
        x_mask = None
        if prompt_mask is not None and not bool(prompt_mask.all()):
            x_mask = prompt_mask[:, None, None, :]
        x_attn = F.scaled_dot_product_attention(qx, kx, vx, attn_mask=x_mask)
        x = x + gate_xattn.unsqueeze(1) * self.xproj(
            x_attn.transpose(1, 2).reshape(b, l, c)
        )

        h2 = _modulate(self.norm2(x), shift_mlp, scale_mlp)
        x = x + gate_mlp.unsqueeze(1) * self.mlp(h2)
        return x


class SubspaceModeFlowNet(nn.Module):
    """Conditional Flow Matching Transformer over blueprint eigen-weight coordinates [B, R_max].

    Eliminates neuron-permutation spectral collapse across unordered hidden layers by assigning each
    orthonormal eigen-model mode `(bp_id, m)` a learned mode query that cross-attends directly to the
    ordered prompt word tokens while interacting across modes via AdaLN-Zero self-attention.
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        num_layers: int = 4,
        max_rank: int = 48,
        max_blueprints: int = 32,
        mlp_ratio: int = 4,
    ) -> None:
        super().__init__()
        self.max_rank = max_rank
        self.max_blueprints = max_blueprints
        self.c_in = nn.Linear(1, d_model)
        self.mode_emb = nn.Parameter(torch.zeros(1, max_rank, d_model))
        self.bp_mode_emb = nn.Embedding(max_blueprints * max_rank, d_model)
        self.bp_cond_emb = nn.Embedding(max_blueprints, d_model)
        nn.init.normal_(self.mode_emb, std=0.02)
        nn.init.normal_(self.bp_mode_emb.weight, std=0.02)
        nn.init.normal_(self.bp_cond_emb.weight, std=0.02)

        self.blocks = nn.ModuleList(
            [
                DiTFlowBlock(d_model=d_model, num_heads=num_heads, mlp_ratio=mlp_ratio)
                for _ in range(num_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)
        self.final_adaln = nn.Sequential(nn.SiLU(), nn.Linear(d_model, 2 * d_model))
        self.v_out = nn.Linear(d_model, 1)
        nn.init.zeros_(self.final_adaln[-1].weight)
        nn.init.zeros_(self.final_adaln[-1].bias)
        nn.init.zeros_(self.v_out.weight)
        nn.init.zeros_(self.v_out.bias)

    def forward(
        self,
        c_t: torch.Tensor,
        bp_ids: torch.Tensor,
        cond_base: torch.Tensor,
        prompt_ctx: torch.Tensor,
        prompt_mask: torch.Tensor | None = None,
        mode_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        b, r = c_t.shape
        bp_clamped = bp_ids.long().clamp(0, self.max_blueprints - 1)
        mode_idx = torch.arange(r, device=c_t.device).unsqueeze(0).expand(b, r)
        flat_idx = bp_clamped.unsqueeze(1) * self.max_rank + mode_idx

        x = (
            self.c_in(c_t.unsqueeze(-1))
            + self.mode_emb[:, :r].to(c_t.dtype)
            + self.bp_mode_emb(flat_idx).to(c_t.dtype)
        )
        cond = cond_base + self.bp_cond_emb(bp_clamped).to(c_t.dtype)
        for blk in self.blocks:
            x = blk(
                x,
                cond,
                prompt_ctx=prompt_ctx,
                prompt_mask=prompt_mask,
                valid_mask=mode_mask,
            )
        shift, scale = self.final_adaln(cond).chunk(2, dim=-1)
        x = _modulate(self.final_norm(x), shift, scale)
        v = self.v_out(x).squeeze(-1)
        if mode_mask is not None:
            v = v * mode_mask.to(v.dtype)
        return v


class SlidingBlockFlowNet(nn.Module):
    """Cross-Window Block-Stream Conditional Flow Matching Transformer for 25M-300M+ `small`-tier nets.

    Represents an L-layer Transformer as a coupled sequence of `1 + L` window coordinate vectors
    `[c_nonblock, c_block_0, ..., c_block_{L-1}]` in `[B, 1 + L, R_max]`, sharing one orthonormal
    per-block basis `Phi_blk` across all repeater layers while conditioning each block window on
    continuous normalized depth `tau_l = l / max(L - 1, 1)` and cross-attending to BGE prompt tokens.
    Enables O(1) per-family basis memory and direct zero-shot synthesis across arbitrary layer counts `L`.
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        num_layers: int = 4,
        max_rank: int = 32,
        max_blueprints: int = 32,
        mlp_ratio: int = 4,
    ) -> None:
        super().__init__()
        self.max_rank = max_rank
        self.max_blueprints = max_blueprints
        self.c_in = nn.Linear(max_rank, d_model)
        self.role_emb = nn.Embedding(2, d_model)  # 0 = stem+top window, 1 = repeater block window
        self.bp_role_emb = nn.Embedding(max_blueprints * 2, d_model)
        self.bp_cond_emb = nn.Embedding(max_blueprints, d_model)
        self.depth_sin = Sinusoidal1D(d_model)
        self.depth_mlp = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        nn.init.normal_(self.role_emb.weight, std=0.02)
        nn.init.normal_(self.bp_role_emb.weight, std=0.02)
        nn.init.normal_(self.bp_cond_emb.weight, std=0.02)

        self.blocks = nn.ModuleList(
            [
                DiTFlowBlock(d_model=d_model, num_heads=num_heads, mlp_ratio=mlp_ratio)
                for _ in range(num_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)
        self.final_adaln = nn.Sequential(nn.SiLU(), nn.Linear(d_model, 2 * d_model))
        self.v_out = nn.Linear(d_model, max_rank)
        nn.init.zeros_(self.final_adaln[-1].weight)
        nn.init.zeros_(self.final_adaln[-1].bias)
        nn.init.zeros_(self.v_out.weight)
        nn.init.zeros_(self.v_out.bias)

    def forward(
        self,
        c_seq: torch.Tensor,
        bp_ids: torch.Tensor,
        cond_base: torch.Tensor,
        prompt_ctx: torch.Tensor,
        prompt_mask: torch.Tensor | None = None,
        window_valid_mask: torch.Tensor | None = None,
        mode_mask: torch.Tensor | None = None,
        num_blocks_vec: torch.Tensor | None = None,
    ) -> torch.Tensor:
        b, w_len, _ = c_seq.shape
        n_blk_max = max(w_len - 1, 1)
        bp_clamped = bp_ids.long().clamp(0, self.max_blueprints - 1)

        roles = torch.ones((b, w_len), dtype=torch.long, device=c_seq.device)
        roles[:, 0] = 0
        bp_role_idx = bp_clamped.unsqueeze(1) * 2 + roles

        if num_blocks_vec is not None:
            denom = (num_blocks_vec.float() - 1.0).clamp(min=1.0).view(b, 1)
        else:
            denom = torch.full((b, 1), float(max(n_blk_max - 1, 1)), device=c_seq.device)
        blk_idx = torch.arange(n_blk_max, device=c_seq.device, dtype=torch.float32).unsqueeze(0)
        taus_blk = (blk_idx / denom).clamp(0.0, 1.0)
        taus = torch.cat([torch.zeros((b, 1), device=c_seq.device), taus_blk[:, : w_len - 1]], dim=1)
        depth_e = self.depth_mlp(self.depth_sin(taus * 1000.0)).to(c_seq.dtype)
        # Zero depth embedding on window 0 (stem+top)
        depth_e[:, 0, :] = 0.0

        x = (
            self.c_in(c_seq)
            + self.role_emb(roles).to(c_seq.dtype)
            + self.bp_role_emb(bp_role_idx).to(c_seq.dtype)
            + depth_e
        )
        cond = cond_base + self.bp_cond_emb(bp_clamped).to(c_seq.dtype)
        for blk in self.blocks:
            x = blk(
                x,
                cond,
                prompt_ctx=prompt_ctx,
                prompt_mask=prompt_mask,
                valid_mask=window_valid_mask,
            )
        shift, scale = self.final_adaln(cond).chunk(2, dim=-1)
        x = _modulate(self.final_norm(x), shift, scale)
        v = self.v_out(x)
        if mode_mask is not None:
            v = v * mode_mask.to(v.dtype)
        if window_valid_mask is not None:
            v = v * window_valid_mask.unsqueeze(-1).to(v.dtype)
        return v


def partition_sliding_block_masks(
    pos: torch.Tensor,
    reference_state_dict: dict[str, torch.Tensor],
    layer_prefix: str,
) -> tuple[torch.Tensor, list[torch.Tensor], torch.Tensor]:
    """Partition `[N_tok]` into `(nonblock_body_mask, [block_0_mask .. block_{L-1}_mask], head_mask)`."""
    body_mask, head_mask = split_body_and_head_masks(pos, reference_state_dict)
    floating_keys = [
        k
        for k, v in reference_state_dict.items()
        if torch.is_tensor(v) and v.is_floating_point() and v.numel() > 0
    ]
    layer_col = pos[:, 0].long()
    by_block: dict[int, list[int]] = {}
    for layer_idx, key_name in enumerate(floating_keys):
        if key_name.startswith(layer_prefix):
            rest = key_name[len(layer_prefix) :]
            head_seg = rest.split(".", 1)[0]
            if head_seg.isdigit():
                by_block.setdefault(int(head_seg), []).append(layer_idx)

    if not by_block:
        return body_mask, [], head_mask

    n_blocks = max(by_block.keys()) + 1
    raw_block_masks: list[torch.Tensor] = []
    for b_idx in range(n_blocks):
        m_b = torch.zeros_like(body_mask)
        for lid in by_block.get(b_idx, []):
            m_b |= layer_col == lid
        m_b &= body_mask
        raw_block_masks.append(m_b)

    # Fold block 0 into non-block stem when an architecture (e.g. ModernBERT) omits pre-norm on layer 0 only
    if len(raw_block_masks) >= 2:
        c1 = int(raw_block_masks[1].sum().item())
        if int(raw_block_masks[0].sum().item()) != c1 and all(
            int(bm.sum().item()) == c1 for bm in raw_block_masks[1:]
        ):
            block_masks = raw_block_masks[1:]
        else:
            block_masks = raw_block_masks
    else:
        block_masks = raw_block_masks

    any_block = torch.zeros_like(body_mask)
    for m_b in block_masks:
        any_block |= m_b

    nonblock_body = body_mask & (~any_block)
    return nonblock_body, block_masks, head_mask


def split_body_and_head_masks(
    pos: torch.Tensor,
    reference_state_dict: dict[str, torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return `(body_mask, head_mask)` over `[L]` tokens, isolating top-level variable-arity `classifier.{weight,bias}`."""
    floating_keys = [
        k
        for k, v in reference_state_dict.items()
        if torch.is_tensor(v) and v.is_floating_point() and v.numel() > 0
    ]
    layer_col = pos[:, 0].long()
    head_mask = torch.zeros(pos.shape[0], dtype=torch.bool, device=pos.device)
    for layer_idx, key_name in enumerate(floating_keys):
        if key_name in ("classifier.weight", "classifier.bias"):
            head_mask |= layer_col == layer_idx
    return ~head_mask, head_mask


def compute_layer_balance_weights(
    pos: torch.Tensor, valid_mask: torch.Tensor, max_boost: float = 45.0
) -> torch.Tensor:
    """Balance flow loss across layers, giving crisp supervision to small norm & output head layers."""
    b, l, _ = pos.shape
    weights = torch.zeros((b, l), dtype=torch.float32, device=pos.device)
    for i in range(b):
        vm = valid_mask[i]
        n_val = int(vm.sum().item())
        if n_val == 0:
            continue
        layers_i = pos[i, vm, 0].long()
        uniq, inv, counts = layers_i.unique(return_inverse=True, return_counts=True)
        n_layers = max(int(uniq.numel()), 1)
        per_tok = (float(n_val) / (n_layers * counts.float().clamp(min=1.0))).clamp(
            max=max_boost
        )
        max_lid = int(layers_i.max().item())
        if n_layers <= 64:
            is_head = (layers_i >= max(max_lid - 1, 0)).float()
        else:
            is_head = torch.zeros_like(layers_i, dtype=torch.float32)
        blended = (0.35 + 0.65 * per_tok[inv]) * (1.0 + 1.5 * is_head)
        blended = blended / blended.mean().clamp(min=1e-6)
        weights[i, vm] = blended
    return weights


def build_token_semantic_conditioning(
    pos: torch.Tensor,
    reference_state_dict: dict[str, torch.Tensor],
    pooled_prompt: torch.Tensor,
    label_vecs: torch.Tensor | None = None,
) -> torch.Tensor:
    """Assign dedicated per-row label conditioning [L, prompt_dim] exclusively on top-level classifier head rows."""
    l = pos.shape[0]
    d_p = pooled_prompt.numel()
    tok_sem = torch.zeros((l, d_p), dtype=torch.float32)
    if label_vecs is None or label_vecs.numel() == 0:
        return tok_sem

    floating_keys = [
        k
        for k, v in reference_state_dict.items()
        if torch.is_tensor(v) and v.is_floating_point() and v.numel() > 0
    ]
    k_labels = label_vecs.shape[0]
    layer_col = pos[:, 0].long()
    row_col = pos[:, 1].long()

    for layer_idx, key_name in enumerate(floating_keys):
        if key_name == "classifier.weight":
            mask = layer_col == layer_idx
            if bool(mask.any()):
                rows = row_col[mask].clamp(0, k_labels - 1)
                tok_sem[mask] = label_vecs[rows].float()
        elif key_name == "classifier.bias":
            mask = layer_col == layer_idx
            if bool(mask.any()):
                mean_lbl = F.normalize(label_vecs.float().mean(dim=0), dim=0)
                tok_sem[mask] = mean_lbl.unsqueeze(0).expand(int(mask.sum().item()), -1)
    return tok_sem


def resolve_blueprint_token_prior(
    prior_bank: dict[str, Any] | None,
    blueprint_name: str,
    pos: torch.Tensor,
    reference_state_dict: dict[str, torch.Tensor],
    fallback_mean: torch.Tensor,
    fallback_std: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build isometric per-blueprint [L, 128] normalization stats preserving true cross-layer variance."""
    l = pos.shape[0]
    d_lat = fallback_mean.numel()
    if not prior_bank or blueprint_name not in prior_bank:
        return (
            fallback_mean.float().view(1, d_lat).expand(l, d_lat).clone(),
            fallback_std.float().view(1, d_lat).expand(l, d_lat).clone(),
        )

    bp_entry = prior_bank[blueprint_name]
    bp_global_mean = bp_entry.get("global_mean", fallback_mean).float().view(1, d_lat)
    bp_global_std = bp_entry.get("global_std", fallback_std).float().clamp(min=0.1).view(1, d_lat)

    tok_mean = bp_global_mean.expand(l, d_lat).clone()
    tok_std = bp_global_std.expand(l, d_lat).clone()

    bp_layers: dict[str, Any] = bp_entry.get("layers", {})
    floating_keys = [
        k
        for k, v in reference_state_dict.items()
        if torch.is_tensor(v) and v.is_floating_point() and v.numel() > 0
    ]
    layer_col = pos[:, 0].long()
    for layer_idx, key_name in enumerate(floating_keys):
        if key_name not in bp_layers:
            continue
        spec = bp_layers[key_name]
        mask = layer_col == layer_idx
        n_tok = int(mask.sum().item())
        if n_tok == 0:
            continue
        m_t = spec["mean"].float()
        if spec.get("per_row_tiled", False) or m_t.shape[0] == 1:
            tok_mean[mask] = m_t[:1].expand(n_tok, d_lat)
        elif m_t.shape[0] == n_tok:
            tok_mean[mask] = m_t
    return tok_mean, tok_std


class LapeFlowTransformer(nn.Module):
    """Dual-Manifold Conditional Flow Matching model over Theta-3B latents.

    Combines:
      1) Orthonormal Blueprint Eigen-Subspace Flow (`subspace_net`) for full-network / fixed-topology body
         synthesis (eliminating high-dimensional neuron-permutation noise on Diffusion, Tiny-LM, LoRA, Embed,
         RL, and classifier backbones), and
      2) Per-Row Semantic Token DiT Flow (`blocks`) for variable-arity `classifier.{weight,bias}` heads
         (supporting arbitrary unseen `num_outputs=K` and exact class-order polarity).
    """

    def __init__(self, config: FlowGeneratorConfig) -> None:
        super().__init__()
        self.config = config
        self.prior_bank: dict[str, Any] = {}
        self._ckpt_dir: Path | None = None
        self._hf_repo_id: str | None = None
        self._hf_revision: str | None = None
        self._basis_files: dict[str, str] = {}
        self._prior_bank_manifest: dict[str, Any] = {}
        d = config.d_model

        self.z_in = nn.Linear(config.latent_dim, d)
        self.lape_in = nn.Sequential(
            nn.Linear(config.lape_dim, d),
            nn.SiLU(),
            nn.Linear(d, d),
        )
        self.pos_in = Sinusoidal3DPos(d)
        self.token_sem_in = nn.Sequential(
            nn.Linear(config.prompt_dim, d),
            nn.SiLU(),
            nn.Linear(d, d),
        )

        self.time_sin = Sinusoidal1D(d)
        self.time_mlp = nn.Sequential(
            nn.Linear(d, d),
            nn.SiLU(),
            nn.Linear(d, d),
        )
        self.null_prompt = nn.Parameter(torch.zeros(config.prompt_dim))
        self.null_prompt_tokens = nn.Parameter(
            torch.zeros(config.max_prompt_tokens, config.prompt_dim)
        )
        self.null_token_sem = nn.Parameter(torch.zeros(config.prompt_dim))
        nn.init.normal_(self.null_prompt, std=0.02)
        nn.init.normal_(self.null_prompt_tokens, std=0.02)
        nn.init.normal_(self.null_token_sem, std=0.02)

        self.prompt_mlp = nn.Sequential(
            nn.Linear(config.prompt_dim, d),
            nn.SiLU(),
            nn.Linear(d, d),
        )
        self.prompt_tok_proj = nn.Linear(config.prompt_dim, d)
        self.prompt_pos_emb = nn.Parameter(
            torch.zeros(1, config.max_prompt_tokens, d)
        )
        nn.init.normal_(self.prompt_pos_emb, std=0.02)

        self.blocks = nn.ModuleList(
            [
                DiTFlowBlock(
                    d_model=d,
                    num_heads=config.num_heads,
                    mlp_ratio=config.mlp_ratio,
                )
                for _ in range(config.num_layers)
            ]
        )

        self.final_norm = nn.LayerNorm(d, elementwise_affine=False, eps=1e-6)
        self.final_adaln = nn.Sequential(
            nn.SiLU(),
            nn.Linear(d, 2 * d),
        )
        self.v_out = nn.Linear(d, config.latent_dim)
        nn.init.zeros_(self.final_adaln[-1].weight)
        nn.init.zeros_(self.final_adaln[-1].bias)
        nn.init.zeros_(self.v_out.weight)
        nn.init.zeros_(self.v_out.bias)

        self.subspace_net = SubspaceModeFlowNet(
            d_model=d,
            num_heads=config.num_heads,
            num_layers=config.subspace_layers,
            max_rank=config.subspace_rank,
            max_blueprints=config.max_blueprints,
            mlp_ratio=config.mlp_ratio,
        )
        self.sliding_block_net = SlidingBlockFlowNet(
            d_model=d,
            num_heads=config.num_heads,
            num_layers=config.sliding_block_layers,
            max_rank=config.sliding_block_rank,
            max_blueprints=config.max_blueprints,
            mlp_ratio=config.mlp_ratio,
        )

        self.null_eval_cond: nn.Parameter | None = None
        self.eval_cond_mlp: nn.Sequential | None = None
        self.latent_eval_head: LatentEvalHead | None = None
        if config.eval_cond_dim > 0:
            self.null_eval_cond = nn.Parameter(torch.zeros(config.eval_cond_dim))
            self.eval_cond_mlp = nn.Sequential(
                nn.Linear(config.eval_cond_dim, d),
                nn.SiLU(),
                nn.Linear(d, d),
            )
            nn.init.zeros_(self.eval_cond_mlp[-1].weight)
            nn.init.zeros_(self.eval_cond_mlp[-1].bias)
            self.latent_eval_head = LatentEvalHead(
                max_rank=config.sliding_block_rank,
                eval_dim=config.eval_cond_dim,
                d_model=min(d, 256),
                max_blueprints=config.max_blueprints,
            )

        self.register_buffer("z_mean", torch.zeros(config.latent_dim))
        self.register_buffer("z_std", torch.ones(config.latent_dim))

    def set_latent_stats(self, mean: torch.Tensor, std: torch.Tensor) -> None:
        self.z_mean.copy_(mean.float().view(-1))
        self.z_std.copy_(std.float().clamp(min=1e-4).view(-1))

    def normalize_latents(
        self,
        z: torch.Tensor,
        tok_mean: torch.Tensor | None = None,
        tok_std: torch.Tensor | None = None,
    ) -> torch.Tensor:
        m = (
            tok_mean.to(z.device, z.dtype)
            if tok_mean is not None
            else self.z_mean.to(z.device, z.dtype)
        )
        s = (
            tok_std.to(z.device, z.dtype)
            if tok_std is not None
            else self.z_std.to(z.device, z.dtype)
        )
        return (z - m) / s.clamp(min=1e-4)

    def denormalize_latents(
        self,
        z_norm: torch.Tensor,
        tok_mean: torch.Tensor | None = None,
        tok_std: torch.Tensor | None = None,
    ) -> torch.Tensor:
        m = (
            tok_mean.to(z_norm.device, z_norm.dtype)
            if tok_mean is not None
            else self.z_mean.to(z_norm.device, z_norm.dtype)
        )
        s = (
            tok_std.to(z_norm.device, z_norm.dtype)
            if tok_std is not None
            else self.z_std.to(z_norm.device, z_norm.dtype)
        )
        return z_norm * s + m

    def _prepare_prompt_context(
        self,
        b: int,
        l: int,
        dtype: torch.dtype,
        device: torch.device,
        prompt_emb: torch.Tensor | None,
        prompt_tokens: torch.Tensor | None,
        prompt_mask: torch.Tensor | None,
        token_sem: torch.Tensor | None,
        force_unconditional: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor]:
        max_t = self.config.max_prompt_tokens
        if force_unconditional or prompt_emb is None:
            p_pool = self.null_prompt.unsqueeze(0).expand(b, -1).to(dtype)
            p_tok = self.null_prompt_tokens.unsqueeze(0).expand(b, -1, -1).to(dtype)
            p_mask = None
            t_sem = torch.zeros((b, l, self.config.prompt_dim), device=device, dtype=dtype)
        else:
            p_pool = prompt_emb.to(device=device, dtype=dtype)
            if token_sem is None:
                t_sem = torch.zeros((b, l, self.config.prompt_dim), device=device, dtype=dtype)
            else:
                t_sem = token_sem.to(device=device, dtype=dtype)

            if prompt_tokens is None:
                p_tok = p_pool.unsqueeze(1).expand(b, max_t, -1)
                p_mask = None
            else:
                t_in = prompt_tokens.shape[1]
                if t_in < max_t:
                    p_tok = F.pad(prompt_tokens, (0, 0, 0, max_t - t_in)).to(
                        device=device, dtype=dtype
                    )
                    p_mask = (
                        F.pad(prompt_mask, (0, max_t - t_in), value=False).to(device)
                        if prompt_mask is not None
                        else None
                    )
                else:
                    p_tok = prompt_tokens[:, :max_t].to(device=device, dtype=dtype)
                    p_mask = (
                        prompt_mask[:, :max_t].to(device)
                        if prompt_mask is not None
                        else None
                    )

            if self.training and self.config.prompt_dropout > 0.0:
                drop = torch.rand(b, 1, device=device) < self.config.prompt_dropout
                p_pool = torch.where(
                    drop, self.null_prompt.unsqueeze(0).to(dtype), p_pool
                )
                p_tok = torch.where(
                    drop.unsqueeze(-1),
                    self.null_prompt_tokens.unsqueeze(0).to(dtype),
                    p_tok,
                )
                t_sem = torch.where(
                    drop.unsqueeze(-1),
                    torch.zeros_like(t_sem),
                    t_sem,
                )
                if p_mask is not None:
                    p_mask = torch.where(
                        drop, torch.ones_like(p_mask, dtype=torch.bool), p_mask
                    )

        ctx = self.prompt_tok_proj(p_tok) + self.prompt_pos_emb[:, :max_t].to(dtype)
        return p_pool, ctx, p_mask, t_sem

    def forward(
        self,
        z_t: torch.Tensor,
        t: torch.Tensor,
        pos: torch.Tensor,
        lape: torch.Tensor,
        prompt_emb: torch.Tensor | None,
        prompt_tokens: torch.Tensor | None = None,
        prompt_mask: torch.Tensor | None = None,
        token_sem: torch.Tensor | None = None,
        valid_mask: torch.Tensor | None = None,
        force_unconditional: bool = False,
    ) -> torch.Tensor:
        b, l, _ = z_t.shape
        p_pool, p_ctx, p_mask, t_sem = self._prepare_prompt_context(
            b=b,
            l=l,
            dtype=z_t.dtype,
            device=z_t.device,
            prompt_emb=prompt_emb,
            prompt_tokens=prompt_tokens,
            prompt_mask=prompt_mask,
            token_sem=token_sem,
            force_unconditional=force_unconditional,
        )

        t_cond = self.time_mlp(self.time_sin(t * 1000.0)).to(z_t.dtype)
        p_cond = self.prompt_mlp(p_pool)
        cond = t_cond + p_cond

        x = (
            self.z_in(z_t)
            + self.lape_in(lape.to(z_t.dtype))
            + self.pos_in(pos).to(z_t.dtype)
            + self.token_sem_in(t_sem)
        )

        for blk in self.blocks:
            x = blk(
                x,
                cond,
                prompt_ctx=p_ctx,
                prompt_mask=p_mask,
                valid_mask=valid_mask,
            )

        shift, scale = self.final_adaln(cond).chunk(2, dim=-1)
        x = _modulate(self.final_norm(x), shift, scale)
        v = self.v_out(x)
        if valid_mask is not None:
            v = v * valid_mask.unsqueeze(-1).to(v.dtype)
        return v

    def forward_subspace(
        self,
        c_t: torch.Tensor,
        t: torch.Tensor,
        bp_ids: torch.Tensor,
        prompt_emb: torch.Tensor | None,
        prompt_tokens: torch.Tensor | None = None,
        prompt_mask: torch.Tensor | None = None,
        mode_mask: torch.Tensor | None = None,
        force_unconditional: bool = False,
    ) -> torch.Tensor:
        b = c_t.shape[0]
        p_pool, p_ctx, p_mask, _ = self._prepare_prompt_context(
            b=b,
            l=1,
            dtype=c_t.dtype,
            device=c_t.device,
            prompt_emb=prompt_emb,
            prompt_tokens=prompt_tokens,
            prompt_mask=prompt_mask,
            token_sem=None,
            force_unconditional=force_unconditional,
        )
        t_cond = self.time_mlp(self.time_sin(t * 1000.0)).to(c_t.dtype)
        p_cond = self.prompt_mlp(p_pool)
        cond_base = t_cond + p_cond
        return self.subspace_net(
            c_t=c_t,
            bp_ids=bp_ids,
            cond_base=cond_base,
            prompt_ctx=p_ctx,
            prompt_mask=p_mask,
            mode_mask=mode_mask,
        )

    def compute_subspace_flow_loss(
        self,
        c_target: torch.Tensor,
        bp_ids: torch.Tensor,
        mode_mask: torch.Tensor,
        prompt_emb: torch.Tensor,
        prompt_tokens: torch.Tensor | None = None,
        prompt_mask: torch.Tensor | None = None,
        mode_weights: torch.Tensor | None = None,
    ) -> torch.Tensor:
        b = c_target.shape[0]
        c_0 = torch.randn_like(c_target)
        u = torch.randn(b, device=c_target.device)
        t = torch.sigmoid(u).clamp(1e-4, 1.0 - 1e-4)
        tv = t.view(b, 1)
        c_t = (1.0 - tv) * c_0 + tv * c_target
        v_target = c_target - c_0

        v_pred = self.forward_subspace(
            c_t=c_t,
            t=t,
            bp_ids=bp_ids,
            prompt_emb=prompt_emb,
            prompt_tokens=prompt_tokens,
            prompt_mask=prompt_mask,
            mode_mask=mode_mask,
        )
        sq = (v_pred - v_target).pow(2)
        w = mode_mask.float() if mode_weights is None else (mode_weights * mode_mask.float())
        per_sample = (sq * w).sum(dim=-1) / w.sum(dim=-1).clamp(min=1.0)
        return per_sample.mean()

    @property
    def has_eval_head(self) -> bool:
        return (
            self.config.eval_cond_dim > 0
            and self.eval_cond_mlp is not None
            and self.latent_eval_head is not None
        )

    @staticmethod
    def _map_eval_axes_dim(ev: torch.Tensor, target_dim: int) -> torch.Tensor:
        """Map capability emphasis vectors semantically between 7-axis (`v0.7`) and 9-axis (`v0.8`) layouts."""
        src_dim = int(ev.shape[-1])
        if src_dim == target_dim:
            return ev
        if src_dim == 7 and target_dim == 9:
            z = torch.zeros_like(ev[..., :1])
            return torch.cat(
                [ev[..., 0:1], ev[..., 1:2], z, ev[..., 2:3], z, ev[..., 3:7]],
                dim=-1,
            )
        if src_dim == 9 and target_dim == 7:
            mapped = torch.cat(
                [
                    ev[..., 0:1] + 0.5 * ev[..., 4:5],
                    ev[..., 1:2] + ev[..., 2:3],
                    ev[..., 3:4] + 0.5 * ev[..., 4:5],
                    ev[..., 5:9],
                ],
                dim=-1,
            )
            denom = mapped.abs().sum(dim=-1, keepdim=True)
            orig_sum = ev.abs().sum(dim=-1, keepdim=True)
            return torch.where(denom > 1e-6, mapped * (orig_sum / denom.clamp(min=1e-6)), mapped)
        if src_dim > target_dim:
            return ev[..., :target_dim]
        return F.pad(ev, (0, target_dim - src_dim))

    def _align_eval_vec(
        self,
        raw_ev: torch.Tensor,
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Align a 1D or 2D `eval_weights` / `eval_cond` tensor to `self.config.eval_cond_dim` (supporting 7-axis v0.7 & 9-axis v0.8 checkpoints)."""
        d_ev = max(1, int(self.config.eval_cond_dim))
        ev = raw_ev.to(device=device, dtype=dtype)
        return self._map_eval_axes_dim(ev, d_ev)

    def _prepare_eval_cond(
        self,
        b: int,
        dtype: torch.dtype,
        device: torch.device,
        eval_cond: torch.Tensor | None,
        force_unconditional: bool,
        eval_valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        if self.eval_cond_mlp is None or self.null_eval_cond is None:
            return None
        d_ev = self.config.eval_cond_dim
        null_row = self.null_eval_cond.unsqueeze(0).to(device=device, dtype=dtype)
        if force_unconditional or eval_cond is None:
            ev = null_row.expand(b, d_ev)
        else:
            aligned = self._align_eval_vec(eval_cond, device=device, dtype=dtype)
            ev = (
                aligned.unsqueeze(0).expand(b, -1)
                if aligned.ndim == 1
                else aligned
            )
            if eval_valid_mask is not None:
                vm_bool = (eval_valid_mask.to(device=device).view(b, 1) > 0.5)
                ev = torch.where(vm_bool, ev, null_row)
            if self.training and self.config.eval_dropout > 0.0:
                drop = torch.rand((b, 1), device=device) < self.config.eval_dropout
                ev = torch.where(drop, null_row, ev)
        return self.eval_cond_mlp(ev)

    def _max_sliding_window_len(self) -> int:
        max_w = 0
        for meta_bp in self._prior_bank_manifest.values():
            sb_m = meta_bp.get("sliding_blocks") if isinstance(meta_bp, dict) else None
            if isinstance(sb_m, dict) and "anchor_num_layers" in sb_m:
                max_w = max(max_w, 1 + int(sb_m["anchor_num_layers"]))
        for bp_entry in self.prior_bank.values():
            sb_e = bp_entry.get("sliding_blocks") if isinstance(bp_entry, dict) else None
            if isinstance(sb_e, dict):
                if "anchor_num_layers" in sb_e:
                    max_w = max(max_w, 1 + int(sb_e["anchor_num_layers"]))
                elif "depth_means" in sb_e and torch.is_tensor(sb_e["depth_means"]):
                    max_w = max(max_w, 1 + int(sb_e["depth_means"].shape[0]))
        return max_w

    def _anchor_layers_by_bp_id(self) -> dict[int, int]:
        anc_map: dict[int, int] = {}
        for meta_bp in self._prior_bank_manifest.values():
            sb_m = meta_bp.get("sliding_blocks") if isinstance(meta_bp, dict) else None
            if isinstance(sb_m, dict) and "bp_id" in sb_m and "anchor_num_layers" in sb_m:
                anc_map[int(sb_m["bp_id"])] = int(sb_m["anchor_num_layers"])
        for bp_entry in self.prior_bank.values():
            sb_e = bp_entry.get("sliding_blocks") if isinstance(bp_entry, dict) else None
            if isinstance(sb_e, dict) and "bp_id" in sb_e:
                if "anchor_num_layers" in sb_e:
                    anc_map[int(sb_e["bp_id"])] = int(sb_e["anchor_num_layers"])
                elif "depth_means" in sb_e and torch.is_tensor(sb_e["depth_means"]):
                    anc_map[int(sb_e["bp_id"])] = int(sb_e["depth_means"].shape[0])
        return anc_map

    def predict_latent_eval_delta(
        self,
        c_seq_t: torch.Tensor,
        t: torch.Tensor,
        bp_ids: torch.Tensor,
        window_valid_mask: torch.Tensor | None = None,
        mode_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.latent_eval_head is None:
            return torch.zeros(
                (c_seq_t.shape[0], max(1, self.config.eval_cond_dim)),
                device=c_seq_t.device,
                dtype=c_seq_t.dtype,
            )
        target_w = self._max_sliding_window_len()
        eff_c = c_seq_t
        eff_wmask = window_valid_mask
        eff_mmask = mode_mask

        # When running inference ODE trajectories (`window_valid_mask` None or all-True) at custom depth
        # `n_blocks != anchor_num_layers` (e.g. `16L -> 32L`), linearly resample repeater blocks back to
        # `anchor_num_layers` before zero-padding to `target_w` so `LatentEvalHead` stays 100% in-distribution!
        n_cur = int(eff_c.shape[1]) - 1
        if n_cur >= 1 and (eff_wmask is None or bool(eff_wmask.all().item())):
            anc_by_id = self._anchor_layers_by_bp_id()
            req_anc = [anc_by_id.get(int(b_i), n_cur) for b_i in bp_ids.detach().cpu().tolist()]
            if any(la > 0 and la != n_cur for la in req_anc):
                max_la = max(max(1, la) for la in req_anc)
                out_w = max(target_w, 1 + max_la)
                resampled_rows: list[torch.Tensor] = []
                wmask_rows: list[torch.Tensor] = []
                mmask_rows: list[torch.Tensor] = []
                for bi, la in enumerate(req_anc):
                    eff_la = la if la > 0 else n_cur
                    glob_tok = eff_c[bi : bi + 1, :1, :]
                    blks = eff_c[bi : bi + 1, 1:, :]
                    if eff_la != n_cur:
                        if eff_la == 1:
                            blks_anc = blks.mean(dim=1, keepdim=True)
                        elif eff_la < n_cur:
                            blks_anc = (
                                F.interpolate(
                                    blks.float().transpose(1, 2),
                                    size=eff_la,
                                    mode="area",
                                )
                                .to(dtype=eff_c.dtype)
                                .transpose(1, 2)
                            )
                        else:
                            blks_anc = (
                                F.interpolate(
                                    blks.float().transpose(1, 2),
                                    size=eff_la,
                                    mode="linear",
                                    align_corners=True,
                                )
                                .to(dtype=eff_c.dtype)
                                .transpose(1, 2)
                            )
                    else:
                        blks_anc = blks
                    row_seq = torch.cat([glob_tok, blks_anc], dim=1)
                    pad_bi = max(0, out_w - int(row_seq.shape[1]))
                    if pad_bi > 0:
                        row_seq = F.pad(row_seq, (0, 0, 0, pad_bi))
                    resampled_rows.append(row_seq)
                    wm_bi = torch.zeros((1, out_w), dtype=torch.bool, device=eff_c.device)
                    wm_bi[:, : 1 + eff_la] = True
                    wmask_rows.append(wm_bi)
                    if eff_mmask is not None:
                        mm_bi = eff_mmask[bi : bi + 1, :1, :].expand(1, 1 + eff_la, -1)
                        if pad_bi > 0:
                            mm_bi = F.pad(mm_bi, (0, 0, 0, pad_bi), value=False)
                        mmask_rows.append(mm_bi)
                eff_c = torch.cat(resampled_rows, dim=0)
                eff_wmask = torch.cat(wmask_rows, dim=0)
                if eff_mmask is not None:
                    eff_mmask = torch.cat(mmask_rows, dim=0)

        if target_w > eff_c.shape[1]:
            pad_w = target_w - int(eff_c.shape[1])
            eff_c = F.pad(eff_c, (0, 0, 0, pad_w))
            if eff_wmask is not None:
                eff_wmask = F.pad(eff_wmask, (0, pad_w), value=False)
            if eff_mmask is not None:
                eff_mmask = F.pad(eff_mmask, (0, 0, 0, pad_w), value=False)
        return self.latent_eval_head(
            c_seq=eff_c,
            t=t,
            bp_ids=bp_ids,
            window_valid_mask=eff_wmask,
            mode_mask=eff_mmask,
        )

    def forward_sliding_blocks(
        self,
        c_seq_t: torch.Tensor,
        t: torch.Tensor,
        bp_ids: torch.Tensor,
        prompt_emb: torch.Tensor | None,
        prompt_tokens: torch.Tensor | None = None,
        prompt_mask: torch.Tensor | None = None,
        window_valid_mask: torch.Tensor | None = None,
        mode_mask: torch.Tensor | None = None,
        num_blocks_vec: torch.Tensor | None = None,
        eval_cond: torch.Tensor | None = None,
        eval_valid_mask: torch.Tensor | None = None,
        force_unconditional: bool = False,
    ) -> torch.Tensor:
        b = c_seq_t.shape[0]
        p_pool, p_ctx, p_mask, _ = self._prepare_prompt_context(
            b=b,
            l=1,
            dtype=c_seq_t.dtype,
            device=c_seq_t.device,
            prompt_emb=prompt_emb,
            prompt_tokens=prompt_tokens,
            prompt_mask=prompt_mask,
            token_sem=None,
            force_unconditional=force_unconditional,
        )
        t_cond = self.time_mlp(self.time_sin(t * 1000.0)).to(c_seq_t.dtype)
        p_cond = self.prompt_mlp(p_pool)
        cond_base = t_cond + p_cond
        e_cond = self._prepare_eval_cond(
            b=b,
            dtype=c_seq_t.dtype,
            device=c_seq_t.device,
            eval_cond=eval_cond,
            force_unconditional=force_unconditional,
            eval_valid_mask=eval_valid_mask,
        )
        if e_cond is not None:
            cond_base = cond_base + e_cond
        return self.sliding_block_net(
            c_seq=c_seq_t,
            bp_ids=bp_ids,
            cond_base=cond_base,
            prompt_ctx=p_ctx,
            prompt_mask=p_mask,
            window_valid_mask=window_valid_mask,
            mode_mask=mode_mask,
            num_blocks_vec=num_blocks_vec,
        )

    def compute_sliding_block_flow_loss(
        self,
        c_seq_target: torch.Tensor,
        bp_ids: torch.Tensor,
        window_valid_mask: torch.Tensor,
        mode_mask: torch.Tensor,
        num_blocks_vec: torch.Tensor,
        prompt_emb: torch.Tensor,
        prompt_tokens: torch.Tensor | None = None,
        prompt_mask: torch.Tensor | None = None,
        mode_weights: torch.Tensor | None = None,
        eval_cond: torch.Tensor | None = None,
        eval_valid_mask: torch.Tensor | None = None,
        eval_head_weight: float = 0.25,
    ) -> torch.Tensor:
        b = c_seq_target.shape[0]
        c_0 = torch.randn_like(c_seq_target)
        u = torch.randn(b, device=c_seq_target.device)
        t = torch.sigmoid(u).clamp(1e-4, 1.0 - 1.e-4)
        tv = t.view(b, 1, 1)
        c_t = (1.0 - tv) * c_0 + tv * c_seq_target
        v_target = c_seq_target - c_0

        v_pred = self.forward_sliding_blocks(
            c_seq_t=c_t,
            t=t,
            bp_ids=bp_ids,
            prompt_emb=prompt_emb,
            prompt_tokens=prompt_tokens,
            prompt_mask=prompt_mask,
            window_valid_mask=window_valid_mask,
            mode_mask=mode_mask,
            num_blocks_vec=num_blocks_vec,
            eval_cond=eval_cond,
            eval_valid_mask=eval_valid_mask,
        )
        sq = (v_pred - v_target).pow(2)
        active = mode_mask.float() * window_valid_mask.unsqueeze(-1).float()
        w = active if mode_weights is None else (mode_weights * active)
        per_sample = (sq * w).sum(dim=(1, 2)) / w.sum(dim=(1, 2)).clamp(min=1.0)
        loss = per_sample.mean()

        if self.latent_eval_head is not None and eval_cond is not None and eval_head_weight > 0.0:
            ev_target = eval_cond.to(device=c_seq_target.device, dtype=c_seq_target.dtype)
            pred_t = self.predict_latent_eval_delta(
                c_seq_t=c_t,
                t=t,
                bp_ids=bp_ids,
                window_valid_mask=window_valid_mask,
                mode_mask=mode_mask,
            )
            pred_1 = self.predict_latent_eval_delta(
                c_seq_t=c_seq_target,
                t=torch.ones_like(t),
                bp_ids=bp_ids,
                window_valid_mask=window_valid_mask,
                mode_mask=mode_mask,
            )
            # Weight noisy-t prediction by t^2 so high-noise t~0 doesn't blur clean t~1 value gradients
            err_t = (pred_t - ev_target).pow(2).mean(dim=-1) * t.pow(2)
            err_1 = (pred_1 - ev_target).pow(2).mean(dim=-1)
            ev_err = 0.5 * (err_t + err_1)
            if eval_valid_mask is not None:
                vm = eval_valid_mask.to(device=ev_err.device, dtype=ev_err.dtype)
                if float(vm.sum().item()) > 0.5:
                    loss = loss + float(eval_head_weight) * ((ev_err * vm).sum() / vm.sum().clamp(min=1.0))
            else:
                loss = loss + float(eval_head_weight) * ev_err.mean()

        return loss

    def compute_flow_loss(
        self,
        z_target_raw: torch.Tensor,
        pos: torch.Tensor,
        lape: torch.Tensor,
        prompt_emb: torch.Tensor,
        valid_mask: torch.Tensor,
        prompt_tokens: torch.Tensor | None = None,
        prompt_mask: torch.Tensor | None = None,
        token_sem: torch.Tensor | None = None,
        tok_mean: torch.Tensor | None = None,
        tok_std: torch.Tensor | None = None,
        token_weights: torch.Tensor | None = None,
    ) -> torch.Tensor:
        z_1 = self.normalize_latents(z_target_raw, tok_mean=tok_mean, tok_std=tok_std)
        z_0 = torch.randn_like(z_1)
        b = z_1.shape[0]
        u = torch.randn(b, device=z_1.device)
        t = torch.sigmoid(u).clamp(1e-4, 1.0 - 1e-4)
        t_view = t.view(b, 1, 1)
        z_t = (1.0 - t_view) * z_0 + t_view * z_1
        v_target = z_1 - z_0

        v_pred = self.forward(
            z_t=z_t,
            t=t,
            pos=pos,
            lape=lape,
            prompt_emb=prompt_emb,
            prompt_tokens=prompt_tokens,
            prompt_mask=prompt_mask,
            token_sem=token_sem,
            valid_mask=valid_mask,
        )
        sq_err = (v_pred - v_target).pow(2).mean(dim=-1)
        if token_weights is None:
            token_weights = compute_layer_balance_weights(pos, valid_mask)
        w = token_weights * valid_mask.float()
        per_sample = (sq_err * w).sum(dim=-1) / w.sum(dim=-1).clamp(min=1.0)
        return per_sample.mean()

    @torch.inference_mode()
    def _sample_token_subset(
        self,
        pos: torch.Tensor,
        lape: torch.Tensor,
        prompt_emb: torch.Tensor,
        prompt_tokens: torch.Tensor | None,
        prompt_mask: torch.Tensor | None,
        token_sem: torch.Tensor | None,
        tok_mean: torch.Tensor | None,
        tok_std: torch.Tensor | None,
        steps: int,
        cfg_scale: float,
        seed: int,
    ) -> torch.Tensor:
        device = next(self.parameters()).device
        dtype = next(self.parameters()).dtype
        pos_b = pos.unsqueeze(0) if pos.ndim == 2 else pos
        lape_b = lape.unsqueeze(0) if lape.ndim == 2 else lape
        p_emb = prompt_emb.unsqueeze(0) if prompt_emb.ndim == 1 else prompt_emb
        p_tok = prompt_tokens.unsqueeze(0) if (prompt_tokens is not None and prompt_tokens.ndim == 2) else prompt_tokens
        p_mask = prompt_mask.unsqueeze(0) if (prompt_mask is not None and prompt_mask.ndim == 1) else prompt_mask
        t_sem = token_sem.unsqueeze(0) if (token_sem is not None and token_sem.ndim == 2) else token_sem
        t_mean = tok_mean.unsqueeze(0) if (tok_mean is not None and tok_mean.ndim == 2) else tok_mean
        t_std = tok_std.unsqueeze(0) if (tok_std is not None and tok_std.ndim == 2) else tok_std

        b, l, _ = pos_b.shape
        gen = torch.Generator(device="cpu").manual_seed(seed)
        z = torch.randn((b, l, self.config.latent_dim), generator=gen, dtype=torch.float32).to(
            device=device, dtype=dtype
        )
        pos_d = pos_b.to(device=device)
        lape_d = lape_b.to(device=device, dtype=dtype)
        prompt_d = p_emb.to(device=device, dtype=dtype)
        ptok_d = p_tok.to(device=device, dtype=dtype) if p_tok is not None else None
        pmask_d = p_mask.to(device=device) if p_mask is not None else None
        tsem_d = t_sem.to(device=device, dtype=dtype) if t_sem is not None else None

        dt = 1.0 / max(steps, 1)

        def guided_v(z_cur: torch.Tensor, t_scalar: float) -> torch.Tensor:
            t_vec = torch.full((b,), t_scalar, device=device, dtype=torch.float32)
            v_cond = self.forward(
                z_cur,
                t_vec,
                pos_d,
                lape_d,
                prompt_d,
                prompt_tokens=ptok_d,
                prompt_mask=pmask_d,
                token_sem=tsem_d,
                force_unconditional=False,
            )
            if abs(cfg_scale - 1.0) < 1e-5:
                return v_cond
            v_uncond = self.forward(
                z_cur,
                t_vec,
                pos_d,
                lape_d,
                None,
                force_unconditional=True,
            )
            return v_uncond + cfg_scale * (v_cond - v_uncond)

        for step_idx in range(max(steps, 1)):
            t0 = step_idx * dt
            v0 = guided_v(z, t0)
            z_mid = z + 0.5 * dt * v0
            v_mid = guided_v(z_mid, min(t0 + 0.5 * dt, 1.0))
            z = z + dt * v_mid

        return self.denormalize_latents(z.float(), tok_mean=t_mean, tok_std=t_std).squeeze(0).cpu()

    @torch.inference_mode()
    def _sample_subspace_body(
        self,
        sub_spec: dict[str, Any],
        prompt_emb: torch.Tensor,
        prompt_tokens: torch.Tensor | None,
        prompt_mask: torch.Tensor | None,
        steps: int,
        cfg_scale: float,
        seed: int,
    ) -> torch.Tensor:
        device = next(self.parameters()).device
        dtype = next(self.parameters()).dtype
        r_max = self.config.subspace_rank
        r_eff = int(sub_spec["r_eff"])
        bp_id = int(sub_spec["bp_id"])

        p_emb = (prompt_emb.unsqueeze(0) if prompt_emb.ndim == 1 else prompt_emb).to(device=device, dtype=dtype)
        p_tok = (
            (prompt_tokens.unsqueeze(0) if prompt_tokens.ndim == 2 else prompt_tokens).to(device=device, dtype=dtype)
            if prompt_tokens is not None
            else None
        )
        p_mask = (
            (prompt_mask.unsqueeze(0) if prompt_mask.ndim == 1 else prompt_mask).to(device=device)
            if prompt_mask is not None
            else None
        )

        gen = torch.Generator(device="cpu").manual_seed(seed)
        c = torch.randn((1, r_max), generator=gen, dtype=torch.float32).to(device=device, dtype=dtype)
        mode_mask = torch.zeros((1, r_max), dtype=torch.bool, device=device)
        mode_mask[:, :r_eff] = True
        c = c * mode_mask.to(c.dtype)
        bp_ids = torch.tensor([bp_id], dtype=torch.long, device=device)

        dt = 1.0 / max(steps, 1)

        def guided_vc(c_cur: torch.Tensor, t_scalar: float) -> torch.Tensor:
            t_vec = torch.full((1,), t_scalar, device=device, dtype=torch.float32)
            v_cond = self.forward_subspace(
                c_cur,
                t_vec,
                bp_ids,
                p_emb,
                prompt_tokens=p_tok,
                prompt_mask=p_mask,
                mode_mask=mode_mask,
                force_unconditional=False,
            )
            if abs(cfg_scale - 1.0) < 1e-5:
                return v_cond
            v_uncond = self.forward_subspace(
                c_cur,
                t_vec,
                bp_ids,
                None,
                mode_mask=mode_mask,
                force_unconditional=True,
            )
            return v_uncond + cfg_scale * (v_cond - v_uncond)

        for step_idx in range(max(steps, 1)):
            t0 = step_idx * dt
            v0 = guided_vc(c, t0)
            c_mid = c + 0.5 * dt * v0
            v_mid = guided_vc(c_mid, min(t0 + 0.5 * dt, 1.0))
            c = c + dt * v_mid

        c_act = c[0, :r_eff].float().cpu()
        scales = sub_spec["scales"].float().cpu()[:r_eff]
        raw_vh = sub_spec["basis_vh"]
        if raw_vh.dtype == torch.int8 and "basis_vh_row_scale" in sub_spec:
            row_sc = sub_spec["basis_vh_row_scale"].float().cpu()[:r_eff].unsqueeze(1)
            basis_vh = raw_vh[:r_eff].float().cpu() * row_sc
        else:
            basis_vh = raw_vh.float().cpu()[:r_eff]  # [r_eff, L_body * 128]
        mean_body = sub_spec["mean_body"].float().cpu()        # [L_body, 128]
        delta_flat = (c_act * scales) @ basis_vh
        return mean_body + delta_flat.reshape_as(mean_body)

    @staticmethod
    def _dequantize_basis(sub_dict: dict[str, Any], vh_key: str, scale_key: str, r_eff: int) -> torch.Tensor:
        raw_vh = sub_dict[vh_key]
        if raw_vh.dtype == torch.int8 and scale_key in sub_dict:
            row_sc = sub_dict[scale_key].float().cpu()[:r_eff].unsqueeze(1)
            return raw_vh[:r_eff].float().cpu() * row_sc
        return raw_vh.float().cpu()[:r_eff]

    @staticmethod
    def _dequantize_token_latents(
        raw_lat: torch.Tensor, scale: torch.Tensor | None = None
    ) -> torch.Tensor:
        if raw_lat.dtype == torch.int8 and scale is not None:
            return raw_lat.float().cpu() * scale.float().cpu().unsqueeze(-1)
        return raw_lat.float().cpu()

    def attach_hf_source(self, repo_id: str, revision: str | None = None) -> None:
        self._hf_repo_id = repo_id
        self._hf_revision = revision

    def stocked_blueprints(self) -> set[str]:
        return set(self.prior_bank.keys()) | set(self._prior_bank_manifest.keys())

    def has_blueprint(self, blueprint_name: str) -> bool:
        return (
            blueprint_name in self.prior_bank
            or blueprint_name in self._prior_bank_manifest
        )

    def ensure_blueprint_loaded(self, blueprint_name: str) -> bool:
        if blueprint_name in self.prior_bank:
            return True
        if blueprint_name not in self._prior_bank_manifest:
            return False

        rel_file = self._basis_files.get(
            blueprint_name, f"bases/{blueprint_name}.safetensors"
        )
        shard_path: Path | None = None
        if self._ckpt_dir is not None:
            cand = self._ckpt_dir / rel_file
            if cand.is_file():
                shard_path = cand
        if shard_path is None and self._hf_repo_id is not None:
            from huggingface_hub import hf_hub_download

            try:
                dl = hf_hub_download(
                    repo_id=self._hf_repo_id,
                    filename=rel_file,
                    revision=self._hf_revision,
                    local_files_only=True,
                )
            except Exception:
                dl = hf_hub_download(
                    repo_id=self._hf_repo_id,
                    filename=rel_file,
                    revision=self._hf_revision,
                    local_files_only=False,
                )
            shard_path = Path(dl)
        if shard_path is None or not shard_path.is_file():
            return False

        sub_tensors = load_file(shard_path, device="cpu")
        unflat = _unflatten_prior_bank(
            {blueprint_name: self._prior_bank_manifest[blueprint_name]}, sub_tensors
        )
        if blueprint_name in unflat:
            self.prior_bank[blueprint_name] = unflat[blueprint_name]
            return True
        return False

    def _apply_eval_value_guidance(
        self,
        c_cur: torch.Tensor,
        t_scalar: float,
        bp_ids: torch.Tensor,
        win_valid: torch.Tensor,
        mode_mask: torch.Tensor,
        eval_weights: torch.Tensor | None,
        eval_guidance_scale: float,
    ) -> torch.Tensor:
        if (
            not self.has_eval_head
            or eval_weights is None
            or eval_guidance_scale <= 1e-6
            or float(eval_weights.abs().sum().item()) <= 1e-6
        ):
            return torch.zeros_like(c_cur)
        t_vec = torch.full((c_cur.shape[0],), t_scalar, device=c_cur.device, dtype=torch.float32)
        ew = self._align_eval_vec(
            eval_weights, device=c_cur.device, dtype=torch.float32
        ).view(1, -1)
        with torch.enable_grad():
            c_var = c_cur.detach().clone().requires_grad_(True)
            pred_delta = self.predict_latent_eval_delta(
                c_seq_t=c_var,
                t=t_vec,
                bp_ids=bp_ids,
                window_valid_mask=win_valid,
                mode_mask=mode_mask,
            ).float()
            obj = (pred_delta * ew).sum()
            grad_c = torch.autograd.grad(obj, c_var)[0]
        grad_c = grad_c * mode_mask.to(grad_c.dtype)
        g_rms = grad_c.pow(2).mean().sqrt().clamp(min=1e-5)
        grad_normed = (grad_c / g_rms).clamp(-2.5, 2.5)
        # Taper guidance smoothly as t -> 1 so endpoint stays strictly on the learned coordinate manifold
        envelope = float(eval_guidance_scale) * max(0.0, 1.0 - 0.65 * t_scalar)
        return (grad_normed * envelope).to(c_cur.dtype)

    @staticmethod
    def _infer_depth_family_from_blueprint(blueprint_name: str, layer_prefix: str = "") -> str:
        bp_low = str(blueprint_name or "").lower()
        lp_low = str(layer_prefix or "").lower()
        if "gemma" in bp_low:
            return "gemma"
        if "modernbert" in bp_low or "encoder.layer." in lp_low:
            return "modernbert"
        if "whisper" in bp_low or "encoder.layers." in lp_low:
            return "whisper"
        if "vit" in bp_low or "vit.layers." in lp_low:
            return "vit"
        return "llama"

    @torch.no_grad()
    def _integrate_sliding_block_ode(
        self,
        *,
        sb_spec: dict[str, Any],
        n_blocks: int,
        prompt_emb: torch.Tensor,
        prompt_tokens: torch.Tensor | None,
        prompt_mask: torch.Tensor | None,
        steps: int,
        cfg_scale: float,
        seed: int,
        eval_weights: torch.Tensor | None = None,
        eval_guidance_scale: float = 0.85,
        blueprint_name: str = "",
        repaint_inpaint: bool = True,
    ) -> torch.Tensor:
        """Integrate `SlidingBlockFlowNet` ODE (`[1 + n_blocks, R_max]`), using RePaint masked OT inpainting when `n_blocks > L_anchor`."""
        from .tangent_manifold import partition_expanded_depth_layers

        device = next(self.parameters()).device
        dtype = next(self.parameters()).dtype
        r_max = self.config.sliding_block_rank
        bp_id = int(sb_spec["bp_id"])
        r_nb = int(sb_spec["r_nb"])
        r_blk = int(sb_spec["r_blk"])
        l_anchor = int(sb_spec["depth_means"].shape[0]) if "depth_means" in sb_spec else n_blocks

        p_emb = (prompt_emb.unsqueeze(0) if prompt_emb.ndim == 1 else prompt_emb).to(
            device=device, dtype=dtype
        )
        p_tok = (
            (prompt_tokens.unsqueeze(0) if prompt_tokens.ndim == 2 else prompt_tokens).to(
                device=device, dtype=dtype
            )
            if prompt_tokens is not None
            else None
        )
        p_mask = (
            (prompt_mask.unsqueeze(0) if prompt_mask.ndim == 1 else prompt_mask).to(
                device=device
            )
            if prompt_mask is not None
            else None
        )
        ev_cond = (
            (self._align_eval_vec(eval_weights, device=device, dtype=dtype) * 1.35)
            if (self.has_eval_head and eval_weights is not None and float(eval_weights.abs().sum().item()) > 1e-6)
            else None
        )
        bp_ids = torch.tensor([bp_id], dtype=torch.long, device=device)
        dt = 1.0 / max(steps, 1)

        def _run_trajectory(
            target_blocks: int,
            traj_seed: int,
            known_mask: torch.Tensor | None = None,
            eps_pin: torch.Tensor | None = None,
            c1_pin: torch.Tensor | None = None,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            w_len = 1 + target_blocks
            gen = torch.Generator(device="cpu").manual_seed(int(traj_seed))
            c0 = torch.randn((1, w_len, r_max), generator=gen, dtype=torch.float32).to(
                device=device, dtype=dtype
            )
            m_mask = torch.zeros((1, w_len, r_max), dtype=torch.bool, device=device)
            if r_nb > 0:
                m_mask[:, 0, :r_nb] = True
            if target_blocks > 0 and r_blk > 0:
                m_mask[:, 1:, :r_blk] = True
            w_valid = torch.ones((1, w_len), dtype=torch.bool, device=device)
            nb_vec = torch.tensor([target_blocks], dtype=torch.long, device=device)
            c0 = c0 * m_mask.to(c0.dtype)
            if known_mask is not None and eps_pin is not None:
                c0 = torch.where(known_mask, eps_pin.to(c0.dtype), c0)
            c_cur_state = c0.clone()

            def _guided_vs(c_in: torch.Tensor, t_s: float) -> torch.Tensor:
                t_vec = torch.full((1,), t_s, device=device, dtype=torch.float32)
                v_cond = self.forward_sliding_blocks(
                    c_in,
                    t_vec,
                    bp_ids,
                    p_emb,
                    prompt_tokens=p_tok,
                    prompt_mask=p_mask,
                    window_valid_mask=w_valid,
                    mode_mask=m_mask,
                    num_blocks_vec=nb_vec,
                    eval_cond=ev_cond,
                    force_unconditional=False,
                )
                if abs(cfg_scale - 1.0) < 1e-5:
                    v_base = v_cond
                else:
                    v_uncond = self.forward_sliding_blocks(
                        c_in,
                        t_vec,
                        bp_ids,
                        None,
                        window_valid_mask=w_valid,
                        mode_mask=m_mask,
                        num_blocks_vec=nb_vec,
                        force_unconditional=True,
                    )
                    v_base = v_uncond + cfg_scale * (v_cond - v_uncond)
                return v_base + self._apply_eval_value_guidance(
                    c_in, t_s, bp_ids, w_valid, m_mask, eval_weights, eval_guidance_scale
                )

            for step_idx in range(max(steps, 1)):
                t0 = step_idx * dt
                if known_mask is not None and eps_pin is not None and c1_pin is not None:
                    pin_t0 = ((1.0 - t0) * eps_pin + t0 * c1_pin).to(c_cur_state.dtype)
                    c_cur_state = torch.where(known_mask, pin_t0, c_cur_state)
                v0 = _guided_vs(c_cur_state, t0)
                t_mid = min(t0 + 0.5 * dt, 1.0)
                c_mid = c_cur_state + 0.5 * dt * v0
                if known_mask is not None and eps_pin is not None and c1_pin is not None:
                    pin_mid = ((1.0 - t_mid) * eps_pin + t_mid * c1_pin).to(c_mid.dtype)
                    c_mid = torch.where(known_mask, pin_mid, c_mid)
                v_mid = _guided_vs(c_mid, t_mid)
                c_cur_state = c_cur_state + dt * v_mid

            if known_mask is not None and c1_pin is not None:
                c_cur_state = torch.where(known_mask, c1_pin.to(c_cur_state.dtype), c_cur_state)
            return c0, c_cur_state

        if repaint_inpaint and l_anchor >= 1 and n_blocks > l_anchor:
            eps_anc, c1_anc = _run_trajectory(l_anchor, seed)
            bp_fam = self._infer_depth_family_from_blueprint(
                blueprint_name, str(sb_spec.get("layer_prefix", ""))
            )
            anc_map, _ = partition_expanded_depth_layers(l_anchor, n_blocks, family=bp_fam)
            w_exp = 1 + n_blocks
            known_mask = torch.zeros((1, w_exp, 1), dtype=torch.bool, device=device)
            eps_pin = torch.zeros((1, w_exp, r_max), dtype=torch.float32, device=device)
            c1_pin = torch.zeros((1, w_exp, r_max), dtype=torch.float32, device=device)
            known_mask[:, 0, 0] = True
            eps_pin[:, 0, :] = eps_anc[:, 0, :].float()
            c1_pin[:, 0, :] = c1_anc[:, 0, :].float()
            for lt_slot, lg_src in anc_map.items():
                if 0 <= lt_slot < n_blocks and 0 <= lg_src < l_anchor:
                    known_mask[:, 1 + lt_slot, 0] = True
                    eps_pin[:, 1 + lt_slot, :] = eps_anc[:, 1 + lg_src, :].float()
                    c1_pin[:, 1 + lt_slot, :] = c1_anc[:, 1 + lg_src, :].float()
            _, c1_exp = _run_trajectory(
                n_blocks,
                int(seed) + 7919,
                known_mask=known_mask,
                eps_pin=eps_pin,
                c1_pin=c1_pin,
            )
            return c1_exp[0].float().cpu()

        _, c1_std = _run_trajectory(n_blocks, seed)
        return c1_std[0].float().cpu()

    @torch.no_grad()
    def sample_sliding_coordinates(
        self,
        *,
        blueprint_name: str,
        n_blocks: int,
        prompt_emb: torch.Tensor,
        prompt_tokens: torch.Tensor | None,
        prompt_mask: torch.Tensor | None,
        steps: int = 32,
        cfg_scale: float = 2.0,
        seed: int = 42,
        eval_weights: torch.Tensor | None = None,
        eval_guidance_scale: float = 0.85,
        repaint_inpaint: bool = True,
    ) -> torch.Tensor:
        """Integrate SlidingBlockFlowNet ODE in `[1 + n_blocks, R_max]` coordinate space (<25 ms)."""
        self.ensure_blueprint_loaded(blueprint_name)
        sb_spec = self.prior_bank[blueprint_name]["sliding_blocks"]
        return self._integrate_sliding_block_ode(
            sb_spec=sb_spec,
            n_blocks=n_blocks,
            prompt_emb=prompt_emb,
            prompt_tokens=prompt_tokens,
            prompt_mask=prompt_mask,
            steps=steps,
            cfg_scale=cfg_scale,
            seed=seed,
            eval_weights=eval_weights,
            eval_guidance_scale=eval_guidance_scale,
            blueprint_name=blueprint_name,
            repaint_inpaint=repaint_inpaint,
        )

    @torch.no_grad()
    def rank_causal_lm_families(
        self,
        *,
        prompt_emb: torch.Tensor,
        prompt_tokens: torch.Tensor | None,
        prompt_mask: torch.Tensor | None,
        eval_weights: torch.Tensor,
        ckpt_meta: dict[str, Any] | None = None,
        steps: int = 16,
        cfg_scale: float = 2.0,
        seed: int = 42,
    ) -> dict[str, Any]:
        """Rank stocked 1B CausalLM families in <50 ms using `trunk_baseline + R_psi(c_1, t=1)`."""
        fam_to_bp = {
            "llama": ("hf_llama_1b", 16),
            "gemma": ("hf_gemma_1b", 26),
            "qwen": ("hf_qwen_1b", 28),
            "olmo": ("hf_olmo_1b", 16),
        }
        meta = ckpt_meta or {}
        trunk_baselines: dict[str, list[float]] = meta.get("trunk_eval_baselines") or {}
        eff_dim = max(1, int(self.config.eval_cond_dim or 7))
        delta_scales_raw = list(meta.get("eval_delta_scales") or [10.0] * eff_dim)
        if len(delta_scales_raw) < eff_dim:
            delta_scales_raw = delta_scales_raw + [10.0] * (eff_dim - len(delta_scales_raw))
        d_ev = eff_dim
        delta_scales = torch.tensor(delta_scales_raw[:d_ev], dtype=torch.float32)
        ew = self._map_eval_axes_dim(eval_weights.float().cpu(), d_ev)
        if float(ew.abs().sum().item()) <= 1e-6:
            ew = torch.ones(d_ev, dtype=torch.float32) / float(d_ev)

        device = next(self.parameters()).device
        dtype = next(self.parameters()).dtype
        rankings: list[dict[str, Any]] = []

        for fam, (bp_name, default_l) in fam_to_bp.items():
            if not self.has_blueprint(bp_name):
                continue
            self.ensure_blueprint_loaded(bp_name)
            sb_spec = self.prior_bank[bp_name].get("sliding_blocks")
            if not sb_spec:
                continue
            c_1 = self.sample_sliding_coordinates(
                blueprint_name=bp_name,
                n_blocks=default_l,
                prompt_emb=prompt_emb,
                prompt_tokens=prompt_tokens,
                prompt_mask=prompt_mask,
                steps=steps,
                cfg_scale=cfg_scale,
                seed=seed,
                eval_weights=ew,
            )
            raw_b = list(trunk_baselines.get(bp_name, [50.0] * d_ev))
            if len(raw_b) == 7 and d_ev == 9:
                mapped_b = [raw_b[0], raw_b[1], raw_b[1], raw_b[2], raw_b[0], raw_b[3], raw_b[4], raw_b[5], raw_b[6]]
            elif len(raw_b) == 9 and d_ev == 7:
                mapped_b = [raw_b[0], raw_b[1], raw_b[3], raw_b[5], raw_b[6], raw_b[7], raw_b[8]]
            elif len(raw_b) < d_ev:
                mapped_b = raw_b + [50.0] * (d_ev - len(raw_b))
            else:
                mapped_b = raw_b[:d_ev]
            base_vec = torch.tensor(mapped_b, dtype=torch.float32)
            if self.has_eval_head:
                bp_ids = torch.tensor([int(sb_spec["bp_id"])], dtype=torch.long, device=device)
                t_one = torch.ones((1,), dtype=torch.float32, device=device)
                pred_norm_delta = (
                    self.predict_latent_eval_delta(
                        c_seq_t=c_1.unsqueeze(0).to(device=device, dtype=dtype),
                        t=t_one,
                        bp_ids=bp_ids,
                    )[0]
                    .float()
                    .cpu()[:d_ev]
                )
                pred_delta = pred_norm_delta * delta_scales
            else:
                pred_delta = torch.zeros(d_ev, dtype=torch.float32)

            expected = (base_vec + pred_delta).clamp(0.0, 100.0)
            utility = float((expected * ew).sum().item())
            rankings.append(
                {
                    "family": fam,
                    "blueprint": bp_name,
                    "utility": round(utility, 3),
                    "trunk_baseline": [round(float(x), 2) for x in base_vec],
                    "predicted_delta": [round(float(x), 2) for x in pred_delta],
                    "expected_scores": [round(float(x), 2) for x in expected],
                }
            )

        rankings.sort(key=lambda item: item["utility"], reverse=True)
        chosen = rankings[0]["family"] if rankings else "llama"
        return {"selected_family": chosen, "rankings": rankings}

    @torch.inference_mode()
    def reconstruct_sliding_nonblock(
        self, blueprint_name: str, c_cpu: torch.Tensor
    ) -> torch.Tensor:
        self.ensure_blueprint_loaded(blueprint_name)
        sb_spec = self.prior_bank[blueprint_name]["sliding_blocks"]
        r_nb = int(sb_spec["r_nb"])
        nb_mean = self._dequantize_token_latents(
            sb_spec["nb_mean"], sb_spec.get("nb_mean_scale")
        )
        if (
            r_nb > 0
            and "nb_basis_vh" in sb_spec
            and torch.is_tensor(sb_spec["nb_basis_vh"])
            and sb_spec["nb_basis_vh"].numel() > 0
        ):
            nb_scales = sb_spec["nb_scales"].float().cpu()[:r_nb]
            nb_vh = self._dequantize_basis(
                sb_spec, "nb_basis_vh", "nb_basis_vh_row_scale", r_nb
            )
            nb_delta = (c_cpu[0, :r_nb] * nb_scales) @ nb_vh
            return nb_mean + nb_delta.reshape_as(nb_mean)
        return nb_mean

    @torch.inference_mode()
    def reconstruct_sliding_block(
        self,
        blueprint_name: str,
        c_cpu: torch.Tensor,
        l_idx: int,
        n_blocks: int,
        *,
        cached_blk_vh: torch.Tensor | None = None,
    ) -> torch.Tensor:
        self.ensure_blueprint_loaded(blueprint_name)
        sb_spec = self.prior_bank[blueprint_name]["sliding_blocks"]
        r_blk = int(sb_spec["r_blk"])
        raw_dm = sb_spec["depth_means"]
        raw_dm_sc = sb_spec.get("depth_means_scale")
        l_anchor = int(raw_dm.shape[0])

        from .tangent_manifold import interpolate_expanded_depth_coordinate

        bp_fam = self._infer_depth_family_from_blueprint(
            blueprint_name, str(sb_spec.get("layer_prefix", ""))
        )
        alpha = interpolate_expanded_depth_coordinate(
            l_idx, l_anchor, n_blocks, family=bp_fam
        )
        i0 = min(l_anchor - 1, max(0, int(math.floor(alpha))))
        i1 = min(l_anchor - 1, i0 + 1)
        w = alpha - float(i0)

        m0 = self._dequantize_token_latents(
            raw_dm[i0], raw_dm_sc[i0] if raw_dm_sc is not None else None
        )
        if i0 == i1 or abs(w) < 1e-6:
            mu_l = m0
        else:
            m1 = self._dequantize_token_latents(
                raw_dm[i1], raw_dm_sc[i1] if raw_dm_sc is not None else None
            )
            target_norm = (1.0 - w) * m0.norm(dim=-1, keepdim=True) + w * m1.norm(
                dim=-1, keepdim=True
            )
            raw_interp = (1.0 - w) * m0 + w * m1
            mu_l = raw_interp * (
                target_norm / raw_interp.norm(dim=-1, keepdim=True).clamp(min=1e-6)
            )

        if (
            r_blk > 0
            and "blk_basis_vh" in sb_spec
            and torch.is_tensor(sb_spec["blk_basis_vh"])
            and sb_spec["blk_basis_vh"].numel() > 0
        ):
            blk_scales = sb_spec["blk_scales"].float().cpu()[:r_blk]
            blk_vh = (
                cached_blk_vh
                if cached_blk_vh is not None
                else self._dequantize_basis(
                    sb_spec, "blk_basis_vh", "blk_basis_vh_row_scale", r_blk
                )
            )
            blk_delta = (c_cpu[1 + l_idx, :r_blk] * blk_scales) @ blk_vh
            return mu_l + blk_delta.reshape_as(mu_l)
        return mu_l

    @torch.no_grad()
    def _sample_sliding_blocks_body(
        self,
        sb_spec: dict[str, Any],
        nonblock_mask: torch.Tensor,
        block_masks: list[torch.Tensor],
        total_tokens: int,
        prompt_emb: torch.Tensor,
        prompt_tokens: torch.Tensor | None,
        prompt_mask: torch.Tensor | None,
        steps: int,
        cfg_scale: float,
        seed: int,
        eval_weights: torch.Tensor | None = None,
        eval_guidance_scale: float = 0.85,
        blueprint_name: str = "",
        repaint_inpaint: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Synthesize arbitrary-depth `small`-tier body latents via SlidingBlockFlowNet (with RePaint masked inpainting when `L > L_anchor`)."""
        from .tangent_manifold import (
            interpolate_expanded_depth_coordinate,
            partition_expanded_depth_layers,
        )

        r_nb = int(sb_spec["r_nb"])
        r_blk = int(sb_spec["r_blk"])
        n_blocks = len(block_masks)
        c_cpu = self._integrate_sliding_block_ode(
            sb_spec=sb_spec,
            n_blocks=n_blocks,
            prompt_emb=prompt_emb,
            prompt_tokens=prompt_tokens,
            prompt_mask=prompt_mask,
            steps=steps,
            cfg_scale=cfg_scale,
            seed=seed,
            eval_weights=eval_weights,
            eval_guidance_scale=eval_guidance_scale,
            blueprint_name=blueprint_name,
            repaint_inpaint=repaint_inpaint,
        )
        out = torch.zeros((total_tokens, self.config.latent_dim), dtype=torch.float32)
        filled_mask = torch.zeros(total_tokens, dtype=torch.bool)

        # 1. Reconstruct non-block stem + top norm/lm_head latents
        nb_mean = self._dequantize_token_latents(
            sb_spec["nb_mean"], sb_spec.get("nb_mean_scale")
        )
        if (
            r_nb > 0
            and "nb_basis_vh" in sb_spec
            and torch.is_tensor(sb_spec["nb_basis_vh"])
            and sb_spec["nb_basis_vh"].numel() > 0
        ):
            nb_scales = sb_spec["nb_scales"].float().cpu()[:r_nb]
            nb_vh = self._dequantize_basis(sb_spec, "nb_basis_vh", "nb_basis_vh_row_scale", r_nb)
            nb_delta = (c_cpu[0, :r_nb] * nb_scales) @ nb_vh
            out[nonblock_mask] = nb_mean + nb_delta.reshape_as(nb_mean)
        else:
            out[nonblock_mask] = nb_mean
        filled_mask |= nonblock_mask

        # 2. Reconstruct each repeater block l in 0 .. n_blocks - 1 with anchor-exact + norm-preserving depth interpolation
        raw_dm = sb_spec["depth_means"]
        raw_dm_sc = sb_spec.get("depth_means_scale")
        l_anchor = int(raw_dm.shape[0])
        bp_fam = self._infer_depth_family_from_blueprint(
            blueprint_name, str(sb_spec.get("layer_prefix", ""))
        )
        exp_anc_map: dict[int, int] | None = None
        if l_anchor >= 2 and n_blocks > l_anchor:
            exp_anc_map, _ = partition_expanded_depth_layers(l_anchor, n_blocks, family=bp_fam)
        has_blk_basis = (
            r_blk > 0
            and "blk_basis_vh" in sb_spec
            and torch.is_tensor(sb_spec["blk_basis_vh"])
            and sb_spec["blk_basis_vh"].numel() > 0
        )
        blk_scales = sb_spec["blk_scales"].float().cpu()[:r_blk] if has_blk_basis else None
        blk_vh = (
            self._dequantize_basis(sb_spec, "blk_basis_vh", "blk_basis_vh_row_scale", r_blk)
            if has_blk_basis
            else None
        )

        for l_idx, b_mask in enumerate(block_masks):
            alpha = interpolate_expanded_depth_coordinate(
                l_idx,
                l_anchor,
                n_blocks,
                family=bp_fam,
                anchor_slot_to_src=exp_anc_map,
            )
            i0 = min(l_anchor - 1, max(0, int(math.floor(alpha))))
            i1 = min(l_anchor - 1, i0 + 1)
            w = alpha - float(i0)
            m0 = self._dequantize_token_latents(
                raw_dm[i0], raw_dm_sc[i0] if raw_dm_sc is not None else None
            )
            if i0 == i1 or abs(w) < 1e-6:
                mu_l = m0
            else:
                m1 = self._dequantize_token_latents(
                    raw_dm[i1], raw_dm_sc[i1] if raw_dm_sc is not None else None
                )
                target_norm = (1.0 - w) * m0.norm(dim=-1, keepdim=True) + w * m1.norm(dim=-1, keepdim=True)
                raw_interp = (1.0 - w) * m0 + w * m1
                mu_l = raw_interp * (target_norm / raw_interp.norm(dim=-1, keepdim=True).clamp(min=1e-6))

            if has_blk_basis and blk_scales is not None and blk_vh is not None:
                blk_delta = (c_cpu[1 + l_idx, :r_blk] * blk_scales) @ blk_vh
                out[b_mask] = mu_l + blk_delta.reshape_as(mu_l)
            else:
                out[b_mask] = mu_l
            filled_mask |= b_mask

        return out, filled_mask

    @torch.no_grad()
    def _sample_unified_body_and_head(
        self,
        *,
        blueprint_name: str,
        pos_2d: torch.Tensor,
        lape_2d: torch.Tensor,
        reference_state_dict: dict[str, torch.Tensor],
        prompt_emb: torch.Tensor,
        prompt_tokens: torch.Tensor | None,
        prompt_mask: torch.Tensor | None,
        tsem_2d: torch.Tensor | None,
        tmean_2d: torch.Tensor | None,
        tstd_2d: torch.Tensor | None,
        steps: int,
        cfg_scale: float,
        seed: int,
        eval_weights: torch.Tensor | None = None,
        eval_guidance_scale: float = 0.85,
    ) -> torch.Tensor | None:
        """Unified block-stream body + per-row semantic head synthesis across L>=1 repeater blocks and L=0 trunks."""
        self.ensure_blueprint_loaded(blueprint_name)
        entry = self.prior_bank.get(blueprint_name) if self.prior_bank else None
        if not entry:
            return None

        out: torch.Tensor | None = None
        head_mask: torch.Tensor | None = None

        if "sliding_blocks" in entry:
            sb_spec = entry["sliding_blocks"]
            nb_mask, blk_masks, h_mask = partition_sliding_block_masks(
                pos_2d, reference_state_dict, str(sb_spec["layer_prefix"])
            )
            t_nb_expected = int(sb_spec["nb_mean"].shape[0])
            t_blk_expected = int(sb_spec["depth_means"].shape[1])
            if (
                len(blk_masks) >= 1
                and int(nb_mask.sum().item()) == t_nb_expected
                and all(int(bm.sum().item()) == t_blk_expected for bm in blk_masks)
            ):
                out, _ = self._sample_sliding_blocks_body(
                    sb_spec=sb_spec,
                    nonblock_mask=nb_mask,
                    block_masks=blk_masks,
                    total_tokens=pos_2d.shape[0],
                    prompt_emb=prompt_emb,
                    prompt_tokens=prompt_tokens,
                    prompt_mask=prompt_mask,
                    steps=steps,
                    cfg_scale=cfg_scale,
                    seed=seed,
                    eval_weights=eval_weights,
                    eval_guidance_scale=eval_guidance_scale,
                    blueprint_name=blueprint_name,
                )
                head_mask = h_mask

        if out is None and "subspace" in entry:
            # L=0 single-trunk boundary case of block-subspace synthesis
            sub_spec = entry["subspace"]
            body_mask, h_mask = split_body_and_head_masks(pos_2d, reference_state_dict)
            n_body = int(body_mask.sum().item())
            if n_body == int(sub_spec["mean_body"].shape[0]):
                out = torch.empty((pos_2d.shape[0], self.config.latent_dim), dtype=torch.float32)
                if n_body > 0:
                    out[body_mask] = self._sample_subspace_body(
                        sub_spec=sub_spec,
                        prompt_emb=prompt_emb,
                        prompt_tokens=prompt_tokens,
                        prompt_mask=prompt_mask,
                        steps=steps,
                        cfg_scale=cfg_scale,
                        seed=seed,
                    )
                head_mask = h_mask

        if out is None:
            return None

        if head_mask is not None and bool(head_mask.any()):
            pos_head = pos_2d[head_mask].clone()
            # Clamp unseen high-arity classifier row indices into trained sinusoidal support while keeping per-row BGE token_sem distinct
            pos_head[:, 1] = pos_head[:, 1].clamp(max=9)
            out[head_mask] = self._sample_token_subset(
                pos=pos_head,
                lape=lape_2d[head_mask],
                prompt_emb=prompt_emb,
                prompt_tokens=prompt_tokens,
                prompt_mask=prompt_mask,
                token_sem=tsem_2d[head_mask] if tsem_2d is not None else None,
                tok_mean=tmean_2d[head_mask] if tmean_2d is not None else None,
                tok_std=tstd_2d[head_mask] if tstd_2d is not None else None,
                steps=steps,
                cfg_scale=cfg_scale,
                seed=seed + 17,
            )
        return out

    @torch.no_grad()
    def sample(
        self,
        pos: torch.Tensor,
        lape: torch.Tensor,
        prompt_emb: torch.Tensor,
        prompt_tokens: torch.Tensor | None = None,
        prompt_mask: torch.Tensor | None = None,
        token_sem: torch.Tensor | None = None,
        tok_mean: torch.Tensor | None = None,
        tok_std: torch.Tensor | None = None,
        steps: int = 32,
        cfg_scale: float = 2.0,
        seed: int = 42,
        blueprint_name: str | None = None,
        reference_state_dict: dict[str, torch.Tensor] | None = None,
        eval_weights: torch.Tensor | None = None,
        eval_guidance_scale: float = 0.85,
    ) -> torch.Tensor:
        """Synthesize Theta latents `[T, 128]` across 1..W windows via unified block-stream + semantic head flow."""
        pos_2d = pos.squeeze(0) if pos.ndim == 3 else pos
        lape_2d = lape.squeeze(0) if lape.ndim == 3 else lape
        tsem_2d = token_sem.squeeze(0) if (token_sem is not None and token_sem.ndim == 3) else token_sem
        tmean_2d = tok_mean.squeeze(0) if (tok_mean is not None and tok_mean.ndim == 3) else tok_mean
        tstd_2d = tok_std.squeeze(0) if (tok_std is not None and tok_std.ndim == 3) else tok_std

        if blueprint_name is not None and reference_state_dict is not None:
            unified = self._sample_unified_body_and_head(
                blueprint_name=blueprint_name,
                pos_2d=pos_2d,
                lape_2d=lape_2d,
                reference_state_dict=reference_state_dict,
                prompt_emb=prompt_emb,
                prompt_tokens=prompt_tokens,
                prompt_mask=prompt_mask,
                tsem_2d=tsem_2d,
                tmean_2d=tmean_2d,
                tstd_2d=tstd_2d,
                steps=steps,
                cfg_scale=cfg_scale,
                seed=seed,
                eval_weights=eval_weights,
                eval_guidance_scale=eval_guidance_scale,
            )
            if unified is not None:
                return unified

        return self._sample_token_subset(
            pos=pos_2d,
            lape=lape_2d,
            prompt_emb=prompt_emb,
            prompt_tokens=prompt_tokens,
            prompt_mask=prompt_mask,
            token_sem=tsem_2d,
            tok_mean=tmean_2d,
            tok_std=tstd_2d,
            steps=steps,
            cfg_scale=cfg_scale,
            seed=seed,
        )

    def save_safetensors_dir(
        self,
        out_dir: str | Path,
        metadata: dict[str, Any] | None = None,
        *,
        max_shard_bytes: int = 44 * 1024 * 1024,
        weight_dtype: torch.dtype | None = torch.bfloat16,
        modular_bases: bool = True,
    ) -> Path:
        """Save pickle-free `.safetensors` + `config.json` checkpoint directory with optional per-family basis shards."""
        directory = Path(out_dir)
        directory.mkdir(parents=True, exist_ok=True)

        flow_tensors: dict[str, torch.Tensor] = {}
        for k, v in self.state_dict().items():
            t = v.detach().cpu().contiguous()
            if (
                weight_dtype is not None
                and t.is_floating_point()
                and t.ndim >= 2
                and t.numel() >= 4096
            ):
                t = t.to(weight_dtype)
            flow_tensors[k] = t

        flow_shards = _write_safetensors_shards(
            directory, prefix="flow", tensors=flow_tensors, max_shard_bytes=max_shard_bytes
        )

        for bp_k in list(self._prior_bank_manifest.keys()):
            self.ensure_blueprint_loaded(bp_k)

        basis_files: dict[str, str] = {}
        if modular_bases and self.prior_bank:
            for stale in directory.glob("prior_bank-*.safetensors"):
                stale.unlink()
            bases_dir = directory / "bases"
            bases_dir.mkdir(parents=True, exist_ok=True)
            prior_manifest: dict[str, Any] = {}
            for bp_name in sorted(self.prior_bank.keys()):
                sub_man, sub_tensors = _flatten_prior_bank({bp_name: self.prior_bank[bp_name]})
                rel_name = f"bases/{bp_name}.safetensors"
                save_file(sub_tensors, directory / rel_name)
                basis_files[bp_name] = rel_name
                prior_manifest[bp_name] = sub_man[bp_name]
            prior_shards: list[str] = []
            fmt_str = "mvm-lape-flow-v4-safetensors"
        else:
            prior_manifest, prior_tensors = _flatten_prior_bank(self.prior_bank)
            prior_shards = _write_safetensors_shards(
                directory, prefix="prior_bank", tensors=prior_tensors, max_shard_bytes=max_shard_bytes
            )
            fmt_str = "mvm-lape-flow-v3-safetensors"

        config_payload = {
            "format": fmt_str,
            "weight_dtype": str(weight_dtype).removeprefix("torch.") if weight_dtype is not None else "float32",
            "config": asdict(self.config),
            "flow_shards": flow_shards,
            "prior_bank_shards": prior_shards,
            "basis_files": basis_files,
            "prior_bank_manifest": prior_manifest,
            "metadata": metadata or {},
        }
        (directory / "config.json").write_text(
            json.dumps(config_payload, indent=2) + "\n", encoding="utf-8"
        )
        self._ckpt_dir = directory
        self._basis_files = basis_files
        self._prior_bank_manifest = prior_manifest
        return directory

    def save_checkpoint(
        self,
        path: str | Path,
        metadata: dict[str, Any] | None = None,
        *,
        max_shard_bytes: int = 44 * 1024 * 1024,
        weight_dtype: torch.dtype | None = torch.bfloat16,
    ) -> None:
        out_path = Path(path)
        if out_path.suffix.lower() in {".pt", ".pth", ".bin"}:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "format": "mvm-lape-flow-v3",
                "config": asdict(self.config),
                "state_dict": {k: v.detach().cpu() for k, v in self.state_dict().items()},
                "prior_bank": self.prior_bank,
                "metadata": metadata or {},
            }
            torch.save(payload, out_path)
            return
        self.save_safetensors_dir(
            out_path,
            metadata=metadata,
            max_shard_bytes=max_shard_bytes,
            weight_dtype=weight_dtype,
        )

    @classmethod
    def load_checkpoint(
        cls,
        path: str | Path,
        device: str | torch.device = "cpu",
    ) -> tuple["LapeFlowTransformer", dict[str, Any]]:
        ckpt_path = Path(path)
        if ckpt_path.is_file() and ckpt_path.name == "config.json":
            ckpt_path = ckpt_path.parent

        if ckpt_path.is_dir():
            manifest_payload = json.loads((ckpt_path / "config.json").read_text(encoding="utf-8"))
            fmt = str(manifest_payload.get("format", "mvm-lape-flow-v3-safetensors"))
            if not fmt.startswith("mvm-lape-flow-"):
                ckpt_ver = (manifest_payload.get("metadata") or {}).get("version", "unknown")
                raise RuntimeError(
                    f"Unsupported checkpoint format {fmt!r} (checkpoint v{ckpt_ver}). "
                    "Please update mvm via 'git pull && pip install -e .'."
                )
            raw_cfg = dict(manifest_payload.get("config") or {})
            valid_cfg_keys = {f.name for f in fields(FlowGeneratorConfig)}
            unknown_keys = sorted(set(raw_cfg) - valid_cfg_keys)
            if unknown_keys:
                print(
                    f"[mvm] Note: ignoring newer checkpoint config fields {unknown_keys}; "
                    "run 'git pull' to update mvm.",
                    file=sys.stderr,
                )
            cfg = FlowGeneratorConfig(**{k: v for k, v in raw_cfg.items() if k in valid_cfg_keys})
            model = cls(cfg)
            flow_sd: dict[str, torch.Tensor] = {}
            for shard_name in manifest_payload.get("flow_shards", []):
                flow_sd.update(load_file(ckpt_path / shard_name, device="cpu"))
            try:
                model.load_state_dict(flow_sd, strict=False)
            except RuntimeError as exc:
                ckpt_ver = (manifest_payload.get("metadata") or {}).get("version", "unknown")
                raise RuntimeError(
                    f"Checkpoint tensor shape mismatch (checkpoint v{ckpt_ver}). "
                    "Update your mvm code via 'git pull && pip install -e .', or pin an older "
                    "checkpoint revision with '--checkpoint ninachaubal/mvm-theta3b@v0.3'."
                ) from exc

            model._ckpt_dir = ckpt_path
            model._basis_files = dict(manifest_payload.get("basis_files") or {})
            model._prior_bank_manifest = dict(manifest_payload.get("prior_bank_manifest") or {})

            prior_shard_names = manifest_payload.get("prior_bank_shards") or []
            if prior_shard_names:
                prior_tensors: dict[str, torch.Tensor] = {}
                for shard_name in prior_shard_names:
                    prior_tensors.update(load_file(ckpt_path / shard_name, device="cpu"))
                model.prior_bank = _unflatten_prior_bank(
                    model._prior_bank_manifest, prior_tensors
                )
            else:
                model.prior_bank = {}
            model = model.to(device).eval()
            return model, manifest_payload.get("metadata", {})

        payload = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        raw_cfg = dict(payload.get("config") or {})
        valid_cfg_keys = {f.name for f in fields(FlowGeneratorConfig)}
        cfg = FlowGeneratorConfig(**{k: v for k, v in raw_cfg.items() if k in valid_cfg_keys})
        model = cls(cfg)
        model.load_state_dict(payload["state_dict"], strict=False)
        model.prior_bank = payload.get("prior_bank", {})
        model = model.to(device).eval()
        return model, payload.get("metadata", {})


def _write_safetensors_shards(
    out_dir: Path,
    prefix: str,
    tensors: dict[str, torch.Tensor],
    max_shard_bytes: int,
) -> list[str]:
    for stale in out_dir.glob(f"{prefix}-*.safetensors"):
        stale.unlink()
    if not tensors:
        return []

    bins: list[dict[str, torch.Tensor]] = []
    cur_bin: dict[str, torch.Tensor] = {}
    cur_bytes = 0
    for key, tensor in tensors.items():
        t_contig = tensor.detach().cpu().contiguous()
        t_bytes = t_contig.numel() * t_contig.element_size() + len(key.encode("utf-8")) + 128
        if cur_bin and (cur_bytes + t_bytes > max_shard_bytes):
            bins.append(cur_bin)
            cur_bin = {}
            cur_bytes = 0
        cur_bin[key] = t_contig
        cur_bytes += t_bytes
    if cur_bin:
        bins.append(cur_bin)

    total = len(bins)
    shard_names: list[str] = []
    for idx, shard_dict in enumerate(bins, start=1):
        name = f"{prefix}-{idx:05d}-of-{total:05d}.safetensors"
        save_file(shard_dict, out_dir / name)
        shard_names.append(name)
    return shard_names


def _flatten_prior_bank(
    prior_bank: dict[str, dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, torch.Tensor]]:
    manifest: dict[str, Any] = {}
    tensors: dict[str, torch.Tensor] = {}
    for bp_name in sorted(prior_bank.keys()):
        entry = prior_bank[bp_name]
        bp_man: dict[str, Any] = {"layers": {}}
        for gk in ("global_mean", "global_std"):
            if gk in entry and torch.is_tensor(entry[gk]):
                tkey = f"{bp_name}::{gk}"
                tensors[tkey] = entry[gk].detach().cpu().contiguous()
                bp_man[gk] = tkey

        layers_dict = entry.get("layers", {})
        if isinstance(layers_dict, dict):
            for layer_name, lspec in layers_dict.items():
                l_man: dict[str, Any] = {
                    "per_row_tiled": bool(lspec.get("per_row_tiled", False)),
                }
                for lk in ("mean", "std"):
                    if lk in lspec and torch.is_tensor(lspec[lk]):
                        tkey = f"{bp_name}::layers::{layer_name}::{lk}"
                        tensors[tkey] = lspec[lk].detach().cpu().contiguous()
                        l_man[lk] = tkey
                bp_man["layers"][layer_name] = l_man

        sub = entry.get("subspace")
        if isinstance(sub, dict):
            s_man: dict[str, Any] = {
                "bp_id": int(sub["bp_id"]),
                "r_eff": int(sub["r_eff"]),
            }
            for sk in ("mean_body", "basis_vh", "basis_vh_row_scale", "scales", "mode_weights"):
                if sk in sub and torch.is_tensor(sub[sk]):
                    t_val = sub[sk].detach().cpu().contiguous()
                    # Compress large XL eigen-bases (>8M elements) via symmetric per-row int8 + fp32 row scale (cos > 0.9999)
                    if sk == "basis_vh" and t_val.is_floating_point() and t_val.numel() >= 8_000_000 and "basis_vh_row_scale" not in sub:
                        vf = t_val.float()
                        row_max = vf.abs().amax(dim=1, keepdim=True).clamp(min=1e-12)
                        row_sc = (row_max / 127.0).squeeze(1).contiguous()
                        q_vh = torch.round(vf / row_max * 127.0).clamp(-127, 127).to(torch.int8).contiguous()
                        tkey_q = f"{bp_name}::subspace::basis_vh"
                        tkey_s = f"{bp_name}::subspace::basis_vh_row_scale"
                        tensors[tkey_q] = q_vh
                        tensors[tkey_s] = row_sc
                        s_man["basis_vh"] = tkey_q
                        s_man["basis_vh_row_scale"] = tkey_s
                        continue
                    if sk == "mean_body" and t_val.dtype == torch.float32 and t_val.shape[0] > 2048:
                        t_val = t_val.to(torch.bfloat16)
                    tkey = f"{bp_name}::subspace::{sk}"
                    tensors[tkey] = t_val
                    s_man[sk] = tkey
            bp_man["subspace"] = s_man

        sb = entry.get("sliding_blocks")
        if isinstance(sb, dict):
            sb_man: dict[str, Any] = {
                "bp_id": int(sb["bp_id"]),
                "r_nb": int(sb["r_nb"]),
                "r_blk": int(sb["r_blk"]),
                "anchor_num_layers": int(sb["anchor_num_layers"]),
                "layer_prefix": str(sb["layer_prefix"]),
            }
            for sbk in (
                "nb_mean",
                "nb_mean_scale",
                "nb_basis_vh",
                "nb_basis_vh_row_scale",
                "nb_scales",
                "depth_means",
                "depth_means_scale",
                "blk_basis_vh",
                "blk_basis_vh_row_scale",
                "blk_scales",
                "mode_weights",
            ):
                if sbk in sb and torch.is_tensor(sb[sbk]):
                    t_val = sb[sbk].detach().cpu().contiguous()
                    if sbk in ("nb_basis_vh", "blk_basis_vh") and t_val.is_floating_point() and t_val.numel() >= 4_000_000 and f"{sbk}_row_scale" not in sb:
                        vf = t_val.float()
                        row_max = vf.abs().amax(dim=1, keepdim=True).clamp(min=1e-12)
                        row_sc = (row_max / 127.0).squeeze(1).contiguous()
                        q_vh = torch.round(vf / row_max * 127.0).clamp(-127, 127).to(torch.int8).contiguous()
                        tkey_q = f"{bp_name}::sliding_blocks::{sbk}"
                        tkey_s = f"{bp_name}::sliding_blocks::{sbk}_row_scale"
                        tensors[tkey_q] = q_vh
                        tensors[tkey_s] = row_sc
                        sb_man[sbk] = tkey_q
                        sb_man[f"{sbk}_row_scale"] = tkey_s
                        continue
                    if sbk in ("nb_mean", "depth_means") and t_val.is_floating_point() and t_val.numel() >= 4_000_000 and f"{sbk}_scale" not in sb:
                        vf = t_val.float()
                        tok_sc = (vf.abs().amax(dim=-1) / 127.0).clamp(min=1e-6).to(torch.float16).contiguous()
                        q_lat = torch.round(vf / tok_sc.float().unsqueeze(-1)).clamp(-127, 127).to(torch.int8).contiguous()
                        tkey_q = f"{bp_name}::sliding_blocks::{sbk}"
                        tkey_s = f"{bp_name}::sliding_blocks::{sbk}_scale"
                        tensors[tkey_q] = q_lat
                        tensors[tkey_s] = tok_sc
                        sb_man[sbk] = tkey_q
                        sb_man[f"{sbk}_scale"] = tkey_s
                        continue
                    if sbk in ("nb_mean", "depth_means") and t_val.dtype == torch.float32 and t_val.numel() > 65536:
                        t_val = t_val.to(torch.bfloat16)
                    tkey = f"{bp_name}::sliding_blocks::{sbk}"
                    tensors[tkey] = t_val
                    sb_man[sbk] = tkey
            bp_man["sliding_blocks"] = sb_man

        manifest[bp_name] = bp_man
    return manifest, tensors


def _unflatten_prior_bank(
    manifest: dict[str, Any],
    tensors: dict[str, torch.Tensor],
) -> dict[str, dict[str, Any]]:
    prior_bank: dict[str, dict[str, Any]] = {}
    for bp_name, bp_man in manifest.items():
        entry: dict[str, Any] = {"layers": {}}
        for gk in ("global_mean", "global_std"):
            if gk in bp_man and bp_man[gk] in tensors:
                entry[gk] = tensors[bp_man[gk]]

        for layer_name, l_man in bp_man.get("layers", {}).items():
            lspec: dict[str, Any] = {
                "per_row_tiled": bool(l_man.get("per_row_tiled", False)),
            }
            for lk in ("mean", "std"):
                if lk in l_man and l_man[lk] in tensors:
                    lspec[lk] = tensors[l_man[lk]]
            entry["layers"][layer_name] = lspec

        if "subspace" in bp_man:
            s_man = bp_man["subspace"]
            sub: dict[str, Any] = {
                "bp_id": int(s_man["bp_id"]),
                "r_eff": int(s_man["r_eff"]),
            }
            for sk in ("mean_body", "basis_vh", "basis_vh_row_scale", "scales", "mode_weights"):
                if sk in s_man and s_man[sk] in tensors:
                    sub[sk] = tensors[s_man[sk]]
            entry["subspace"] = sub

        if "sliding_blocks" in bp_man:
            sb_man = bp_man["sliding_blocks"]
            sb_out: dict[str, Any] = {
                "bp_id": int(sb_man["bp_id"]),
                "r_nb": int(sb_man["r_nb"]),
                "r_blk": int(sb_man["r_blk"]),
                "anchor_num_layers": int(sb_man["anchor_num_layers"]),
                "layer_prefix": str(sb_man["layer_prefix"]),
            }
            for sbk in (
                "nb_mean",
                "nb_mean_scale",
                "nb_basis_vh",
                "nb_basis_vh_row_scale",
                "nb_scales",
                "depth_means",
                "depth_means_scale",
                "blk_basis_vh",
                "blk_basis_vh_row_scale",
                "blk_scales",
                "mode_weights",
            ):
                if sbk in sb_man and sb_man[sbk] in tensors:
                    sb_out[sbk] = tensors[sb_man[sbk]]
            entry["sliding_blocks"] = sb_out

        prior_bank[bp_name] = entry
    return prior_bank
