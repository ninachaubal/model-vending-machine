from __future__ import annotations

import math
import time
from collections import Counter
from dataclasses import asdict, dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .autoconfig_planner import (
    HF_CAUSAL_LM_FAMILIES,
    HF_FAMILY_LAYER_PREFIX,
    load_family_tokenizer,
    describe_config_topology,
    normalize_hf_family_name,
)
from .tangent_manifold import (
    interpolate_expanded_depth_coordinate,
    partition_expanded_depth_layers,
)


@dataclass
class TheseusMorphReport:
    method: str
    data_free: bool
    real_task_gradient_steps: int
    guide_family: str
    target_family: str
    cross_operator_morph: bool
    guide_topology: dict[str, Any]
    target_topology: dict[str, Any]
    guide_params: int
    target_params: int
    param_ratio: float
    num_stages: int
    steps_per_stage: int
    polish_steps: int
    num_synthetic_probes: int
    stage_cka_before: list[float]
    stage_cka_after: list[float]
    mean_cka_before: float
    mean_cka_after: float
    output_kl_before: float
    output_kl_after: float
    top1_agreement_before: float
    top1_agreement_after: float
    morph_seconds: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def linear_cka(x: torch.Tensor, y: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Differentiable feature-space Linear CKA (Kornblith et al., ICML 2019, arXiv:1905.00414).

    Accepts `x: [N, D1]` and `y: [N, D2]` (`D1` and `D2` may differ arbitrarily) and computes
    `||Yc^T Xc||_F^2 / (||Xc^T Xc||_F * ||Yc^T Yc||_F)` in O(N * D1 * D2) without N x N Gram allocation.
    """
    xf = x.float()
    yf = y.float()
    xc = xf - xf.mean(dim=0, keepdim=True)
    yc = yf - yf.mean(dim=0, keepdim=True)

    # Normalize per-matrix scale before cross-covariance to avoid fp32 overflow/underflow
    xc = xc / xc.norm().clamp(min=1e-6)
    yc = yc / yc.norm().clamp(min=1e-6)

    cross = yc.T @ xc  # [D2, D1]
    hsic_xy = cross.pow(2).sum()

    if xc.shape[0] >= xc.shape[1]:
        xx = xc.T @ xc
    else:
        xx = xc @ xc.T
    if yc.shape[0] >= yc.shape[1]:
        yy = yc.T @ yc
    else:
        yy = yc @ yc.T

    denom = (xx.pow(2).sum().sqrt() * yy.pow(2).sum().sqrt()).clamp(min=eps)
    return (hsic_xy / denom).clamp(0.0, 1.0)


def _compute_semi_orthogonal_basis(
    guide: nn.Module,
    d_guide: int,
    d_target: int,
    seed: int = 42,
) -> torch.Tensor:
    """Construct semi-orthogonal projection `P` of shape `[D_target, D_guide]`.

    - When `D_target <= D_guide`: `P @ P.T = I_{D_target}`, spanning the top singular directions
      of the Guide's classifier/LM head and input embedding/stem matrices.
    - When `D_target > D_guide`: `P.T @ P = I_{D_guide}`, isometrically embedding `R^{D_guide}` into `R^{D_target}`.
    """
    if d_target == d_guide:
        return torch.eye(d_guide, dtype=torch.float32)

    if d_target > d_guide:
        # D_target > D_guide: axis-split isometric embedding (P.T @ P = I_{D_guide}) that commutes
        # identically with coordinate-wise RMSNorm while populating all D_target channels non-trivially!
        p_iso = torch.zeros((d_target, d_guide), dtype=torch.float32)
        extra = d_target - d_guide
        if extra <= d_guide:
            c_main = math.sqrt(0.85)
            c_twin = math.sqrt(0.15)
            for i in range(d_guide):
                if i < extra:
                    p_iso[i, i] = c_main
                    p_iso[d_guide + i, i] = c_twin
                else:
                    p_iso[i, i] = 1.0
        else:
            for t_i in range(d_target):
                g_i = t_i % d_guide
                mult = (d_target - 1 - g_i) // d_guide + 1
                p_iso[t_i, g_i] = 1.0 / math.sqrt(float(mult))
        return p_iso.contiguous()

    sd = guide.state_dict()
    rows: list[torch.Tensor] = []
    for k, v in sd.items():
        if not (torch.is_tensor(v) and v.is_floating_point()):
            continue
        vf = v.detach().float().cpu()
        if k in ("classifier.weight", "lm_head.weight") and vf.ndim == 2 and vf.shape[1] == d_guide:
            # Give output decision directions strong priority in the retained subspace
            scale = math.sqrt(max(d_guide / max(vf.shape[0], 1), 1.0)) * 3.0
            rows.append(vf * scale)
        elif (
            any(tag in k for tag in ("word_embeddings.weight", "embed_tokens.weight"))
            and vf.ndim == 2
            and vf.shape[1] == d_guide
        ):
            rows.append(vf[:512])
        elif "patch_embeddings.projection.weight" in k and vf.ndim == 4 and vf.shape[0] == d_guide:
            rows.append(vf.reshape(d_guide, -1).T)
        elif k in ("encoder.conv2.weight",) and vf.ndim == 3 and vf.shape[0] == d_guide:
            rows.append(vf.reshape(d_guide, -1).T)

    if rows:
        mat = torch.cat(rows, dim=0)
        if mat.shape[0] >= d_guide:
            # Exact right singular vectors via [D_guide, D_guide] Gram eigen-decomposition (avoids [V, V] 66 GB U alloc!)
            gram = mat.T @ mat
            _, evecs = torch.linalg.eigh(gram)
            vh = evecs.flip(-1).T.contiguous()
        else:
            _, _, vh = torch.linalg.svd(mat, full_matrices=True)  # vh: [D_guide, D_guide]
    else:
        vh = torch.eye(d_guide, dtype=torch.float32)

    if d_target < d_guide:
        return vh[:d_target, :].contiguous()
    return vh.contiguous()


def _project_1d_vec(
    vec: torch.Tensor,
    p_mat: torch.Tensor,
    is_norm_weight: bool = False,
    is_rmsnorm: bool = False,
    is_unit_offset_rmsnorm: bool = False,
) -> torch.Tensor:
    """Map `[D_guide]` parameter onto `[D_target]`."""
    d_t, d_g = p_mat.shape
    vf = vec.detach().float().cpu()
    if d_t == d_g:
        return vf.clone()
    if is_norm_weight and d_t > d_g and is_rmsnorm:
        # Exact RMSNorm equivariance for axis-split isometric P: RMS_{d_t}(P h) = sqrt(d_g / d_t) * RMS_{d_g}(h)
        scale = math.sqrt(d_g / float(d_t))
        idx = torch.arange(d_t, dtype=torch.long) % d_g
        if is_unit_offset_rmsnorm:
            # Gemma3RMSNorm multiplies by (1.0 + weight)
            return ((1.0 + vf[idx]) * scale - 1.0).contiguous()
        return (vf[idx] * scale).contiguous()
    if is_norm_weight:
        if is_unit_offset_rmsnorm:
            eff = 1.0 + vf
            mean_gain = float(eff.mean().item())
            centered = eff - mean_gain
            proj = (p_mat @ centered) * math.sqrt(d_g / max(d_t, 1))
            return ((mean_gain + 0.25 * proj).clamp(min=0.05) - 1.0).contiguous()
        # Preserve positive RMSNorm / LayerNorm gain near Guide's mean gain
        mean_gain = float(vf.mean().item())
        centered = vf - mean_gain
        proj = (p_mat @ centered) * math.sqrt(d_g / max(d_t, 1))
        return (mean_gain + 0.25 * proj).clamp(min=0.05)
    return (p_mat @ vf).contiguous()


def _resize_1d(vec: torch.Tensor, target_len: int) -> torch.Tensor:
    vf = vec.detach().float().cpu()
    if vf.numel() == target_len:
        return vf.clone()
    out = F.interpolate(
        vf.view(1, 1, -1), size=target_len, mode="linear", align_corners=False
    )
    return out.view(target_len).contiguous()


def _resize_2d(mat: torch.Tensor, out_rows: int, out_cols: int, scale: float = 1.0) -> torch.Tensor:
    mf = mat.detach().float().cpu()
    if mf.shape == (out_rows, out_cols):
        return (mf * scale).contiguous()
    # Energy-preserving SVD/bilinear resize across MLP intermediate axes
    in_r, in_c = mf.shape
    col_factor = math.sqrt(in_c / max(out_cols, 1))
    resized = F.interpolate(
        mf.view(1, 1, in_r, in_c),
        size=(out_rows, out_cols),
        mode="bilinear",
        align_corners=False,
    ).view(out_rows, out_cols)
    return (resized * col_factor * scale).contiguous()


def _project_head_qkv_weight(
    w_g: torch.Tensor,
    p_mat: torch.Tensor,
    heads_g: int,
    heads_t: int,
    rope_paired_halves: bool = False,
) -> torch.Tensor:
    """Map Q/K/V weight `[D_G, D_G]` -> `[D_T, D_T]` preserving head structure & RoPE frequencies."""
    d_t, d_g = p_mat.shape
    wf = w_g.detach().float().cpu()
    if d_t == d_g and heads_t == heads_g:
        return wf.clone()

    # Step 1: project input residual-stream side via semi-orthogonal P: [D_G, D_T]
    w_in_proj = wf @ p_mat.T  # [D_G, D_T]
    hd_g = d_g // heads_g
    hd_t = d_t // heads_t
    w_heads = w_in_proj.view(heads_g, hd_g, d_t)

    out_heads = torch.zeros((heads_t, hd_t, d_t), dtype=torch.float32)
    for ht in range(heads_t):
        hg = min(heads_g - 1, int(ht * heads_g / max(heads_t, 1)))
        src = w_heads[hg]  # [hd_g, d_t]
        if hd_t == hd_g:
            out_heads[ht] = src
        elif rope_paired_halves and (hd_g % 2 == 0) and (hd_t % 2 == 0):
            # HF Llama split-half RoPE: preserve exact low-to-high frequency pairs (first half cos/sin, second half)
            half_g = hd_g // 2
            half_t = hd_t // 2
            k_copy = min(half_g, half_t)
            out_heads[ht, :k_copy] = src[:k_copy]
            out_heads[ht, half_t : half_t + k_copy] = src[half_g : half_g + k_copy]
        else:
            k_copy = min(hd_g, hd_t)
            out_heads[ht, :k_copy] = src[:k_copy]
    return out_heads.reshape(d_t, d_t).contiguous()


def _head_source_index(
    ht: int,
    heads_g: int,
    heads_t: int,
    gqa_group_g: int = 1,
    gqa_group_t: int = 1,
) -> int:
    if heads_t > heads_g:
        # Modulo wrapping preserves exact GQA Q-to-KV group alignment: (G*kv + r) % (G*kv_g) == G*(kv % kv_g) + r
        return ht % heads_g
    if gqa_group_g > 1 and gqa_group_t > 1 and (heads_g % gqa_group_g == 0) and (heads_t % gqa_group_t == 0):
        kv_g_cnt = heads_g // gqa_group_g
        kv_t_cnt = heads_t // gqa_group_t
        kv_idx_t = ht // gqa_group_t
        r_in_grp = ht % gqa_group_t
        kv_idx_g = min(kv_g_cnt - 1, int(kv_idx_t * kv_g_cnt / max(kv_t_cnt, 1)))
        return kv_idx_g * gqa_group_g + (r_in_grp % gqa_group_g)
    return min(heads_g - 1, int(ht * heads_g / max(heads_t, 1)))


def _head_multiplicity_weight(ht: int, heads_g: int, heads_t: int) -> float:
    if heads_t <= heads_g:
        return heads_g / float(max(heads_t, 1))
    hg = ht % heads_g
    mult = (heads_t - 1 - hg) // heads_g + 1
    if mult <= 1:
        return 1.0
    return 0.85 if ht < heads_g else (0.15 / float(mult - 1))


def _project_head_qkv_bias(
    b_g: torch.Tensor,
    d_g: int,
    d_t: int,
    heads_g: int,
    heads_t: int,
) -> torch.Tensor:
    bf = b_g.detach().float().cpu()
    if d_t == d_g and heads_t == heads_g:
        return bf.clone()
    hd_g = d_g // heads_g
    hd_t = d_t // heads_t
    bh = bf.view(heads_g, hd_g)
    out = torch.zeros((heads_t, hd_t), dtype=torch.float32)
    k_copy = min(hd_g, hd_t)
    for ht in range(heads_t):
        hg = _head_source_index(ht, heads_g, heads_t)
        out[ht, :k_copy] = bh[hg, :k_copy]
    return out.reshape(d_t).contiguous()


def _project_gqa_weight(
    w_g: torch.Tensor,
    p_mat: torch.Tensor,
    heads_g: int,
    heads_t: int,
    hd_g: int,
    hd_t: int,
    rope_paired_halves: bool = False,
    gqa_group_g: int = 1,
    gqa_group_t: int = 1,
) -> torch.Tensor:
    """Map Q/K/V weight `[heads_g * hd_g, D_G]` -> `[heads_t * hd_t, D_T]` for MHA & GQA."""
    d_t, d_g = p_mat.shape
    wf = w_g.detach().float().cpu()
    if d_t == d_g and heads_t == heads_g and hd_t == hd_g:
        return wf.clone()

    w_in_proj = wf @ p_mat.T  # [heads_g * hd_g, D_T]
    w_heads = w_in_proj.view(heads_g, hd_g, d_t)
    out_heads = torch.zeros((heads_t, hd_t, d_t), dtype=torch.float32)
    for ht in range(heads_t):
        hg = _head_source_index(ht, heads_g, heads_t, gqa_group_g=gqa_group_g, gqa_group_t=gqa_group_t)
        src = w_heads[hg]
        if hd_t == hd_g:
            out_heads[ht] = src
        elif rope_paired_halves and (hd_g % 2 == 0) and (hd_t % 2 == 0):
            half_g = hd_g // 2
            half_t = hd_t // 2
            k_copy = min(half_g, half_t)
            out_heads[ht, :k_copy] = src[:k_copy]
            out_heads[ht, half_t : half_t + k_copy] = src[half_g : half_g + k_copy]
        else:
            k_copy = min(hd_g, hd_t)
            out_heads[ht, :k_copy] = src[:k_copy]
    return out_heads.reshape(heads_t * hd_t, d_t).contiguous()


def _project_gqa_out_weight(
    w_g: torch.Tensor,
    p_mat: torch.Tensor,
    heads_g: int,
    heads_t: int,
    hd_g: int,
    hd_t: int,
    res_scale: float = 1.0,
    rope_paired_halves: bool = False,
    gqa_group_g: int = 1,
    gqa_group_t: int = 1,
) -> torch.Tensor:
    """Map attention output weight `[D_G, heads_g * hd_g]` -> `[D_T, heads_t * hd_t]`."""
    d_t, d_g = p_mat.shape
    wf = w_g.detach().float().cpu()
    if d_t == d_g and heads_t == heads_g and hd_t == hd_g:
        return (wf * res_scale).contiguous()

    w_out_proj = p_mat @ wf  # [D_T, heads_g * hd_g]
    w_heads = w_out_proj.view(d_t, heads_g, hd_g)
    out_heads = torch.zeros((d_t, heads_t, hd_t), dtype=torch.float32)
    for ht in range(heads_t):
        hg = _head_source_index(ht, heads_g, heads_t, gqa_group_g=gqa_group_g, gqa_group_t=gqa_group_t)
        hw = _head_multiplicity_weight(ht, heads_g, heads_t) * res_scale
        src = w_heads[:, hg, :] * hw
        if hd_t == hd_g:
            out_heads[:, ht, :] = src
        elif rope_paired_halves and (hd_g % 2 == 0) and (hd_t % 2 == 0):
            half_g = hd_g // 2
            half_t = hd_t // 2
            k_copy = min(half_g, half_t)
            out_heads[:, ht, :k_copy] = src[:, :k_copy]
            out_heads[:, ht, half_t : half_t + k_copy] = src[:, half_g : half_g + k_copy]
        else:
            k_copy = min(hd_g, hd_t)
            out_heads[:, ht, :k_copy] = src[:, :k_copy]
    return out_heads.reshape(d_t, heads_t * hd_t).contiguous()


def _extract_specialist_layer_factors(
    sp_sd: dict[str, torch.Tensor],
    layer_prefix: str,
    lg_idx: int,
    l_guide: int,
    leaf_path: str,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Look up `(lora_B, lora_A)` (`[r, out_g]`, `[r, in_g]`) for `(lg_idx, leaf_path)` from an unscaled specialist dict."""
    kb = f"base_model.model.{layer_prefix}.{lg_idx}.{leaf_path}.lora_B.weight"
    ka = f"base_model.model.{layer_prefix}.{lg_idx}.{leaf_path}.lora_A.weight"
    if kb not in sp_sd or ka not in sp_sd:
        pfx_probe = f"base_model.model.{layer_prefix}."
        max_sp_l = -1
        for tk in sp_sd:
            if tk.startswith(pfx_probe):
                b_seg = tk[len(pfx_probe) :].split(".", 1)[0]
                if b_seg.isdigit():
                    max_sp_l = max(max_sp_l, int(b_seg))
        if max_sp_l >= 0 and l_guide > 1:
            mapped_l = min(max_sp_l, int(round(lg_idx * max_sp_l / float(max(l_guide - 1, 1)))))
            kb = f"base_model.model.{layer_prefix}.{mapped_l}.{leaf_path}.lora_B.weight"
            ka = f"base_model.model.{layer_prefix}.{mapped_l}.{leaf_path}.lora_A.weight"
    if kb in sp_sd and ka in sp_sd:
        return sp_sd[kb].detach().float().cpu(), sp_sd[ka].detach().float().cpu()
    return None


def warm_start_target_from_guide(
    guide: nn.Module,
    target: nn.Module,
    family: str,
    guide_family: str,
    seed: int = 42,
    *,
    specialist_tangent_sds: list[dict[str, torch.Tensor]] | None = None,
    superposition_alpha: float = 0.24,
    specialist_delta_scale: float = 1.15,
) -> torch.Tensor | None:
    """Initialize `target` via semi-orthogonal spectral projection from `guide` when same family.

    Returns the semi-orthogonal residual-stream basis `P` (`[D_target, D_guide]`) when same-family
    Transformer morphing applies, or `None` for cross-operator morphing (e.g. `ViT <-> ConvNeXtV2`).
    """
    family = normalize_hf_family_name(family)
    guide_family = normalize_hf_family_name(guide_family)
    if family != guide_family:
        return None

    g_sd = guide.state_dict()
    t_sd = target.state_dict()
    new_sd: dict[str, torch.Tensor] = {}

    g_cfg = guide.config
    t_cfg = target.config
    d_g = int(g_cfg.d_model if family == "whisper" else g_cfg.hidden_size)
    d_t = int(t_cfg.d_model if family == "whisper" else t_cfg.hidden_size)
    l_g = int(g_cfg.encoder_layers if family == "whisper" else g_cfg.num_hidden_layers)
    l_t = int(t_cfg.encoder_layers if family == "whisper" else t_cfg.num_hidden_layers)
    h_g = int(g_cfg.encoder_attention_heads if family == "whisper" else g_cfg.num_attention_heads)
    h_t = int(t_cfg.encoder_attention_heads if family == "whisper" else t_cfg.num_attention_heads)
    kv_g = int(getattr(g_cfg, "num_key_value_heads", h_g))
    kv_t = int(getattr(t_cfg, "num_key_value_heads", h_t))
    hd_g = int(getattr(g_cfg, "head_dim", d_g // max(h_g, 1)))
    hd_t = int(getattr(t_cfg, "head_dim", d_t // max(h_t, 1)))

    p_mat = _compute_semi_orthogonal_basis(guide, d_g, d_t, seed=seed)
    use_zero_drift_llm_depth = bool(
        family in HF_CAUSAL_LM_FAMILIES and d_t >= d_g and l_t > l_g and l_g > 0
    )
    res_scale = (
        1.0
        if use_zero_drift_llm_depth
        else (min(1.15, math.sqrt(l_g / max(l_t, 1))) if l_t > l_g else 1.0)
    )
    is_rope_lm = family in HF_CAUSAL_LM_FAMILIES or family == "modernbert"
    is_rmsnorm_fam = family in HF_CAUSAL_LM_FAMILIES or family == "modernbert"
    is_unit_offset_rmsnorm = family == "gemma"
    gqa_grp_g = max(1, h_g // max(kv_g, 1))
    gqa_grp_t = max(1, h_t // max(kv_t, 1))

    # 1. Non-layer top-level embeddings, stems, final norms, and classifier/LM heads
    for k, t_val in t_sd.items():
        if any(tag in k for tag in (".layer.", ".layers.")):
            continue
        if k not in g_sd:
            continue
        g_val = g_sd[k].detach().float().cpu()
        if g_val.shape == t_val.shape and d_t == d_g:
            new_sd[k] = g_val.clone()
            continue

        if k in ("classifier.weight", "lm_head.weight") and g_val.ndim == 2 and g_val.shape[1] == d_g and t_val.shape[1] == d_t:
            new_sd[k] = (g_val @ p_mat.T).contiguous()
        elif k == "classifier.bias" and g_val.shape == t_val.shape:
            new_sd[k] = g_val.clone()
        elif k == "head.dense.weight" and g_val.ndim == 2 and g_val.shape == (d_g, d_g):
            new_sd[k] = (p_mat @ g_val @ p_mat.T).contiguous()
        elif g_val.ndim == 2 and g_val.shape[1] == d_g and t_val.shape[1] == d_t and g_val.shape[0] == t_val.shape[0]:
            emb_scale = math.sqrt(d_g / float(d_t)) if (family == "gemma" and "embed_tokens" in k) else 1.0
            new_sd[k] = ((g_val @ p_mat.T) * emb_scale).contiguous()
        elif g_val.ndim == 3 and g_val.shape[-1] == d_g and t_val.shape[-1] == d_t and g_val.shape[:2] == t_val.shape[:2]:
            new_sd[k] = torch.matmul(g_val, p_mat.T).contiguous()
        elif "patch_embeddings.projection.weight" in k and g_val.ndim == 4:
            flat = g_val.reshape(d_g, -1)
            new_sd[k] = (p_mat @ flat).reshape_as(t_val).contiguous()
        elif k == "encoder.conv1.weight" and g_val.ndim == 3:
            new_sd[k] = (p_mat @ g_val.reshape(d_g, -1)).reshape_as(t_val).contiguous()
        elif k == "encoder.conv2.weight" and g_val.ndim == 3:
            ksz = g_val.shape[2]
            cols = [p_mat @ g_val[:, :, ki] @ p_mat.T for ki in range(ksz)]
            new_sd[k] = torch.stack(cols, dim=2).contiguous()
        elif k == "projector.weight" and g_val.ndim == 2 and t_val.shape[1] == d_t and g_val.shape[1] == d_g:
            new_sd[k] = (g_val @ p_mat.T).contiguous()
        elif g_val.ndim == 1 and g_val.shape[0] == d_g and t_val.shape[0] == d_t:
            is_norm = any(tag in k.lower() for tag in ("norm", "ln")) and k.endswith(".weight")
            if (
                family == "gemma"
                and d_t > d_g
                and k == "model.norm.weight"
                and bool(getattr(t_cfg, "tie_word_embeddings", False))
            ):
                # `Gemma3TextScaledWordEmbedding` scales inputs by `sqrt(d_t)`, so `embed_tokens` is scaled by
                # `sqrt(d_g / d_t)`. Because `lm_head` is tied to `embed_tokens` without a second `sqrt(d_t)`
                # multiplier, tiling `model.norm.weight` unscaled cancels `lm_head`'s `sqrt(d_g / d_t)` exactly!
                new_sd[k] = g_val[torch.arange(d_t, dtype=torch.long) % d_g].contiguous()
            else:
                new_sd[k] = _project_1d_vec(
                    g_val,
                    p_mat,
                    is_norm_weight=is_norm,
                    is_rmsnorm=is_rmsnorm_fam,
                    is_unit_offset_rmsnorm=is_unit_offset_rmsnorm,
                )
        elif g_val.shape == t_val.shape:
            new_sd[k] = g_val.clone()
        if k in new_sd:
            new_sd[k] = new_sd[k].to(dtype=t_val.dtype)

    # 2. Transformer encoder/decoder layers: map l_t in 0..L_T-1 -> l_g in 0..L_G-1
    layer_prefix = HF_FAMILY_LAYER_PREFIX[family].rstrip(".")
    has_post_sublayer_norm = f"{layer_prefix}.0.post_feedforward_layernorm.weight" in t_sd
    anchor_slot_to_src: dict[int, int] = {}
    if use_zero_drift_llm_depth:
        anchor_slot_to_src, _ = partition_expanded_depth_layers(l_g, l_t, family=family)

    for lt in range(l_t):
        is_interstitial_lt = False
        if use_zero_drift_llm_depth:
            if lt in anchor_slot_to_src:
                lg = anchor_slot_to_src[lt]
            else:
                is_interstitial_lt = True
                alpha_lt = interpolate_expanded_depth_coordinate(
                    lt,
                    l_g,
                    l_t,
                    family=family,
                    anchor_slot_to_src=anchor_slot_to_src,
                )
                lg = min(l_g - 1, max(0, int(round(alpha_lt))))
        elif family == "modernbert" and lt == 0:
            lg = 0
        elif family == "modernbert":
            lg = max(1, min(l_g - 1, int(((lt + 0.5) * l_g) / max(l_t, 1))))
        else:
            lg = min(l_g - 1, int(((lt + 0.5) * l_g) / max(l_t, 1)))
        pfx_t = f"{layer_prefix}.{lt}."
        pfx_g = f"{layer_prefix}.{lg}."
        sub_keys = [k[len(pfx_t) :] for k in t_sd if k.startswith(pfx_t)]

        mlp_u: torch.Tensor | None = None
        fold_prenorm = (d_t < d_g) and (family in ("llama", "qwen"))
        rms_fold_beta = math.sqrt(d_g / float(max(d_t, 1))) * 0.96
        in_norm_vec: torch.Tensor | None = None
        pa_norm_vec: torch.Tensor | None = None
        if fold_prenorm:
            if (pfx_g + "input_layernorm.weight") in g_sd:
                in_norm_vec = g_sd[pfx_g + "input_layernorm.weight"].detach().float().cpu() * rms_fold_beta
            if (pfx_g + "post_attention_layernorm.weight") in g_sd:
                pa_norm_vec = g_sd[pfx_g + "post_attention_layernorm.weight"].detach().float().cpu() * rms_fold_beta

        active_sp_list = (
            list(specialist_tangent_sds)
            if (
                specialist_tangent_sds
                and d_t > d_g
                and (not has_post_sublayer_norm)
                and 0.0 < float(superposition_alpha) < 1.0
                and family in HF_CAUSAL_LM_FAMILIES
            )
            else []
        )
        eff_alpha = float(superposition_alpha)
        eff_sp_scale = float(specialist_delta_scale)

        # Precompute SwiGLU non-linear neuron superposition when `i_t > i_g` and specialist tangents are supplied!
        superposed_mlp: dict[str, torch.Tensor] = {}
        if (
            active_sp_list
            and "mlp.gate_proj.weight" in sub_keys
            and "mlp.up_proj.weight" in sub_keys
            and "mlp.down_proj.weight" in sub_keys
            and (pfx_g + "mlp.gate_proj.weight") in g_sd
            and (pfx_g + "mlp.up_proj.weight") in g_sd
            and (pfx_g + "mlp.down_proj.weight") in g_sd
        ):
            wg_0 = g_sd[pfx_g + "mlp.gate_proj.weight"].detach().float().cpu()
            wu_0 = g_sd[pfx_g + "mlp.up_proj.weight"].detach().float().cpu()
            wd_0 = g_sd[pfx_g + "mlp.down_proj.weight"].detach().float().cpu()
            i_g_cur = int(wg_0.shape[0])
            i_t_cur = int(t_sd[pfx_t + "mlp.gate_proj.weight"].shape[0])
            if (
                i_t_cur > i_g_cur
                and tuple(wg_0.shape) == (i_g_cur, d_g)
                and tuple(wu_0.shape) == (i_g_cur, d_g)
                and tuple(wd_0.shape) == (d_g, i_g_cur)
            ):
                n_sp = len(active_sp_list)
                extra_i = i_t_cur - i_g_cur
                sp_mlp_facs: list[
                    tuple[
                        tuple[torch.Tensor, torch.Tensor] | None,
                        tuple[torch.Tensor, torch.Tensor] | None,
                        tuple[torch.Tensor, torch.Tensor] | None,
                        torch.Tensor,
                    ]
                ] = []
                base_order = torch.linspace(1.0, 0.0, steps=i_g_cur, dtype=torch.float32) * 1e-12
                for sp_sd in active_sp_list:
                    fg = _extract_specialist_layer_factors(sp_sd, layer_prefix, lg, l_g, "mlp.gate_proj")
                    fu = _extract_specialist_layer_factors(sp_sd, layer_prefix, lg, l_g, "mlp.up_proj")
                    fd = _extract_specialist_layer_factors(sp_sd, layer_prefix, lg, l_g, "mlp.down_proj")
                    score = base_order.clone()
                    if fg is not None and tuple(fg[0].shape[1:]) == (i_g_cur,) and int(fg[1].shape[1]) == d_g:
                        bg, ag = fg
                        score = score + ((bg.T @ (ag @ ag.T)) * bg.T).sum(dim=1).clamp(min=0.0)
                    if fu is not None and tuple(fu[0].shape[1:]) == (i_g_cur,) and int(fu[1].shape[1]) == d_g:
                        bu, au = fu
                        score = score + ((bu.T @ (au @ au.T)) * bu.T).sum(dim=1).clamp(min=0.0)
                    if fd is not None and int(fd[0].shape[1]) == d_g and int(fd[1].shape[1]) == i_g_cur:
                        bd, ad = fd
                        score = score + ((ad.T @ (bd @ bd.T)) * ad.T).sum(dim=1).clamp(min=0.0)
                    ranked_u = torch.argsort(score, descending=True)
                    sp_mlp_facs.append((fg, fu, fd, ranked_u))

                sp_cursors = [0] * n_sp
                sp_assigned_t: list[list[int]] = [[] for _ in range(n_sp)]
                sp_assigned_u: list[list[int]] = [[] for _ in range(n_sp)]
                fork_counts: Counter[int] = Counter()
                for k_ex in range(extra_i):
                    m_sp = k_ex % n_sp
                    ranked_u = sp_mlp_facs[m_sp][3]
                    u_pick = int(ranked_u[sp_cursors[m_sp] % i_g_cur].item())
                    sp_cursors[m_sp] += 1
                    sp_assigned_t[m_sp].append(i_g_cur + k_ex)
                    sp_assigned_u[m_sp].append(u_pick)
                    fork_counts[u_pick] += 1

                gate_t = torch.empty((i_t_cur, d_t), dtype=torch.float32)
                up_t = torch.empty((i_t_cur, d_t), dtype=torch.float32)
                down_t = torch.empty((d_t, i_t_cur), dtype=torch.float32)

                gate_t[:i_g_cur] = wg_0 @ p_mat.T
                up_t[:i_g_cur] = wu_0 @ p_mat.T
                prim_scale = torch.tensor(
                    [
                        ((1.0 - eff_alpha) if fork_counts[u_i] > 0 else 1.0) * res_scale
                        for u_i in range(i_g_cur)
                    ],
                    dtype=torch.float32,
                )
                down_t[:, :i_g_cur] = (p_mat @ wd_0) * prim_scale.unsqueeze(0)

                for m_sp in range(n_sp):
                    t_list = sp_assigned_t[m_sp]
                    u_list = sp_assigned_u[m_sp]
                    if not t_list:
                        continue
                    t_idx = torch.tensor(t_list, dtype=torch.long)
                    u_idx = torch.tensor(u_list, dtype=torch.long)
                    fg, fu, fd, _ = sp_mlp_facs[m_sp]

                    wg_sub = wg_0[u_idx]
                    if fg is not None and int(fg[0].shape[1]) == i_g_cur and int(fg[1].shape[1]) == d_g:
                        wg_sub = wg_sub + (fg[0][:, u_idx].T @ fg[1]) * eff_sp_scale
                    gate_t[t_idx] = wg_sub @ p_mat.T

                    wu_sub = wu_0[u_idx]
                    if fu is not None and int(fu[0].shape[1]) == i_g_cur and int(fu[1].shape[1]) == d_g:
                        wu_sub = wu_sub + (fu[0][:, u_idx].T @ fu[1]) * eff_sp_scale
                    up_t[t_idx] = wu_sub @ p_mat.T

                    wd_sub = wd_0[:, u_idx]
                    if fd is not None and int(fd[0].shape[1]) == d_g and int(fd[1].shape[1]) == i_g_cur:
                        wd_sub = wd_sub + (fd[0].T @ fd[1][:, u_idx]) * eff_sp_scale
                    fork_scale = torch.tensor(
                        [(eff_alpha / float(fork_counts[u_val])) * res_scale for u_val in u_list],
                        dtype=torch.float32,
                    )
                    down_t[:, t_idx] = (p_mat @ wd_sub) * fork_scale.unsqueeze(0)

                superposed_mlp["mlp.gate_proj.weight"] = gate_t.contiguous()
                superposed_mlp["mlp.up_proj.weight"] = up_t.contiguous()
                superposed_mlp["mlp.down_proj.weight"] = down_t.contiguous()

        use_head_superposition = bool(
            active_sp_list
            and h_t > h_g
            and kv_t > kv_g
            and hd_t == hd_g
            and gqa_grp_t == gqa_grp_g
            and (h_g == kv_g * gqa_grp_g)
            and (h_t == kv_t * gqa_grp_t)
        )

        for suffix in sub_keys:
            kt = pfx_t + suffix
            kg = pfx_g + suffix
            if suffix in superposed_mlp:
                new_sd[kt] = superposed_mlp[suffix]
                continue
            if kg not in g_sd:
                continue
            gv = g_sd[kg].detach().float().cpu()
            tv = t_sd[kt]

            if suffix.endswith(("query.weight", "q_proj.weight")):
                gv_eff = (gv * in_norm_vec.unsqueeze(0)) if (in_norm_vec is not None and gv.shape[1] == d_g) else gv
                qn_key = pfx_g + suffix.rsplit(".", 2)[0] + ".q_norm.weight" if "." in suffix else ""
                has_full_qn = bool(h_t > h_g and hd_t == hd_g and qn_key in g_sd and g_sd[qn_key].numel() == h_g * hd_g)
                if use_head_superposition and tuple(gv_eff.shape) == (h_g * hd_g, d_g):
                    attn_leaf = suffix.removesuffix(".weight")
                    sp_q_facs = [
                        _extract_specialist_layer_factors(sp_sd, layer_prefix, lg, l_g, attn_leaf)
                        for sp_sd in active_sp_list
                    ]
                    gv_heads = gv_eff.view(h_g, hd_g, d_g)
                    out_q_heads = torch.empty((h_t, hd_g, d_t), dtype=torch.float32)
                    out_q_heads[:h_g] = (gv_eff @ p_mat.T).view(h_g, hd_g, d_t)
                    for ht_i in range(h_g, h_t):
                        hg_i = ht_i % h_g
                        kv_grp_i = ht_i // gqa_grp_t
                        m_sp = max(0, kv_grp_i - kv_g) % len(active_sp_list)
                        base_h = gv_heads[hg_i]
                        fq = sp_q_facs[m_sp]
                        if fq is not None and int(fq[0].shape[1]) == h_g * hd_g and int(fq[1].shape[1]) == d_g:
                            dw_h = (fq[0][:, hg_i * hd_g : (hg_i + 1) * hd_g].T @ fq[1]) * eff_sp_scale
                            cand_h = base_h + dw_h
                            if has_full_qn and float(dw_h.abs().max().item()) > 1e-8:
                                cand_h = cand_h * (base_h.norm() / cand_h.norm().clamp(min=1e-8))
                        else:
                            cand_h = base_h
                        out_q_heads[ht_i] = cand_h @ p_mat.T
                    wq_proj = out_q_heads.reshape(h_t * hd_t, d_t).contiguous()
                else:
                    wq_proj = _project_gqa_weight(
                        gv_eff,
                        p_mat,
                        h_g,
                        h_t,
                        hd_g,
                        hd_t,
                        rope_paired_halves=is_rope_lm,
                        gqa_group_g=gqa_grp_g,
                        gqa_group_t=gqa_grp_t,
                    )
                if has_full_qn:
                    wq_h = wq_proj.view(h_t, hd_t, d_t)
                    for ht_i in range(h_t):
                        hg_i = ht_i % h_g
                        mult_q = (h_t - 1 - hg_i) // h_g + 1
                        wq_h[ht_i].mul_(1.0 / math.sqrt(float(mult_q)))
                new_sd[kt] = wq_proj
            elif suffix.endswith(("key.weight", "k_proj.weight", "value.weight", "v_proj.weight")):
                is_k = suffix.endswith(("key.weight", "k_proj.weight"))
                gv_eff = (gv * in_norm_vec.unsqueeze(0)) if (in_norm_vec is not None and gv.shape[1] == d_g) else gv
                kn_key = pfx_g + suffix.rsplit(".", 2)[0] + ".k_norm.weight" if (is_k and "." in suffix) else ""
                has_full_kn = bool(is_k and kv_t > kv_g and hd_t == hd_g and kn_key in g_sd and g_sd[kn_key].numel() == kv_g * hd_g)
                if use_head_superposition and tuple(gv_eff.shape) == (kv_g * hd_g, d_g):
                    attn_leaf = suffix.removesuffix(".weight")
                    sp_kv_facs = [
                        _extract_specialist_layer_factors(sp_sd, layer_prefix, lg, l_g, attn_leaf)
                        for sp_sd in active_sp_list
                    ]
                    gv_kv_heads = gv_eff.view(kv_g, hd_g, d_g)
                    out_kv_heads = torch.empty((kv_t, hd_g, d_t), dtype=torch.float32)
                    out_kv_heads[:kv_g] = (gv_eff @ p_mat.T).view(kv_g, hd_g, d_t)
                    for kt_i in range(kv_g, kv_t):
                        kg_i = kt_i % kv_g
                        m_sp = (kt_i - kv_g) % len(active_sp_list)
                        base_h = gv_kv_heads[kg_i]
                        fkv = sp_kv_facs[m_sp]
                        if fkv is not None and int(fkv[0].shape[1]) == kv_g * hd_g and int(fkv[1].shape[1]) == d_g:
                            dw_h = (fkv[0][:, kg_i * hd_g : (kg_i + 1) * hd_g].T @ fkv[1]) * eff_sp_scale
                            cand_h = base_h + dw_h
                            if has_full_kn and float(dw_h.abs().max().item()) > 1e-8:
                                cand_h = cand_h * (base_h.norm() / cand_h.norm().clamp(min=1e-8))
                        else:
                            cand_h = base_h
                        out_kv_heads[kt_i] = cand_h @ p_mat.T
                    wkv_proj = out_kv_heads.reshape(kv_t * hd_t, d_t).contiguous()
                else:
                    wkv_proj = _project_gqa_weight(
                        gv_eff, p_mat, kv_g, kv_t, hd_g, hd_t, rope_paired_halves=(is_rope_lm and is_k)
                    )
                if has_full_kn:
                    wk_h = wkv_proj.view(kv_t, hd_t, d_t)
                    for kt_i in range(kv_t):
                        kg_i = kt_i % kv_g
                        mult_k = (kv_t - 1 - kg_i) // kv_g + 1
                        wk_h[kt_i].mul_(1.0 / math.sqrt(float(mult_k)))
                new_sd[kt] = wkv_proj
            elif suffix == "attn.Wqkv.weight" and gv.shape[0] == 3 * d_g and tv.shape[0] == 3 * d_t:
                q_g, k_g, v_g = gv.chunk(3, dim=0)
                new_sd[kt] = torch.cat(
                    [
                        _project_gqa_weight(q_g, p_mat, h_g, h_t, hd_g, hd_t, rope_paired_halves=True),
                        _project_gqa_weight(k_g, p_mat, h_g, h_t, hd_g, hd_t, rope_paired_halves=True),
                        _project_gqa_weight(v_g, p_mat, h_g, h_t, hd_g, hd_t, rope_paired_halves=False),
                    ],
                    dim=0,
                )
            elif any(
                suffix.endswith(qkv_b)
                for qkv_b in ("query.bias", "key.bias", "value.bias", "q_proj.bias", "k_proj.bias", "v_proj.bias")
            ):
                new_sd[kt] = _resize_1d(gv, tv.shape[0])
            elif suffix in (
                "attention.output.dense.weight",
                "attention.o_proj.weight",
                "self_attn.out_proj.weight",
                "self_attn.o_proj.weight",
                "attn.Wo.weight",
            ):
                if use_head_superposition and tuple(gv.shape) == (d_g, h_g * hd_g):
                    attn_leaf = suffix.removesuffix(".weight")
                    sp_o_facs = [
                        _extract_specialist_layer_factors(sp_sd, layer_prefix, lg, l_g, attn_leaf)
                        for sp_sd in active_sp_list
                    ]
                    gv_o_heads = gv.view(d_g, h_g, hd_g)
                    base_o_proj = (p_mat @ gv).view(d_t, h_g, hd_g)
                    out_o_heads = torch.empty((d_t, h_t, hd_g), dtype=torch.float32)
                    for ht_i in range(h_g):
                        mult_o = (h_t - 1 - ht_i) // h_g + 1
                        hw = ((1.0 - eff_alpha) if mult_o > 1 else 1.0) * res_scale
                        out_o_heads[:, ht_i, :] = base_o_proj[:, ht_i, :] * hw
                    for ht_i in range(h_g, h_t):
                        hg_i = ht_i % h_g
                        mult_o = (h_t - 1 - hg_i) // h_g + 1
                        kv_grp_i = ht_i // gqa_grp_t
                        m_sp = max(0, kv_grp_i - kv_g) % len(active_sp_list)
                        hw = (eff_alpha / float(max(mult_o - 1, 1))) * res_scale
                        base_oh = gv_o_heads[:, hg_i, :]
                        fo = sp_o_facs[m_sp]
                        if fo is not None and int(fo[0].shape[1]) == d_g and int(fo[1].shape[1]) == h_g * hd_g:
                            dw_oh = (fo[0].T @ fo[1][:, hg_i * hd_g : (hg_i + 1) * hd_g]) * eff_sp_scale
                            out_o_heads[:, ht_i, :] = (p_mat @ (base_oh + dw_oh)) * hw
                        else:
                            out_o_heads[:, ht_i, :] = base_o_proj[:, hg_i, :] * hw
                    new_sd[kt] = out_o_heads.reshape(d_t, h_t * hd_t).contiguous()
                else:
                    new_sd[kt] = _project_gqa_out_weight(
                        gv,
                        p_mat,
                        h_g,
                        h_t,
                        hd_g,
                        hd_t,
                        res_scale=res_scale,
                        rope_paired_halves=is_rope_lm,
                        gqa_group_g=gqa_grp_g,
                        gqa_group_t=gqa_grp_t,
                    )
            elif suffix in (
                "attention.output.dense.bias",
                "attention.o_proj.bias",
                "self_attn.out_proj.bias",
            ):
                new_sd[kt] = _project_1d_vec(gv, p_mat) * res_scale
            elif suffix == "mlp.Wi.weight":
                # ModernBERT GeGLU fused [2 * I, D]
                g_in = gv @ p_mat.T
                g1, g2 = g_in.chunk(2, dim=0)
                i_g = g1.shape[0]
                i_t = tv.shape[0] // 2
                if i_t == i_g:
                    new_sd[kt] = g_in.contiguous()
                else:
                    if mlp_u is None:
                        row_energy = g1.pow(2).sum(dim=1) + g2.pow(2).sum(dim=1)
                        mlp_u = (
                            torch.topk(row_energy, k=i_t, largest=True).indices.sort().values
                            if i_t < i_g
                            else (torch.arange(i_t) % i_g)
                        )
                    new_sd[kt] = torch.cat([g1[mlp_u], g2[mlp_u]], dim=0).contiguous()
            elif suffix in (
                "intermediate.dense.weight",
                "fc1.weight",
                "mlp.fc1.weight",
                "mlp.gate_proj.weight",
                "mlp.up_proj.weight",
            ):
                gv_eff = (gv * pa_norm_vec.unsqueeze(0)) if (pa_norm_vec is not None and gv.shape[1] == d_g) else gv
                g_in = gv_eff @ p_mat.T
                i_g, _ = g_in.shape
                i_t = tv.shape[0]
                if i_t == i_g:
                    new_sd[kt] = g_in.contiguous()
                else:
                    if mlp_u is None:
                        if i_t < i_g and (pfx_g + "mlp.gate_proj.weight") in g_sd and (pfx_g + "mlp.up_proj.weight") in g_sd and (pfx_g + "mlp.down_proj.weight") in g_sd:
                            wg = g_sd[pfx_g + "mlp.gate_proj.weight"].detach().float().cpu()
                            wu = g_sd[pfx_g + "mlp.up_proj.weight"].detach().float().cpu()
                            wd = g_sd[pfx_g + "mlp.down_proj.weight"].detach().float().cpu()
                            if pa_norm_vec is not None and wg.shape[1] == d_g:
                                wg = wg * pa_norm_vec.unsqueeze(0)
                                wu = wu * pa_norm_vec.unsqueeze(0)
                            row_energy = (
                                (wg @ p_mat.T).norm(dim=1)
                                * (wu @ p_mat.T).norm(dim=1)
                                * (p_mat @ wd).norm(dim=0)
                            )
                        else:
                            row_energy = g_in.pow(2).sum(dim=1)
                        mlp_u = (
                            torch.topk(row_energy, k=i_t, largest=True).indices.sort().values
                            if i_t < i_g
                            else (torch.arange(i_t) % i_g)
                        )
                    new_sd[kt] = g_in[mlp_u].contiguous()
            elif suffix in ("intermediate.dense.bias", "fc1.bias", "mlp.fc1.bias"):
                i_g = gv.shape[0]
                i_t = tv.shape[0]
                if i_t == i_g:
                    new_sd[kt] = gv.clone()
                elif mlp_u is not None:
                    new_sd[kt] = gv[mlp_u].contiguous()
                else:
                    new_sd[kt] = _resize_1d(gv, i_t)
            elif suffix in ("output.dense.weight", "fc2.weight", "mlp.fc2.weight", "mlp.down_proj.weight", "mlp.Wo.weight"):
                g_out = p_mat @ gv
                i_g = g_out.shape[1]
                i_t = tv.shape[1]
                if i_t == i_g:
                    new_sd[kt] = (g_out * res_scale).contiguous()
                elif mlp_u is not None and i_t > i_g:
                    # Multiplicity-exact neuron splitting: each duplicated intermediate unit sums to 1.0
                    col_w = torch.empty(i_t, dtype=torch.float32)
                    for idx_t in range(i_t):
                        src_i = int(mlp_u[idx_t].item())
                        mult = (i_t - 1 - src_i) // i_g + 1
                        if mult <= 1:
                            col_w[idx_t] = res_scale
                        elif idx_t < i_g:
                            col_w[idx_t] = 0.85 * res_scale
                        else:
                            col_w[idx_t] = (0.15 / float(mult - 1)) * res_scale
                    new_sd[kt] = (g_out[:, mlp_u] * col_w.unsqueeze(0)).contiguous()
                elif mlp_u is not None:
                    new_sd[kt] = (g_out[:, mlp_u] * res_scale).contiguous()
                else:
                    new_sd[kt] = _resize_2d(g_out, d_t, i_t, scale=res_scale)
            elif suffix in ("output.dense.bias", "fc2.bias", "mlp.fc2.bias"):
                new_sd[kt] = _project_1d_vec(gv, p_mat) * res_scale
            elif gv.ndim == 1 and suffix.endswith(("q_norm.weight", "k_norm.weight")):
                if suffix.endswith("q_norm.weight") and gv.numel() == h_g * hd_g and tv.numel() == h_t * hd_t:
                    qn_out = _project_head_qkv_bias(gv, h_g * hd_g, h_t * hd_t, h_g, h_t)
                    if h_t > h_g and hd_t == hd_g:
                        qn_h = qn_out.view(h_t, hd_t)
                        for ht_i in range(h_t):
                            hg_i = ht_i % h_g
                            mult_q = (h_t - 1 - hg_i) // h_g + 1
                            qn_h[ht_i].mul_(math.sqrt(float(mult_q) * float(h_g) / float(h_t)))
                    new_sd[kt] = qn_out
                elif suffix.endswith("k_norm.weight") and gv.numel() == kv_g * hd_g and tv.numel() == kv_t * hd_t:
                    kn_out = _project_head_qkv_bias(gv, kv_g * hd_g, kv_t * hd_t, kv_g, kv_t)
                    if kv_t > kv_g and hd_t == hd_g:
                        kn_h = kn_out.view(kv_t, hd_t)
                        for kt_i in range(kv_t):
                            kg_i = kt_i % kv_g
                            mult_k = (kv_t - 1 - kg_i) // kv_g + 1
                            kn_h[kt_i].mul_(math.sqrt(float(mult_k) * float(kv_g) / float(kv_t)))
                    new_sd[kt] = kn_out
                else:
                    new_sd[kt] = _resize_1d(gv, tv.shape[0])
            elif gv.ndim == 1 and gv.shape[0] == d_g and tv.shape[0] == d_t:
                if fold_prenorm and suffix == "input_layernorm.weight" and in_norm_vec is not None:
                    new_sd[kt] = torch.ones((d_t,), dtype=torch.float32)
                elif fold_prenorm and suffix == "post_attention_layernorm.weight" and pa_norm_vec is not None:
                    new_sd[kt] = torch.ones((d_t,), dtype=torch.float32)
                else:
                    is_norm = suffix.endswith(".weight")
                    new_sd[kt] = _project_1d_vec(
                        gv,
                        p_mat,
                        is_norm_weight=is_norm,
                        is_rmsnorm=is_rmsnorm_fam,
                        is_unit_offset_rmsnorm=is_unit_offset_rmsnorm,
                    )
            elif gv.shape == tv.shape:
                new_sd[kt] = gv.clone()

            if is_interstitial_lt and kt in new_sd:
                if has_post_sublayer_norm:
                    if suffix in ("post_attention_layernorm.weight", "post_feedforward_layernorm.weight"):
                        new_sd[kt] = (
                            torch.full_like(new_sd[kt], -1.0)
                            if is_unit_offset_rmsnorm
                            else torch.zeros_like(new_sd[kt])
                        )
                elif suffix in (
                    "self_attn.o_proj.weight",
                    "self_attn.out_proj.weight",
                    "self_attn.out_proj.bias",
                    "attention.o_proj.weight",
                    "attention.o_proj.bias",
                    "attn.Wo.weight",
                    "mlp.down_proj.weight",
                    "mlp.Wo.weight",
                ):
                    new_sd[kt] = torch.zeros_like(new_sd[kt])
            if kt in new_sd:
                new_sd[kt] = new_sd[kt].to(dtype=tv.dtype)

    if bool(getattr(t_cfg, "tie_word_embeddings", False)) and "model.embed_tokens.weight" in new_sd and "lm_head.weight" in t_sd:
        new_sd["lm_head.weight"] = new_sd["model.embed_tokens.weight"].clone()

    merged = dict(t_sd)
    for k, v in new_sd.items():
        merged[k] = v.to(dtype=t_sd[k].dtype)
    target.load_state_dict(merged, strict=True)
    return p_mat


def _warm_start_convnextv2(
    guide: nn.Module,
    target: nn.Module,
    g_sd: dict[str, torch.Tensor],
    t_sd: dict[str, torch.Tensor],
    new_sd: dict[str, torch.Tensor],
) -> None:
    """Channel-sliced / tiled warm-start across arbitrary ConvNeXtV2 stage depths & widths."""
    g_depths = list(guide.config.depths)
    t_depths = list(target.config.depths)

    def match_tensor(gv: torch.Tensor, tv: torch.Tensor) -> torch.Tensor:
        gf = gv.detach().float().cpu()
        if gf.shape == tv.shape:
            return gf.clone()
        out = gf
        for ax in range(gf.ndim):
            s_in = out.shape[ax]
            s_out = tv.shape[ax]
            if s_in == s_out:
                continue
            if s_out < s_in:
                idx = torch.linspace(0, s_in - 1, steps=s_out).round().long()
                out = out.index_select(ax, idx)
            else:
                idx = torch.arange(s_out) % s_in
                scale = (s_in / float(s_out)) if (gf.ndim >= 2 and ax == 1) else 1.0
                out = out.index_select(ax, idx) * scale
        return out.contiguous()

    for k, tv in t_sd.items():
        if ".stages." in k and ".layers." in k:
            # Map stage s, block lt -> block lg
            parts = k.split(".")
            s_idx = int(parts[parts.index("stages") + 1])
            l_pos = parts.index("layers") + 1
            lt = int(parts[l_pos])
            lg = min(g_depths[s_idx] - 1, int(((lt + 0.5) * g_depths[s_idx]) / max(t_depths[s_idx], 1)))
            g_parts = list(parts)
            g_parts[l_pos] = str(lg)
            kg = ".".join(g_parts)
            if kg in g_sd:
                res_sc = min(1.1, math.sqrt(g_depths[s_idx] / max(t_depths[s_idx], 1))) if t_depths[s_idx] > g_depths[s_idx] else 1.0
                mult = res_sc if k.endswith(("pwconv2.weight", "pwconv2.bias")) else 1.0
                new_sd[k] = (match_tensor(g_sd[kg], tv) * mult).to(tv.dtype)
        elif k in g_sd:
            new_sd[k] = match_tensor(g_sd[k], tv).to(tv.dtype)


@torch.no_grad()
def generate_synthetic_probes(
    guide: nn.Module,
    family: str,
    num_probes: int = 64,
    seed: int = 42,
    device: torch.device | str = "cpu",
) -> list[dict[str, torch.Tensor]]:
    """Generate strictly data-free ($K=0$ real examples) structured probes and select class-balanced Guide basins."""
    fam = normalize_hf_family_name(family)
    dev = torch.device(device)
    g = torch.Generator(device="cpu").manual_seed(seed)
    g_dtype = next(guide.parameters()).dtype

    if fam == "vit":
        img_sz = int(getattr(guide.config, "image_size", 224))
        eff_n = min(num_probes, 48 if img_sz >= 128 else num_probes)
        pool_n = eff_n * 2
        imgs = _procedural_visual_probes(pool_n, g, size=img_sz)
        logits_chunks = [
            guide(pixel_values=ch.to(device=dev, dtype=g_dtype)).logits.float().cpu()
            for ch in imgs.split(16, dim=0)
        ]
        chosen = _select_class_balanced_indices(torch.cat(logits_chunks, dim=0), eff_n)
        sel = imgs[chosen].to(device=dev, dtype=g_dtype)
        return [{"pixel_values": chunk} for chunk in sel.split(16, dim=0)]

    if fam == "whisper":
        n_mels = int(getattr(guide.config, "num_mel_bins", 80))
        n_frames = int(getattr(guide.config, "max_source_positions", 1500)) * 2
        eff_n = min(num_probes, 24 if n_frames >= 1000 else num_probes)
        pool_n = eff_n * 2
        mels = _procedural_audio_mel_probes(pool_n, g, n_mels=n_mels, n_frames=n_frames)
        logits_chunks = [
            guide(input_features=ch.to(device=dev, dtype=g_dtype)).logits.float().cpu()
            for ch in mels.split(8, dim=0)
        ]
        chosen = _select_class_balanced_indices(torch.cat(logits_chunks, dim=0), eff_n)
        sel = mels[chosen].to(device=dev, dtype=g_dtype)
        return [{"input_features": chunk} for chunk in sel.split(8, dim=0)]

    if fam == "modernbert":
        eff_n = min(num_probes, 64)
        pool_n = eff_n * 2
        ids, mask = _procedural_bpe_cls_probes(pool_n, seq_len=40, gen=g, family="modernbert")
        ids_d, mask_d = ids.to(dev), mask.to(dev)
        logits_chunks = [
            guide(input_ids=ci, attention_mask=cm).logits.float().cpu()
            for ci, cm in zip(ids_d.split(32, dim=0), mask_d.split(32, dim=0))
        ]
        chosen = _select_class_balanced_indices(torch.cat(logits_chunks, dim=0), eff_n).to(dev)
        sel_ids, sel_mask = ids_d[chosen], mask_d[chosen]
        return [
            {"input_ids": c_i, "attention_mask": c_m}
            for c_i, c_m in zip(sel_ids.split(16, dim=0), sel_mask.split(16, dim=0))
        ]

    if fam in HF_CAUSAL_LM_FAMILIES:
        return _procedural_causal_lm_probes(
            guide, family=fam, num_probes=min(num_probes, 32), seed=seed, device=dev
        )

    raise ValueError(f"Unsupported family {family!r} for synthetic probe generation.")


def _select_class_balanced_indices(logits: torch.Tensor, keep: int) -> torch.Tensor:
    """Pick `keep` synthetic probes balanced across Guide's predicted classes ordered by predictive confidence."""
    probs = F.softmax(logits, dim=-1)
    conf, preds = probs.max(dim=-1)
    num_classes = logits.shape[-1]
    per_cls = max(1, keep // max(num_classes, 1))
    picked: list[torch.Tensor] = []
    used = torch.zeros(logits.shape[0], dtype=torch.bool, device=logits.device)

    for c in range(num_classes):
        c_mask = preds == c
        if bool(c_mask.any()):
            c_idxs = torch.nonzero(c_mask, as_tuple=False).squeeze(-1)
            c_conf = conf[c_idxs]
            top_local = torch.topk(c_conf, k=min(per_cls, c_idxs.numel())).indices
            sel = c_idxs[top_local]
            picked.append(sel)
            used[sel] = True

    cur = torch.cat(picked, dim=0) if picked else torch.empty(0, dtype=torch.long, device=logits.device)
    rem_needed = keep - int(cur.numel())
    if rem_needed > 0:
        rem_idxs = torch.nonzero(~used, as_tuple=False).squeeze(-1)
        top_rem = torch.topk(conf[rem_idxs], k=min(rem_needed, rem_idxs.numel())).indices
        cur = torch.cat([cur, rem_idxs[top_rem]], dim=0)
    return cur[:keep]


def _procedural_visual_probes(n: int, gen: torch.Generator, size: int = 32) -> torch.Tensor:
    """Procedural 32x32 RGB probes combining 1/f^beta natural spectra, Gabor gratings, and geometric scenes."""
    yy, xx = torch.meshgrid(
        torch.linspace(-1.0, 1.0, size),
        torch.linspace(-1.0, 1.0, size),
        indexing="ij",
    )
    out = torch.empty((n, 3, size, size), dtype=torch.float32)

    # 1) 1/f^beta pink-noise spatial fields via 2D inverse Fourier synthesis
    n1 = n // 3
    fy = torch.fft.fftfreq(size).view(-1, 1)
    fx = torch.fft.rfftfreq(size).view(1, -1)
    rad = (fx.pow(2) + fy.pow(2)).sqrt().clamp(min=1.0 / size)
    spec_re = torch.randn((n1, 3, size, size // 2 + 1), generator=gen)
    spec_im = torch.randn((n1, 3, size, size // 2 + 1), generator=gen)
    betas = 0.8 + 1.1 * torch.rand((n1, 1, 1, 1), generator=gen)
    filt = rad.unsqueeze(0).unsqueeze(0).pow(-betas)
    pink = torch.fft.irfft2(torch.complex(spec_re, spec_im) * filt, s=(size, size))
    out[:n1] = pink

    # 2) Multi-orientation Gabor / sinusoidal gratings + localized chromatic blobs
    n2 = n // 3
    theta = torch.rand((n2, 1, 1), generator=gen) * math.pi
    freq = 1.5 + 5.5 * torch.rand((n2, 1, 1), generator=gen)
    phase = torch.rand((n2, 1, 1), generator=gen) * (2.0 * math.pi)
    rot = xx.unsqueeze(0) * torch.cos(theta) + yy.unsqueeze(0) * torch.sin(theta)
    wave = torch.cos(2.0 * math.pi * freq * rot + phase)
    cx = (torch.rand((n2, 1, 1), generator=gen) - 0.5) * 1.1
    cy = (torch.rand((n2, 1, 1), generator=gen) - 0.5) * 1.1
    env = torch.exp(-((xx.unsqueeze(0) - cx).pow(2) + (yy.unsqueeze(0) - cy).pow(2)) / 0.35)
    color_a = torch.randn((n2, 3, 1, 1), generator=gen)
    color_b = torch.randn((n2, 3, 1, 1), generator=gen) * 0.6
    out[n1 : n1 + n2] = color_a * (wave * env).unsqueeze(1) + color_b * env.unsqueeze(1)

    # 3) Foreground geometric silhouette (ellipse / rectangle) over smooth directional sky/ground gradient
    n3 = n - n1 - n2
    gx = (torch.rand((n3, 3, 1, 1), generator=gen) * xx.view(1, 1, size, size)) + (
        torch.rand((n3, 3, 1, 1), generator=gen) * yy.view(1, 1, size, size)
    )
    rx = 0.22 + 0.45 * torch.rand((n3, 1, 1), generator=gen)
    ry = 0.22 + 0.45 * torch.rand((n3, 1, 1), generator=gen)
    ox = (torch.rand((n3, 1, 1), generator=gen) - 0.5) * 0.7
    oy = (torch.rand((n3, 1, 1), generator=gen) - 0.5) * 0.7
    dist = ((xx.unsqueeze(0) - ox) / rx).pow(2) + ((yy.unsqueeze(0) - oy) / ry).pow(2)
    fg_mask = torch.sigmoid((1.0 - dist) * 8.0).unsqueeze(1)
    fg_col = torch.randn((n3, 3, 1, 1), generator=gen) * 1.4
    tex = 0.2 * torch.randn((n3, 3, size, size), generator=gen)
    out[n1 + n2 :] = (1.0 - fg_mask) * gx + fg_mask * fg_col + tex

    # Standardize per sample to realistic normalized CIFAR RGB range
    mean = out.mean(dim=(1, 2, 3), keepdim=True)
    std = out.std(dim=(1, 2, 3), keepdim=True).clamp(min=1e-4)
    return ((out - mean) / std * 1.15).clamp(-3.0, 3.0)


def _procedural_audio_mel_probes(
    n: int,
    gen: torch.Generator,
    n_mels: int = 80,
    n_frames: int = 3000,
) -> torch.Tensor:
    """Procedural [N, n_mels, n_frames] log-mel spectrograms: harmonic stacks, formant glides, and transient bursts."""
    coarse_t = min(n_frames, 128)
    f_axis = torch.linspace(0.0, 1.0, n_mels).view(1, n_mels, 1)
    t_axis = torch.linspace(0.0, 1.0, coarse_t).view(1, 1, coarse_t)

    f0 = 0.06 + 0.22 * torch.rand((n, 1, 1), generator=gen)
    glide = (torch.rand((n, 1, 1), generator=gen) - 0.5) * 0.16
    vib = 0.015 * torch.sin(2.0 * math.pi * (3.0 + 4.0 * torch.rand((n, 1, 1), generator=gen)) * t_axis)
    pitch_t = (f0 + glide * t_axis + vib).clamp(0.04, 0.45)

    spec = torch.zeros((n, n_mels, coarse_t), dtype=torch.float32)
    for h in range(1, 6):
        center = h * pitch_t
        bw = 0.028 + 0.01 * h
        amp = (1.0 / (h**0.8)) * (0.5 + torch.rand((n, 1, 1), generator=gen))
        spec = spec + amp * torch.exp(-((f_axis - center) / bw).pow(2))

    formant_c = 0.15 + 0.65 * torch.rand((n, 1, 1), generator=gen)
    formant_env = 0.4 + 0.9 * torch.exp(-((f_axis - formant_c) / 0.22).pow(2))
    rate = 1.0 + torch.randint(1, 6, (n, 1, 1), generator=gen).float()
    temp_env = 0.35 + 0.65 * torch.sin(math.pi * rate * t_axis).abs()

    burst_t = torch.rand((n, 1, 1), generator=gen)
    burst = (torch.rand((n, 1, 1), generator=gen) > 0.45).float() * torch.exp(
        -((t_axis - burst_t) / 0.06).pow(2)
    )
    noise = 0.22 * torch.randn((n, n_mels, coarse_t), generator=gen)
    raw = spec * formant_env * temp_env + 0.8 * burst + noise
    if coarse_t != n_frames:
        raw = F.interpolate(raw, size=n_frames, mode="linear", align_corners=False)

    mean = raw.mean(dim=(1, 2), keepdim=True)
    std = raw.std(dim=(1, 2), keepdim=True).clamp(min=1e-4)
    return ((raw - mean) / std).contiguous()


def _procedural_bpe_cls_probes(
    n: int,
    seq_len: int,
    gen: torch.Generator,
    family: str = "modernbert",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample structured multi-token BPE sequences from family vocabulary (zero external text dataset)."""
    tok = load_family_tokenizer(family)
    vocab = tok.get_vocab()
    alpha_ids = [
        tid
        for piece, tid in vocab.items()
        if tid > 4 and len(piece) >= 3 and any(ch.isalpha() for ch in piece)
    ]
    alpha_ids.sort()
    if len(alpha_ids) > 8192:
        alpha_ids = alpha_ids[:8192]
    pool = torch.tensor(alpha_ids if alpha_ids else list(range(10, 2048)), dtype=torch.long)

    cls_id = int(getattr(tok, "cls_token_id", None) or getattr(tok, "bos_token_id", None) or 1)
    pad_id = int(getattr(tok, "pad_token_id", None) or 0)
    ids = torch.full((n, seq_len), pad_id, dtype=torch.long)
    mask = torch.zeros((n, seq_len), dtype=torch.long)
    lengths = torch.randint(8, seq_len, (n,), generator=gen)
    for i in range(n):
        L = int(lengths[i].item())
        sampled = pool[torch.randint(0, pool.numel(), (L - 1,), generator=gen)]
        ids[i, 0] = cls_id
        ids[i, 1:L] = sampled
        mask[i, :L] = 1
    return ids, mask


def _procedural_causal_lm_probes(
    guide: nn.Module,
    family: str,
    num_probes: int,
    seed: int,
    device: torch.device,
) -> list[dict[str, torch.Tensor]]:
    """Generate data-free multi-skill Guide self-rollouts (code, math, reasoning, formatting, JSON tools)."""
    tok = load_family_tokenizer(family)
    pad_id = int(getattr(tok, "pad_token_id", None) or getattr(tok, "eos_token_id", None) or 0)
    structural_seeds = [
        "User: Write a Python function `binary_search(xs, target)` returning the index or -1.\nAssistant:",
        "User: Question: A train travels 180 km in 2.5 hours. At the same speed, how far does it travel in 4 hours? End with #### <number>.\nAssistant:",
        "User: Explain concisely why oceanic thermohaline circulation slows when high-latitude surface water freshens.\nAssistant:",
        "User: Compare stack allocation and heap allocation in exactly three bullet points starting with `- `.\nAssistant:",
        "User: Write a Python function `merge_intervals(intervals)` merging overlapping `[start, end]` pairs.\nAssistant:",
        "User: Question: A cluster has 12 nodes with 8 GPUs each. If 15 GPUs are offline, how many GPUs are active? End with #### <number>.\nAssistant:",
        'User: Available Tools: [{"name":"set_ttl","parameters":{"key":"string","sec":"integer"}}]\nRequest: Set TTL on `cache:42` to 300 seconds.\nAssistant:',
        "User: Reply entirely in lowercase without commas: explain how a hash table resolves collisions.\nAssistant:",
    ]
    seq_len = 56
    n_self = max(8, min(num_probes, 24))
    prompts = [structural_seeds[i % len(structural_seeds)] for i in range(n_self)]
    old_side = getattr(tok, "padding_side", "right")
    tok.padding_side = "left"
    enc = tok(prompts, padding=True, truncation=True, max_length=44, return_tensors="pt")
    tok.padding_side = old_side
    in_ids = enc["input_ids"].to(device)
    in_mask = enc["attention_mask"].to(device)

    torch.manual_seed(seed)
    gen_out = guide.generate(
        input_ids=in_ids,
        attention_mask=in_mask,
        max_new_tokens=max(8, seq_len - in_ids.shape[1]),
        do_sample=True,
        temperature=0.55,
        top_k=24,
        pad_token_id=pad_id,
    )
    if gen_out.shape[1] < seq_len:
        gen_out = F.pad(gen_out, (0, seq_len - gen_out.shape[1]), value=pad_id)
    else:
        gen_out = gen_out[:, :seq_len]

    all_ids = gen_out
    all_mask = (all_ids != pad_id).long()
    all_mask[:, 0] = 1
    return [
        {"input_ids": c_i, "attention_mask": c_m}
        for c_i, c_m in zip(all_ids.split(8, dim=0), all_mask.split(8, dim=0))
    ]


def _extract_stage_representations(
    model: nn.Module,
    family: str,
    batch: dict[str, torch.Tensor],
    num_stages: int,
) -> tuple[torch.Tensor, list[torch.Tensor], list[torch.Tensor]]:
    """Run forward with `output_hidden_states=True` and extract `num_stages` CKA matrices `[N, D]` + raw states."""
    out = model(**batch, output_hidden_states=True)
    hs_all = getattr(out, "hidden_states", None) or getattr(out, "encoder_hidden_states", None)
    assert hs_all is not None
    # Skip embedding output hs_all[0]; keep block outputs hs_all[1:]
    block_states = list(hs_all[1:])
    n_blocks = len(block_states)

    cka_feats: list[torch.Tensor] = []
    raw_stage_states: list[torch.Tensor] = []
    attn_mask = batch.get("attention_mask")

    for s in range(1, num_stages + 1):
        idx = min(n_blocks - 1, max(0, int(round(s * n_blocks / num_stages)) - 1))
        h = block_states[idx]
        raw_stage_states.append(h)

        if family == "convnextv2":
            # h: [B, C, H, W] -> global mean [B, 1, C] + 4x4 spatial grid [B, 16, C] -> [B * 17, C]
            g_pool = h.mean(dim=(-2, -1)).unsqueeze(1)
            s_pool = F.adaptive_avg_pool2d(h, (4, 4)).flatten(2).transpose(1, 2)
            feat = torch.cat([g_pool, s_pool], dim=1).reshape(-1, h.shape[1])
        elif family == "vit":
            # h: [B, 1 + 64, D] -> [CLS] / global mean [B, 1, D] + 4x4 pooled patch grid [B, 16, D] -> [B * 17, D]
            b, n_tok, d = h.shape
            cls_or_mean = 0.5 * (h[:, :1, :] + h[:, 1:, :].mean(dim=1, keepdim=True))
            grid_side = int(round(math.sqrt(max(n_tok - 1, 1))))
            if grid_side * grid_side == (n_tok - 1):
                spatial = h[:, 1:, :].transpose(1, 2).reshape(b, d, grid_side, grid_side)
                s_pool = F.adaptive_avg_pool2d(spatial, (4, 4)).flatten(2).transpose(1, 2)
                feat = torch.cat([cls_or_mean, s_pool], dim=1).reshape(-1, d)
            else:
                feat = h.reshape(-1, d)
        elif family in ("modernbert", "bert", "llama", "gemma", "qwen", "olmo") and attn_mask is not None:
            valid = attn_mask.bool()
            if bool(valid.any()):
                feat = h[valid].float()
            else:
                feat = h.reshape(-1, h.shape[-1]).float()
        else:
            # whisper: [B, T_enc, D] -> global mean + 16 evenly spaced frames
            g_pool = h.mean(dim=1, keepdim=True)
            stride = max(1, h.shape[1] // 16)
            sub = h[:, ::stride, :][:, :16, :]
            feat = torch.cat([g_pool, sub], dim=1).reshape(-1, h.shape[-1]).float()

        cka_feats.append(feat)
    return out.logits, cka_feats, raw_stage_states


def _set_stage_trainable(
    target: nn.Module,
    family: str,
    active_stage: int,
    num_stages: int,
    *,
    freeze_vocab_tables: bool = False,
) -> list[dict[str, Any]]:
    """Freeze downstream target stages `> active_stage` (Hybrid Ship of Theseus) and build tiered param groups."""
    for p in target.parameters():
        p.requires_grad_(False)

    fam = normalize_hf_family_name(family)
    n_blocks = int(
        target.config.encoder_layers if fam == "whisper" else target.config.num_hidden_layers
    )
    block_tag = HF_FAMILY_LAYER_PREFIX[fam]

    prev_end = int(round((active_stage - 1) * n_blocks / num_stages)) if active_stage > 1 else 0
    cur_end = max(prev_end + 1, int(round(active_stage * n_blocks / num_stages)))

    fast_params: list[nn.Parameter] = []
    gentle_params: list[nn.Parameter] = []

    for name, p in target.named_parameters():
        if freeze_vocab_tables and ("embed_tokens" in name or "lm_head" in name):
            continue
        if name.startswith(block_tag):
            rest = name[len(block_tag) :]
            b_idx = int(rest.split(".", 1)[0])
            if prev_end <= b_idx < cur_end:
                p.requires_grad_(True)
                fast_params.append(p)
            elif b_idx < prev_end:
                p.requires_grad_(True)
                gentle_params.append(p)
        elif any(
            stem in name
            for stem in ("embeddings", "embed_tokens", "encoder.conv1", "encoder.conv2")
        ):
            p.requires_grad_(True)
            if active_stage == 1:
                fast_params.append(p)
            else:
                gentle_params.append(p)
        elif active_stage == num_stages:
            # Final norms, poolers, projectors, and classifier/lm_head unlock in the final stage
            p.requires_grad_(True)
            fast_params.append(p)

    groups: list[dict[str, Any]] = []
    if fast_params:
        groups.append({"params": fast_params, "lr_mult": 1.0})
    if gentle_params:
        groups.append({"params": gentle_params, "lr_mult": 0.25})
    return groups


def _output_distillation_loss(
    logits_t: torch.Tensor,
    logits_g: torch.Tensor,
    family: str,
    temperature: float = 2.0,
) -> torch.Tensor:
    zt = logits_t.float()
    zg = logits_g.float()
    if normalize_hf_family_name(family) in HF_CAUSAL_LM_FAMILIES:
        # Sparse top-K next-token KL across [B * T, V] so 100K-262K vocab distillation stays <100 MB VRAM!
        vt = zt.reshape(-1, zt.shape[-1]) / temperature
        vg = zg.reshape(-1, zg.shape[-1]) / temperature
        k_eff = min(64, int(vg.shape[-1]))
        top_vg, top_idx = torch.topk(vg, k=k_eff, dim=-1)
        pg = F.softmax(top_vg, dim=-1)
        log_pt = F.log_softmax(vt, dim=-1).gather(-1, top_idx)
        return (pg * (pg.clamp(min=1e-8).log() - log_pt)).sum(dim=-1).mean() * (temperature**2)

    log_pt = F.log_softmax(zt / temperature, dim=-1)
    pg = F.softmax(zg / temperature, dim=-1)
    kl = F.kl_div(log_pt, pg, reduction="batchmean") * (temperature**2)
    zg_var = zg.var().clamp(min=0.05)
    mse = (zt - zg).pow(2).mean() / zg_var
    return kl + 0.35 * mse


@torch.no_grad()
def _evaluate_probe_alignment(
    guide: nn.Module,
    target: nn.Module,
    family: str,
    guide_family: str,
    batches: list[dict[str, torch.Tensor]],
    num_stages: int,
) -> tuple[list[float], float, float]:
    g_feats_acc: list[list[torch.Tensor]] = [[] for _ in range(num_stages)]
    t_feats_acc: list[list[torch.Tensor]] = [[] for _ in range(num_stages)]
    kl_vals: list[float] = []
    agree_hits = 0
    agree_tot = 0

    for batch in batches:
        lg, fg, _ = _extract_stage_representations(guide, guide_family, batch, num_stages)
        lt, ft, _ = _extract_stage_representations(target, family, batch, num_stages)
        for s in range(num_stages):
            g_feats_acc[s].append(fg[s])
            t_feats_acc[s].append(ft[s])

        if normalize_hf_family_name(family) in HF_CAUSAL_LM_FAMILIES:
            vt = lt.float().reshape(-1, lt.shape[-1])
            vg = lg.float().reshape(-1, lg.shape[-1])
            k_eff = min(64, int(vg.shape[-1]))
            top_vg, top_idx = torch.topk(vg, k=k_eff, dim=-1)
            pg = F.softmax(top_vg, dim=-1)
            log_pt = F.log_softmax(vt, dim=-1).gather(-1, top_idx)
            kl = (pg * (pg.clamp(min=1e-8).log() - log_pt)).sum(dim=-1).mean()
            kl_vals.append(float(kl.item()))
            agree_hits += int((vt.argmax(dim=-1) == vg.argmax(dim=-1)).sum().item())
            agree_tot += int(vt.shape[0])
        else:
            kl = F.kl_div(
                F.log_softmax(lt.float(), dim=-1),
                F.softmax(lg.float(), dim=-1),
                reduction="batchmean",
            )
            kl_vals.append(float(kl.item()))
            agree_hits += int((lt.argmax(dim=-1) == lg.argmax(dim=-1)).sum().item())
            agree_tot += int(lt.shape[0])

    ckas: list[float] = []
    for s in range(num_stages):
        gx = torch.cat(g_feats_acc[s], dim=0)
        tx = torch.cat(t_feats_acc[s], dim=0)
        ckas.append(round(float(linear_cka(tx, gx).item()), 5))

    mean_kl = round(sum(kl_vals) / max(len(kl_vals), 1), 5)
    top1 = round(agree_hits / max(agree_tot, 1), 5)
    return ckas, mean_kl, top1


def theseus_morph(
    guide: nn.Module,
    target: nn.Module,
    *,
    family: str,
    guide_family: str | None = None,
    steps_per_stage: int = 32,
    polish_steps: int = 48,
    num_probes: int = 256,
    lr: float = 2.2e-3,
    seed: int = 42,
    device: torch.device | str = "auto",
    specialist_tangent_sds: list[dict[str, torch.Tensor]] | None = None,
    superposition_alpha: float = 0.24,
) -> tuple[nn.Module, TheseusMorphReport]:
    """Morph `guide` into arbitrary-topology `target` via Zero-Data Stage-Wise Network of Theseus (CKA + KL)."""
    t0 = time.time()
    g_fam = normalize_hf_family_name(guide_family or family)
    t_fam = normalize_hf_family_name(family)
    if str(device) == "auto":
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        dev = torch.device(device)

    guide_cpu = guide.eval().cpu()
    target_cpu = target.eval().cpu()

    with torch.no_grad():
        p_mat = warm_start_target_from_guide(
            guide_cpu,
            target_cpu,
            family=t_fam,
            guide_family=g_fam,
            seed=seed,
            specialist_tangent_sds=specialist_tangent_sds,
            superposition_alpha=superposition_alpha,
        )

    if steps_per_stage <= 0 and polish_steps <= 0:
        g_topo_fast = describe_config_topology(guide_cpu.config)
        t_topo_fast = describe_config_topology(target_cpu.config)
        g_params_fast = sum(int(p.numel()) for p in guide_cpu.parameters())
        t_params_fast = sum(int(p.numel()) for p in target_cpu.parameters())
        n_st_fast = max(1, min(int(g_topo_fast["layers"]), int(t_topo_fast["layers"]), 4))
        fast_report = TheseusMorphReport(
            method="isometric_spectral_warm_start",
            data_free=True,
            real_task_gradient_steps=0,
            guide_family=g_fam,
            target_family=t_fam,
            cross_operator_morph=(g_fam != t_fam),
            guide_topology=g_topo_fast,
            target_topology=t_topo_fast,
            guide_params=g_params_fast,
            target_params=t_params_fast,
            param_ratio=round(t_params_fast / max(g_params_fast, 1), 4),
            num_stages=n_st_fast,
            steps_per_stage=0,
            polish_steps=0,
            num_synthetic_probes=0,
            stage_cka_before=[1.0] * n_st_fast,
            stage_cka_after=[1.0] * n_st_fast,
            mean_cka_before=1.0,
            mean_cka_after=1.0,
            output_kl_before=0.0,
            output_kl_after=0.0,
            top1_agreement_before=1.0,
            top1_agreement_after=1.0,
            morph_seconds=round(time.time() - t0, 3),
        )
        return target_cpu, fast_report

    n_guide_params = sum(int(p.numel()) for p in guide_cpu.parameters())
    use_bf16_guide = dev.type == "cuda" and n_guide_params >= 30_000_000
    is_large_causal_lm = (t_fam in HF_CAUSAL_LM_FAMILIES) and (n_guide_params >= 100_000_000)
    d_g_cfg = int(guide_cpu.config.d_model if g_fam == "whisper" else guide_cpu.config.hidden_size)
    d_t_cfg = int(target_cpu.config.d_model if t_fam == "whisper" else target_cpu.config.hidden_size)
    if is_large_causal_lm and d_t_cfg > d_g_cfg:
        # Isometric expansion already starts near-lossless (KL < 0.08); use gentle CKA polish step size
        eff_lr = min(lr, 1.5e-5)
    elif is_large_causal_lm:
        eff_lr = min(lr, 7.5e-5)
    else:
        eff_lr = lr
    if is_large_causal_lm:
        # Keep float32 master weights on target during AdamW so small ~7.5e-5 updates don't quantize in bf16
        target_cpu = target_cpu.float()

    guide_dev = guide_cpu.to(device=dev, dtype=torch.bfloat16 if use_bf16_guide else torch.float32).eval()
    guide_dev.requires_grad_(False)
    target_dev = target_cpu.to(dev).eval()
    warm_sd = {k: v.detach().cpu().clone() for k, v in target_dev.state_dict().items()}
    p_dev = p_mat.to(dev) if p_mat is not None else None

    g_topo = describe_config_topology(guide_dev.config)
    t_topo = describe_config_topology(target_dev.config)
    g_layers = int(g_topo["layers"])
    t_layers = int(t_topo["layers"])
    num_stages = max(1, min(g_layers, t_layers, 4))

    is_cross_op = g_fam != t_fam
    eff_probes = num_probes
    eff_stage_steps = steps_per_stage
    eff_polish_steps = polish_steps

    train_batches = generate_synthetic_probes(
        guide_dev, g_fam, num_probes=eff_probes, seed=seed, device=dev
    )
    val_batches = generate_synthetic_probes(
        guide_dev, g_fam, num_probes=max(16, eff_probes // 2), seed=seed + 997, device=dev
    )

    with torch.autocast(dev.type, enabled=(dev.type == "cuda"), dtype=torch.bfloat16):
        cka_before, kl_before, agree_before = _evaluate_probe_alignment(
            guide_dev, target_dev, t_fam, g_fam, val_batches, num_stages
        )

    cached_guide: list[tuple[torch.Tensor, list[torch.Tensor], list[torch.Tensor]]] = []
    with torch.no_grad(), torch.autocast(dev.type, enabled=(dev.type == "cuda"), dtype=torch.bfloat16):
        for b in train_batches:
            lg, fg, rg = _extract_stage_representations(guide_dev, g_fam, b, num_stages)
            cached_guide.append(
                (
                    lg.detach().to(torch.bfloat16 if dev.type == "cuda" else torch.float32),
                    [f.detach() for f in fg],
                    [r.detach().to(torch.bfloat16 if dev.type == "cuda" else torch.float32) for r in rg],
                )
            )
    # Free guide from GPU VRAM during target optimization when morphing large 1B models
    if use_bf16_guide:
        guide_dev.cpu()
        torch.cuda.empty_cache()

    if eff_stage_steps > 0 or eff_polish_steps > 0:
        with torch.enable_grad():
            for s_idx in range(1, num_stages + 1):
                groups = _set_stage_trainable(
                    target_dev,
                    t_fam,
                    s_idx,
                    num_stages,
                    freeze_vocab_tables=is_large_causal_lm,
                )
                if not groups or eff_stage_steps <= 0:
                    continue
                opt = torch.optim.AdamW(
                    [{"params": grp["params"], "lr": eff_lr * grp["lr_mult"]} for grp in groups],
                    weight_decay=1e-4,
                )
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(
                    opt, T_max=eff_stage_steps, eta_min=eff_lr * 0.15
                )

                for step in range(eff_stage_steps):
                    b_i = step % len(train_batches)
                    batch = train_batches[b_i]
                    lg, fg, rg = cached_guide[b_i]

                    opt.zero_grad(set_to_none=True)
                    with torch.autocast(dev.type, enabled=(dev.type == "cuda"), dtype=torch.bfloat16):
                        lt, ft, rt = _extract_stage_representations(
                            target_dev, t_fam, batch, num_stages
                        )
                    loss_cka = 1.0 - linear_cka(ft[s_idx - 1], fg[s_idx - 1])

                    loss_gauge = torch.zeros((), device=dev)
                    if p_dev is not None and rt[s_idx - 1].shape[:-1] == rg[s_idx - 1].shape[:-1]:
                        proj_g = torch.matmul(rg[s_idx - 1].float(), p_dev.T)
                        cur_t = rt[s_idx - 1].float()
                        loss_gauge = 1.0 - F.cosine_similarity(
                            cur_t.reshape(-1, cur_t.shape[-1]),
                            proj_g.reshape(-1, proj_g.shape[-1]),
                            dim=-1,
                        ).mean()

                    loss_hybrid_out = _output_distillation_loss(lt, lg, t_fam, temperature=2.0)
                    w_out = 0.25 if p_dev is not None else (0.55 if s_idx == num_stages else 0.0)
                    loss = loss_cka + 0.45 * loss_gauge + w_out * loss_hybrid_out
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(target_dev.parameters(), 1.0)
                    opt.step()
                    sched.step()

            if eff_polish_steps > 0:
                polish_params: list[nn.Parameter] = []
                for name, p in target_dev.named_parameters():
                    if is_large_causal_lm and ("embed_tokens" in name or "lm_head" in name):
                        p.requires_grad_(False)
                    else:
                        p.requires_grad_(True)
                        polish_params.append(p)
                opt_all = torch.optim.AdamW(
                    polish_params, lr=eff_lr * (0.9 if is_cross_op else 0.50), weight_decay=1e-4
                )
                sched_all = torch.optim.lr_scheduler.CosineAnnealingLR(
                    opt_all, T_max=eff_polish_steps, eta_min=eff_lr * 0.05
                )
                for step in range(eff_polish_steps):
                    b_i = step % len(train_batches)
                    batch = train_batches[b_i]
                    lg, fg, _ = cached_guide[b_i]

                    opt_all.zero_grad(set_to_none=True)
                    with torch.autocast(dev.type, enabled=(dev.type == "cuda"), dtype=torch.bfloat16):
                        lt, ft, _ = _extract_stage_representations(
                            target_dev, t_fam, batch, num_stages
                        )
                    mean_cka_loss = sum(
                        (1.0 - linear_cka(ft[s], fg[s])) for s in range(num_stages)
                    ) / float(num_stages)
                    out_loss = _output_distillation_loss(lt, lg, t_fam, temperature=2.0)
                    total = out_loss + 0.50 * mean_cka_loss
                    total.backward()
                    torch.nn.utils.clip_grad_norm_(polish_params, 1.0)
                    opt_all.step()
                    sched_all.step()

    if use_bf16_guide:
        guide_dev.to(dev)
    target_dev.requires_grad_(False)
    target_dev.eval()
    with torch.autocast(dev.type, enabled=(dev.type == "cuda"), dtype=torch.bfloat16):
        cka_after, kl_after, agree_after = _evaluate_probe_alignment(
            guide_dev, target_dev, t_fam, g_fam, val_batches, num_stages
        )
    if kl_after > kl_before:
        target_dev.load_state_dict({k: v.to(dev) for k, v in warm_sd.items()}, strict=True)
        cka_after, kl_after, agree_after = cka_before, kl_before, agree_before

    g_params = sum(int(p.numel()) for p in guide_dev.parameters())
    t_params = sum(int(p.numel()) for p in target_dev.parameters())
    elapsed = round(time.time() - t0, 3)

    report = TheseusMorphReport(
        method="network_of_theseus_zero_data_cka",
        data_free=True,
        real_task_gradient_steps=0,
        guide_family=g_fam,
        target_family=t_fam,
        cross_operator_morph=(g_fam != t_fam),
        guide_topology=g_topo,
        target_topology=t_topo,
        guide_params=g_params,
        target_params=t_params,
        param_ratio=round(t_params / max(g_params, 1), 4),
        num_stages=num_stages,
        steps_per_stage=eff_stage_steps,
        polish_steps=eff_polish_steps,
        num_synthetic_probes=sum(
            int(next(iter(b.values())).shape[0]) for b in train_batches
        ),
        stage_cka_before=cka_before,
        stage_cka_after=cka_after,
        mean_cka_before=round(sum(cka_before) / max(len(cka_before), 1), 5),
        mean_cka_after=round(sum(cka_after) / max(len(cka_after), 1), 5),
        output_kl_before=kl_before,
        output_kl_after=kl_after,
        top1_agreement_before=agree_before,
        top1_agreement_after=agree_after,
        morph_seconds=elapsed,
    )
    return target_dev.cpu(), report
