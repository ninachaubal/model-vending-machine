from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .autoconfig_planner import build_bundled_hf_tokenizer, describe_config_topology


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
        _, _, vh = torch.linalg.svd(mat, full_matrices=True)  # vh: [D_guide, D_guide]
    else:
        vh = torch.eye(d_guide, dtype=torch.float32)

    if d_target < d_guide:
        return vh[:d_target, :].contiguous()

    # D_target > D_guide: isometric semi-orthogonal expansion (P.T @ P = I_{D_guide})
    g = torch.Generator(device="cpu").manual_seed(seed)
    rand_mat = torch.randn((d_target, d_target), generator=g, dtype=torch.float32)
    q, _ = torch.linalg.qr(rand_mat)
    return (q[:, :d_guide] @ vh).contiguous()


def _project_1d_vec(vec: torch.Tensor, p_mat: torch.Tensor, is_norm_weight: bool = False) -> torch.Tensor:
    """Map `[D_guide]` parameter onto `[D_target]`."""
    d_t, d_g = p_mat.shape
    vf = vec.detach().float().cpu()
    if d_t == d_g:
        return vf.clone()
    if is_norm_weight:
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
        hg = min(heads_g - 1, int(ht * heads_g / max(heads_t, 1)))
        out[ht, :k_copy] = bh[hg, :k_copy]
    return out.reshape(d_t).contiguous()


def _project_head_out_weight(
    w_g: torch.Tensor,
    p_mat: torch.Tensor,
    heads_g: int,
    heads_t: int,
    res_scale: float = 1.0,
    rope_paired_halves: bool = False,
) -> torch.Tensor:
    """Map attention output weight `[D_G, D_G]` -> `[D_T, D_T]` matching `_project_head_qkv_weight`."""
    d_t, d_g = p_mat.shape
    wf = w_g.detach().float().cpu()
    if d_t == d_g and heads_t == heads_g:
        return (wf * res_scale).contiguous()

    # Project output residual-stream side via P: [D_T, D_G] @ [D_G, D_G] -> [D_T, D_G]
    w_out_proj = p_mat @ wf  # [D_T, D_G]
    hd_g = d_g // heads_g
    hd_t = d_t // heads_t
    w_heads = w_out_proj.view(d_t, heads_g, hd_g)

    head_ratio = heads_g / max(heads_t, 1)
    out_heads = torch.zeros((d_t, heads_t, hd_t), dtype=torch.float32)
    for ht in range(heads_t):
        hg = min(heads_g - 1, int(ht * heads_g / max(heads_t, 1)))
        src = w_heads[:, hg, :]  # [d_t, hd_g]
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
    return (out_heads.reshape(d_t, d_t) * (head_ratio * res_scale)).contiguous()


def warm_start_target_from_guide(
    guide: nn.Module,
    target: nn.Module,
    family: str,
    guide_family: str,
    seed: int = 42,
) -> torch.Tensor | None:
    """Initialize `target` via semi-orthogonal spectral projection from `guide` when same family.

    Returns the semi-orthogonal residual-stream basis `P` (`[D_target, D_guide]`) when same-family
    Transformer morphing applies, or `None` for cross-operator morphing (e.g. `ViT <-> ConvNeXtV2`).
    """
    if family != guide_family:
        return None

    g_sd = guide.state_dict()
    t_sd = target.state_dict()
    new_sd: dict[str, torch.Tensor] = {}

    if family == "convnextv2":
        _warm_start_convnextv2(guide, target, g_sd, t_sd, new_sd)
        target.load_state_dict(new_sd, strict=False)
        return None

    g_cfg = guide.config
    t_cfg = target.config
    d_g = int(g_cfg.d_model if family == "whisper" else g_cfg.hidden_size)
    d_t = int(t_cfg.d_model if family == "whisper" else t_cfg.hidden_size)
    l_g = int(g_cfg.encoder_layers if family == "whisper" else g_cfg.num_hidden_layers)
    l_t = int(t_cfg.encoder_layers if family == "whisper" else t_cfg.num_hidden_layers)
    h_g = int(g_cfg.encoder_attention_heads if family == "whisper" else g_cfg.num_attention_heads)
    h_t = int(t_cfg.encoder_attention_heads if family == "whisper" else t_cfg.num_attention_heads)

    p_mat = _compute_semi_orthogonal_basis(guide, d_g, d_t, seed=seed)
    res_scale = min(1.15, math.sqrt(l_g / max(l_t, 1))) if l_t > l_g else 1.0
    is_llama = family == "llama"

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
        elif g_val.ndim == 2 and g_val.shape[1] == d_g and t_val.shape[1] == d_t and g_val.shape[0] == t_val.shape[0]:
            # word_embeddings, position_embeddings, token_type_embeddings, embed_tokens
            new_sd[k] = (g_val @ p_mat.T).contiguous()
        elif g_val.ndim == 3 and g_val.shape[-1] == d_g and t_val.shape[-1] == d_t and g_val.shape[:2] == t_val.shape[:2]:
            # vit cls_token [1, 1, D] & position_embeddings [1, 65, D]
            new_sd[k] = torch.matmul(g_val, p_mat.T).contiguous()
        elif "patch_embeddings.projection.weight" in k and g_val.ndim == 4:
            # [D_G, 3, P, P] -> [D_T, 3, P, P]
            flat = g_val.reshape(d_g, -1)
            new_sd[k] = (p_mat @ flat).reshape_as(t_val).contiguous()
        elif k == "encoder.conv1.weight" and g_val.ndim == 3:
            # [D_G, 32, K] -> [D_T, 32, K]
            new_sd[k] = (p_mat @ g_val.reshape(d_g, -1)).reshape_as(t_val).contiguous()
        elif k == "encoder.conv2.weight" and g_val.ndim == 3:
            # [D_G, D_G, K] -> [D_T, D_T, K]
            ksz = g_val.shape[2]
            cols = [p_mat @ g_val[:, :, ki] @ p_mat.T for ki in range(ksz)]
            new_sd[k] = torch.stack(cols, dim=2).contiguous()
        elif k == "projector.weight" and g_val.ndim == 2 and t_val.shape[1] == d_t and g_val.shape[1] == d_g:
            # Whisper projector [256, D] (classifier_proj_size stays 256!)
            new_sd[k] = (g_val @ p_mat.T).contiguous()
        elif k == "bert.pooler.dense.weight" and g_val.ndim == 2:
            new_sd[k] = (p_mat @ g_val @ p_mat.T).contiguous()
        elif g_val.ndim == 1 and g_val.shape[0] == d_g and t_val.shape[0] == d_t:
            is_norm = any(tag in k.lower() for tag in ("norm", "ln")) and k.endswith(".weight")
            new_sd[k] = _project_1d_vec(g_val, p_mat, is_norm_weight=is_norm)
        elif g_val.shape == t_val.shape:
            new_sd[k] = g_val.clone()

    # 2. Transformer encoder/decoder layers: map l_t in 0..L_T-1 -> l_g in 0..L_G-1
    layer_prefix = {
        "vit": "vit.layers",
        "bert": "bert.encoder.layer",
        "whisper": "encoder.layers",
        "llama": "model.layers",
    }[family]

    for lt in range(l_t):
        lg = min(l_g - 1, int(((lt + 0.5) * l_g) / max(l_t, 1)))
        pfx_t = f"{layer_prefix}.{lt}."
        pfx_g = f"{layer_prefix}.{lg}."
        sub_keys = [k[len(pfx_t) :] for k in t_sd if k.startswith(pfx_t)]

        # Build coherent intermediate MLP basis when intermediate_size changes
        mlp_u: torch.Tensor | None = None
        for suffix in sub_keys:
            kt = pfx_t + suffix
            kg = pfx_g + suffix
            if kg not in g_sd:
                continue
            gv = g_sd[kg].detach().float().cpu()
            tv = t_sd[kt]

            if any(
                suffix.endswith(qkv_n)
                for qkv_n in (
                    "query.weight",
                    "key.weight",
                    "value.weight",
                    "q_proj.weight",
                    "k_proj.weight",
                    "v_proj.weight",
                )
            ):
                is_qk_rope = is_llama and suffix.endswith(("q_proj.weight", "k_proj.weight"))
                new_sd[kt] = _project_head_qkv_weight(
                    gv, p_mat, h_g, h_t, rope_paired_halves=is_qk_rope
                )
            elif any(
                suffix.endswith(qkv_b)
                for qkv_b in (
                    "query.bias",
                    "key.bias",
                    "value.bias",
                    "q_proj.bias",
                    "k_proj.bias",
                    "v_proj.bias",
                )
            ):
                new_sd[kt] = _project_head_qkv_bias(gv, d_g, d_t, h_g, h_t)
            elif suffix in (
                "attention.output.dense.weight",
                "attention.o_proj.weight",
                "self_attn.out_proj.weight",
                "self_attn.o_proj.weight",
            ):
                new_sd[kt] = _project_head_out_weight(
                    gv, p_mat, h_g, h_t, res_scale=res_scale, rope_paired_halves=is_llama
                )
            elif suffix in (
                "attention.output.dense.bias",
                "attention.o_proj.bias",
                "self_attn.out_proj.bias",
            ):
                new_sd[kt] = _project_1d_vec(gv, p_mat) * res_scale
            elif suffix in (
                "intermediate.dense.weight",
                "fc1.weight",
                "mlp.fc1.weight",
                "mlp.gate_proj.weight",
                "mlp.up_proj.weight",
            ):
                # [I_G, D_G] -> project input to D_T -> [I_G, D_T], then resize intermediate I_G -> I_T
                g_in = gv @ p_mat.T  # [I_G, D_T]
                i_g, _ = g_in.shape
                i_t = tv.shape[0]
                if i_t == i_g:
                    new_sd[kt] = g_in.contiguous()
                else:
                    if mlp_u is None:
                        # Construct shared intermediate index mapping so gate_proj/up_proj/down_proj stay channel-aligned!
                        row_energy = g_in.pow(2).sum(dim=1)
                        if i_t < i_g:
                            top_idx = torch.topk(row_energy, k=i_t, largest=True).indices.sort().values
                            mlp_u = top_idx
                        else:
                            rep = torch.arange(i_t) % i_g
                            mlp_u = rep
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
            elif suffix in ("output.dense.weight", "fc2.weight", "mlp.fc2.weight", "mlp.down_proj.weight"):
                # [D_G, I_G] -> project output via P -> [D_T, I_G], then align intermediate columns
                g_out = p_mat @ gv  # [D_T, I_G]
                i_g = g_out.shape[1]
                i_t = tv.shape[1]
                if i_t == i_g:
                    new_sd[kt] = (g_out * res_scale).contiguous()
                elif mlp_u is not None:
                    col_scale = (i_g / max(i_t, 1)) if i_t > i_g else 1.0
                    new_sd[kt] = (g_out[:, mlp_u] * (col_scale * res_scale)).contiguous()
                else:
                    new_sd[kt] = _resize_2d(g_out, d_t, i_t, scale=res_scale)
            elif suffix in ("output.dense.bias", "fc2.bias", "mlp.fc2.bias"):
                new_sd[kt] = _project_1d_vec(gv, p_mat) * res_scale
            elif gv.ndim == 1 and gv.shape[0] == d_g and tv.shape[0] == d_t:
                is_norm = suffix.endswith(".weight")
                new_sd[kt] = _project_1d_vec(gv, p_mat, is_norm_weight=is_norm)
            elif gv.shape == tv.shape:
                new_sd[kt] = gv.clone()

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
    num_probes: int = 256,
    seed: int = 42,
    device: torch.device | str = "cpu",
) -> list[dict[str, torch.Tensor]]:
    """Generate strictly data-free ($K=0$ real examples) structured probes and select class-balanced Guide basins."""
    dev = torch.device(device)
    g = torch.Generator(device="cpu").manual_seed(seed)

    if family in ("vit", "convnextv2"):
        pool_n = num_probes * 2
        imgs = _procedural_visual_probes(pool_n, g).to(dev)
        logits = guide(pixel_values=imgs).logits.float()
        chosen = _select_class_balanced_indices(logits, num_probes)
        sel = imgs[chosen]
        return [{"pixel_values": chunk} for chunk in sel.split(64, dim=0)]

    if family == "whisper":
        pool_n = num_probes * 2
        mels = _procedural_audio_mel_probes(pool_n, g).to(dev)
        logits = guide(input_features=mels).logits.float()
        chosen = _select_class_balanced_indices(logits, num_probes)
        sel = mels[chosen]
        return [{"input_features": chunk} for chunk in sel.split(64, dim=0)]

    if family == "bert":
        pool_n = num_probes * 2
        ids, mask = _procedural_bpe_cls_probes(pool_n, seq_len=36, gen=g)
        ids_d, mask_d = ids.to(dev), mask.to(dev)
        logits = guide(input_ids=ids_d, attention_mask=mask_d).logits.float()
        chosen = _select_class_balanced_indices(logits, num_probes)
        sel_ids, sel_mask = ids_d[chosen], mask_d[chosen]
        return [
            {"input_ids": c_i, "attention_mask": c_m}
            for c_i, c_m in zip(sel_ids.split(64, dim=0), sel_mask.split(64, dim=0))
        ]

    if family == "llama":
        return _procedural_llama_causal_probes(guide, num_probes=min(num_probes, 128), seed=seed, device=dev)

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


def _procedural_audio_mel_probes(n: int, gen: torch.Generator) -> torch.Tensor:
    """Procedural [N, 32, 64] log-mel spectrograms: harmonic stacks, formant glides, and transient bursts."""
    f_axis = torch.linspace(0.0, 1.0, 32).view(1, 32, 1)
    t_axis = torch.linspace(0.0, 1.0, 64).view(1, 1, 64)

    f0 = 0.06 + 0.22 * torch.rand((n, 1, 1), generator=gen)
    glide = (torch.rand((n, 1, 1), generator=gen) - 0.5) * 0.16
    vib = 0.015 * torch.sin(2.0 * math.pi * (3.0 + 4.0 * torch.rand((n, 1, 1), generator=gen)) * t_axis)
    pitch_t = (f0 + glide * t_axis + vib).clamp(0.04, 0.45)

    spec = torch.zeros((n, 32, 64), dtype=torch.float32)
    for h in range(1, 6):
        center = h * pitch_t
        bw = 0.028 + 0.01 * h
        amp = (1.0 / (h**0.8)) * (0.5 + torch.rand((n, 1, 1), generator=gen))
        spec = spec + amp * torch.exp(-((f_axis - center) / bw).pow(2))

    # Formant spectral envelope + temporal syllable/onset envelope
    formant_c = 0.15 + 0.65 * torch.rand((n, 1, 1), generator=gen)
    formant_env = 0.4 + 0.9 * torch.exp(-((f_axis - formant_c) / 0.22).pow(2))
    rate = 1.0 + torch.randint(1, 6, (n, 1, 1), generator=gen).float()
    temp_env = (0.35 + 0.65 * torch.sin(math.pi * rate * t_axis).abs())

    burst_t = torch.rand((n, 1, 1), generator=gen)
    burst = (torch.rand((n, 1, 1), generator=gen) > 0.45).float() * torch.exp(
        -((t_axis - burst_t) / 0.06).pow(2)
    )
    noise = 0.22 * torch.randn((n, 32, 64), generator=gen)
    raw = spec * formant_env * temp_env + 0.8 * burst + noise

    mean = raw.mean(dim=(1, 2), keepdim=True)
    std = raw.std(dim=(1, 2), keepdim=True).clamp(min=1e-4)
    return ((raw - mean) / std).contiguous()


def _procedural_bpe_cls_probes(
    n: int,
    seq_len: int,
    gen: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample structured multi-token BPE sequences from bundled vocabulary (zero external text dataset)."""
    tok = build_bundled_hf_tokenizer("bert")
    vocab = tok.get_vocab()
    alpha_ids = sorted(
        tid
        for piece, tid in vocab.items()
        if tid > 0 and any(ch.isalpha() for ch in piece)
    )
    pool = torch.tensor(alpha_ids if alpha_ids else list(range(1, 2048)), dtype=torch.long)

    ids = torch.zeros((n, seq_len), dtype=torch.long)
    mask = torch.zeros((n, seq_len), dtype=torch.long)
    lengths = torch.randint(8, seq_len, (n,), generator=gen)
    for i in range(n):
        L = int(lengths[i].item())
        sampled = pool[torch.randint(0, pool.numel(), (L - 1,), generator=gen)]
        ids[i, 0] = 0  # [CLS] / <|endofturn|>
        ids[i, 1:L] = sampled
        mask[i, :L] = 1
    return ids, mask


def _procedural_llama_causal_probes(
    guide: nn.Module,
    num_probes: int,
    seed: int,
    device: torch.device,
) -> list[dict[str, torch.Tensor]]:
    """Combine Guide self-sampled conversational rollouts from structural prefixes + BPE token probes."""
    tok = build_bundled_hf_tokenizer("llama")
    structural_seeds = [
        "User: Hello! Who are you?\nAssistant:",
        "User: How does this work?\nAssistant:",
        "User: Why do patterns emerge?\nAssistant:",
        "User: What can we learn today?\nAssistant:",
        "User: Tell me a thoughtful idea.\nAssistant:",
        "User: How do systems adapt?\nAssistant:",
        "User: Good morning!\nAssistant:",
        "User: Can you explain that simply?\nAssistant:",
    ]
    seq_len = 48
    n_self = min(num_probes // 2, 48)
    prompts = [structural_seeds[i % len(structural_seeds)] for i in range(n_self)]
    enc = tok(prompts, padding=True, truncation=True, max_length=20, return_tensors="pt")
    in_ids = enc["input_ids"].to(device)
    in_mask = enc["attention_mask"].to(device)

    torch.manual_seed(seed)
    gen_out = guide.generate(
        input_ids=in_ids,
        attention_mask=in_mask,
        max_new_tokens=seq_len - in_ids.shape[1],
        do_sample=True,
        temperature=0.65,
        top_k=20,
        pad_token_id=0,
    )
    if gen_out.shape[1] < seq_len:
        gen_out = F.pad(gen_out, (0, seq_len - gen_out.shape[1]), value=0)
    else:
        gen_out = gen_out[:, :seq_len]

    # Add broad vocabulary-covering procedural BPE sequences for the remaining half
    g = torch.Generator(device="cpu").manual_seed(seed + 13)
    n_rem = max(0, num_probes - n_self)
    bpe_ids, _ = _procedural_bpe_cls_probes(n_rem, seq_len=seq_len, gen=g)
    # Replace index 0 with valid word token so causal prefix doesn't begin with EOS
    bpe_ids[:, 0] = bpe_ids[:, 1].clamp(min=1)

    all_ids = torch.cat([gen_out, bpe_ids.to(device)], dim=0)
    all_mask = torch.ones_like(all_ids)
    return [
        {"input_ids": c_i, "attention_mask": c_m}
        for c_i, c_m in zip(all_ids.split(32, dim=0), all_mask.split(32, dim=0))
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
        elif family in ("bert", "llama") and attn_mask is not None:
            valid = attn_mask.bool()
            if bool(valid.any()):
                feat = h[valid]
            else:
                feat = h.reshape(-1, h.shape[-1])
        else:
            # whisper: [B, 32, D] -> subsample 16 frames + global mean
            g_pool = h.mean(dim=1, keepdim=True)
            sub = h[:, ::2, :]
            feat = torch.cat([g_pool, sub], dim=1).reshape(-1, h.shape[-1])

        cka_feats.append(feat)
    return out.logits, cka_feats, raw_stage_states


def _set_stage_trainable(
    target: nn.Module,
    family: str,
    active_stage: int,
    num_stages: int,
) -> list[dict[str, Any]]:
    """Freeze downstream target stages `> active_stage` (Hybrid Ship of Theseus) and build tiered param groups."""
    for p in target.parameters():
        p.requires_grad_(False)

    if family == "convnextv2":
        n_blocks = len(target.config.depths)
        block_tag = "convnextv2.encoder.stages."
    elif family == "vit":
        n_blocks = int(target.config.num_hidden_layers)
        block_tag = "vit.layers."
    elif family == "bert":
        n_blocks = int(target.config.num_hidden_layers)
        block_tag = "bert.encoder.layer."
    elif family == "whisper":
        n_blocks = int(target.config.encoder_layers)
        block_tag = "encoder.layers."
    elif family == "llama":
        n_blocks = int(target.config.num_hidden_layers)
        block_tag = "model.layers."
    else:
        raise ValueError(family)

    prev_end = int(round((active_stage - 1) * n_blocks / num_stages)) if active_stage > 1 else 0
    cur_end = max(prev_end + 1, int(round(active_stage * n_blocks / num_stages)))

    fast_params: list[nn.Parameter] = []
    gentle_params: list[nn.Parameter] = []

    for name, p in target.named_parameters():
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
    if family == "llama":
        # Causal next-token vocabulary KL across [B * T, V]
        vt = zt.reshape(-1, zt.shape[-1])
        vg = zg.reshape(-1, zg.shape[-1])
        log_pt = F.log_softmax(vt / temperature, dim=-1)
        pg = F.softmax(vg / temperature, dim=-1)
        return F.kl_div(log_pt, pg, reduction="batchmean") * (temperature**2)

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

        if family == "llama":
            vt = lt.float().reshape(-1, lt.shape[-1])
            vg = lg.float().reshape(-1, lg.shape[-1])
            kl = F.kl_div(F.log_softmax(vt, dim=-1), F.softmax(vg, dim=-1), reduction="batchmean")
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
) -> tuple[nn.Module, TheseusMorphReport]:
    """Morph `guide` into arbitrary-topology `target` via Zero-Data Stage-Wise Network of Theseus (CKA + KL)."""
    t0 = time.time()
    g_fam = (guide_family or family).lower().strip()
    t_fam = family.lower().strip()
    if str(device) == "auto":
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        dev = torch.device(device)

    guide_cpu = guide.eval().cpu()
    target_cpu = target.eval().cpu()

    with torch.no_grad():
        p_mat = warm_start_target_from_guide(
            guide_cpu, target_cpu, family=t_fam, guide_family=g_fam, seed=seed
        )

    guide_dev = guide_cpu.to(dev).eval()
    guide_dev.requires_grad_(False)
    target_dev = target_cpu.to(dev).eval()
    p_dev = p_mat.to(dev) if p_mat is not None else None

    g_topo = describe_config_topology(guide_dev.config)
    t_topo = describe_config_topology(target_dev.config)
    g_layers = 3 if g_fam == "convnextv2" else int(g_topo["layers"])
    t_layers = 3 if t_fam == "convnextv2" else int(t_topo["layers"])
    num_stages = max(1, min(g_layers, t_layers, 3 if "convnextv2" in (g_fam, t_fam) else 4))

    is_cross_op = g_fam != t_fam
    eff_probes = max(num_probes, 512) if (is_cross_op and steps_per_stage > 0) else num_probes
    eff_stage_steps = max(steps_per_stage, 60) if (is_cross_op and steps_per_stage >= 16) else steps_per_stage
    eff_polish_steps = max(polish_steps, 120) if (is_cross_op and polish_steps >= 16) else polish_steps

    train_batches = generate_synthetic_probes(
        guide_dev, g_fam, num_probes=eff_probes, seed=seed, device=dev
    )
    val_batches = generate_synthetic_probes(
        guide_dev, g_fam, num_probes=max(64, eff_probes // 2), seed=seed + 997, device=dev
    )

    cka_before, kl_before, agree_before = _evaluate_probe_alignment(
        guide_dev, target_dev, t_fam, g_fam, val_batches, num_stages
    )

    # Precompute frozen Guide outputs and stage representations across training probe batches
    cached_guide: list[tuple[torch.Tensor, list[torch.Tensor], list[torch.Tensor]]] = []
    with torch.no_grad():
        for b in train_batches:
            lg, fg, rg = _extract_stage_representations(guide_dev, g_fam, b, num_stages)
            cached_guide.append(
                (
                    lg.detach(),
                    [f.detach() for f in fg],
                    [r.detach() for r in rg],
                )
            )

    if eff_stage_steps > 0 or eff_polish_steps > 0:
        with torch.enable_grad():
            # Phase 1: Progressive Stage-by-Stage Plank Replacement (s = 1 .. S)
            for s_idx in range(1, num_stages + 1):
                groups = _set_stage_trainable(target_dev, t_fam, s_idx, num_stages)
                if not groups or eff_stage_steps <= 0:
                    continue
                opt = torch.optim.AdamW(
                    [{"params": grp["params"], "lr": lr * grp["lr_mult"]} for grp in groups],
                    weight_decay=1e-4,
                )
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(
                    opt, T_max=eff_stage_steps, eta_min=lr * 0.15
                )

                for step in range(eff_stage_steps):
                    b_i = step % len(train_batches)
                    batch = train_batches[b_i]
                    lg, fg, rg = cached_guide[b_i]

                    opt.zero_grad(set_to_none=True)
                    lt, ft, rt = _extract_stage_representations(
                        target_dev, t_fam, batch, num_stages
                    )
                    loss_cka = 1.0 - linear_cka(ft[s_idx - 1], fg[s_idx - 1])

                    # Subspace gauge lock onto frozen downstream planks when basis P exists
                    loss_gauge = torch.zeros((), device=dev)
                    if p_dev is not None and rt[s_idx - 1].shape[:-1] == rg[s_idx - 1].shape[:-1]:
                        proj_g = torch.matmul(rg[s_idx - 1].float(), p_dev.T)
                        cur_t = rt[s_idx - 1].float()
                        loss_gauge = 1.0 - F.cosine_similarity(
                            cur_t.reshape(-1, cur_t.shape[-1]),
                            proj_g.reshape(-1, proj_g.shape[-1]),
                            dim=-1,
                        ).mean()

                    # Hybrid Ship output consistency through frozen downstream warm-started planks
                    loss_hybrid_out = _output_distillation_loss(lt, lg, t_fam, temperature=2.0)
                    w_out = 0.25 if p_dev is not None else (0.55 if s_idx == num_stages else 0.0)
                    loss = loss_cka + 0.45 * loss_gauge + w_out * loss_hybrid_out
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(target_dev.parameters(), 1.0)
                    opt.step()
                    sched.step()

            # Phase 2: Full-Ship End-to-End Joint CKA + Functional Output KL Polish
            if eff_polish_steps > 0:
                for p in target_dev.parameters():
                    p.requires_grad_(True)
                opt_all = torch.optim.AdamW(
                    target_dev.parameters(), lr=lr * (0.9 if is_cross_op else 0.65), weight_decay=1e-4
                )
                sched_all = torch.optim.lr_scheduler.CosineAnnealingLR(
                    opt_all, T_max=eff_polish_steps, eta_min=lr * 0.05
                )
                for step in range(eff_polish_steps):
                    b_i = step % len(train_batches)
                    batch = train_batches[b_i]
                    lg, fg, _ = cached_guide[b_i]

                    opt_all.zero_grad(set_to_none=True)
                    lt, ft, _ = _extract_stage_representations(
                        target_dev, t_fam, batch, num_stages
                    )
                    mean_cka_loss = sum(
                        (1.0 - linear_cka(ft[s], fg[s])) for s in range(num_stages)
                    ) / float(num_stages)
                    out_loss = _output_distillation_loss(lt, lg, t_fam, temperature=2.0)
                    total = out_loss + 0.50 * mean_cka_loss
                    total.backward()
                    torch.nn.utils.clip_grad_norm_(target_dev.parameters(), 1.0)
                    opt_all.step()
                    sched_all.step()

    target_dev.requires_grad_(False)
    target_dev.eval()
    cka_after, kl_after, agree_after = _evaluate_probe_alignment(
        guide_dev, target_dev, t_fam, g_fam, val_batches, num_stages
    )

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
