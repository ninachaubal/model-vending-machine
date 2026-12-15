from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
from transformers import (
    AutoModelForAudioClassification,
    AutoModelForCausalLM,
    AutoModelForImageClassification,
    AutoModelForSequenceClassification,
    PretrainedConfig,
)

from .autoconfig_planner import (
    HF_CAUSAL_LM_FAMILIES,
    HF_FAMILY_LAYER_PREFIX,
    HF_FAMILY_TRUNK_REPO,
    instantiate_hf_model,
    normalize_hf_family_name,
)

DEFAULT_TANGENT_RANK_LLM = 12
DEFAULT_TANGENT_RANK_CLS = 12
THETA_TARGET_RMS = 0.030

_TRUNK_SD_CACHE: dict[str, dict[str, torch.Tensor]] = {}


def get_family_tangent_rank(family: str) -> int:
    fam = normalize_hf_family_name(family)
    return DEFAULT_TANGENT_RANK_LLM if fam in HF_CAUSAL_LM_FAMILIES else DEFAULT_TANGENT_RANK_CLS


def get_tangent_layer_prefix(family: str) -> str:
    """Return the `Theta-3B` tangent state_dict repeater block prefix for `SlidingBlockFlowNet`."""
    fam = normalize_hf_family_name(family)
    raw_pfx = HF_FAMILY_LAYER_PREFIX[fam]  # e.g. 'model.layers.', 'vit.layers.', 'encoder.layers.'
    return f"base_model.model.{raw_pfx}"


def load_canonical_trunk_state_dict(
    family: str,
    *,
    cache_in_ram: bool = False,
) -> dict[str, torch.Tensor]:
    """Load the public canonical Hugging Face trunk floating-point `state_dict` on CPU (`bfloat16` for 1B LLMs)."""
    fam = normalize_hf_family_name(family)
    if fam in _TRUNK_SD_CACHE:
        return _TRUNK_SD_CACHE[fam]

    repo_id = HF_FAMILY_TRUNK_REPO[fam]
    is_llm = fam in HF_CAUSAL_LM_FAMILIES
    load_dtype = torch.bfloat16 if is_llm else torch.float32

    if is_llm:
        loader_cls: Any = AutoModelForCausalLM
    elif fam == "vit":
        loader_cls = AutoModelForImageClassification
    elif fam == "modernbert":
        loader_cls = AutoModelForSequenceClassification
    elif fam == "whisper":
        loader_cls = AutoModelForAudioClassification
    else:
        raise ValueError(f"Unsupported family {fam!r}")

    try:
        model = loader_cls.from_pretrained(
            repo_id, dtype=load_dtype, local_files_only=True, trust_remote_code=False
        )
    except Exception:
        model = loader_cls.from_pretrained(
            repo_id, dtype=load_dtype, local_files_only=False, trust_remote_code=False
        )

    sd: dict[str, torch.Tensor] = {}
    for k, v in model.state_dict().items():
        if not (torch.is_tensor(v) and v.is_floating_point()):
            continue
        if k.startswith(("classifier.", "projector.")):
            continue
        sd[k] = v.detach().cpu().contiguous()
    del model

    if cache_in_ram and not is_llm:
        _TRUNK_SD_CACHE[fam] = sd
    return sd


def build_tangent_skeleton_state_dict(
    config: PretrainedConfig,
    family: str,
    *,
    rank: int | None = None,
) -> dict[str, torch.Tensor]:
    """Construct the zero-initialized tangent `state_dict` for `config` (matching exact insertion order!)."""
    fam = normalize_hf_family_name(family)
    eff_rank = int(rank) if rank is not None else get_family_tangent_rank(fam)
    raw_pfx = HF_FAMILY_LAYER_PREFIX[fam]

    with torch.device("meta"):
        meta_model = instantiate_hf_model(config)
        meta_sd = meta_model.state_dict()

    tan_sd: dict[str, torch.Tensor] = {}
    for k, v in meta_sd.items():
        if not v.is_floating_point():
            continue
        if k in ("classifier.weight", "classifier.bias", "projector.weight", "projector.bias"):
            tan_sd[k] = torch.zeros(tuple(v.shape), dtype=torch.float32)
            continue
        if (k.startswith(raw_pfx) or k == "head.dense.weight") and v.ndim == 2 and min(v.shape) > eff_rank * 2:
            d_out, d_in = int(v.shape[0]), int(v.shape[1])
            bk = k.removesuffix(".weight")
            tan_sd[f"base_model.model.{bk}.lora_B.weight"] = torch.zeros(
                (eff_rank, d_out), dtype=torch.float32
            )
            tan_sd[f"base_model.model.{bk}.lora_A.weight"] = torch.zeros(
                (eff_rank, d_in), dtype=torch.float32
            )
        elif v.ndim == 1 and (k.startswith(raw_pfx) or "norm" in k.lower()):
            pk = f"base_model.model.{k}" if k.startswith(raw_pfx) else k
            tan_sd[pk] = torch.zeros(tuple(v.shape), dtype=torch.float32)
    return tan_sd


@torch.no_grad()
def compute_whisper_canonical_projector(
    ft_sds: list[dict[str, torch.Tensor]],
    *,
    proj_dim: int = 256,
    enc_dim: int = 768,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute an exact shared semi-orthogonal 256x768 gauge `P_0` (`P_0 @ P_0.T = I`) across wild Whisper heads."""
    eff_rows: list[torch.Tensor] = []
    for sd in ft_sds:
        if "classifier.weight" in sd and "projector.weight" in sd:
            cw = sd["classifier.weight"].detach().float().cpu()
            pw = sd["projector.weight"].detach().float().cpu()
            if cw.ndim == 2 and pw.shape == (proj_dim, enc_dim) and cw.shape[1] == proj_dim:
                eff_rows.append(cw @ pw)
    if not eff_rows:
        g = torch.Generator(device="cpu").manual_seed(0)
        q, _ = torch.linalg.qr(torch.randn((enc_dim, proj_dim), generator=g))
        return q.T.contiguous(), torch.zeros(proj_dim, dtype=torch.float32)

    stacked = torch.cat(eff_rows, dim=0)  # [Sum_K, 768]
    _, _, vh = torch.linalg.svd(stacked, full_matrices=True)
    p0 = vh[:proj_dim].contiguous()  # [256, 768], exact orthonormal rows covering 100% of wild span when Sum_K <= 256
    return p0, torch.zeros(proj_dim, dtype=torch.float32)


@torch.no_grad()
def extract_raw_tangent_factors(
    trunk_sd: dict[str, torch.Tensor],
    ft_sd: dict[str, torch.Tensor],
    *,
    family: str,
    num_outputs: int = 2,
    rank: int | None = None,
    device: str | torch.device = "cpu",
    canonical_projector: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> dict[str, torch.Tensor]:
    """Extract unscaled balanced rank-`r` SVD tangent factors `[r, D]` + 1D norm deltas + native classifier head."""
    fam = normalize_hf_family_name(family)
    eff_rank = int(rank) if rank is not None else get_family_tangent_rank(fam)
    raw_pfx = HF_FAMILY_LAYER_PREFIX[fam]
    dev = torch.device(device)

    from .autoconfig_planner import build_anchor_hf_config

    skel = build_tangent_skeleton_state_dict(
        build_anchor_hf_config(fam, num_outputs=num_outputs), fam, rank=eff_rank
    )
    out: dict[str, torch.Tensor] = {}

    for k, w0 in trunk_sd.items():
        if not (torch.is_tensor(w0) and w0.is_floating_point()):
            continue
        if (k.startswith(raw_pfx) or k == "head.dense.weight") and w0.ndim == 2 and min(w0.shape) > eff_rank * 2:
            bk = k.removesuffix(".weight")
            kb = f"base_model.model.{bk}.lora_B.weight"
            ka = f"base_model.model.{bk}.lora_A.weight"
            if kb not in skel:
                continue
            if k not in ft_sd or ft_sd[k].shape != w0.shape:
                out[kb] = skel[kb].clone()
                out[ka] = skel[ka].clone()
                continue
            dw = ft_sd[k].detach().float().to(dev) - w0.detach().float().to(dev)
            if float(dw.abs().max().item()) < 1e-8:
                out[kb] = skel[kb].clone()
                out[ka] = skel[ka].clone()
                continue
            q_svd = min(eff_rank + 8, min(int(dw.shape[0]), int(dw.shape[1])))
            u, s, vh = torch.svd_lowrank(dw, q=q_svd, niter=3)
            u_r = u[:, :eff_rank]
            s_r = s[:eff_rank].clamp(min=0.0)
            vh_r = vh[:, :eff_rank].T
            max_idx = u_r.abs().argmax(dim=0)
            signs = torch.sign(u_r[max_idx, torch.arange(eff_rank, device=dev)])
            signs = torch.where(signs == 0, torch.ones_like(signs), signs)
            u_r = u_r * signs.unsqueeze(0)
            vh_r = vh_r * signs.unsqueeze(1)
            sqrt_s = s_r.sqrt()
            out[kb] = (u_r * sqrt_s.unsqueeze(0)).T.cpu().contiguous()
            out[ka] = (sqrt_s.unsqueeze(1) * vh_r).cpu().contiguous()
        elif w0.ndim == 1 and (k.startswith(raw_pfx) or "norm" in k.lower()):
            pk = f"base_model.model.{k}" if k.startswith(raw_pfx) else k
            if pk not in skel:
                continue
            if k in ft_sd and ft_sd[k].shape == w0.shape:
                out[pk] = (ft_sd[k].detach().float().cpu() - w0.detach().float().cpu()).contiguous()
            else:
                out[pk] = skel[pk].clone()

    if (
        fam == "whisper"
        and canonical_projector is not None
        and "projector.weight" in skel
        and "classifier.weight" in ft_sd
        and "projector.weight" in ft_sd
    ):
        p0, b0 = canonical_projector
        cw = ft_sd["classifier.weight"].detach().float().cpu()
        cb = (
            ft_sd["classifier.bias"].detach().float().cpu()
            if "classifier.bias" in ft_sd
            else torch.zeros(cw.shape[0], dtype=torch.float32)
        )
        pw = ft_sd["projector.weight"].detach().float().cpu()
        pb = (
            ft_sd["projector.bias"].detach().float().cpu()
            if "projector.bias" in ft_sd
            else torch.zeros(pw.shape[0], dtype=torch.float32)
        )
        w_eff = cw @ pw
        b_eff = cw @ pb + cb
        out["projector.weight"] = p0.float().cpu().contiguous()
        out["projector.bias"] = b0.float().cpu().contiguous()
        if tuple(skel["classifier.weight"].shape) == (cw.shape[0], p0.shape[0]):
            out["classifier.weight"] = (w_eff @ p0.T).contiguous()
            out["classifier.bias"] = b_eff.contiguous()
        else:
            out["classifier.weight"] = skel["classifier.weight"].clone()
            out["classifier.bias"] = skel["classifier.bias"].clone()
    else:
        for hk in ("projector.weight", "projector.bias", "classifier.weight", "classifier.bias"):
            if hk in skel:
                if hk in ft_sd and ft_sd[hk].shape == skel[hk].shape:
                    out[hk] = ft_sd[hk].detach().float().cpu().contiguous()
                else:
                    out[hk] = skel[hk].clone()

    # Emit in exact skeleton key insertion order
    return {k: out[k] for k in skel if k in out}


_NATIVE_HEAD_KEYS = frozenset(
    {"classifier.weight", "classifier.bias", "projector.weight", "projector.bias"}
)


def compute_family_tangent_scales(
    raw_tangent_sds: list[dict[str, torch.Tensor]],
    *,
    target_rms: float = THETA_TARGET_RMS,
) -> dict[str, float]:
    """Compute a single shared per-key linear scale `rms / target_rms` across a family's wild fine-tunes."""
    rms_lists: dict[str, list[float]] = {}
    for tsd in raw_tangent_sds:
        for k, v in tsd.items():
            if k in _NATIVE_HEAD_KEYS:
                continue
            r = float(v.float().pow(2).mean().sqrt().item())
            if r > 1e-7:
                rms_lists.setdefault(k, []).append(r)

    scales: dict[str, float] = {}
    for k in raw_tangent_sds[0]:
        if k in _NATIVE_HEAD_KEYS:
            scales[k] = 1.0
            continue
        vals = rms_lists.get(k, [])
        mean_rms = (sum(vals) / len(vals)) if vals else 1e-4
        scales[k] = max(mean_rms / target_rms, 1e-7)
    return scales


def scale_tangent_sd_for_theta(
    raw_tan_sd: dict[str, torch.Tensor],
    tangent_scales: dict[str, float],
) -> dict[str, torch.Tensor]:
    """Normalize tangent factors up to `Theta-3B`'s `~0.030` native weight amplitude (keeping classifier heads native)."""
    out: dict[str, torch.Tensor] = {}
    for k, v in raw_tan_sd.items():
        if k in _NATIVE_HEAD_KEYS:
            out[k] = v.float().contiguous()
        else:
            sc = float(tangent_scales.get(k, 1.0))
            out[k] = (v.float() / max(sc, 1e-8)).contiguous()
    return out


def unscale_tangent_sd_from_theta(
    decoded_tan_sd: dict[str, torch.Tensor],
    tangent_scales: dict[str, float],
    *,
    family: str,
) -> dict[str, torch.Tensor]:
    """Map `Theta-3B`-decoded tangent factors back to physical weight-delta units (interpolating scales across slid depth `L`)."""
    fam = normalize_hf_family_name(family)
    tan_pfx = get_tangent_layer_prefix(fam)

    # Index anchor block scales so slid depths L != L_anchor map cleanly to nearest anchor block scale!
    anchor_blk_scales: dict[tuple[int, str], float] = {}
    max_anchor_blk = -1
    for sk, sval in tangent_scales.items():
        if sk.startswith(tan_pfx):
            rest = sk[len(tan_pfx) :]
            b_seg, suffix = rest.split(".", 1)
            if b_seg.isdigit():
                bi = int(b_seg)
                anchor_blk_scales[(bi, suffix)] = float(sval)
                max_anchor_blk = max(max_anchor_blk, bi)

    # Count target blocks in decoded_tan_sd
    max_tgt_blk = -1
    for dk in decoded_tan_sd:
        if dk.startswith(tan_pfx):
            rest = dk[len(tan_pfx) :]
            b_seg = rest.split(".", 1)[0]
            if b_seg.isdigit():
                max_tgt_blk = max(max_tgt_blk, int(b_seg))

    out: dict[str, torch.Tensor] = {}
    for dk, dv in decoded_tan_sd.items():
        if dk in _NATIVE_HEAD_KEYS:
            out[dk] = dv.float().cpu().contiguous()
            continue
        if dk in tangent_scales and max_tgt_blk == max_anchor_blk:
            sc = float(tangent_scales[dk])
        elif dk.startswith(tan_pfx) and max_anchor_blk >= 0 and max_tgt_blk >= 0:
            rest = dk[len(tan_pfx) :]
            b_seg, suffix = rest.split(".", 1)
            if b_seg.isdigit():
                bi_t = int(b_seg)
                bi_a = min(
                    max_anchor_blk,
                    int(round(bi_t * max_anchor_blk / float(max(max_tgt_blk, 1)))),
                )
                sc = anchor_blk_scales.get((bi_a, suffix), float(tangent_scales.get(dk, 0.01)))
            else:
                sc = float(tangent_scales.get(dk, 0.01))
        else:
            sc = float(tangent_scales.get(dk, 0.01))
        out[dk] = (dv.float().cpu() * sc).contiguous()
    return out


@torch.no_grad()
def merge_tangent_into_standalone_sd(
    *,
    target_config: PretrainedConfig,
    family: str,
    unscaled_tangent_sd: dict[str, torch.Tensor],
    trunk_sd: dict[str, torch.Tensor] | None = None,
    device: str | torch.device = "cpu",
    out_dtype: torch.dtype | None = None,
) -> dict[str, torch.Tensor]:
    """Merge `Theta-3B`-decoded tangent specialization weights onto canonical trunk (supporting arbitrary slid `--layers L`)."""
    fam = normalize_hf_family_name(family)
    is_llm = fam in HF_CAUSAL_LM_FAMILIES
    eff_dtype = out_dtype if out_dtype is not None else (torch.bfloat16 if is_llm else torch.float32)
    dev = torch.device(device)

    if trunk_sd is None:
        trunk_sd = load_canonical_trunk_state_dict(fam)

    raw_pfx = HF_FAMILY_LAYER_PREFIX[fam]
    # Determine trunk layer count
    l_anchor = 0
    for k in trunk_sd:
        if k.startswith(raw_pfx):
            b_seg = k[len(raw_pfx) :].split(".", 1)[0]
            if b_seg.isdigit():
                l_anchor = max(l_anchor, int(b_seg) + 1)

    l_target = int(
        target_config.encoder_layers if fam == "whisper" else target_config.num_hidden_layers
    )

    def _map_target_to_anchor_layer(lt_idx: int) -> int:
        if l_anchor <= 0:
            return lt_idx
        if fam == "modernbert" and lt_idx == 0:
            return 0
        if fam == "modernbert" and l_anchor > 1:
            return max(
                1,
                min(
                    l_anchor - 1,
                    1 + int(round((lt_idx - 1) * (l_anchor - 2) / float(max(l_target - 2, 1)))),
                ),
            )
        return min(
            l_anchor - 1,
            int(round(lt_idx * (l_anchor - 1) / float(max(l_target - 1, 1)))),
        )

    # Exact Depth-ODE per-anchor multiplicity step-splitting: when l_target > l_anchor, unsplit blocks keep
    # step_scale = 1.0 while blocks split across m twin layers each step by 1/m (0.5 + 0.5 = 1.0)!
    anchor_mult: dict[int, int] = {}
    if l_anchor > 0 and l_target > 0:
        for lt_i in range(l_target):
            lg_i = _map_target_to_anchor_layer(lt_i)
            anchor_mult[lg_i] = anchor_mult.get(lg_i, 0) + 1

    compress_res_scale = (
        min(1.20, math.sqrt(l_anchor / float(max(l_target, 1))))
        if (0 < l_target < l_anchor)
        else 1.0
    )

    with torch.device("meta"):
        meta_sd = instantiate_hf_model(target_config).state_dict()

    # Post-sublayer RMSNorm architectures (OLMo-2, Gemma-2/3) normalize AFTER o_proj/down_proj (`h + RMSNorm(W x)`),
    # which cancels weight scaling on o_proj/down_proj; step_scale must instead scale the post-sublayer RMSNorm gain!
    has_post_sublayer_norm = f"{raw_pfx}0.post_feedforward_layernorm.weight" in meta_sd
    is_gemma_unit_offset_norm = fam == "gemma"

    tied = bool(getattr(target_config, "tie_word_embeddings", False))
    merged: dict[str, torch.Tensor] = {}

    for k, meta_v in meta_sd.items():
        if not meta_v.is_floating_point():
            continue
        if k in _NATIVE_HEAD_KEYS and k in unscaled_tangent_sd:
            merged[k] = unscaled_tangent_sd[k].to(eff_dtype).contiguous()
            continue

        # Map target key `k` to trunk source key `src_k` (supporting arbitrary slid layer counts L != L_anchor!)
        src_k = k
        layer_step_scale = 1.0
        if k.startswith(raw_pfx) and l_anchor > 0:
            rest = k[len(raw_pfx) :]
            b_seg, suffix = rest.split(".", 1)
            if b_seg.isdigit():
                lt = int(b_seg)
                lg = _map_target_to_anchor_layer(lt)
                src_k = f"{raw_pfx}{lg}.{suffix}"
                if l_target > l_anchor:
                    layer_step_scale = 1.0 / float(max(anchor_mult.get(lg, 1), 1))
                elif l_target < l_anchor:
                    layer_step_scale = compress_res_scale

        if src_k in trunk_sd and tuple(trunk_sd[src_k].shape) == tuple(meta_v.shape):
            w_base = trunk_sd[src_k].float()
        elif tied and k == "lm_head.weight" and "model.embed_tokens.weight" in trunk_sd:
            w_base = trunk_sd["model.embed_tokens.weight"].float()
        else:
            w_base = torch.zeros(tuple(meta_v.shape), dtype=torch.float32)

        bk = k.removesuffix(".weight")
        kb = f"base_model.model.{bk}.lora_B.weight"
        ka = f"base_model.model.{bk}.lora_A.weight"
        if kb in unscaled_tangent_sd and ka in unscaled_tangent_sd:
            b_w = unscaled_tangent_sd[kb].to(device=dev, dtype=torch.float32)
            a_w = unscaled_tangent_sd[ka].to(device=dev, dtype=torch.float32)
            dw = (b_w.T @ a_w).cpu()
            w_out = w_base + dw
        else:
            pk = f"base_model.model.{k}" if k.startswith(raw_pfx) else k
            if pk in unscaled_tangent_sd and w_base.ndim == 1:
                w_out = w_base + unscaled_tangent_sd[pk].float().cpu()
            else:
                w_out = w_base

        if layer_step_scale != 1.0:
            if has_post_sublayer_norm:
                if k.endswith(
                    (
                        "post_attention_layernorm.weight",
                        "post_feedforward_layernorm.weight",
                    )
                ):
                    if is_gemma_unit_offset_norm:
                        w_out = (1.0 + w_out) * layer_step_scale - 1.0
                    else:
                        w_out = w_out * layer_step_scale
            elif k.endswith(
                (
                    "self_attn.o_proj.weight",
                    "self_attn.out_proj.weight",
                    "self_attn.out_proj.bias",
                    "attention.o_proj.weight",
                    "attention.o_proj.bias",
                    "attn.Wo.weight",
                    "mlp.down_proj.weight",
                    "mlp.Wo.weight",
                    "mlp.fc2.weight",
                    "mlp.fc2.bias",
                    "fc2.weight",
                    "fc2.bias",
                )
            ):
                w_out = w_out * layer_step_scale

        merged[k] = w_out.to(eff_dtype).contiguous()

    return merged
