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


@torch.no_grad()
def pack_multi_draw_tangent_sds(
    draws: list[dict[str, torch.Tensor]],
    *,
    max_rank: int | None = None,
    energy_gain: float = 1.12,
) -> dict[str, torch.Tensor]:
    """Pack `M >= 1` unscaled low-rank tangent draws (`rank r` each) into an orthogonalized `rank <= M*r` tangent dict.

    Computes the exact reduced-QR SVD of `sum_m B_m^T A_m` in `O((M*r)^2 * (d_out + d_in))` without materializing
    dense `[d_out, d_in]` matrices, capping shared dominant singular modes so common directions do not double-inflate
    while retaining novel higher-rank orthogonal modes (`rank 24..36`).
    """
    if not draws:
        return {}
    if len(draws) == 1:
        return {k: v.detach().float().cpu().clone() for k, v in draws[0].items()}

    out: dict[str, torch.Tensor] = {}
    ref = draws[0]
    for k in ref:
        if k.endswith(".lora_A.weight"):
            continue
        if k.endswith(".lora_B.weight"):
            ka = k[: -len(".lora_B.weight")] + ".lora_A.weight"
            pairs = [
                (d[k].detach().float().cpu(), d[ka].detach().float().cpu())
                for d in draws
                if (k in d and ka in d)
            ]
            if not pairs:
                continue
            if len(pairs) == 1:
                out[k] = pairs[0][0].contiguous()
                out[ka] = pairs[0][1].contiguous()
                continue

            d_out = int(pairs[0][0].shape[1])
            d_in = int(pairs[0][1].shape[1])
            b_cat = torch.cat([bp for bp, _ in pairs], dim=0)  # [R_tot, d_out]
            a_cat = torch.cat([ap for _, ap in pairs], dim=0)  # [R_tot, d_in]
            r_tot = int(b_cat.shape[0])
            eff_r = min(
                r_tot,
                d_out,
                d_in,
                int(max_rank) if max_rank is not None else r_tot,
            )

            energies: list[float] = []
            top_svs: list[float] = []
            for bp, ap in pairs:
                e_val = float(((bp @ bp.T) * (ap @ ap.T)).sum().clamp(min=0.0).item())
                energies.append(e_val)
                if e_val > 1e-14:
                    _, rb_i = torch.linalg.qr(bp.T, mode="reduced")
                    _, ra_i = torch.linalg.qr(ap.T, mode="reduced")
                    sv_i = torch.linalg.svdvals(rb_i @ ra_i.T)
                    top_svs.append(float(sv_i[0].item()) if sv_i.numel() > 0 else 0.0)
            mean_e = sum(energies) / float(len(energies))
            if mean_e <= 1e-14 or eff_r <= 0:
                out[k] = torch.zeros((max(1, eff_r), d_out), dtype=torch.float32)
                out[ka] = torch.zeros((max(1, eff_r), d_in), dtype=torch.float32)
                continue

            qb, rb = torch.linalg.qr(b_cat.T, mode="reduced")  # qb: [d_out, r_qb], rb: [r_qb, R_tot]
            qa, ra = torch.linalg.qr(a_cat.T, mode="reduced")  # qa: [d_in, r_qa], ra: [r_qa, R_tot]
            u_s, s_s, vh_s = torch.linalg.svd(rb @ ra.T, full_matrices=False)
            eff_r = min(eff_r, int(s_s.shape[0]))
            u_r = u_s[:, :eff_r]
            s_r = s_s[:eff_r].clamp(min=0.0)
            vh_r = vh_s[:eff_r, :]

            max_single_sv = max(top_svs) if top_svs else float(s_r[0].item())
            sv_cap = max(max_single_sv * 1.18, 1e-8)
            s_tempered = s_r.clamp(max=sv_cap)
            cur_norm = float(s_tempered.pow(2).sum().sqrt().item())
            target_norm = math.sqrt(mean_e) * float(energy_gain)
            if cur_norm > 1e-8:
                s_tempered = (s_tempered * (target_norm / cur_norm)).clamp(max=max_single_sv * 1.35)

            u_full = qb @ u_r      # [d_out, eff_r]
            v_full = vh_r @ qa.T   # [eff_r, d_in]
            max_idx = u_full.abs().argmax(dim=0)
            signs = torch.sign(u_full[max_idx, torch.arange(eff_r)])
            signs = torch.where(signs == 0, torch.ones_like(signs), signs)
            u_full = u_full * signs.unsqueeze(0)
            v_full = v_full * signs.unsqueeze(1)

            sqrt_s = s_tempered.sqrt()
            out[k] = (u_full * sqrt_s.unsqueeze(0)).T.contiguous()
            out[ka] = (sqrt_s.unsqueeze(1) * v_full).contiguous()
        else:
            tensors = [d[k].detach().float().cpu() for d in draws if k in d]
            if tensors:
                out[k] = (sum(tensors) / float(len(tensors))).contiguous()

    return out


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

    l_anc_cnt = max_anchor_blk + 1
    l_tgt_cnt = max_tgt_blk + 1
    exp_anc_map: dict[int, int] | None = None
    if l_anc_cnt >= 2 and l_tgt_cnt > l_anc_cnt:
        exp_anc_map, _ = partition_expanded_depth_layers(l_anc_cnt, l_tgt_cnt, family=fam)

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
                alpha_a = interpolate_expanded_depth_coordinate(
                    bi_t,
                    l_anc_cnt,
                    l_tgt_cnt,
                    family=fam,
                    anchor_slot_to_src=exp_anc_map,
                )
                bi_a = min(max_anchor_blk, max(0, int(round(alpha_a))))
                sc = anchor_blk_scales.get((bi_a, suffix), float(tangent_scales.get(dk, 0.01)))
            else:
                sc = float(tangent_scales.get(dk, 0.01))
        else:
            sc = float(tangent_scales.get(dk, 0.01))
        out[dk] = (dv.float().cpu() * sc).contiguous()
    return out


def partition_expanded_depth_layers(
    l_anchor: int,
    l_target: int,
    *,
    family: str = "llama",
) -> tuple[dict[int, int], list[int]]:
    """Map `l_anchor` trunk layers 1-to-1 onto `l_target > l_anchor` slots and return `(anchor_slot_to_src, interstitial_slots)`."""
    fam = normalize_hf_family_name(family)
    if l_anchor <= 0 or l_target <= l_anchor:
        return {i: i for i in range(max(0, l_target))}, []
    anchor_slot_to_src: dict[int, int] = {}
    if l_anchor == 1:
        anchor_slot_to_src[0] = 0
    elif fam == "modernbert" and l_anchor >= 3:
        # Preserve ModernBERT's period-3 (`idx % 3 == 0` global, `idx % 3 in (1, 2)` local) attention schedule
        # while keeping layer 0 pinned at slot 0 (`anchor_slot_to_src[0] = 0`) and strict depth monotonicity!
        n_ep_a = l_anchor // 3
        rem_a = l_anchor % 3
        n_ep_t = l_target // 3

        def _tail_fits_rem(after_slot: int) -> bool:
            if rem_a == 0:
                return True
            glob_tail = [lt for lt in range(after_slot, l_target) if lt % 3 == 0]
            if not glob_tail:
                return False
            if rem_a == 1:
                return True
            return any(lt % 3 != 0 for lt in range(glob_tail[0] + 1, l_target))

        valid_ep_t = [et for et in range(n_ep_t) if _tail_fits_rem(3 * et + 3)]
        last_slot = -1
        if n_ep_a > 0 and len(valid_ep_t) >= n_ep_a and valid_ep_t[0] == 0:
            chosen_eps: list[int] = [0]
            for ea in range(1, n_ep_a):
                pick_pos = int(round(ea * (len(valid_ep_t) - 1) / float(max(n_ep_a - 1, 1))))
                et_cand = valid_ep_t[pick_pos]
                while et_cand in chosen_eps and pick_pos + 1 < len(valid_ep_t):
                    pick_pos += 1
                    et_cand = valid_ep_t[pick_pos]
                chosen_eps.append(et_cand)
            for ea, et in enumerate(sorted(chosen_eps)):
                for off in range(3):
                    anchor_slot_to_src[3 * et + off] = 3 * ea + off
                    last_slot = max(last_slot, 3 * et + off)
            if rem_a >= 1:
                g_slot = next((lt for lt in range(last_slot + 1, l_target) if lt % 3 == 0), None)
                if g_slot is not None:
                    anchor_slot_to_src[g_slot] = 3 * n_ep_a
                    last_slot = g_slot
                    if rem_a == 2:
                        l_slot = next((lt for lt in range(last_slot + 1, l_target) if lt % 3 != 0), None)
                        if l_slot is not None:
                            anchor_slot_to_src[l_slot] = 3 * n_ep_a + 1
        if len(anchor_slot_to_src) != l_anchor:
            anchor_slot_to_src = {0: 0}
            for g_idx in range(1, l_anchor):
                mapped = 1 + int(round((g_idx - 1) * (l_target - 2) / float(max(l_anchor - 2, 1))))
                while mapped in anchor_slot_to_src and mapped + 1 < l_target:
                    mapped += 1
                anchor_slot_to_src[mapped] = g_idx
    elif fam == "gemma":
        # Preserve Gemma-3's `(idx + 1) % 6 == 0` hybrid global (`theta=1e6`) vs local (`theta=1e4`) RoPE schedule!
        n_ep_a = l_anchor // 6
        rem_a = l_anchor % 6
        n_ep_t = l_target // 6
        valid_ep_t = [
            et
            for et in range(n_ep_t)
            if sum(1 for lt in range(6 * et + 6, l_target) if (lt + 1) % 6 != 0) >= rem_a
        ]
        last_slot = -1
        if n_ep_a > 0 and len(valid_ep_t) >= n_ep_a:
            chosen_eps: list[int] = []
            for ea in range(n_ep_a):
                pick_pos = int(round(ea * (len(valid_ep_t) - 1) / float(max(n_ep_a - 1, 1))))
                et_cand = valid_ep_t[pick_pos]
                while et_cand in chosen_eps and pick_pos + 1 < len(valid_ep_t):
                    pick_pos += 1
                    et_cand = valid_ep_t[pick_pos]
                chosen_eps.append(et_cand)
            for ea, et in enumerate(sorted(chosen_eps)):
                for off in range(6):
                    anchor_slot_to_src[6 * et + off] = 6 * ea + off
                    last_slot = max(last_slot, 6 * et + off)
        if rem_a > 0:
            rem_local_slots = [
                lt for lt in range(last_slot + 1, l_target) if (lt + 1) % 6 != 0
            ]
            if len(rem_local_slots) >= rem_a:
                used_pos: set[int] = set()
                for r_i in(range(rem_a)):
                    p_i = int(round(r_i * (len(rem_local_slots) - 1) / float(max(rem_a - 1, 1))))
                    while p_i in used_pos and p_i + 1 < len(rem_local_slots):
                        p_i += 1
                    used_pos.add(p_i)
                    anchor_slot_to_src[rem_local_slots[p_i]] = 6 * n_ep_a + r_i
        if len(anchor_slot_to_src) != l_anchor:
            anchor_slot_to_src.clear()
            for g_idx in range(l_anchor):
                mapped = int(round(g_idx * (l_target - 1) / float(max(l_anchor - 1, 1))))
                while mapped in anchor_slot_to_src and mapped + 1 < l_target:
                    mapped += 1
                anchor_slot_to_src[mapped] = g_idx
    elif l_anchor >= 8:
        # Middle-circuit depth unrolling: preserve early lexical/induction stem (`0 .. k_early-1`)
        # and late unembedding-alignment layers (`l_anchor - k_late .. l_anchor - 1`) contiguously,
        # placing all new interstitial blocks evenly inside the middle reasoning band!
        k_early = max(2, l_anchor // 4)
        k_late = max(2, l_anchor // 4)
        n_mid_a = l_anchor - k_early - k_late
        n_mid_t = l_target - k_early - k_late
        for g_idx in range(k_early):
            anchor_slot_to_src[g_idx] = g_idx
        for off in range(k_late):
            anchor_slot_to_src[l_target - k_late + off] = l_anchor - k_late + off
        for m_i in range(n_mid_a):
            rel = int(round(m_i * (n_mid_t - 1) / float(max(n_mid_a - 1, 1))))
            slot = k_early + rel
            while slot in anchor_slot_to_src and slot + 1 < l_target - k_late:
                slot += 1
            anchor_slot_to_src[slot] = k_early + m_i
    else:
        for g_idx in range(l_anchor):
            mapped = int(round(g_idx * (l_target - 1) / float(max(l_anchor - 1, 1))))
            while mapped in anchor_slot_to_src and mapped + 1 < l_target:
                mapped += 1
            anchor_slot_to_src[mapped] = g_idx
    interstitial = sorted(lt for lt in range(l_target) if lt not in anchor_slot_to_src)
    return anchor_slot_to_src, interstitial


def interpolate_expanded_depth_coordinate(
    lt_idx: int,
    l_anchor: int,
    l_target: int,
    *,
    family: str = "llama",
    anchor_slot_to_src: dict[int, int] | None = None,
) -> float:
    """Return continuous source depth coordinate `alpha in [0, l_anchor - 1]` aligned 1-to-1 with `anchor_slot_to_src`."""
    if l_anchor <= 1 or l_target <= 1:
        return 0.0
    if l_target <= l_anchor:
        return float(lt_idx) * float(l_anchor - 1) / float(max(l_target - 1, 1))
    fam = normalize_hf_family_name(family)
    anc_map = (
        anchor_slot_to_src
        if anchor_slot_to_src is not None
        else partition_expanded_depth_layers(l_anchor, l_target, family=fam)[0]
    )
    if lt_idx in anc_map:
        return float(anc_map[lt_idx])
    if fam == "gemma" and l_anchor >= 6:
        # Phase-match Gemma-3's 6-layer `[5 local (theta=1e4) + 1 global (theta=1e6)]` hybrid RoPE epoch
        # so inserted local slots (`(lt + 1) % 6 != 0`) initialize from local Q/K weights and global slots
        # (`(lt + 1) % 6 == 0`) initialize from global Q/K weights trained at the incoming residual-stream depth!
        off = lt_idx % 6
        is_full_t = ((lt_idx + 1) % 6) == 0
        same_phase_after = [
            s
            for s in anc_map
            if s > lt_idx and (s % 6) == off and (((anc_map[s] + 1) % 6 == 0) == is_full_t)
        ]
        if same_phase_after:
            return float(anc_map[min(same_phase_after)])
        same_phase_before = [
            s
            for s in anc_map
            if s < lt_idx and (s % 6) == off and (((anc_map[s] + 1) % 6 == 0) == is_full_t)
        ]
        if same_phase_before:
            return float(anc_map[max(same_phase_before)])
        same_type_slots = [s for s in anc_map if (((anc_map[s] + 1) % 6 == 0) == is_full_t)]
        if same_type_slots:
            return float(anc_map[min(same_type_slots, key=lambda s: abs(s - lt_idx))])
    elif fam == "modernbert" and l_anchor >= 3:
        is_glob_t = (lt_idx % 3) == 0
        off3 = lt_idx % 3
        same_phase3_after = [
            s
            for s in anc_map
            if s > lt_idx and s > 0 and (s % 3) == off3 and ((anc_map[s] % 3 == 0) == is_glob_t)
        ]
        if same_phase3_after:
            return float(anc_map[min(same_phase3_after)])
        same_type3 = [
            s
            for s in anc_map
            if (anc_map[s] > 0 or is_glob_t) and ((anc_map[s] % 3 == 0) == is_glob_t)
        ]
        if same_type3:
            return float(anc_map[min(same_type3, key=lambda s: abs(s - lt_idx))])
    s_lo = max((s for s in anc_map if s < lt_idx), default=None)
    s_hi = min((s for s in anc_map if s > lt_idx), default=None)
    if s_lo is not None and s_hi is not None and s_hi > s_lo:
        w = float(lt_idx - s_lo) / float(s_hi - s_lo)
        return float(anc_map[s_lo]) * (1.0 - w) + float(anc_map[s_hi]) * w
    if s_lo is not None:
        return float(anc_map[s_lo])
    if s_hi is not None:
        return float(anc_map[s_hi])
    return float(lt_idx) * float(l_anchor - 1) / float(max(l_target - 1, 1))


@torch.no_grad()
def merge_tangent_into_standalone_sd(
    *,
    target_config: PretrainedConfig,
    family: str,
    unscaled_tangent_sd: dict[str, torch.Tensor],
    trunk_sd: dict[str, torch.Tensor] | None = None,
    device: str | torch.device = "cpu",
    out_dtype: torch.dtype | None = None,
    core_delta_scale: float = 1.0,
    zero_drift_interstitial: bool = False,
    specialist_unscaled_tangent_sds: list[dict[str, torch.Tensor]] | None = None,
    specialist_delta_scale: float = 1.15,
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

    # Exact Depth-ODE per-anchor multiplicity step-splitting (or zero-drift identity interstitial insertion in v0.8!):
    use_zero_drift_depth = bool(zero_drift_interstitial and l_anchor > 0 and l_target > l_anchor)
    anchor_slot_to_src: dict[int, int] = {}
    interstitial_rank_map: dict[int, int] = {}
    anchor_mult: dict[int, int] = {}
    if use_zero_drift_depth:
        anchor_slot_to_src, inter_list = partition_expanded_depth_layers(
            l_anchor, l_target, family=fam
        )
        interstitial_rank_map = {lt_i: idx for idx, lt_i in enumerate(inter_list)}
    elif l_anchor > 0 and l_target > 0:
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
        is_interstitial_layer = False
        active_tan_sd = unscaled_tangent_sd
        eff_delta_scale = float(core_delta_scale)
        tan_lookup_layer: int | None = None
        tan_anchor_fallback: int | None = None
        if k.startswith(raw_pfx) and l_anchor > 0:
            rest = k[len(raw_pfx) :]
            b_seg, suffix = rest.split(".", 1)
            if b_seg.isdigit():
                lt = int(b_seg)
                if use_zero_drift_depth:
                    if lt in anchor_slot_to_src:
                        lg = anchor_slot_to_src[lt]
                        src_k = f"{raw_pfx}{lg}.{suffix}"
                        layer_step_scale = 1.0
                        tan_lookup_layer = lt
                        tan_anchor_fallback = lg
                    else:
                        is_interstitial_layer = True
                        alpha_lt = interpolate_expanded_depth_coordinate(
                            lt,
                            l_anchor,
                            l_target,
                            family=fam,
                            anchor_slot_to_src=anchor_slot_to_src,
                        )
                        lg = min(l_anchor - 1, max(0, int(round(alpha_lt))))
                        src_k = f"{raw_pfx}{lg}.{suffix}"
                        layer_step_scale = 1.0
                        tan_lookup_layer = lt
                        tan_anchor_fallback = lg
                        eff_delta_scale = float(specialist_delta_scale)
                        if specialist_unscaled_tangent_sds:
                            sp_idx = interstitial_rank_map[lt] % len(specialist_unscaled_tangent_sds)
                            active_tan_sd = specialist_unscaled_tangent_sds[sp_idx]
                else:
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
        if kb not in active_tan_sd and tan_lookup_layer is not None and k.startswith(raw_pfx):
            # Allow anchor-depth specialist dicts (`L_anchor` blocks) to index cleanly via `lg` as well as `lt`
            lg_fb = (
                tan_anchor_fallback
                if tan_anchor_fallback is not None
                else anchor_slot_to_src.get(tan_lookup_layer, _map_target_to_anchor_layer(tan_lookup_layer))
            )
            suffix_fb = k[len(raw_pfx) :].split(".", 1)[1].removesuffix(".weight")
            bk_fb = f"{raw_pfx}{lg_fb}.{suffix_fb}"
            kb = f"base_model.model.{bk_fb}.lora_B.weight"
            ka = f"base_model.model.{bk_fb}.lora_A.weight"

        if kb in active_tan_sd and ka in active_tan_sd:
            b_w = active_tan_sd[kb].to(device=dev, dtype=torch.float32)
            a_w = active_tan_sd[ka].to(device=dev, dtype=torch.float32)
            dw = (b_w.T @ a_w).cpu() * eff_delta_scale
            w_out = w_base + dw
        else:
            pk = f"base_model.model.{k}" if k.startswith(raw_pfx) else k
            if pk not in active_tan_sd and tan_lookup_layer is not None and k.startswith(raw_pfx):
                lg_fb = (
                    tan_anchor_fallback
                    if tan_anchor_fallback is not None
                    else anchor_slot_to_src.get(tan_lookup_layer, _map_target_to_anchor_layer(tan_lookup_layer))
                )
                suffix_fb = k[len(raw_pfx) :].split(".", 1)[1]
                pk = f"base_model.model.{raw_pfx}{lg_fb}.{suffix_fb}"
            if pk in active_tan_sd and w_base.ndim == 1:
                w_out = w_base + active_tan_sd[pk].float().cpu() * eff_delta_scale
            else:
                w_out = w_base

        if is_interstitial_layer:
            # Zero-drift identity residual write at step 0:
            # - Post-sublayer-norm architectures (OLMo-2, Gemma-3): keep `o_proj`/`down_proj` full-rank so RMS(y) is
            #   well-conditioned, and zero the effective post-norm gain (`0.0` on OLMo-2, `-1.0` on unit-offset Gemma-3).
            # - Pre-norm architectures (Llama, Qwen): zero `o_proj` and `down_proj` directly.
            if has_post_sublayer_norm:
                if k.endswith(("post_attention_layernorm.weight", "post_feedforward_layernorm.weight")):
                    w_out = (
                        torch.full_like(w_out, -1.0)
                        if is_gemma_unit_offset_norm
                        else torch.zeros_like(w_out)
                    )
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
                w_out = torch.zeros_like(w_out)
        elif layer_step_scale != 1.0:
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
