from __future__ import annotations

import torch


@torch.no_grad()
def canonicalize_lora_svd(
    state_dict: dict[str, torch.Tensor],
    ref_state_dict: dict[str, torch.Tensor] | None = None,
) -> dict[str, torch.Tensor]:
    """Canonicalize rank-r LoRA (B, A) pairs via exact thin QR+SVD so:
      1) B_c @ A_c == B @ A identically (zero functional change),
      2) ||B_c|| == ||A_c|| (balanced scales for Theta-3B weight-space tokenization),
      3) Singular directions are ordered sigma_1 >= ... >= sigma_r with deterministic sign.
    """
    out = {k: v.detach().clone() for k, v in state_dict.items()}
    a_keys = [k for k in out if k.endswith(".lora_A.weight")]
    for ka in a_keys:
        kb = ka.replace(".lora_A.weight", ".lora_B.weight")
        if kb not in out:
            continue
        a = out[ka].float()  # [r, d_in]
        b = out[kb].float()  # [d_out, r]
        r = a.shape[0]

        # Fast exact rank-r SVD via QR without forming [d_out, d_in] dense matrix
        qb, rb = torch.linalg.qr(b, mode="reduced")        # qb: [d_out, r], rb: [r, r]
        qa, ra = torch.linalg.qr(a.T, mode="reduced")      # qa: [d_in, r],  ra: [r, r]
        core = rb @ ra.T                                    # [r, r]
        u_c, s_vals, vh_c = torch.linalg.svd(core)
        u = qb @ u_c[:, :r]                                 # [d_out, r]
        vh = vh_c[:r, :] @ qa.T                             # [r, d_in]

        max_idx = u.abs().argmax(dim=0)
        fallback_signs = torch.sign(u[max_idx, torch.arange(r, device=u.device)])
        fallback_signs = torch.where(
            fallback_signs == 0, torch.ones_like(fallback_signs), fallback_signs
        )
        if ref_state_dict is not None and kb in ref_state_dict:
            ref_b = ref_state_dict[kb].float().to(u.device)
            dots = (u * ref_b).sum(dim=0)
            signs = torch.where(dots.abs() > 1e-6, torch.sign(dots), fallback_signs)
        else:
            signs = fallback_signs
        u = u * signs.unsqueeze(0)
        vh = vh * signs.unsqueeze(1)

        sqrt_s = s_vals[:r].clamp(min=0.0).sqrt()
        b_canon = u * sqrt_s.unsqueeze(0)
        a_canon = sqrt_s.unsqueeze(1) * vh
        out[kb] = b_canon.to(out[kb].dtype)
        out[ka] = a_canon.to(out[ka].dtype)
    return out
