from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class FlowGeneratorConfig:
    latent_dim: int = 128
    lape_dim: int = 512
    prompt_dim: int = 384
    max_prompt_tokens: int = 48
    d_model: int = 384
    num_layers: int = 6
    num_heads: int = 6
    mlp_ratio: int = 4
    prompt_dropout: float = 0.12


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
        # Extra 2x focus on the final two tensor layers (classifier.weight and classifier.bias)
        max_lid = int(layers_i.max().item())
        is_head = (layers_i >= max(max_lid - 1, 0)).float()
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
    """Assign dedicated per-row label conditioning [L, prompt_dim] exclusively on output head rows.

    Backbone tokens receive zeros (so 100% of `token_sem_in` capacity maps `label_vecs[r]` -> output row r,
    while backbone tokens receive task context via AdaLN + prompt-token cross-attention).
    """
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
        if key_name.endswith("classifier.weight"):
            mask = layer_col == layer_idx
            if bool(mask.any()):
                rows = row_col[mask].clamp(0, k_labels - 1)
                tok_sem[mask] = label_vecs[rows].float()
        elif key_name.endswith("classifier.bias"):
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
    """Build isometric per-blueprint [L, 128] normalization stats preserving true cross-layer variance.

    Centers each layer around its blueprint mean while using a single shared 128-d blueprint std scale
    so frozen low-variance layers are NOT artificially noise-amplified relative to high-variance heads.
    """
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
    """Architecture- and modality-agnostic Conditional Flow Matching model over Theta latents."""

    def __init__(self, config: FlowGeneratorConfig) -> None:
        super().__init__()
        self.config = config
        self.prior_bank: dict[str, Any] = {}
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
    ) -> torch.Tensor:
        """Integrate rectified flow ODE from t=0 -> t=1 using 2nd-order midpoint method."""
        device = next(self.parameters()).device
        dtype = next(self.parameters()).dtype
        if pos.ndim == 2:
            pos = pos.unsqueeze(0)
        if lape.ndim == 2:
            lape = lape.unsqueeze(0)
        if prompt_emb.ndim == 1:
            prompt_emb = prompt_emb.unsqueeze(0)
        if prompt_tokens is not None and prompt_tokens.ndim == 2:
            prompt_tokens = prompt_tokens.unsqueeze(0)
        if prompt_mask is not None and prompt_mask.ndim == 1:
            prompt_mask = prompt_mask.unsqueeze(0)
        if token_sem is not None and token_sem.ndim == 2:
            token_sem = token_sem.unsqueeze(0)
        if tok_mean is not None and tok_mean.ndim == 2:
            tok_mean = tok_mean.unsqueeze(0)
        if tok_std is not None and tok_std.ndim == 2:
            tok_std = tok_std.unsqueeze(0)

        b, l, _ = pos.shape
        gen = torch.Generator(device="cpu").manual_seed(seed)
        z = torch.randn(
            (b, l, self.config.latent_dim), generator=gen, dtype=torch.float32
        ).to(device=device, dtype=dtype)
        pos_d = pos.to(device=device)
        lape_d = lape.to(device=device, dtype=dtype)
        prompt_d = prompt_emb.to(device=device, dtype=dtype)
        ptok_d = (
            prompt_tokens.to(device=device, dtype=dtype)
            if prompt_tokens is not None
            else None
        )
        pmask_d = prompt_mask.to(device=device) if prompt_mask is not None else None
        tsem_d = (
            token_sem.to(device=device, dtype=dtype) if token_sem is not None else None
        )

        dt = 1.0 / max(steps, 1)

        def guided_velocity(z_cur: torch.Tensor, t_scalar: float) -> torch.Tensor:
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
            v0 = guided_velocity(z, t0)
            z_mid = z + 0.5 * dt * v0
            v_mid = guided_velocity(z_mid, min(t0 + 0.5 * dt, 1.0))
            z = z + dt * v_mid

        z_raw = self.denormalize_latents(z.float(), tok_mean=tok_mean, tok_std=tok_std)
        return z_raw.squeeze(0).cpu()

    def save_checkpoint(
        self,
        path: str | Path,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "format": "mvm-lape-flow-v2",
            "config": asdict(self.config),
            "state_dict": {k: v.detach().cpu() for k, v in self.state_dict().items()},
            "prior_bank": self.prior_bank,
            "metadata": metadata or {},
        }
        torch.save(payload, out_path)

    @classmethod
    def load_checkpoint(
        cls,
        path: str | Path,
        device: str | torch.device = "cpu",
    ) -> tuple["LapeFlowTransformer", dict[str, Any]]:
        payload = torch.load(Path(path), map_location="cpu", weights_only=False)
        cfg = FlowGeneratorConfig(**payload["config"])
        model = cls(cfg)
        model.load_state_dict(payload["state_dict"], strict=False)
        model.prior_bank = payload.get("prior_bank", {})
        model.to(device).eval()
        model.requires_grad_(False)
        return model, payload.get("metadata", {})
