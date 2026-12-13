from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass, field
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .lora_utils import (
    ATTN_ALL_LORA_MODULES,
    COMPACT_LORA_MODULES,
    FULL_LORA_MODULES,
    INKLING2_ATTN_LORA_MODULES,
    INKLING2_QV_LORA_MODULES,
    QWEN4_ATTN_LORA_MODULES,
    QWEN4_HYBRID_LORA_MODULES,
    QwenLoRACartridge,
)


class ChannelLayerNorm2d(nn.Module):
    """Stateless per-pixel channel LayerNorm for [B, C, H, W] feature maps (no BatchNorm buffers)."""

    def __init__(self, channels: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=1, keepdim=True)
        var = (x - mean).pow(2).mean(dim=1, keepdim=True)
        x = (x - mean) / torch.sqrt(var + self.eps)
        return x * self.weight.view(1, -1, 1, 1) + self.bias.view(1, -1, 1, 1)


class ChannelLayerNorm1d(nn.Module):
    """Stateless per-timestep channel LayerNorm for [B, C, T] feature maps."""

    def __init__(self, channels: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=1, keepdim=True)
        var = (x - mean).pow(2).mean(dim=1, keepdim=True)
        x = (x - mean) / torch.sqrt(var + self.eps)
        return x * self.weight.view(1, -1, 1) + self.bias.view(1, -1, 1)


class VisionConvNetLN(nn.Module):
    """Single-window stateless LayerNorm ConvNet for RGB image classification."""

    def __init__(
        self,
        num_outputs: int = 10,
        in_channels: int = 3,
        widths: tuple[int, int, int] = (32, 64, 128),
    ) -> None:
        super().__init__()
        c1, c2, c3 = widths
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, c1, kernel_size=3, stride=1, padding=1),
            ChannelLayerNorm2d(c1),
            nn.GELU(),
        )
        self.stage1 = nn.Sequential(
            nn.Conv2d(c1, c2, kernel_size=3, stride=2, padding=1),
            ChannelLayerNorm2d(c2),
            nn.GELU(),
            nn.Conv2d(c2, c2, kernel_size=3, stride=1, padding=1),
            ChannelLayerNorm2d(c2),
            nn.GELU(),
        )
        self.stage2 = nn.Sequential(
            nn.Conv2d(c2, c3, kernel_size=3, stride=2, padding=1),
            ChannelLayerNorm2d(c3),
            nn.GELU(),
            nn.Conv2d(c3, c3, kernel_size=3, stride=1, padding=1),
            ChannelLayerNorm2d(c3),
            nn.GELU(),
        )
        self.norm = nn.LayerNorm(c3)
        self.classifier = nn.Linear(c3, num_outputs)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = x.mean(dim=(-2, -1))
        return self.norm(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.forward_features(x))


class ConvNeXtPicoBlock(nn.Module):
    def __init__(self, dim: int, mlp_ratio: int = 2, kernel_size: int = 5) -> None:
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=kernel_size, padding=kernel_size // 2, groups=dim)
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, dim * mlp_ratio)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(dim * mlp_ratio, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.dwconv(x)
        x = x.permute(0, 2, 3, 1)
        x = self.norm(x)
        x = self.fc2(self.act(self.fc1(x)))
        x = x.permute(0, 3, 1, 2)
        return residual + x


class ConvNeXtPico(nn.Module):
    """Single-window pure-LayerNorm ConvNeXt miniature (~117K params, ~1,390 Theta tokens)."""

    def __init__(
        self,
        num_outputs: int = 10,
        in_channels: int = 3,
        dim: int = 80,
        depth: int = 4,
        mlp_ratio: int = 2,
    ) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, dim, kernel_size=4, stride=2, padding=1),
            ChannelLayerNorm2d(dim),
        )
        self.blocks = nn.ModuleList(
            [ConvNeXtPicoBlock(dim=dim, mlp_ratio=mlp_ratio) for _ in range(depth)]
        )
        self.norm = nn.LayerNorm(dim)
        self.classifier = nn.Linear(dim, num_outputs)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        for blk in self.blocks:
            x = blk(x)
        x = x.mean(dim=(-2, -1))
        return self.norm(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.forward_features(x))


class MiniViTBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int = 4, mlp_ratio: int = 2) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, dim * mlp_ratio)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(dim * mlp_ratio, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, c = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).reshape(b, n, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        attn = torch.nn.functional.scaled_dot_product_attention(q, k, v)
        x = x + self.proj(attn.transpose(1, 2).reshape(b, n, c))
        x = x + self.fc2(self.act(self.fc1(self.norm2(x))))
        return x


class MiniViT(nn.Module):
    """Single-window miniature Vision Transformer (~108K params, ~1,456 Theta tokens)."""

    def __init__(
        self,
        num_outputs: int = 10,
        image_size: int = 32,
        patch_size: int = 4,
        in_channels: int = 3,
        dim: int = 64,
        depth: int = 3,
        num_heads: int = 4,
        mlp_ratio: int = 2,
    ) -> None:
        super().__init__()
        num_patches = (image_size // patch_size) ** 2
        self.conv_proj = nn.Conv2d(in_channels, dim, kernel_size=patch_size, stride=patch_size)
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches, dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        self.blocks = nn.ModuleList(
            [MiniViTBlock(dim=dim, num_heads=num_heads, mlp_ratio=mlp_ratio) for _ in range(depth)]
        )
        self.norm = nn.LayerNorm(dim)
        self.classifier = nn.Linear(dim, num_outputs)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv_proj(x).flatten(2).transpose(1, 2)
        x = x + self.pos_embed
        for blk in self.blocks:
            x = blk(x)
        return self.norm(x.mean(dim=1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.forward_features(x))


class ViT6L(nn.Module):
    """Mini-tier 6-layer d=256 Vision Transformer (~3.17M params, ~12,500 Theta tokens, multi-res RGB).

    Uses pure dense GEMMs + FlashAttention and dynamic 2D positional embedding interpolation
    so a single model accepts 32x32, 64x64, or 128x128+ RGB images with zero stateful buffers.
    """

    def __init__(
        self,
        num_outputs: int = 10,
        image_size: int = 32,
        patch_size: int = 4,
        in_channels: int = 3,
        dim: int = 256,
        depth: int = 6,
        num_heads: int = 8,
        mlp_ratio: int = 3,
    ) -> None:
        super().__init__()
        self.base_grid = image_size // patch_size
        num_patches = self.base_grid * self.base_grid
        self.conv_proj = nn.Conv2d(in_channels, dim, kernel_size=patch_size, stride=patch_size)
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches, dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        self.blocks = nn.ModuleList(
            [MiniViTBlock(dim=dim, num_heads=num_heads, mlp_ratio=mlp_ratio) for _ in range(depth)]
        )
        self.norm = nn.LayerNorm(dim)
        self.classifier = nn.Linear(dim, num_outputs)

    def _interp_pos_embed(self, h_grid: int, w_grid: int) -> torch.Tensor:
        if h_grid == self.base_grid and w_grid == self.base_grid:
            return self.pos_embed
        pe = self.pos_embed.reshape(1, self.base_grid, self.base_grid, -1).permute(0, 3, 1, 2)
        pe = F.interpolate(pe, size=(h_grid, w_grid), mode="bicubic", align_corners=False)
        return pe.permute(0, 2, 3, 1).reshape(1, h_grid * w_grid, -1)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.conv_proj(x)
        hp, wp = int(feat.shape[-2]), int(feat.shape[-1])
        tokens = feat.flatten(2).transpose(1, 2)
        tokens = tokens + self._interp_pos_embed(hp, wp).to(tokens.dtype)
        for blk in self.blocks:
            tokens = blk(tokens)
        return self.norm(tokens.mean(dim=1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.forward_features(x))


class AudioSpectrogramNet(nn.Module):
    """Single-window 1D ConvNet over log-mel spectrograms [B, n_mels=32, T=64] with LayerNorm."""

    def __init__(
        self,
        num_outputs: int = 6,
        n_mels: int = 32,
        widths: tuple[int, int, int] = (48, 64, 96),
    ) -> None:
        super().__init__()
        c1, c2, c3 = widths
        self.encoder = nn.Sequential(
            nn.Conv1d(n_mels, c1, kernel_size=5, stride=1, padding=2),
            ChannelLayerNorm1d(c1),
            nn.GELU(),
            nn.Conv1d(c1, c2, kernel_size=5, stride=2, padding=2),
            ChannelLayerNorm1d(c2),
            nn.GELU(),
            nn.Conv1d(c2, c3, kernel_size=3, stride=2, padding=1),
            ChannelLayerNorm1d(c3),
            nn.GELU(),
        )
        self.norm = nn.LayerNorm(c3)
        self.classifier = nn.Linear(c3, num_outputs)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        h = self.encoder(x).mean(dim=-1)
        return self.norm(h)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.forward_features(x))


_WORD_RE = re.compile(r"[a-z0-9']+")


def featurize_texts_hashed256(
    texts: Sequence[str], seq_len: int = 48, channels: int = 256
) -> torch.Tensor:
    """Tokenizer-free deterministic 256-channel word + char-3gram sequence featurizer [B, 256, seq_len].

    Allows vended TextConvNetLN models to run directly on raw strings with zero external vocab files
    and zero large embedding matrices (~260 Theta tokens total).
    """
    out = torch.zeros((len(texts), channels, seq_len), dtype=torch.float32)
    for b_idx, text in enumerate(texts):
        tokens = _WORD_RE.findall(text.lower())[:seq_len]
        for t_idx, word in enumerate(tokens):
            # Hash full word + character trigrams with signed projections
            grams = [f"w:{word}"]
            padded = f"<{word}>"
            if len(padded) >= 3:
                grams.extend(padded[k : k + 3] for k in range(len(padded) - 2))
            scale = 1.0 / (len(grams) ** 0.5)
            for g in grams:
                h = int.from_bytes(hashlib.md5(g.encode("utf-8")).digest()[:8], "little")
                c1 = h % channels
                s1 = 1.0 if ((h >> 16) & 1) == 0 else -1.0
                c2 = (h >> 20) % channels
                s2 = 1.0 if ((h >> 36) & 1) == 0 else -1.0
                out[b_idx, c1, t_idx] += s1 * scale
                out[b_idx, c2, t_idx] += s2 * 0.5 * scale
    return out


class TextConvNetLN(nn.Module):
    """Tokenizer-free single-window 1D Text ConvNet (~62K params, ~275 Theta tokens).

    Accepts either pre-featurized [B, 256, T] tensors or a list of raw Python strings via forward_texts().
    """

    def __init__(
        self,
        num_outputs: int = 4,
        in_channels: int = 256,
        hidden_dim: int = 64,
        out_dim: int = 96,
    ) -> None:
        super().__init__()
        self.proj = nn.Sequential(
            nn.Conv1d(in_channels, hidden_dim, kernel_size=1),
            ChannelLayerNorm1d(hidden_dim),
            nn.GELU(),
        )
        self.conv_blocks = nn.Sequential(
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
            ChannelLayerNorm1d(hidden_dim),
            nn.GELU(),
            nn.Conv1d(hidden_dim, out_dim, kernel_size=5, padding=2),
            ChannelLayerNorm1d(out_dim),
            nn.GELU(),
        )
        self.norm = nn.LayerNorm(out_dim * 2)
        self.classifier = nn.Linear(out_dim * 2, num_outputs)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv_blocks(self.proj(x))
        h_mean = h.mean(dim=-1)
        h_max = h.amax(dim=-1)
        return self.norm(torch.cat([h_mean, h_max], dim=-1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.forward_features(x))

    def forward_texts(self, texts: Sequence[str], seq_len: int = 48) -> torch.Tensor:
        device = next(self.parameters()).device
        feats = featurize_texts_hashed256(texts, seq_len=seq_len).to(device)
        return self.forward(feats)


class TimeSeriesConvNetLN(nn.Module):
    """Single-window multichannel time-series sensor classifier/forecaster [B, C=4, T=64]."""

    def __init__(
        self,
        num_outputs: int = 4,
        in_channels: int = 4,
        widths: tuple[int, int, int] = (32, 64, 96),
    ) -> None:
        super().__init__()
        c1, c2, c3 = widths
        self.encoder = nn.Sequential(
            nn.Conv1d(in_channels, c1, kernel_size=5, padding=2),
            ChannelLayerNorm1d(c1),
            nn.GELU(),
            nn.Conv1d(c1, c2, kernel_size=5, stride=2, padding=2),
            ChannelLayerNorm1d(c2),
            nn.GELU(),
            nn.Conv1d(c2, c3, kernel_size=3, stride=2, padding=1),
            ChannelLayerNorm1d(c3),
            nn.GELU(),
        )
        self.norm = nn.LayerNorm(c3 * 2)
        self.classifier = nn.Linear(c3 * 2, num_outputs)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        h = self.encoder(x)
        # Concatenate global mean and final-window state so both regime classification and forecasting work
        h_mean = h.mean(dim=-1)
        h_last = h[:, :, -4:].mean(dim=-1)
        return self.norm(torch.cat([h_mean, h_last], dim=-1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.forward_features(x))


class TabularMLP(nn.Module):
    """Single-window residual LayerNorm MLP for structured tabular / sensor classification."""

    def __init__(
        self,
        num_outputs: int = 2,
        in_features: int = 24,
        hidden_dim: int = 128,
        depth: int = 2,
    ) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.blocks = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(hidden_dim, hidden_dim),
                    nn.LayerNorm(hidden_dim),
                    nn.SiLU(),
                )
                for _ in range(depth)
            ]
        )
        self.classifier = nn.Linear(hidden_dim, num_outputs)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x)
        for blk in self.blocks:
            h = h + blk(h)
        return h

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.forward_features(x))


class PolicyMLP(nn.Module):
    """Single-window stateless LayerNorm policy network for continuous/discrete control."""

    def __init__(
        self,
        num_outputs: int = 4,
        obs_dim: int = 8,
        hidden_dim: int = 64,
    ) -> None:
        super().__init__()
        self.fc1 = nn.Linear(obs_dim, hidden_dim)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.classifier = nn.Linear(hidden_dim, num_outputs)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.tanh(self.norm1(self.fc1(x)))
        h = torch.tanh(self.norm2(self.fc2(h)))
        return h

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.forward_features(x))


class MiniCLIPDualEncoder(nn.Module):
    """Single-window cross-modal Image + Text 64-d unit-sphere embedding model (~106K params, 1,153 tokens)."""

    def __init__(self, num_outputs: int = 64, **_: Any) -> None:
        super().__init__()
        self.embed_dim = num_outputs
        self.img_enc = ConvNeXtPico(num_outputs=num_outputs, dim=64, depth=3)
        self.txt_enc = TextConvNetLN(num_outputs=num_outputs, hidden_dim=48, out_dim=64)

    def encode_image(self, images: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.img_enc(images), dim=-1)

    def encode_text(self, texts_or_feats: Sequence[str] | torch.Tensor) -> torch.Tensor:
        if isinstance(texts_or_feats, torch.Tensor):
            raw = self.txt_enc(texts_or_feats)
        else:
            raw = self.txt_enc.forward_texts(texts_or_feats)
        return F.normalize(raw, dim=-1)

    def forward(
        self, images: torch.Tensor, text_feats: torch.Tensor | None = None
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        img_z = self.encode_image(images)
        if text_feats is None:
            return img_z
        return img_z, self.encode_text(text_feats)


class ImageFlowUNet32(nn.Module):
    """Single-window 32x32 RGB x1-Parameterized Rectified-Flow / Diffusion Image Generator.

    Uses 3-scale (32->16->8->16->32) encoder-decoder with nearest-conv upsampling, an 8x8 global
    self-attention bottleneck, stateless ChannelLayerNorm2d + FiLM time conditioning, and bounded
    tanh x1-prediction (`v = (x1_hat - x_t) / (1 - t)`) (~205K params, ~1,990 Theta tokens).
    """

    def __init__(
        self,
        num_outputs: int = 3,
        c1: int = 24,
        c2: int = 48,
        c3: int = 64,
    ) -> None:
        super().__init__()
        self.out_channels = num_outputs
        self.t_mlp = nn.Sequential(
            nn.Linear(64, c3),
            nn.SiLU(),
            nn.Linear(c3, c3),
        )
        # 32x32 -> 32x32
        self.enc1_conv = nn.Conv2d(num_outputs, c1, kernel_size=3, padding=1)
        self.enc1_norm = ChannelLayerNorm2d(c1)
        self.film1 = nn.Linear(c3, c1 * 2)

        # 32x32 -> 16x16
        self.enc2_conv = nn.Conv2d(c1, c2, kernel_size=3, stride=2, padding=1)
        self.enc2_norm = ChannelLayerNorm2d(c2)
        self.film2 = nn.Linear(c3, c2 * 2)

        # 16x16 -> 8x8
        self.enc3_conv = nn.Conv2d(c2, c3, kernel_size=3, stride=2, padding=1)
        self.enc3_norm = ChannelLayerNorm2d(c3)
        self.film3 = nn.Linear(c3, c3 * 2)

        # 8x8 global bottleneck: local conv + global 64-patch self-attention
        self.mid_conv = nn.Conv2d(c3, c3, kernel_size=3, padding=1)
        self.mid_norm = ChannelLayerNorm2d(c3)
        self.film_mid = nn.Linear(c3, c3 * 2)
        self.mid_attn = MiniViTBlock(dim=c3, num_heads=4, mlp_ratio=2)

        # 8x8 -> 16x16 (checkerboard-free nearest upsample + 3x3 conv)
        self.up2_conv = nn.Conv2d(c3, c2, kernel_size=3, padding=1)
        self.up2_norm = ChannelLayerNorm2d(c2)
        self.dec2_conv = nn.Conv2d(c2 * 2, c2, kernel_size=3, padding=1)
        self.dec2_norm = ChannelLayerNorm2d(c2)
        self.film_dec2 = nn.Linear(c3, c2 * 2)

        # 16x16 -> 32x32
        self.up1_conv = nn.Conv2d(c2, c1, kernel_size=3, padding=1)
        self.up1_norm = ChannelLayerNorm2d(c1)
        self.dec1_conv = nn.Conv2d(c1 * 2, c1, kernel_size=3, padding=1)
        self.dec1_norm = ChannelLayerNorm2d(c1)
        self.film_dec1 = nn.Linear(c3, c1 * 2)

        self.out_conv = nn.Conv2d(c1, num_outputs, kernel_size=3, padding=1)

    def _time_emb(self, t: torch.Tensor) -> torch.Tensor:
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(0, 32, device=t.device, dtype=torch.float32) / 32.0
        )
        angles = t.float().view(-1, 1) * 1000.0 * freqs
        sin_cos = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)
        return self.t_mlp(sin_cos.to(self.t_mlp[0].weight.dtype))

    @staticmethod
    def _apply_film(h: torch.Tensor, film_out: torch.Tensor) -> torch.Tensor:
        scale, shift = film_out.chunk(2, dim=-1)
        return F.silu(h * (1.0 + scale[:, :, None, None]) + shift[:, :, None, None])

    def predict_x1(self, x_t: torch.Tensor, t: torch.Tensor | None = None) -> torch.Tensor:
        """Predict clean target image x_1 in [-1, 1] given noisy interpolation x_t at time t."""
        if t is None:
            t = torch.full((x_t.shape[0],), 0.5, device=x_t.device, dtype=x_t.dtype)
        temb = self._time_emb(t)
        h1 = self._apply_film(self.enc1_norm(self.enc1_conv(x_t)), self.film1(temb))
        h2 = self._apply_film(self.enc2_norm(self.enc2_conv(h1)), self.film2(temb))
        h3 = self._apply_film(self.enc3_norm(self.enc3_conv(h2)), self.film3(temb))
        hm = h3 + self._apply_film(self.mid_norm(self.mid_conv(h3)), self.film_mid(temb))
        b, c, hh, ww = hm.shape
        hm = self.mid_attn(hm.flatten(2).transpose(1, 2)).transpose(1, 2).reshape(b, c, hh, ww)

        u2 = F.silu(self.up2_norm(self.up2_conv(F.interpolate(hm, scale_factor=2.0, mode="nearest"))))
        d2 = self._apply_film(
            self.dec2_norm(self.dec2_conv(torch.cat([u2, h2], dim=1))),
            self.film_dec2(temb),
        )
        u1 = F.silu(self.up1_norm(self.up1_conv(F.interpolate(d2, scale_factor=2.0, mode="nearest"))))
        d1 = self._apply_film(
            self.dec1_norm(self.dec1_conv(torch.cat([u1, h1], dim=1))),
            self.film_dec1(temb),
        )
        return torch.tanh(self.out_conv(d1))

    def forward(self, x_t: torch.Tensor, t: torch.Tensor | None = None) -> torch.Tensor:
        if t is None:
            t = torch.full((x_t.shape[0],), 0.5, device=x_t.device, dtype=x_t.dtype)
        x1_hat = self.predict_x1(x_t, t)
        denom = (1.0 - t.float()).clamp(min=0.05).view(-1, 1, 1, 1).to(x1_hat.dtype)
        return (x1_hat - x_t) / denom

    @torch.inference_mode()
    def sample(
        self,
        num_samples: int = 16,
        steps: int = 20,
        seed: int = 42,
        image_size: int = 32,
    ) -> torch.Tensor:
        """Sample [N, 3, 32, 32] RGB images in [0, 1] via stochastic/ODE x1-flow refinement."""
        device = next(self.parameters()).device
        dtype = next(self.parameters()).dtype
        g = torch.Generator(device="cpu").manual_seed(seed)
        x = torch.randn((num_samples, self.out_channels, image_size, image_size), generator=g).to(
            device=device, dtype=dtype
        )
        n_steps = max(steps, 1)
        for s_idx in range(n_steps):
            t_cur = s_idx / n_steps
            t_next = (s_idx + 1) / n_steps
            t_vec = torch.full((num_samples,), t_cur, device=device, dtype=torch.float32)
            x1_hat = self.predict_x1(x, t_vec)
            if s_idx == n_steps - 1:
                x = x1_hat
            else:
                # Exact linear bridge update toward x1_hat along rectified trajectory
                alpha = (t_next - t_cur) / max(1.0 - t_cur, 1e-4)
                x = (1.0 - alpha) * x + alpha * x1_hat
        return ((x.float().clamp(-1.0, 1.0) + 1.0) * 0.5).cpu()


class ImageFlowUNet64(nn.Module):
    """Mini-tier native 64x64 RGB x1-Rectified-Flow UNet (~3.99M params, 16,241 Theta tokens).

    4-scale pure-LayerNorm encoder/decoder (64 -> 32 -> 16 -> 8) + 8x8 global 8-head ViT attention.
    """

    DEFAULT_IMAGE_SIZE = 64

    def __init__(
        self,
        num_outputs: int = 3,
        c1: int = 48,
        c2: int = 96,
        c3: int = 192,
        c4: int = 256,
    ) -> None:
        super().__init__()
        self.out_channels = num_outputs
        self.t_mlp = nn.Sequential(
            nn.Linear(64, c4),
            nn.SiLU(),
            nn.Linear(c4, c4),
        )

        # 64x64
        self.enc1_conv = nn.Conv2d(num_outputs, c1, kernel_size=3, padding=1)
        self.enc1_norm = ChannelLayerNorm2d(c1)
        self.film1 = nn.Linear(c4, c1 * 2)

        # 64x64 -> 32x32
        self.enc2_conv = nn.Conv2d(c1, c2, kernel_size=3, stride=2, padding=1)
        self.enc2_norm = ChannelLayerNorm2d(c2)
        self.film2 = nn.Linear(c4, c2 * 2)

        # 32x32 -> 16x16
        self.enc3_conv = nn.Conv2d(c2, c3, kernel_size=3, stride=2, padding=1)
        self.enc3_norm = ChannelLayerNorm2d(c3)
        self.film3 = nn.Linear(c4, c3 * 2)

        # 16x16 -> 8x8
        self.enc4_conv = nn.Conv2d(c3, c4, kernel_size=3, stride=2, padding=1)
        self.enc4_norm = ChannelLayerNorm2d(c4)
        self.film4 = nn.Linear(c4, c4 * 2)

        # 8x8 bottleneck + global 64-token self-attention
        self.mid_conv = nn.Conv2d(c4, c4, kernel_size=3, padding=1)
        self.mid_norm = ChannelLayerNorm2d(c4)
        self.film_mid = nn.Linear(c4, c4 * 2)
        self.mid_attn = MiniViTBlock(dim=c4, num_heads=8, mlp_ratio=2)

        # 8x8 -> 16x16
        self.up3_conv = nn.Conv2d(c4, c3, kernel_size=3, padding=1)
        self.up3_norm = ChannelLayerNorm2d(c3)
        self.dec3_conv = nn.Conv2d(c3 * 2, c3, kernel_size=3, padding=1)
        self.dec3_norm = ChannelLayerNorm2d(c3)
        self.film_dec3 = nn.Linear(c4, c3 * 2)

        # 16x16 -> 32x32
        self.up2_conv = nn.Conv2d(c3, c2, kernel_size=3, padding=1)
        self.up2_norm = ChannelLayerNorm2d(c2)
        self.dec2_conv = nn.Conv2d(c2 * 2, c2, kernel_size=3, padding=1)
        self.dec2_norm = ChannelLayerNorm2d(c2)
        self.film_dec2 = nn.Linear(c4, c2 * 2)

        # 32x32 -> 64x64
        self.up1_conv = nn.Conv2d(c2, c1, kernel_size=3, padding=1)
        self.up1_norm = ChannelLayerNorm2d(c1)
        self.dec1_conv = nn.Conv2d(c1 * 2, c1, kernel_size=3, padding=1)
        self.dec1_norm = ChannelLayerNorm2d(c1)
        self.film_dec1 = nn.Linear(c4, c1 * 2)

        self.out_conv = nn.Conv2d(c1, num_outputs, kernel_size=3, padding=1)

    def _time_emb(self, t: torch.Tensor) -> torch.Tensor:
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(0, 32, device=t.device, dtype=torch.float32) / 32.0
        )
        angles = t.float().view(-1, 1) * 1000.0 * freqs
        sin_cos = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)
        return self.t_mlp(sin_cos.to(self.t_mlp[0].weight.dtype))

    @staticmethod
    def _apply_film(h: torch.Tensor, film_out: torch.Tensor) -> torch.Tensor:
        scale, shift = film_out.chunk(2, dim=-1)
        return F.silu(h * (1.0 + scale[:, :, None, None]) + shift[:, :, None, None])

    def predict_x1(self, x_t: torch.Tensor, t: torch.Tensor | None = None) -> torch.Tensor:
        if t is None:
            t = torch.full((x_t.shape[0],), 0.5, device=x_t.device, dtype=x_t.dtype)
        temb = self._time_emb(t)
        h1 = self._apply_film(self.enc1_norm(self.enc1_conv(x_t)), self.film1(temb))
        h2 = self._apply_film(self.enc2_norm(self.enc2_conv(h1)), self.film2(temb))
        h3 = self._apply_film(self.enc3_norm(self.enc3_conv(h2)), self.film3(temb))
        h4 = self._apply_film(self.enc4_norm(self.enc4_conv(h3)), self.film4(temb))
        hm = h4 + self._apply_film(self.mid_norm(self.mid_conv(h4)), self.film_mid(temb))
        b, c, hh, ww = hm.shape
        hm = self.mid_attn(hm.flatten(2).transpose(1, 2)).transpose(1, 2).reshape(b, c, hh, ww)

        u3 = F.silu(self.up3_norm(self.up3_conv(F.interpolate(hm, scale_factor=2.0, mode="nearest"))))
        d3 = self._apply_film(
            self.dec3_norm(self.dec3_conv(torch.cat([u3, h3], dim=1))),
            self.film_dec3(temb),
        )
        u2 = F.silu(self.up2_norm(self.up2_conv(F.interpolate(d3, scale_factor=2.0, mode="nearest"))))
        d2 = self._apply_film(
            self.dec2_norm(self.dec2_conv(torch.cat([u2, h2], dim=1))),
            self.film_dec2(temb),
        )
        u1 = F.silu(self.up1_norm(self.up1_conv(F.interpolate(d2, scale_factor=2.0, mode="nearest"))))
        d1 = self._apply_film(
            self.dec1_norm(self.dec1_conv(torch.cat([u1, h1], dim=1))),
            self.film_dec1(temb),
        )
        return torch.tanh(self.out_conv(d1))

    def forward(self, x_t: torch.Tensor, t: torch.Tensor | None = None) -> torch.Tensor:
        if t is None:
            t = torch.full((x_t.shape[0],), 0.5, device=x_t.device, dtype=x_t.dtype)
        x1_hat = self.predict_x1(x_t, t)
        denom = (1.0 - t.float()).clamp(min=0.05).view(-1, 1, 1, 1).to(x1_hat.dtype)
        return (x1_hat - x_t) / denom

    @torch.inference_mode()
    def sample(
        self,
        num_samples: int = 16,
        steps: int = 24,
        seed: int = 42,
        image_size: int = 64,
    ) -> torch.Tensor:
        device = next(self.parameters()).device
        dtype = next(self.parameters()).dtype
        g = torch.Generator(device="cpu").manual_seed(seed)
        x = torch.randn((num_samples, self.out_channels, image_size, image_size), generator=g).to(
            device=device, dtype=dtype
        )
        n_steps = max(steps, 1)
        for s_idx in range(n_steps):
            t_cur = s_idx / n_steps
            t_next = (s_idx + 1) / n_steps
            t_vec = torch.full((num_samples,), t_cur, device=device, dtype=torch.float32)
            x1_hat = self.predict_x1(x, t_vec)
            if s_idx == n_steps - 1:
                x = x1_hat
            else:
                alpha = (t_next - t_cur) / max(1.0 - t_cur, 1e-4)
                x = (1.0 - alpha) * x + alpha * x1_hat
        return ((x.float().clamp(-1.0, 1.0) + 1.0) * 0.5).cpu()


class TinyCharGPTBlock(nn.Module):
    def __init__(self, dim: int = 128, num_heads: int = 4, mlp_ratio: int = 2) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.ln1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.ln2 = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, dim * mlp_ratio)
        self.fc2 = nn.Linear(dim * mlp_ratio, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, c = x.shape
        h = self.ln1(x)
        qkv = self.qkv(h).reshape(b, t, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(attn.transpose(1, 2).reshape(b, t, c))
        x = x + self.fc2(F.gelu(self.fc1(self.ln2(x))))
        return x


class TinyCharGPT(nn.Module):
    """Single-window causal ASCII Character-GPT (~290K params, 1,956 tokens, vocab=96, weight-tied head)."""

    VOCAB_SIZE = 96  # index 0 = '\n', indices 1..95 = ASCII 32..126

    def __init__(
        self,
        num_outputs: int = 96,
        dim: int = 128,
        depth: int = 2,
        num_heads: int = 4,
        max_seq_len: int = 96,
        mlp_ratio: int = 2,
    ) -> None:
        super().__init__()
        self.vocab_size = self.VOCAB_SIZE
        self.max_seq_len = max_seq_len
        self.tok_emb = nn.Embedding(self.vocab_size, dim)
        self.pos_emb = nn.Parameter(torch.zeros(1, max_seq_len, dim))
        nn.init.normal_(self.tok_emb.weight, std=0.02)
        nn.init.normal_(self.pos_emb, std=0.02)
        self.blocks = nn.ModuleList(
            [TinyCharGPTBlock(dim=dim, num_heads=num_heads, mlp_ratio=mlp_ratio) for _ in range(depth)]
        )
        self.ln_f = nn.LayerNorm(dim)

    @classmethod
    def encode_str(cls, text: str) -> list[int]:
        ids: list[int] = []
        for ch in text:
            if ch == "\n":
                ids.append(0)
            else:
                code = ord(ch)
                ids.append((code - 31) if 32 <= code <= 126 else 1)
        return ids

    @classmethod
    def decode_ids(cls, ids: Sequence[int]) -> str:
        chars: list[str] = []
        for idx in ids:
            v = int(idx)
            if v == 0:
                chars.append("\n")
            elif 1 <= v <= 95:
                chars.append(chr(v + 31))
        return "".join(chars)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        if input_ids.dtype not in (torch.long, torch.int32, torch.int64):
            input_ids = input_ids.long().clamp(0, self.vocab_size - 1)
        t = min(input_ids.shape[1], self.max_seq_len)
        idx = input_ids[:, -t:]
        x = self.tok_emb(idx) + self.pos_emb[:, :t]
        for blk in self.blocks:
            x = blk(x)
        x = self.ln_f(x)
        return F.linear(x, self.tok_emb.weight)

    @torch.inference_mode()
    def generate_text(
        self,
        prefix: str = "\n",
        max_new_tokens: int = 64,
        temperature: float = 0.35,
        seed: int = 42,
    ) -> str:
        device = next(self.parameters()).device
        ids = self.encode_str(prefix or "\n")
        cur = torch.tensor([ids], dtype=torch.long, device=device)
        g = torch.Generator(device="cpu").manual_seed(seed)
        generated: list[int] = []
        for _ in range(max_new_tokens):
            logits = self.forward(cur[:, -self.max_seq_len :])[:, -1, :].float().cpu()
            if temperature <= 1e-4:
                nxt = int(logits.argmax(dim=-1).item())
            else:
                probs = F.softmax(logits / temperature, dim=-1)
                nxt = int(torch.multinomial(probs, num_samples=1, generator=g).item())
            generated.append(nxt)
            cur = torch.cat([cur, torch.tensor([[nxt]], dtype=torch.long, device=device)], dim=1)
        return (prefix if prefix != "\n" else "") + self.decode_ids(generated)


class CharGPT4L(TinyCharGPT):
    """Mini-tier 4-layer d=256 causal Character-GPT (~3.22M params, 12,566 Theta tokens)."""

    def __init__(
        self,
        num_outputs: int = 96,
        dim: int = 256,
        depth: int = 4,
        num_heads: int = 8,
        max_seq_len: int = 128,
        mlp_ratio: int = 4,
    ) -> None:
        super().__init__(
            num_outputs=num_outputs,
            dim=dim,
            depth=depth,
            num_heads=num_heads,
            max_seq_len=max_seq_len,
            mlp_ratio=mlp_ratio,
        )


class LlamaRMSNorm(nn.Module):
    """Stateless RMSNorm matching Theta-3B's Llama/Qwen LAPE conventions (zero running buffers)."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x32 = x.float()
        normed = x32 * torch.rsqrt(x32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (normed * self.weight.float()).to(x.dtype)


def _apply_llama_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    x1, x2 = x[..., ::2], x[..., 1::2]
    rx1 = x1 * cos - x2 * sin
    rx2 = x1 * sin + x2 * cos
    return torch.stack((rx1, rx2), dim=-1).flatten(-2)


class MiniLlamaLayer(nn.Module):
    """Causal RoPE + RMSNorm + SwiGLU decoder layer with canonical HuggingFace Llama parameter names."""

    def __init__(self, dim: int = 512, num_heads: int = 8, intermediate_size: int = 768) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.input_layernorm = LlamaRMSNorm(dim)
        self.self_attn = nn.ModuleDict(
            {
                "q_proj": nn.Linear(dim, dim, bias=False),
                "k_proj": nn.Linear(dim, dim, bias=False),
                "v_proj": nn.Linear(dim, dim, bias=False),
                "o_proj": nn.Linear(dim, dim, bias=False),
            }
        )
        self.post_attention_layernorm = LlamaRMSNorm(dim)
        self.mlp = nn.ModuleDict(
            {
                "gate_proj": nn.Linear(dim, intermediate_size, bias=False),
                "up_proj": nn.Linear(dim, intermediate_size, bias=False),
                "down_proj": nn.Linear(intermediate_size, dim, bias=False),
            }
        )

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        b, t, c = x.shape
        h = self.input_layernorm(x)
        q = self.self_attn["q_proj"](h).view(b, t, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.self_attn["k_proj"](h).view(b, t, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.self_attn["v_proj"](h).view(b, t, self.num_heads, self.head_dim).transpose(1, 2)
        q = _apply_llama_rope(q, cos, sin)
        k = _apply_llama_rope(k, cos, sin)
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.self_attn["o_proj"](attn.transpose(1, 2).contiguous().view(b, t, c))
        hm = self.post_attention_layernorm(x)
        x = x + self.mlp["down_proj"](F.silu(self.mlp["gate_proj"](hm)) * self.mlp["up_proj"](hm))
        return x


class MiniLlamaChat11M(nn.Module):
    """11.01M-parameter (43,030 Theta tokens) RoPE + RMSNorm + SwiGLU conversational causal text LLM.

    Uses a bundled 2,048-token ByteLevel BPE vocabulary (`assets/chat_lm_11m_bpe.json`) and canonical
    Llama parameter hierarchy (`model.embed_tokens`, `model.layers.{0..3}`, `model.norm`, `lm_head`)
    achieving 37/39 exact LAPE store hits and R² ≈ 0.987 on frozen Theta-3B.
    """

    VOCAB_SIZE = 2048
    EOT_TOKEN = "<|endofturn|>"
    _TOKENIZER_CACHE: Any = None

    def __init__(
        self,
        num_outputs: int = 2048,
        dim: int = 512,
        depth: int = 4,
        num_heads: int = 8,
        intermediate_size: int = 768,
        max_seq_len: int = 256,
    ) -> None:
        super().__init__()
        self.vocab_size = self.VOCAB_SIZE
        self.dim = dim
        self.head_dim = dim // num_heads
        self.max_seq_len = max_seq_len
        self.model = nn.ModuleDict(
            {
                "embed_tokens": nn.Embedding(self.vocab_size, dim),
                "layers": nn.ModuleList(
                    [MiniLlamaLayer(dim=dim, num_heads=num_heads, intermediate_size=intermediate_size) for _ in range(depth)]
                ),
                "norm": LlamaRMSNorm(dim),
            }
        )
        self.lm_head = nn.Linear(dim, self.vocab_size, bias=False)
        nn.init.normal_(self.model["embed_tokens"].weight, std=0.03)
        nn.init.normal_(self.lm_head.weight, std=0.02)

    @classmethod
    def get_tokenizer(cls) -> Any:
        if cls._TOKENIZER_CACHE is None:
            from pathlib import Path
            from tokenizers import Tokenizer

            bpe_path = Path(__file__).resolve().parents[2] / "assets" / "chat_lm_11m_bpe.json"
            if bpe_path.is_file():
                cls._TOKENIZER_CACHE = Tokenizer.from_file(str(bpe_path))
        return cls._TOKENIZER_CACHE

    @classmethod
    def encode_str(cls, text: str) -> list[int]:
        tok = cls.get_tokenizer()
        if tok is not None:
            return list(tok.encode(text).ids)
        return [b % cls.VOCAB_SIZE for b in text.encode("utf-8")]

    @classmethod
    def decode_ids(cls, ids: Sequence[int]) -> str:
        tok = cls.get_tokenizer()
        if tok is not None:
            eot_id = tok.token_to_id(cls.EOT_TOKEN)
            clean = [int(i) for i in ids if 0 <= int(i) < cls.VOCAB_SIZE and int(i) != eot_id]
            return str(tok.decode(clean))
        return bytes(int(i) % 256 for i in ids).decode("utf-8", errors="replace")

    def _rope_cos_sin(self, t: int, device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        half = self.head_dim // 2
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, half, device=device, dtype=torch.float32) / half))
        pos = torch.arange(t, device=device, dtype=torch.float32)
        angles = torch.outer(pos, inv_freq)[None, None, :, :]
        return torch.cos(angles).to(dtype), torch.sin(angles).to(dtype)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        if input_ids.dtype not in (torch.long, torch.int32, torch.int64):
            input_ids = input_ids.long().clamp(0, self.vocab_size - 1)
        t = min(input_ids.shape[1], self.max_seq_len)
        idx = input_ids[:, -t:]
        x = self.model["embed_tokens"](idx)
        cos, sin = self._rope_cos_sin(t, x.device, x.dtype)
        for layer in self.model["layers"]:
            x = layer(x, cos, sin)
        x = self.model["norm"](x)
        return self.lm_head(x)

    @torch.inference_mode()
    def generate_text(
        self,
        prefix: str = "\n",
        max_new_tokens: int = 72,
        temperature: float = 0.28,
        seed: int = 42,
        top_k: int = 12,
        repetition_penalty: float = 1.15,
    ) -> str:
        device = next(self.parameters()).device
        default_smoke = prefix in ("", "\n")
        prompt_str = "User: Hello! How can you help me today?\nAssistant:" if default_smoke else prefix
        ids = self.encode_str(prompt_str)
        if not ids:
            ids = [0]
        tok = self.get_tokenizer()
        eot_id = tok.token_to_id(self.EOT_TOKEN) if tok is not None else 0

        cur = torch.tensor([ids], dtype=torch.long, device=device)
        g = torch.Generator(device="cpu").manual_seed(seed)
        generated: list[int] = []
        for _ in range(max_new_tokens):
            logits = self.forward(cur[:, -self.max_seq_len :])[:, -1, :].float().cpu().squeeze(0)
            if repetition_penalty > 1.0 and generated:
                for seen_id in set(generated[-32:]):
                    if logits[seen_id] > 0:
                        logits[seen_id] /= repetition_penalty
                    else:
                        logits[seen_id] *= repetition_penalty
            if temperature <= 1e-4 or top_k <= 1:
                nxt = int(logits.argmax(dim=-1).item())
            else:
                k_eff = min(top_k, logits.numel())
                vals, idxs = torch.topk(logits, k=k_eff)
                probs = F.softmax(vals / temperature, dim=-1)
                nxt = int(idxs[torch.multinomial(probs, num_samples=1, generator=g)].item())
            if tok is not None and nxt == eot_id:
                break
            generated.append(nxt)
            decoded_so_far = self.decode_ids(generated)
            if "\nUser:" in decoded_so_far:
                break
            cur = torch.cat([cur, torch.tensor([[nxt]], dtype=torch.long, device=device)], dim=1)

        reply = self.decode_ids(generated).split("\nUser:")[0].strip()
        if default_smoke:
            return f"{prompt_str} {reply}"
        return f"{prompt_str}{self.decode_ids(generated)}"

    @torch.inference_mode()
    def chat_reply(
        self,
        user_message: str,
        history: Sequence[tuple[str, str]] = (),
        max_new_tokens: int = 84,
        temperature: float = 0.28,
        top_k: int = 12,
        repetition_penalty: float = 1.15,
        seed: int = 42,
    ) -> str:
        """Generate a conversational Assistant reply given optional (user, assistant) turn history."""
        tok = self.get_tokenizer()
        eot_tok = self.EOT_TOKEN if tok is not None else ""
        cur_turn = f"User: {user_message.strip()}\nAssistant:"
        cur_ids = self.encode_str(cur_turn)
        train_horizon = min(self.max_seq_len, 224)
        budget = max(0, train_horizon - min(max_new_tokens, 96) - len(cur_ids))

        hist_chunks: list[list[int]] = []
        used = 0
        # Keep the most recent turn when it fits cleanly inside the 224-token RoPE training horizon
        for u_prev, a_prev in reversed(list(history)[-1:]):
            t_str = f"User: {u_prev.strip()}\nAssistant: {a_prev.strip()}{eot_tok}\n"
            t_ids = self.encode_str(t_str)
            if used + len(t_ids) > budget:
                break
            hist_chunks.append(t_ids)
            used += len(t_ids)
        hist_chunks.reverse()
        full_prefix_ids = [i for ch in hist_chunks for i in ch] + cur_ids

        device = next(self.parameters()).device
        eot_id = tok.token_to_id(self.EOT_TOKEN) if tok is not None else 0
        cur = torch.tensor([full_prefix_ids], dtype=torch.long, device=device)
        g = torch.Generator(device="cpu").manual_seed(seed)
        generated: list[int] = []
        for _ in range(max_new_tokens):
            logits = self.forward(cur[:, -self.max_seq_len :])[:, -1, :].float().cpu().squeeze(0)
            if repetition_penalty > 1.0 and generated:
                for seen_id in set(generated[-36:]):
                    if logits[seen_id] > 0:
                        logits[seen_id] /= repetition_penalty
                    else:
                        logits[seen_id] *= repetition_penalty
            if temperature <= 1e-4 or top_k <= 1:
                nxt = int(logits.argmax(dim=-1).item())
            else:
                k_eff = min(top_k, logits.numel())
                vals, idxs = torch.topk(logits, k=k_eff)
                probs = F.softmax(vals / temperature, dim=-1)
                nxt = int(idxs[torch.multinomial(probs, num_samples=1, generator=g)].item())
            if tok is not None and nxt == eot_id:
                break
            generated.append(nxt)
            if "\nUser:" in self.decode_ids(generated):
                break
            cur = torch.cat([cur, torch.tensor([[nxt]], dtype=torch.long, device=device)], dim=1)
        return self.decode_ids(generated).split("\nUser:")[0].strip()


class QwenLoRABlueprint(QwenLoRACartridge):
    """Blueprint wrapper accepting standard num_outputs kwarg while exposing PEFT LoRA parameters."""

    def __init__(
        self,
        num_outputs: int = 1,
        base_model_id: str = "Qwen/Qwen3-1.7B",
        target_modules: tuple[str, ...] | list[str] = COMPACT_LORA_MODULES,
        layer_stride: int | None = None,
    ) -> None:
        super().__init__(
            base_model_id=base_model_id,
            target_modules=target_modules,
            layer_stride=layer_stride,
        )


FUSION_SUPPORTED_SLOTS: tuple[str, ...] = (
    "vision",
    "audio",
    "text",
    "timeseries",
    "tabular",
)


class MultiModalFusionCartridge(nn.Module):
    """Multi-tower multimodal fusion cartridge combining 2..N clean-window Theta modality specialists.

    Each modality tower is synthesized and decoded in its own isolated Theta-3B window
    (preventing cross-modality self-attention interference) and fused via differentiable
    inverse-entropy confidence-weighted log-probabilities. Supports dict, keyword, or
    positional inputs, raw text strings on the `text` tower, and partial/missing modalities.
    """

    def __init__(
        self,
        num_outputs: int = 2,
        tower_blueprints: dict[str, str] | None = None,
        temperature: float = 1.0,
    ) -> None:
        super().__init__()
        if not tower_blueprints:
            tower_blueprints = {
                "vision": "vision_convnext_pico",
                "audio": "audio_conv1d_ln",
            }
        self.num_outputs = int(num_outputs)
        self.tower_blueprints = dict(tower_blueprints)
        self.modalities = list(self.tower_blueprints.keys())
        self.temperature = float(temperature)
        self.towers = nn.ModuleDict(
            {
                mod: build_blueprint_model(bp_name, num_outputs=self.num_outputs)
                for mod, bp_name in self.tower_blueprints.items()
            }
        )
        self.fusion_logits = nn.Parameter(
            torch.zeros(len(self.modalities), dtype=torch.float32)
        )

    def _parse_inputs(self, args: tuple[Any, ...], kwargs: dict[str, Any]) -> dict[str, Any]:
        if len(args) == 1 and isinstance(args[0], dict) and not kwargs:
            return dict(args[0])
        parsed: dict[str, Any] = {}
        if args:
            if len(args) == 1 and len(self.modalities) >= 1 and torch.is_tensor(args[0]):
                # Single tensor passed (e.g. generic shape smoke check): route to first tower if compatible
                parsed[self.modalities[0]] = args[0]
            else:
                for mod, val in zip(self.modalities, args):
                    if val is not None:
                        parsed[mod] = val
        for k, val in kwargs.items():
            if val is not None:
                parsed[k] = val
        return parsed

    def forward_with_breakdown(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        inputs = self._parse_inputs(args, kwargs)
        active = [m for m in self.modalities if m in inputs]
        if not active:
            raise ValueError(
                f"MultiModalFusionCartridge expected inputs for at least one of {self.modalities}; got {sorted(inputs)}"
            )

        prior_w = F.softmax(self.fusion_logits.float(), dim=0)
        mod_to_idx = {m: idx for idx, m in enumerate(self.modalities)}
        per_mod_logits: dict[str, torch.Tensor] = {}
        per_mod_weights: dict[str, torch.Tensor] = {}

        weighted_sum: torch.Tensor | None = None
        weight_total: torch.Tensor | None = None
        denom_h = math.log(max(self.num_outputs, 2))

        for mod in active:
            tower = self.towers[mod]
            inp = inputs[mod]
            if (
                mod == "text"
                and isinstance(inp, (list, tuple))
                and hasattr(tower, "forward_texts")
            ):
                raw_logits = tower.forward_texts(list(inp))
            else:
                raw_logits = tower(inp)
            per_mod_logits[mod] = raw_logits

            scaled = raw_logits.float() / max(self.temperature, 1e-4)
            log_p = F.log_softmax(scaled, dim=-1)
            p = log_p.exp()
            if self.num_outputs >= 2:
                norm_h = -(p * log_p).sum(dim=-1, keepdim=True) / denom_h
                conf = (1.0 - norm_h).clamp(min=0.10)
            else:
                conf = torch.ones_like(log_p[:, :1])

            w_m = prior_w[mod_to_idx[mod]] * conf
            per_mod_weights[mod] = w_m
            term = w_m * log_p
            weighted_sum = term if weighted_sum is None else (weighted_sum + term)
            weight_total = w_m if weight_total is None else (weight_total + w_m)

        assert weighted_sum is not None and weight_total is not None
        fused_log_scores = weighted_sum / weight_total.clamp(min=1e-8)
        fused_logits = F.log_softmax(fused_log_scores, dim=-1)
        return {
            "logits": fused_logits,
            "probs": fused_logits.exp(),
            "per_modality_logits": per_mod_logits,
            "per_modality_weights": per_mod_weights,
        }

    def forward(self, *args: Any, **kwargs: Any) -> torch.Tensor:
        return self.forward_with_breakdown(*args, **kwargs)["logits"]


@dataclass
class BlueprintSpec:
    name: str
    slot: str
    num_outputs: int
    labels: list[str] = field(default_factory=list)
    input_spec: dict[str, Any] = field(default_factory=dict)
    arch_kwargs: dict[str, Any] = field(default_factory=dict)

    def instantiate(self) -> nn.Module:
        return build_blueprint_model(
            self.name, num_outputs=self.num_outputs, **self.arch_kwargs
        ).eval()

    def to_dict(self) -> dict[str, Any]:
        return {
            "blueprint": self.name,
            "slot": self.slot,
            "num_outputs": self.num_outputs,
            "labels": self.labels,
            "input_spec": self.input_spec,
            "arch_kwargs": self.arch_kwargs,
        }


BLUEPRINT_CLASSES: dict[str, tuple[str, type[nn.Module], dict[str, Any]]] = {
    "vision_cnn_ln": (
        "vision",
        VisionConvNetLN,
        {"type": "rgb_image", "shape": [3, 32, 32], "normalization": "cifar_rgb"},
    ),
    "vision_convnext_pico": (
        "vision",
        ConvNeXtPico,
        {"type": "rgb_image", "shape": [3, 32, 32], "normalization": "cifar_rgb"},
    ),
    "vision_mini_vit": (
        "vision",
        MiniViT,
        {"type": "rgb_image", "shape": [3, 32, 32], "normalization": "cifar_rgb", "tier": "micro"},
    ),
    "vision_vit_6l": (
        "vision",
        ViT6L,
        {
            "type": "rgb_image",
            "shape": [3, 64, 64],
            "supports_variable_resolution": True,
            "normalization": "cifar_rgb",
            "tier": "mini",
        },
    ),
    "audio_conv1d_ln": (
        "audio",
        AudioSpectrogramNet,
        {"type": "log_mel_spectrogram", "shape": [32, 64], "sample_rate_hz": 16000},
    ),
    "text_conv1d_ln": (
        "text",
        TextConvNetLN,
        {
            "type": "hashed256_text_sequence",
            "shape": [256, 48],
            "featurizer": "mvm.blueprints.featurize_texts_hashed256",
        },
    ),
    "timeseries_conv1d_ln": (
        "timeseries",
        TimeSeriesConvNetLN,
        {"type": "multichannel_timeseries", "shape": [4, 64], "normalization": "per_channel_zscore"},
    ),
    "tabular_mlp_ln": (
        "tabular",
        TabularMLP,
        {"type": "numeric_vector", "shape": [24], "normalization": "zscore"},
    ),
    "rl_policy_mlp": (
        "rl",
        PolicyMLP,
        {"type": "state_vector", "shape": [8], "output_semantics": "action_logits"},
    ),
    "embed_miniclip": (
        "embed",
        MiniCLIPDualEncoder,
        {
            "type": "image_and_text_embedding",
            "image_shape": [3, 32, 32],
            "text_shape": [256, 48],
            "embed_dim": 64,
        },
    ),
    "diffusion_unet_32": (
        "diffusion",
        ImageFlowUNet32,
        {
            "type": "rectified_flow_image_generator",
            "shape": [3, 32, 32],
            "sampler": "model.sample(num_samples=16, steps=32)",
            "tier": "micro",
        },
    ),
    "diffusion_unet_64": (
        "diffusion",
        ImageFlowUNet64,
        {
            "type": "rectified_flow_image_generator",
            "shape": [3, 64, 64],
            "sampler": "model.sample(num_samples=16, steps=24, image_size=64)",
            "tier": "mini",
        },
    ),
    "tiny_chargpt_2l": (
        "tiny_lm",
        TinyCharGPT,
        {
            "type": "ascii_causal_char_lm",
            "vocab_size": 96,
            "max_seq_len": 96,
            "generator": "model.generate_text(prefix='', max_new_tokens=64)",
            "tier": "micro",
        },
    ),
    "chargpt_4l": (
        "tiny_lm",
        CharGPT4L,
        {
            "type": "ascii_causal_char_lm",
            "vocab_size": 96,
            "max_seq_len": 128,
            "generator": "model.generate_text(prefix='', max_new_tokens=96)",
            "tier": "mini",
        },
    ),
    "chat_lm_11m": (
        "tiny_lm",
        MiniLlamaChat11M,
        {
            "type": "bpe_causal_chat_llm",
            "vocab_size": 2048,
            "max_seq_len": 256,
            "tokenizer_asset": "assets/chat_lm_11m_bpe.json",
            "generator": "model.chat_reply('Hello!', history=[])",
            "tier": "mini",
        },
    ),
    "lora_qwen3_1p7b": (
        "lora",
        QwenLoRABlueprint,
        {
            "type": "peft_lora_adapter",
            "base_model": "Qwen/Qwen3-1.7B",
            "rank": 2,
            "target_modules": ["q_proj", "v_proj"],
            "tier": "micro",
        },
    ),
    "lora_qwen3_1p7b_full": (
        "lora",
        lambda num_outputs=1, **kw: QwenLoRABlueprint(
            num_outputs=num_outputs,
            base_model_id="Qwen/Qwen3-1.7B",
            target_modules=FULL_LORA_MODULES,
            layer_stride=1,
            **kw,
        ),
        {
            "type": "peft_lora_adapter",
            "base_model": "Qwen/Qwen3-1.7B",
            "rank": 2,
            "target_modules": list(FULL_LORA_MODULES),
            "tier": "mini",
        },
    ),
    "lora_qwen3_0p6b": (
        "lora",
        lambda num_outputs=1, **kw: QwenLoRABlueprint(
            num_outputs=num_outputs, base_model_id="Qwen/Qwen3-0.6B", **kw
        ),
        {
            "type": "peft_lora_adapter",
            "base_model": "Qwen/Qwen3-0.6B",
            "rank": 2,
            "target_modules": ["q_proj", "v_proj"],
            "tier": "micro",
        },
    ),
    "lora_qwen3_8b": (
        "lora",
        lambda num_outputs=1, **kw: QwenLoRABlueprint(
            num_outputs=num_outputs, base_model_id="Qwen/Qwen3-8B", **kw
        ),
        {
            "type": "peft_lora_adapter",
            "base_model": "Qwen/Qwen3-8B",
            "rank": 2,
            "target_modules": ["q_proj", "v_proj"],
            "layer_stride": 2,
            "tier": "micro",
        },
    ),
    "lora_qwen3_8b_full": (
        "lora",
        lambda num_outputs=1, **kw: QwenLoRABlueprint(
            num_outputs=num_outputs,
            base_model_id="Qwen/Qwen3-8B",
            target_modules=FULL_LORA_MODULES,
            layer_stride=1,
            **kw,
        ),
        {
            "type": "peft_lora_adapter",
            "base_model": "Qwen/Qwen3-8B",
            "rank": 2,
            "target_modules": list(FULL_LORA_MODULES),
            "layer_stride": 1,
            "tier": "mini",
        },
    ),
    "lora_gemma4_31b": (
        "lora",
        lambda num_outputs=1, **kw: QwenLoRABlueprint(
            num_outputs=num_outputs,
            base_model_id="google/gemma-4-31B-it",
            target_modules=COMPACT_LORA_MODULES,
            layer_stride=1,
            **kw,
        ),
        {
            "type": "peft_lora_adapter",
            "base_model": "google/gemma-4-31B-it",
            "rank": 2,
            "target_modules": ["q_proj", "v_proj", "k_proj"],
            "layer_stride": 1,
            "tier": "mini",
        },
    ),
    "lora_gemma4_31b_attn": (
        "lora",
        lambda num_outputs=1, **kw: QwenLoRABlueprint(
            num_outputs=num_outputs,
            base_model_id="google/gemma-4-31B-it",
            target_modules=ATTN_ALL_LORA_MODULES,
            layer_stride=1,
            **kw,
        ),
        {
            "type": "peft_lora_adapter",
            "base_model": "google/gemma-4-31B-it",
            "rank": 2,
            "target_modules": list(ATTN_ALL_LORA_MODULES),
            "layer_stride": 1,
            "tier": "mini",
        },
    ),
    "lora_inkling2_mini": (
        "lora",
        lambda num_outputs=1, **kw: QwenLoRABlueprint(
            num_outputs=num_outputs,
            base_model_id="thinkingmachines/Inkling-2-Mini",
            target_modules=INKLING2_ATTN_LORA_MODULES,
            layer_stride=1,
            **kw,
        ),
        {
            "type": "peft_lora_adapter",
            "base_model": "thinkingmachines/Inkling-2-Mini",
            "rank": 2,
            "target_modules": list(INKLING2_ATTN_LORA_MODULES),
            "layer_stride": 1,
            "loop_passes": 3,
            "tier": "mini",
        },
    ),
    "lora_inkling2_mini_qv": (
        "lora",
        lambda num_outputs=1, **kw: QwenLoRABlueprint(
            num_outputs=num_outputs,
            base_model_id="thinkingmachines/Inkling-2-Mini",
            target_modules=INKLING2_QV_LORA_MODULES,
            layer_stride=1,
            **kw,
        ),
        {
            "type": "peft_lora_adapter",
            "base_model": "thinkingmachines/Inkling-2-Mini",
            "rank": 2,
            "target_modules": list(INKLING2_QV_LORA_MODULES),
            "layer_stride": 1,
            "loop_passes": 3,
            "tier": "micro",
        },
    ),
    "lora_qwen4_35b_a3b": (
        "lora",
        lambda num_outputs=1, **kw: QwenLoRABlueprint(
            num_outputs=num_outputs,
            base_model_id="Qwen/Qwen4-35B-A3B",
            target_modules=QWEN4_HYBRID_LORA_MODULES,
            layer_stride=1,
            **kw,
        ),
        {
            "type": "peft_lora_adapter",
            "base_model": "Qwen/Qwen4-35B-A3B",
            "rank": 2,
            "target_modules": list(QWEN4_HYBRID_LORA_MODULES),
            "layer_stride": 1,
            "tier": "mini",
        },
    ),
    "lora_qwen4_35b_a3b_attn": (
        "lora",
        lambda num_outputs=1, **kw: QwenLoRABlueprint(
            num_outputs=num_outputs,
            base_model_id="Qwen/Qwen4-35B-A3B",
            target_modules=QWEN4_ATTN_LORA_MODULES,
            layer_stride=1,
            **kw,
        ),
        {
            "type": "peft_lora_adapter",
            "base_model": "Qwen/Qwen4-35B-A3B",
            "rank": 2,
            "target_modules": list(QWEN4_ATTN_LORA_MODULES),
            "layer_stride": 1,
            "tier": "mini",
        },
    ),
    "multimodal_fusion": (
        "fusion",
        MultiModalFusionCartridge,
        {
            "type": "multimodal_fusion_cartridge",
            "default_modalities": ["vision", "audio"],
            "calling_convention": "model(vision=..., audio=...) or model({'vision': ..., 'audio': ...})",
        },
    ),
}

DEFAULT_SLOT_BLUEPRINT: dict[str, str] = {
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
    "fusion": "multimodal_fusion",
}


def build_blueprint_model(
    blueprint_name: str, num_outputs: int, **arch_kwargs: Any
) -> nn.Module:
    if blueprint_name not in BLUEPRINT_CLASSES:
        raise ValueError(
            f"Unknown blueprint {blueprint_name!r}. Available: {sorted(BLUEPRINT_CLASSES)}"
        )
    _, cls, _ = BLUEPRINT_CLASSES[blueprint_name]
    return cls(num_outputs=num_outputs, **arch_kwargs)


_MODALITY_HEADER_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "vision",
        re.compile(
            r"\b(?:vision|visual|images?|rgb|32x32|photos?|camera|vit|convnext|audiovisual|audio-visual)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "audio",
        re.compile(
            r"\b(?:audio|speech|spoken|sounds?|voice|spectrograms?|khz|acoustic|waveforms?|audiovisual|audio-visual)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "text",
        re.compile(
            r"\b(?:text|nlp|textual|captions?|sentences?|documents?|transcripts?|headlines?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "timeseries",
        re.compile(
            r"\b(?:time[- ]series|timeseries|telemetry|sensor streams?|ecg|eeg|temporal signals?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "tabular",
        re.compile(
            r"\b(?:tabular|structured|numeric features?|csv|clinical|biomarkers?)\b",
            re.IGNORECASE,
        ),
    ),
)


def detect_fusion_modalities(prompt: str) -> list[str]:
    """Detect 2..N ordered input modalities in a prompt's task clause (before ':' label list)."""
    header = prompt.split(":", 1)[0] if ":" in prompt else prompt
    hits: list[tuple[int, str]] = []
    for mod, pat in _MODALITY_HEADER_PATTERNS:
        m = pat.search(header)
        if m is not None:
            hits.append((m.start(), mod))
    hits.sort(key=lambda item: item[0])
    return [mod for _, mod in hits]


def _infer_slot_from_prompt(prompt: str) -> str:
    p = prompt.lower()
    if any(w in p for w in ("lora", "peft", "adapter", "cartridge", "qwen", "gemma", "inkling")):
        if not any(w in p for w in ("fusion cartridge", "multimodal cartridge", "multi-modal cartridge")):
            return "lora"
    if any(
        w in p
        for w in (
            "diffusion",
            "image generator",
            "image generation",
            "generate images",
            "pixel generator",
            "flow generator",
            "rectified-flow image",
            "rectified flow image",
            "image synthesis",
            "unet generator",
            "denoise generator",
        )
    ):
        return "diffusion"
    if any(
        w in p
        for w in (
            "embed",
            "embedding",
            "miniclip",
            "clip",
            "retrieval",
            "similarity search",
            "contrastive",
            "metric space",
            "dual encoder",
        )
    ):
        return "embed"
    if any(
        w in p
        for w in (
            "tiny llm",
            "tiny lm",
            "tiny language model",
            "char-gpt",
            "chargpt",
            "char-lm",
            "character lm",
            "character-level",
            "micro-lm",
            "micro llm",
            "autoregressive lm",
            "language model generating",
            "tiny gpt",
            "text llm",
            "chat llm",
            "chat lm",
            "chat-lm",
            "chat_lm",
            "conversational llm",
            "conversational lm",
            "conversational text",
            "conversational language model",
            "dialogue llm",
            "dialogue model",
            "chatbot",
            "11m ",
            "11m-",
            "11.0m",
            "mini-llama",
            "llamachat",
        )
    ) or (re.search(r"\b(?:10m|11m|12m|llm)\b", p) is not None and "classifier" not in p):
        return "tiny_lm"

    detected_mods = detect_fusion_modalities(prompt)
    if len(detected_mods) >= 2:
        return "fusion"
    if any(w in p for w in ("multimodal", "multi-modal", "trimodal", "tri-modal", "audiovisual", "audio-visual", "fusion cartridge")):
        return "fusion"
    if any(
        w in p
        for w in (
            "audio",
            "speech",
            "spoken",
            "sound",
            "voice",
            "spectrogram",
            "khz",
            "acoustic",
            "keyword",
            "waveform",
            "esc-50",
            "esc50",
        )
    ):
        return "audio"
    if any(
        w in p
        for w in (
            "text ",
            "nlp",
            "sentiment",
            "emotion",
            "news",
            "article",
            "headline",
            "sentence",
            "spam",
            "topic",
            "document",
            "language",
        )
    ):
        return "text"
    if any(
        w in p
        for w in (
            "time-series",
            "timeseries",
            "time series",
            "forecast",
            "oscillat",
            "waveform sensor",
            "ecg",
            "eeg",
            "telemetry",
            "anomaly stream",
            "temporal signal",
        )
    ):
        return "timeseries"
    if any(
        w in p
        for w in (
            "rl ",
            "reinforcement",
            "policy",
            "lunarlander",
            "lander",
            "cartpole",
            "pendulum",
            "drone",
            "waypoint",
            "control",
            "gymnasium",
            "atari",
            "minatar",
            "thruster",
        )
    ):
        return "rl"
    if any(
        w in p
        for w in (
            "tabular",
            "structured",
            "numeric feature",
            "csv",
            "higgs",
            "credit",
            "fraud",
            "biomarker",
            "clinical",
            "wine",
            "diagnosis",
        )
    ):
        return "tabular"
    return "vision"


# Scale taxonomy calibrated toward 1B-30B open-weights LLMs (Gemma / Inkling-Mini):
#   micro : < 1M params   (single native 2,048-token Theta window)
#   mini  : 1M - 25M      (single stretched 8K-32K Theta window)
#   small : 25M - 300M    (reserved: block-aligned multi-window)
#   base  : 300M - 3B     (reserved: Inkling-Mini / Gemma-2B class)
#   large : 3B - 30B      (reserved: Gemma-9B / 27B class)
MINI_SLOT_BLUEPRINT: dict[str, str] = {
    "vision": "vision_vit_6l",
    "diffusion": "diffusion_unet_64",
    "tiny_lm": "chargpt_4l",
    "lora": "lora_qwen3_1p7b_full",
}


def _prompt_requests_mini(prompt: str) -> bool:
    p = prompt.lower()
    p_clean = re.sub(r"\b(?:miniclip|mini[- ]vit|minivit|inkling[- ]?2?[- ]?mini)\b", "", p)
    return bool(
        re.search(
            r"\b(?:mini[- ]tier|multi[- ]million|million[- ]param|high[- ]capacity|high[- ]res|64x64|128x128|4[- ]layer|6[- ]layer|vit[- ]6l|chargpt[- ]4l|full[- ]module|all[- ]module|attn\+mlp|mlp lora|2m|3m|4m|5m)\b",
            p_clean,
        )
    )


def _infer_blueprint_override_from_prompt(
    prompt: str,
    slot: str,
    size: str = "auto",
    target_params: int | None = None,
) -> str | None:
    p = prompt.lower()
    norm_size = "micro" if size == "compact" else size
    if target_params is None and norm_size == "auto":
        m_p = re.search(
            r"\b([0-9]+(?:\.[0-9]+)?)\s*([km])\s*(?:[- ]?(?:param|parameter|parameters|net|model|diffusion|unet|lora|adapter|cartridge|fusion))\b",
            re.sub(r"\b(?:qwen\d*[- ]?\d+(?:\.\d+)?b(?:-a\d+b)?|gemma[- ]?\d*[- ]?\d+b|theta[- ]?\d+b|inkling[- ]?\d*(?:[- ]?mini)?)\b", "", p),
        )
        if m_p:
            target_params = int(round(float(m_p.group(1)) * (1_000_000.0 if m_p.group(2) == "m" else 1_000.0)))

    want_mini = (
        (norm_size == "mini")
        or (target_params is not None and target_params >= 1_400_000)
        or (norm_size == "auto" and target_params is None and _prompt_requests_mini(prompt))
    )
    if norm_size == "micro" or (target_params is not None and target_params < 1_400_000 and norm_size == "auto"):
        want_mini = False

    if slot == "vision":
        if want_mini or "vit_6l" in p or "vit-6l" in p or "6-layer vit" in p:
            return "vision_vit_6l"
        if any(w in p for w in ("vit", "vision transformer", "attention", "patch")):
            return "vision_mini_vit"
        if "convnext" in p:
            return "vision_convnext_pico"
    if slot == "diffusion":
        if want_mini or "64x64" in p:
            return "diffusion_unet_64"
    if slot == "tiny_lm":
        if target_params is not None and target_params >= 6_500_000:
            return "chat_lm_11m"
        if (
            norm_size != "micro"
            and (target_params is None or target_params >= 6_500_000)
            and (
                re.search(
                    r"\b(?:10m|11m|12m|chat_lm_11m|chat[-_ ]lm|chat[-_ ]llm|text[-_ ]llm|conversational|chatbot|dialogue|assistant|q&a|mini[-_ ]llama|llamachat)\b",
                    p,
                )
                is not None
            )
        ):
            return "chat_lm_11m"
        if want_mini or "4-layer" in p or "chargpt_4l" in p or "chargpt-4l" in p:
            return "chargpt_4l"
    if slot == "lora":
        if "qwen4" in p or "qwen-4" in p or "35b" in p or "a3b" in p:
            if any(w in p for w in ("attn-only", "attn_only", "attention-only")):
                return "lora_qwen4_35b_a3b_attn"
            return "lora_qwen4_35b_a3b"
        if "gemma" in p or "31b" in p:
            if any(w in p for w in ("q,k,v,o", "qkvo", "all-attn", "4-proj", "attn_all")):
                return "lora_gemma4_31b_attn"
            return "lora_gemma4_31b"
        if "inkling" in p:
            if norm_size == "micro" or "wq+wv" in p or "qv-only" in p:
                return "lora_inkling2_mini_qv"
            return "lora_inkling2_mini"
        if "0.6b" in p or "0p6b" in p:
            return "lora_qwen3_0p6b"
        if "8b" in p:
            return "lora_qwen3_8b_full" if want_mini else "lora_qwen3_8b"
        if want_mini:
            return "lora_qwen3_1p7b_full"
        if "1.7b" in p or "1p7b" in p:
            return "lora_qwen3_1p7b"
    return MINI_SLOT_BLUEPRINT.get(slot) if want_mini else None


def _infer_labels_and_outputs(
    prompt: str,
    slot: str,
    num_outputs: int | None,
    labels: list[str] | None,
) -> tuple[int, list[str]]:
    if slot == "embed":
        return 64, ["embedding_sphere_64d"]
    if slot == "diffusion":
        return 3, ["rgb_32x32"]
    if slot == "tiny_lm":
        return 96, ["ascii_96_char_vocab"]
    if slot == "lora":
        return 1, ["peft_lora_cartridge"]

    if labels:
        k = num_outputs if num_outputs is not None else len(labels)
        return k, labels[:k]

    p = prompt.strip()
    pl = p.lower()

    m_num = re.search(
        r"\b(\d+)\s*[-]?\s*(?:class|classes|way|actions|outputs|categories|step|horizon)\b",
        pl,
    )
    if num_outputs is None and m_num:
        num_outputs = int(m_num.group(1))

    if num_outputs is None and "binary" in pl:
        num_outputs = 2

    # Check colon comma-list first e.g. "5-class vision classifier: rocket, tiger, sunflower, oak tree, whale"
    if ":" in p:
        tail = p.split(":", 1)[1].strip()
        tail_clean = re.sub(r"\([^)]*\)\s*$", "", tail).strip(" .")
        if "," in tail_clean and not re.search(r"\b(?:vs\.?|versus)\b", tail_clean, flags=re.I):
            parts = [
                re.sub(r"^(?:and|or)\s+", "", item.strip(), flags=re.I).strip()
                for item in tail_clean.split(",")
                if item.strip()
            ]
            if 2 <= len(parts) <= 32 and all(len(x.split()) <= 6 for x in parts):
                k = num_outputs if num_outputs is not None else len(parts)
                return k, parts[:k]

    # Check "X vs Y" / "X versus Y" / "distinguish X from Y"
    m_vs = re.search(
        r"(?:distinguish(?:ing)?|between|classify(?:ing)?|separat(?:e|ing)|:)\s*([^.;:\n]+?)\s+(?:vs\.?|versus|from)\s+([^.;:\n]+)",
        p,
        flags=re.IGNORECASE,
    )
    if not m_vs:
        m_vs = re.search(
            r"([A-Za-z0-9 _\-/]+?)\s+(?:vs\.?|versus)\s+([A-Za-z0-9 _\-/]+)", p
        )
    if m_vs:
        lhs = re.sub(
            r"^(?:distinguish(?:ing)?|classify(?:ing)?|separat(?:e|ing)|detect(?:ing)?|between)\s+",
            "",
            m_vs.group(1).strip(" ,.:"),
            flags=re.IGNORECASE,
        ).strip(" ,.")
        rhs = re.sub(r"\([^)]*\)\s*$", "", m_vs.group(2)).strip(" ,.")
        inferred = [lhs, rhs]
        k = num_outputs if num_outputs is not None else 2
        if k == 2:
            return 2, inferred

    if slot == "rl":
        if "cartpole" in pl or "pendulum" in pl:
            k = num_outputs if num_outputs is not None else 2
            return k, ["push_left", "push_right"][:k]
        if "drone" in pl or "waypoint" in pl:
            k = num_outputs if num_outputs is not None else 4
            return k, ["thrust_north", "thrust_south", "thrust_east", "thrust_west"][:k]
        k = num_outputs if num_outputs is not None else 4
        return k, ["noop", "left_thruster", "main_engine", "right_thruster"][:k]

    default_k = {
        "vision": 2,
        "audio": 4,
        "text": 4,
        "timeseries": 4,
        "tabular": 2,
        "rl": 4,
        "fusion": 2,
    }.get(slot, 2)
    k = num_outputs if num_outputs is not None else default_k
    return k, [f"output_{i}" for i in range(k)]


def resolve_fusion_tower_blueprints(
    prompt: str,
    modalities: list[str] | None = None,
    preferred_slot_blueprints: dict[str, str] | None = None,
    size: str = "auto",
    target_params: int | None = None,
) -> dict[str, str]:
    mods = [m.strip().lower() for m in (modalities or []) if m.strip()]
    if not mods:
        mods = detect_fusion_modalities(prompt)
    if len(mods) < 2:
        for fallback in ("vision", "audio"):
            if fallback not in mods:
                mods.append(fallback)
            if len(mods) >= 2:
                break

    per_tower_budget = (target_params // max(len(mods), 1)) if target_params is not None else None
    tower_bps: dict[str, str] = {}
    for mod in mods:
        if mod not in FUSION_SUPPORTED_SLOTS:
            raise ValueError(
                f"Unsupported fusion tower modality {mod!r}. Supported: {FUSION_SUPPORTED_SLOTS}"
            )
        override = _infer_blueprint_override_from_prompt(
            prompt, mod, size=size, target_params=per_tower_budget
        )
        if override is not None:
            tower_bps[mod] = override
        elif (
            preferred_slot_blueprints
            and mod in preferred_slot_blueprints
            and preferred_slot_blueprints[mod] in BLUEPRINT_CLASSES
        ):
            tower_bps[mod] = preferred_slot_blueprints[mod]
        else:
            tower_bps[mod] = DEFAULT_SLOT_BLUEPRINT[mod]
    return tower_bps


def route_prompt(
    prompt: str,
    slot: str = "auto",
    blueprint_name: str | None = None,
    num_outputs: int | None = None,
    labels: list[str] | None = None,
    modalities: list[str] | None = None,
    preferred_slot_blueprints: dict[str, str] | None = None,
    size: str = "auto",
    target_params: int | None = None,
) -> BlueprintSpec:
    if modalities and len(modalities) >= 2 and slot == "auto" and blueprint_name is None:
        resolved_slot = "fusion"
    else:
        resolved_slot = _infer_slot_from_prompt(prompt) if slot == "auto" else slot

    if blueprint_name is not None:
        if blueprint_name not in BLUEPRINT_CLASSES:
            raise ValueError(
                f"Unknown blueprint {blueprint_name!r}. Valid: {sorted(BLUEPRINT_CLASSES)}"
            )
        resolved_slot = BLUEPRINT_CLASSES[blueprint_name][0]
    else:
        override = _infer_blueprint_override_from_prompt(
            prompt, resolved_slot, size=size, target_params=target_params
        )
        if override is not None:
            blueprint_name = override
        elif (
            preferred_slot_blueprints
            and resolved_slot in preferred_slot_blueprints
            and preferred_slot_blueprints[resolved_slot] in BLUEPRINT_CLASSES
        ):
            blueprint_name = preferred_slot_blueprints[resolved_slot]
        else:
            blueprint_name = DEFAULT_SLOT_BLUEPRINT[resolved_slot]

    k, resolved_labels = _infer_labels_and_outputs(
        prompt, resolved_slot, num_outputs, labels
    )
    if blueprint_name == "diffusion_unet_64":
        resolved_labels = ["rgb_64x64"]
    elif blueprint_name == "chat_lm_11m":
        k = 2048
        resolved_labels = ["bpe_2048_chat_vocab"]

    _, _, base_input_spec = BLUEPRINT_CLASSES[blueprint_name]
    input_spec = dict(base_input_spec)
    arch_kwargs: dict[str, Any] = {}

    if blueprint_name == "multimodal_fusion":
        tower_bps = resolve_fusion_tower_blueprints(
            prompt,
            modalities=modalities,
            preferred_slot_blueprints=preferred_slot_blueprints,
            size=size,
            target_params=target_params,
        )
        arch_kwargs = {"tower_blueprints": tower_bps}
        input_spec = {
            "type": "multimodal_fusion_cartridge",
            "modalities": list(tower_bps.keys()),
            "tower_blueprints": tower_bps,
            "tower_inputs": {
                mod: dict(BLUEPRINT_CLASSES[bp][2]) for mod, bp in tower_bps.items()
            },
            "calling_convention": "model(vision=..., audio=...) or model({'vision': ..., 'audio': ...})",
        }

    return BlueprintSpec(
        name=blueprint_name,
        slot=resolved_slot,
        num_outputs=k,
        labels=resolved_labels,
        input_spec=input_spec,
        arch_kwargs=arch_kwargs,
    )


def get_menu_catalog() -> list[dict[str, Any]]:
    """Return structured metadata (tier, slot, params, Theta tokens) across all stocked & supported blueprints."""
    from theta.tokenizer import ThetaTokenizer

    tok = ThetaTokenizer()
    catalog: list[dict[str, Any]] = []
    for bp_name, (slot, _, spec) in BLUEPRINT_CLASSES.items():
        default_out = 64 if slot == "embed" else (3 if slot == "diffusion" else (96 if slot == "tiny_lm" else (1 if slot == "lora" else 4)))
        mod = build_blueprint_model(bp_name, num_outputs=default_out)
        sd = mod.state_dict()
        n_params = sum(int(v.numel()) for v in sd.values() if torch.is_tensor(v))
        if slot == "fusion":
            n_tokens = 0
            for sub_m in mod.towers.values():
                w_sub, _, _ = tok.tokenize(sub_m.state_dict())
                n_tokens += int(w_sub.shape[0])
        else:
            w_tok, _, _ = tok.tokenize(sd)
            n_tokens = int(w_tok.shape[0])
        tier = spec.get("tier") or ("mini" if n_params >= 1_000_000 else "micro")
        catalog.append(
            {
                "blueprint": bp_name,
                "slot": slot,
                "tier": tier,
                "n_params": n_params,
                "n_theta_tokens": n_tokens,
                "input_type": spec.get("type", "tensor"),
            }
        )
    catalog.sort(key=lambda r: (0 if r["tier"] == "micro" else 1, r["slot"], r["n_params"]))
    return catalog


def format_menu_table() -> str:
    rows = get_menu_catalog()
    lines = [
        "Model Vending Machine (mvm) Unified Continuous Menu (50K -> 133M+ Params, W=1..256 Theta Windows)",
        "Unified pipeline: prompt + optional --params / --layers -> nearest anchor -> latent block slide + Theseus CKA",
        "=" * 102,
        f"{'Band':8s}  {'Slot':11s}  {'Blueprint':23s}  {'Params':>11s}  {'Theta Tok':>10s}  {'Input / Family'}",
        "-" * 102,
    ]
    for r in rows:
        lines.append(
            f"{r['tier'].upper():8s}  {r['slot']:11s}  {r['blueprint']:23s}  "
            f"{r['n_params']:11,d}  {r['n_theta_tokens']:10,d}  {r['input_type']}"
        )
    lines.append("-" * 102)
    lines.append(
        "Continuous Blueprint-Free Hugging Face AutoConfig Families (50K -> 133M+ via SlidingBlock + Theseus)"
    )
    lines.append(
        f"{'Family':11s}  {'Slot':10s}  {'Internal Anchors':25s}  {'AutoModel Class':34s}  {'Continuous Range'}"
    )
    lines.append("-" * 102)
    for fam, sl, anc, acls, cdesc in (
        ("vit", "vision", "hf_vit (1.8M) + hf_vit_small (25.3M)", "AutoModelForImageClassification", "100K - 60M+ (--params / --layers)"),
        ("convnextv2", "vision", "hf_convnextv2 (2.68M)", "AutoModelForImageClassification", "200K - 15M+ (--params / --morph-from vit)"),
        ("bert", "text", "hf_bert (3.82M)", "AutoModelForSequenceClassification", "400K - 20M+ (--params / --layers)"),
        ("whisper", "audio", "hf_whisper (3.46M)", "AutoModelForAudioClassification", "400K - 20M+ (--params / --layers)"),
        ("llama", "tiny_lm", "hf_llama (11M) + hf_llama_small (38.5M)", "AutoModelForCausalLM", "2M - 133M+ (--params / --layers)"),
    ):
        lines.append(f"{fam:11s}  {sl:10s}  {anc:25s}  {acls:34s}  {cdesc}")
    lines.append("-" * 102)
    lines.append(
        "Tips: pass --params (e.g. '600K', '8M', '50M') or --layers to synthesize any size along one continuous pipeline;"
    )
    lines.append(
        "      --hf-auto outputs pure transformers AutoModel directories (trust_remote_code=False) with zero mvm dependency."
    )
    return "\n".join(lines)
