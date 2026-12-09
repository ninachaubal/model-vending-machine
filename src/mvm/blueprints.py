from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from typing import Any, Sequence

import torch
import torch.nn as nn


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
    def __init__(self, dim: int, mlp_ratio: int = 2) -> None:
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=5, padding=2, groups=dim)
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
        {"type": "rgb_image", "shape": [3, 32, 32], "normalization": "cifar_rgb"},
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
}

DEFAULT_SLOT_BLUEPRINT: dict[str, str] = {
    "vision": "vision_convnext_pico",
    "audio": "audio_conv1d_ln",
    "text": "text_conv1d_ln",
    "timeseries": "timeseries_conv1d_ln",
    "tabular": "tabular_mlp_ln",
    "rl": "rl_policy_mlp",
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


def _infer_slot_from_prompt(prompt: str) -> str:
    p = prompt.lower()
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


def _infer_blueprint_override_from_prompt(prompt: str, slot: str) -> str | None:
    p = prompt.lower()
    if slot == "vision":
        if any(w in p for w in ("vit", "vision transformer", "attention", "patch")):
            return "vision_mini_vit"
        if "convnext" in p:
            return "vision_convnext_pico"
    return None


def _infer_labels_and_outputs(
    prompt: str,
    slot: str,
    num_outputs: int | None,
    labels: list[str] | None,
) -> tuple[int, list[str]]:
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
    }.get(slot, 2)
    k = num_outputs if num_outputs is not None else default_k
    return k, [f"output_{i}" for i in range(k)]


def route_prompt(
    prompt: str,
    slot: str = "auto",
    blueprint_name: str | None = None,
    num_outputs: int | None = None,
    labels: list[str] | None = None,
) -> BlueprintSpec:
    resolved_slot = _infer_slot_from_prompt(prompt) if slot == "auto" else slot
    if blueprint_name is not None:
        if blueprint_name not in BLUEPRINT_CLASSES:
            raise ValueError(
                f"Unknown blueprint {blueprint_name!r}. Valid: {sorted(BLUEPRINT_CLASSES)}"
            )
        resolved_slot = BLUEPRINT_CLASSES[blueprint_name][0]
    else:
        blueprint_name = (
            _infer_blueprint_override_from_prompt(prompt, resolved_slot)
            or DEFAULT_SLOT_BLUEPRINT[resolved_slot]
        )

    k, resolved_labels = _infer_labels_and_outputs(
        prompt, resolved_slot, num_outputs, labels
    )
    _, _, input_spec = BLUEPRINT_CLASSES[blueprint_name]
    return BlueprintSpec(
        name=blueprint_name,
        slot=resolved_slot,
        num_outputs=k,
        labels=resolved_labels,
        input_spec=dict(input_spec),
        arch_kwargs={},
    )
