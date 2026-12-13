from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from transformers import (
    AutoConfig,
    AutoModelForAudioClassification,
    AutoModelForCausalLM,
    AutoModelForImageClassification,
    AutoModelForSequenceClassification,
    BertConfig,
    BertForSequenceClassification,
    ConvNextV2Config,
    ConvNextV2ForImageClassification,
    LlamaConfig,
    LlamaForCausalLM,
    PretrainedConfig,
    PreTrainedTokenizerFast,
    ViTConfig,
    ViTForImageClassification,
    WhisperConfig,
    WhisperForAudioClassification,
)

from .blueprints import _infer_labels_and_outputs, _infer_slot_from_prompt

PROJECT_ROOT = Path(__file__).resolve().parents[2]
BUNDLED_BPE_PATH = PROJECT_ROOT / "assets" / "chat_lm_11m_bpe.json"

HF_SUPPORTED_FAMILIES: tuple[str, ...] = (
    "vit",
    "convnextv2",
    "bert",
    "whisper",
    "llama",
)

HF_FAMILY_TO_ANCHOR_BLUEPRINT: dict[str, str] = {
    "vit": "hf_vit",
    "convnextv2": "hf_convnextv2",
    "bert": "hf_bert",
    "whisper": "hf_whisper",
    "llama": "hf_llama",
}

HF_SMALL_FAMILY_TO_ANCHOR_BLUEPRINT: dict[str, str] = {
    "vit": "hf_vit_small",
    "llama": "hf_llama_small",
}

ANCHOR_BLUEPRINT_TO_HF_FAMILY: dict[str, str] = {
    **{v: k for k, v in HF_FAMILY_TO_ANCHOR_BLUEPRINT.items()},
    **{v: k for k, v in HF_SMALL_FAMILY_TO_ANCHOR_BLUEPRINT.items()},
}

HF_FAMILY_SLOT: dict[str, str] = {
    "vit": "vision",
    "convnextv2": "vision",
    "bert": "text",
    "whisper": "audio",
    "llama": "tiny_lm",
}

HF_FAMILY_AUTO_CLASS_NAME: dict[str, str] = {
    "vit": "AutoModelForImageClassification",
    "convnextv2": "AutoModelForImageClassification",
    "bert": "AutoModelForSequenceClassification",
    "whisper": "AutoModelForAudioClassification",
    "llama": "AutoModelForCausalLM",
}


@dataclass
class PlannedAutoConfig:
    family: str
    guide_family: str
    anchor_blueprint: str
    slot: str
    tier: str
    auto_class_name: str
    num_outputs: int
    labels: list[str]
    target_config: PretrainedConfig
    guide_config: PretrainedConfig
    needs_morph: bool
    sliding_window_blocks: bool = False
    anchor_num_layers: int | None = None
    requested_params: int | None = None
    requested_layers: int | None = None
    requested_hidden_size: int | None = None
    input_spec: dict[str, Any] = field(default_factory=dict)

    def to_metadata_dict(self) -> dict[str, Any]:
        return {
            "hf_native": True,
            "trust_remote_code": False,
            "hf_family": self.family,
            "guide_family": self.guide_family,
            "anchor_blueprint": self.anchor_blueprint,
            "tier": self.tier,
            "sliding_window_blocks": self.sliding_window_blocks,
            "auto_class": self.auto_class_name,
            "slot": self.slot,
            "num_outputs": self.num_outputs,
            "labels": self.labels,
            "needs_morph": self.needs_morph,
            "requested_params": self.requested_params,
            "requested_layers": self.requested_layers,
            "requested_hidden_size": self.requested_hidden_size,
            "input_spec": self.input_spec,
        }


def parse_param_budget(spec: str | int | float | None) -> int | None:
    """Parse human parameter strings like '1.2M', '850K', '15M', '0.01B', or '2500000'."""
    if spec is None:
        return None
    if isinstance(spec, (int, float)):
        val = int(round(float(spec)))
        return val if val > 0 else None
    raw = str(spec).strip().lower().replace(",", "").replace("_", "")
    if not raw:
        return None
    m = re.fullmatch(r"([0-9]*\.?[0-9]+)\s*([kmb])?(?:[- ]?params?|-?parameters?)?", raw)
    if not m:
        raise ValueError(
            f"Could not parse --params budget {spec!r}; expected e.g. '900K', '2.5M', or '14M'."
        )
    num = float(m.group(1))
    mult = {"k": 1_000.0, "m": 1_000_000.0, "b": 1_000_000_000.0}.get(m.group(2) or "", 1.0)
    out = int(round(num * mult))
    return out if out > 0 else None


def extract_topology_hints_from_prompt(
    prompt: str,
) -> tuple[int | None, int | None, int | None]:
    """Extract optional (target_params, target_layers, target_hidden_size) from prompt text."""
    p = prompt.lower()
    # Ignore well-known base LLM names like Qwen3-1.7B, Gemma-4-31B, Qwen4-35B, Inkling-2-Mini when parsing target net budget
    p_clean = re.sub(
        r"\b(?:qwen\d*[- ]?\d+(?:\.\d+)?b(?:-a\d+b)?|gemma[- ]?\d*[- ]?\d+b|theta[- ]?\d+b|inkling[- ]?\d*(?:[- ]?mini)?)\b",
        "",
        p,
    )

    target_params: int | None = None
    m_p = re.search(
        r"\b([0-9]+(?:\.[0-9]+)?)\s*([km])\s*(?:[- ]?(?:param|parameter|parameters|net|network|model|llm|lm|classifier|transformer|vit|bert|llama|whisper|convnext|conversational|vision|text|audio))\b",
        p_clean,
    )
    if m_p:
        num = float(m_p.group(1))
        mult = 1_000_000.0 if m_p.group(2) == "m" else 1_000.0
        cand = int(round(num * mult))
        if 50_000 <= cand <= 250_000_000:
            target_params = cand

    target_layers: int | None = None
    m_l = re.search(r"\b(\d{1,2})\s*[- ]?\s*layers?\b", p_clean)
    if m_l:
        lv = int(m_l.group(1))
        if 1 <= lv <= 24:
            target_layers = lv

    target_hidden: int | None = None
    m_h = re.search(
        r"\b(?:hidden[-_ ]size|d_model|width|dim|d)\s*[=:]?\s*(\d{2,4})\b", p_clean
    )
    if m_h:
        hv = int(m_h.group(1))
        if 32 <= hv <= 2048:
            target_hidden = hv

    return target_params, target_layers, target_hidden


def prompt_requests_small_tier(prompt: str) -> bool:
    p = prompt.lower()
    p_clean = re.sub(
        r"\b(?:qwen\d*[- ]?\d+(?:\.\d+)?b(?:-a\d+b)?|gemma[- ]?\d*[- ]?\d+b|theta[- ]?\d+b)\b",
        "",
        p,
    )
    if any(
        cue in p_clean
        for cue in (
            "small-tier",
            "small tier",
            "vit-small",
            "vit_small",
            "llama-small",
            "llama_small",
            "sliding-window",
            "sliding window",
        )
    ):
        return True
    m = re.search(r"\b(\d{2,3}(?:\.\d+)?)\s*m\b", p_clean)
    if m and float(m.group(1)) >= 20.0:
        return True
    return False


def prompt_requests_hf_auto(prompt: str) -> bool:
    p = prompt.lower()
    if any(w in p for w in ("lora", "peft", "adapter", "multimodal", "multi-modal", "trimodal", "miniclip", "diffusion", "lunarlander")):
        return False
    p_hint, _, _ = extract_topology_hints_from_prompt(prompt)
    if p_hint is not None and p_hint >= 15_000_000:
        return True
    if "llama" in p and "mini-llama" not in p and "llamachat" not in p:
        return True
    return prompt_requests_small_tier(prompt) or any(
        cue in p
        for cue in (
            "huggingface",
            "hugging face",
            "autoconfig",
            "automodel",
            "from_pretrained",
            "blueprint-free",
            "without blueprint",
            "no blueprint",
            "theseus",
            "bert",
            "whisper",
            "convnextv2",
            "convnext-v2",
        )
    )


def build_anchor_hf_config(
    family: str,
    num_outputs: int = 4,
    labels: list[str] | None = None,
    size: str = "mini",
) -> PretrainedConfig:
    fam = family.lower().strip()
    id2label, label2id = _build_label_maps(num_outputs, labels)
    use_small = size == "small"

    if fam == "vit":
        if use_small:
            return ViTConfig(
                image_size=32,
                patch_size=4,
                num_channels=3,
                hidden_size=512,
                num_hidden_layers=8,
                num_attention_heads=8,
                intermediate_size=2048,
                hidden_act="gelu",
                layer_norm_eps=1e-12,
                num_labels=num_outputs,
                id2label=id2label,
                label2id=label2id,
            )
        return ViTConfig(
            image_size=32,
            patch_size=4,
            num_channels=3,
            hidden_size=192,
            num_hidden_layers=4,
            num_attention_heads=6,
            intermediate_size=768,
            hidden_act="gelu",
            layer_norm_eps=1e-12,
            num_labels=num_outputs,
            id2label=id2label,
            label2id=label2id,
        )
    if fam == "convnextv2":
        return ConvNextV2Config(
            image_size=32,
            num_channels=3,
            patch_size=2,
            num_stages=3,
            hidden_sizes=[64, 128, 256],
            depths=[2, 2, 4],
            num_labels=num_outputs,
            id2label=id2label,
            label2id=label2id,
        )
    if fam == "bert":
        return BertConfig(
            vocab_size=2048,
            hidden_size=256,
            num_hidden_layers=4,
            num_attention_heads=4,
            intermediate_size=1024,
            max_position_embeddings=256,
            type_vocab_size=2,
            pad_token_id=None,
            classifier_dropout=0.0,
            hidden_dropout_prob=0.0,
            attention_probs_dropout_prob=0.0,
            num_labels=num_outputs,
            id2label=id2label,
            label2id=label2id,
        )
    if fam == "whisper":
        return WhisperConfig(
            num_mel_bins=32,
            max_source_positions=32,
            d_model=256,
            encoder_layers=4,
            encoder_attention_heads=4,
            encoder_ffn_dim=1024,
            classifier_proj_size=256,
            decoder_layers=1,
            decoder_attention_heads=4,
            decoder_ffn_dim=512,
            num_labels=num_outputs,
            id2label=id2label,
            label2id=label2id,
        )
    if fam == "llama":
        if use_small:
            return LlamaConfig(
                vocab_size=2048,
                hidden_size=768,
                intermediate_size=1536,
                num_hidden_layers=6,
                num_attention_heads=12,
                num_key_value_heads=12,
                max_position_embeddings=256,
                rms_norm_eps=1e-6,
                rope_theta=10000.0,
                tie_word_embeddings=False,
                bos_token_id=0,
                eos_token_id=0,
                pad_token_id=0,
            )
        return LlamaConfig(
            vocab_size=2048,
            hidden_size=512,
            intermediate_size=768,
            num_hidden_layers=4,
            num_attention_heads=8,
            num_key_value_heads=8,
            max_position_embeddings=256,
            rms_norm_eps=1e-6,
            rope_theta=10000.0,
            tie_word_embeddings=False,
            bos_token_id=0,
            eos_token_id=0,
            pad_token_id=0,
        )
    raise ValueError(
        f"Unsupported Hugging Face AutoConfig family {family!r}. Supported: {HF_SUPPORTED_FAMILIES}"
    )


def _build_label_maps(
    num_outputs: int,
    labels: list[str] | None,
) -> tuple[dict[int, str], dict[str, int]]:
    clean = list(labels or [])
    while len(clean) < num_outputs:
        clean.append(f"LABEL_{len(clean)}")
    clean = clean[:num_outputs]
    used: set[str] = set()
    deduped: list[str] = []
    for idx, lbl in enumerate(clean):
        cand = str(lbl).strip() or f"LABEL_{idx}"
        if cand in used:
            cand = f"{cand}_{idx}"
        used.add(cand)
        deduped.append(cand)
    id2label = {i: deduped[i] for i in range(num_outputs)}
    label2id = {deduped[i]: i for i in range(num_outputs)}
    return id2label, label2id


def _choose_num_heads(hidden_size: int, preferred_head_dim: int = 64) -> int:
    for hd in (preferred_head_dim, 48, 32, 24, 16, 64, 8):
        if hidden_size >= hd and hidden_size % hd == 0:
            heads = hidden_size // hd
            if heads >= 2 and (hd % 2 == 0):
                return heads
    for heads in (8, 6, 4, 2, 1):
        if hidden_size % heads == 0 and ((hidden_size // heads) % 2 == 0):
            return heads
    return 1


def estimate_config_params(config: PretrainedConfig) -> int:
    """Return exact floating-point parameter count of a stock HF config on meta device (zero RAM)."""
    with torch.device("meta"):
        model = instantiate_hf_model(config)
        return sum(int(p.numel()) for p in model.parameters())


def solve_family_topology(
    family: str,
    *,
    num_outputs: int,
    labels: list[str] | None = None,
    target_params: int | None = None,
    target_layers: int | None = None,
    target_hidden_size: int | None = None,
    size: str = "mini",
) -> PretrainedConfig:
    """Solve for a valid stock Hugging Face PretrainedConfig matching arbitrary user constraints."""
    fam = family.lower().strip()
    anchor = build_anchor_hf_config(fam, num_outputs=num_outputs, labels=labels, size=size)
    if target_params is None and target_layers is None and target_hidden_size is None:
        return anchor

    id2label, label2id = _build_label_maps(num_outputs, labels)

    if fam == "convnextv2":
        return _solve_convnextv2_topology(
            num_outputs=num_outputs,
            id2label=id2label,
            label2id=label2id,
            target_params=target_params,
            target_layers=target_layers,
            target_hidden_size=target_hidden_size,
        )

    anchor_l = int(
        anchor.encoder_layers if fam == "whisper" else anchor.num_hidden_layers
    )
    anchor_d = int(anchor.d_model if fam == "whisper" else anchor.hidden_size)
    anchor_heads = int(
        anchor.encoder_attention_heads
        if fam == "whisper"
        else anchor.num_attention_heads
    )
    anchor_inter = int(
        anchor.encoder_ffn_dim if fam == "whisper" else anchor.intermediate_size
    )

    layer_grid = (
        [int(target_layers)]
        if target_layers is not None
        else [1, 2, 3, 4, 5, 6, 8, 10, 12, 14, 16]
    )
    if target_hidden_size is not None:
        rem = int(target_hidden_size) % 16
        d_aligned = max(32, int(target_hidden_size) - rem)
        width_grid = [d_aligned]
    else:
        width_grid = [
            64, 96, 128, 160, 192, 224, 256, 288, 320, 384, 448, 512, 576, 640, 768, 896, 1024
        ]

    mlp_mults = [1.5, 2.0, 3.0, 4.0] if fam == "llama" else ([3.0, 4.0] if target_params is not None else [4.0])
    if fam == "llama" and target_params is None:
        mlp_mults = [2.0 if size == "small" else 1.5]

    best_cfg: PretrainedConfig | None = None
    best_score = float("inf")

    for l_cand in layer_grid:
        for d_cand in width_grid:
            if d_cand == anchor_d:
                n_heads = anchor_heads
            else:
                pref_hd = (
                    64
                    if (fam in ("llama", "bert", "whisper") or size == "small")
                    else 32
                )
                n_heads = _choose_num_heads(d_cand, preferred_head_dim=pref_hd)
            if (d_cand // n_heads) % 2 != 0:
                continue
            for mult in mlp_mults:
                inter = int(round((d_cand * mult) / 32.0)) * 32
                inter = max(inter, d_cand)
                if fam == "vit":
                    cfg = ViTConfig(
                        image_size=32,
                        patch_size=4,
                        num_channels=3,
                        hidden_size=d_cand,
                        num_hidden_layers=l_cand,
                        num_attention_heads=n_heads,
                        intermediate_size=inter,
                        hidden_act="gelu",
                        layer_norm_eps=1e-12,
                        num_labels=num_outputs,
                        id2label=id2label,
                        label2id=label2id,
                    )
                elif fam == "bert":
                    cfg = BertConfig(
                        vocab_size=2048,
                        hidden_size=d_cand,
                        num_hidden_layers=l_cand,
                        num_attention_heads=n_heads,
                        intermediate_size=inter,
                        max_position_embeddings=256,
                        type_vocab_size=2,
                        pad_token_id=None,
                        classifier_dropout=0.0,
                        hidden_dropout_prob=0.0,
                        attention_probs_dropout_prob=0.0,
                        num_labels=num_outputs,
                        id2label=id2label,
                        label2id=label2id,
                    )
                elif fam == "whisper":
                    cfg = WhisperConfig(
                        num_mel_bins=32,
                        max_source_positions=32,
                        d_model=d_cand,
                        encoder_layers=l_cand,
                        encoder_attention_heads=n_heads,
                        encoder_ffn_dim=inter,
                        classifier_proj_size=256,
                        decoder_layers=1,
                        decoder_attention_heads=max(2, n_heads),
                        decoder_ffn_dim=max(256, d_cand * 2),
                        num_labels=num_outputs,
                        id2label=id2label,
                        label2id=label2id,
                    )
                elif fam == "llama":
                    cfg = LlamaConfig(
                        vocab_size=2048,
                        hidden_size=d_cand,
                        intermediate_size=inter,
                        num_hidden_layers=l_cand,
                        num_attention_heads=n_heads,
                        num_key_value_heads=n_heads,
                        max_position_embeddings=256,
                        rms_norm_eps=1e-6,
                        rope_theta=10000.0,
                        tie_word_embeddings=False,
                        bos_token_id=0,
                        eos_token_id=0,
                        pad_token_id=0,
                    )
                else:
                    raise ValueError(f"Unexpected family {fam}")

                n_p = estimate_config_params(cfg)
                if target_params is not None:
                    rel_err = abs(math.log(max(n_p, 1) / float(target_params)))
                    aspect_pen = 0.015 * abs(math.log((d_cand / max(l_cand, 1)) / (anchor_d / anchor_l)))
                    block_bonus = -0.025 if (size == "small" and d_cand == anchor_d and inter == anchor_inter) else 0.0
                    score = rel_err + aspect_pen + block_bonus
                else:
                    d_target = target_hidden_size if target_hidden_size is not None else anchor_d
                    l_target = target_layers if target_layers is not None else anchor_l
                    score = abs(d_cand - d_target) / max(anchor_d, 1) + abs(l_cand - l_target)

                if score < best_score:
                    best_score = score
                    best_cfg = cfg

    assert best_cfg is not None
    return best_cfg


def _solve_convnextv2_topology(
    *,
    num_outputs: int,
    id2label: dict[int, str],
    label2id: dict[str, int],
    target_params: int | None,
    target_layers: int | None,
    target_hidden_size: int | None,
) -> ConvNextV2Config:
    depth_patterns = [
        [1, 1, 1],
        [1, 1, 2],
        [1, 2, 2],
        [2, 2, 2],
        [2, 2, 3],
        [2, 2, 4],
        [2, 3, 4],
        [3, 3, 4],
        [3, 3, 6],
        [3, 4, 7],
    ]
    if target_layers is not None:
        tot = max(3, int(target_layers))
        d1 = max(1, tot // 4)
        d2 = max(1, (tot - d1) // 3)
        d3 = max(1, tot - d1 - d2)
        depth_patterns = [[d1, d2, d3]]

    base_c_grid = [24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160]
    if target_hidden_size is not None:
        # Interpret target_hidden_size on ConvNeXtV2 as final-stage width (4 * c)
        c_est = max(16, (int(target_hidden_size) // 4 // 8) * 8)
        base_c_grid = [c_est]

    best_cfg: ConvNextV2Config | None = None
    best_score = float("inf")
    for depths in depth_patterns:
        for c0 in base_c_grid:
            widths = [c0, c0 * 2, c0 * 4]
            cfg = ConvNextV2Config(
                image_size=32,
                num_channels=3,
                patch_size=2,
                num_stages=3,
                hidden_sizes=widths,
                depths=depths,
                num_labels=num_outputs,
                id2label=id2label,
                label2id=label2id,
            )
            n_p = estimate_config_params(cfg)
            if target_params is not None:
                score = abs(math.log(max(n_p, 1) / float(target_params)))
            else:
                score = abs(sum(depths) - (target_layers or 8)) + abs(widths[-1] - (target_hidden_size or 256)) / 256.0
            if score < best_score:
                best_score = score
                best_cfg = cfg
    assert best_cfg is not None
    return best_cfg


def infer_hf_family(
    prompt: str,
    slot: str = "auto",
    arch: str = "auto",
) -> str:
    if arch and arch.lower() != "auto":
        norm = arch.lower().strip().replace("-", "").replace("_", "")
        alias = {
            "vit": "vit",
            "visiontransformer": "vit",
            "convnext": "convnextv2",
            "convnextv2": "convnextv2",
            "cnn": "convnextv2",
            "bert": "bert",
            "whisper": "whisper",
            "audio": "whisper",
            "llama": "llama",
            "causallm": "llama",
            "llm": "llama",
        }.get(norm)
        if alias is None:
            raise ValueError(
                f"Unknown --arch {arch!r}. Supported: auto, {', '.join(HF_SUPPORTED_FAMILIES)}"
            )
        return alias

    p = prompt.lower()
    if any(w in p for w in ("convnext", "convnet", "cnn", "depthwise conv")):
        return "convnextv2"
    if "bert" in p:
        return "bert"
    if "whisper" in p:
        return "whisper"
    if "llama" in p:
        return "llama"
    if "vit" in p or "vision transformer" in p:
        return "vit"

    resolved_slot = _infer_slot_from_prompt(prompt) if slot == "auto" else slot
    if resolved_slot == "text":
        return "bert"
    if resolved_slot == "audio":
        return "whisper"
    if resolved_slot == "tiny_lm":
        return "llama"
    if resolved_slot == "vision":
        return "vit"
    raise ValueError(
        f"Native Hugging Face AutoConfig synthesis currently supports vision (vit, convnextv2), "
        f"text (bert), audio (whisper), and causal LLM (llama); got slot={resolved_slot!r}."
    )


def configs_have_same_topology(a: PretrainedConfig, b: PretrainedConfig) -> bool:
    if a.model_type != b.model_type:
        return False
    mt = a.model_type
    if mt in ("vit", "bert", "llama"):
        return (
            int(a.hidden_size) == int(b.hidden_size)
            and int(a.num_hidden_layers) == int(b.num_hidden_layers)
            and int(a.num_attention_heads) == int(b.num_attention_heads)
            and int(a.intermediate_size) == int(b.intermediate_size)
        )
    if mt == "whisper":
        return (
            int(a.d_model) == int(b.d_model)
            and int(a.encoder_layers) == int(b.encoder_layers)
            and int(a.encoder_attention_heads) == int(b.encoder_attention_heads)
            and int(a.encoder_ffn_dim) == int(b.encoder_ffn_dim)
        )
    if mt == "convnextv2":
        return list(a.hidden_sizes) == list(b.hidden_sizes) and list(a.depths) == list(b.depths)
    return False


def describe_config_topology(config: PretrainedConfig) -> dict[str, Any]:
    mt = config.model_type
    if mt in ("vit", "bert", "llama"):
        return {
            "model_type": mt,
            "layers": int(config.num_hidden_layers),
            "hidden_size": int(config.hidden_size),
            "num_attention_heads": int(config.num_attention_heads),
            "intermediate_size": int(config.intermediate_size),
        }
    if mt == "whisper":
        return {
            "model_type": mt,
            "layers": int(config.encoder_layers),
            "hidden_size": int(config.d_model),
            "num_attention_heads": int(config.encoder_attention_heads),
            "intermediate_size": int(config.encoder_ffn_dim),
        }
    if mt == "convnextv2":
        return {
            "model_type": mt,
            "layers": int(sum(config.depths)),
            "depths": list(config.depths),
            "hidden_sizes": list(config.hidden_sizes),
            "hidden_size": int(config.hidden_sizes[-1]),
        }
    return {"model_type": mt}


def configs_share_repeater_block_shape(a: PretrainedConfig, b: PretrainedConfig) -> bool:
    """Return True when `a` and `b` share identical per-layer block widths/heads (differing only in layer count)."""
    if a.model_type != b.model_type:
        return False
    if a.model_type in ("vit", "bert", "llama"):
        return (
            int(a.hidden_size) == int(b.hidden_size)
            and int(a.num_attention_heads) == int(b.num_attention_heads)
            and int(a.intermediate_size) == int(b.intermediate_size)
        )
    return False


def plan_autoconfig(
    prompt: str,
    *,
    slot: str = "auto",
    size: str = "auto",
    arch: str = "auto",
    morph_from: str | None = None,
    num_outputs: int | None = None,
    labels: list[str] | None = None,
    params: str | int | float | None = None,
    layers: int | None = None,
    hidden_size: int | None = None,
) -> PlannedAutoConfig:
    family = infer_hf_family(prompt, slot=slot, arch=arch)
    guide_family = (
        infer_hf_family(prompt, slot=HF_FAMILY_SLOT[family], arch=morph_from)
        if morph_from
        else family
    )
    if HF_FAMILY_SLOT[guide_family] != HF_FAMILY_SLOT[family]:
        raise ValueError(
            f"Cannot morph across incompatible modality slots: guide={guide_family!r} "
            f"({HF_FAMILY_SLOT[guide_family]}) -> target={family!r} ({HF_FAMILY_SLOT[family]})."
        )

    fam_slot = HF_FAMILY_SLOT[family]
    if family == "llama":
        k = 2048
        resolved_labels = ["bpe_2048_chat_vocab"]
    else:
        k, resolved_labels = _infer_labels_and_outputs(
            prompt, fam_slot, num_outputs, labels
        )

    p_hint, l_hint, h_hint = extract_topology_hints_from_prompt(prompt)
    req_params = parse_param_budget(params) if params is not None else p_hint
    req_layers = int(layers) if layers is not None else l_hint
    req_hidden = int(hidden_size) if hidden_size is not None else h_hint

    # Continuous tierless anchor selection across all stocked internal anchors (50K -> 133M+)
    has_small_guide = guide_family in HF_SMALL_FAMILY_TO_ANCHOR_BLUEPRINT
    if size in ("micro", "compact", "mini"):
        candidate_scales = ["mini"]
    elif size == "small":
        candidate_scales = ["small"] if has_small_guide else ["mini"]
    elif not has_small_guide:
        candidate_scales = ["mini"]
    elif req_params is not None:
        candidate_scales = ["mini", "small"]
    elif prompt_requests_small_tier(prompt):
        candidate_scales = ["small"]
    elif req_hidden is not None:
        d_mini = int(build_anchor_hf_config(guide_family, size="mini").hidden_size)
        d_small = int(build_anchor_hf_config(guide_family, size="small").hidden_size)
        candidate_scales = (
            ["small"]
            if abs(math.log(max(req_hidden, 1) / d_small)) < abs(math.log(max(req_hidden, 1) / d_mini))
            else ["mini"]
        )
    elif req_layers is not None and req_layers >= 6 and guide_family == family:
        candidate_scales = ["small"]
    else:
        candidate_scales = ["mini"]

    best_choice: tuple[float, str, PretrainedConfig, PretrainedConfig] | None = None
    for sc in candidate_scales:
        anc_c = build_anchor_hf_config(
            guide_family, num_outputs=k, labels=resolved_labels, size=sc
        )
        tgt_sc = sc if (sc == "small" and family in HF_SMALL_FAMILY_TO_ANCHOR_BLUEPRINT) else "mini"
        tgt_c = solve_family_topology(
            family,
            num_outputs=k,
            labels=resolved_labels,
            target_params=req_params,
            target_layers=req_layers,
            target_hidden_size=req_hidden,
            size=tgt_sc,
        )
        n_anc = estimate_config_params(anc_c)
        n_tgt = estimate_config_params(tgt_c)
        zero_morph = (guide_family == family) and (
            configs_have_same_topology(anc_c, tgt_c)
            or (sc == "small" and configs_share_repeater_block_shape(anc_c, tgt_c))
        )
        p_err = (
            abs(math.log(max(n_tgt, 1) / float(req_params)))
            if req_params is not None
            else 0.0
        )
        a_dist = (
            0.0
            if zero_morph
            else 0.35 * abs(math.log(max(n_tgt, 1) / float(max(n_anc, 1))))
        )
        cost = p_err + a_dist + (-0.04 if zero_morph else 0.0)
        if best_choice is None or cost < best_choice[0]:
            best_choice = (cost, sc, anc_c, tgt_c)

    assert best_choice is not None
    _, eff_tier, anchor_cfg, target_cfg = best_choice
    use_small_anchor = eff_tier == "small"
    anchor_bp = (
        HF_SMALL_FAMILY_TO_ANCHOR_BLUEPRINT[guide_family]
        if use_small_anchor
        else HF_FAMILY_TO_ANCHOR_BLUEPRINT[guide_family]
    )

    anchor_layers = int(
        anchor_cfg.encoder_layers
        if anchor_cfg.model_type == "whisper"
        else (
            sum(anchor_cfg.depths)
            if anchor_cfg.model_type == "convnextv2"
            else anchor_cfg.num_hidden_layers
        )
    )
    # Sliding-window small-tier anchors can synthesize arbitrary layer counts L directly in latent space!
    if (
        use_small_anchor
        and guide_family == family
        and configs_share_repeater_block_shape(anchor_cfg, target_cfg)
    ):
        guide_cfg = target_cfg
        needs_morph = False
        sliding_blocks = True
    else:
        guide_cfg = anchor_cfg
        needs_morph = (guide_family != family) or (
            not configs_have_same_topology(guide_cfg, target_cfg)
        )
        sliding_blocks = use_small_anchor

    input_spec = _build_hf_input_spec(family)
    return PlannedAutoConfig(
        family=family,
        guide_family=guide_family,
        anchor_blueprint=anchor_bp,
        slot=fam_slot,
        tier=eff_tier,
        auto_class_name=HF_FAMILY_AUTO_CLASS_NAME[family],
        num_outputs=k,
        labels=resolved_labels,
        target_config=target_cfg,
        guide_config=guide_cfg,
        needs_morph=needs_morph,
        sliding_window_blocks=sliding_blocks,
        anchor_num_layers=anchor_layers,
        requested_params=req_params,
        requested_layers=req_layers,
        requested_hidden_size=req_hidden,
        input_spec=input_spec,
    )


def _build_hf_input_spec(family: str) -> dict[str, Any]:
    if family in ("vit", "convnextv2"):
        return {
            "type": "hf_image_classification",
            "kwarg": "pixel_values",
            "shape": [3, 32, 32],
            "normalization": "cifar_rgb",
            "auto_class": "AutoModelForImageClassification",
        }
    if family == "bert":
        return {
            "type": "hf_sequence_classification",
            "kwarg": "input_ids",
            "vocab_size": 2048,
            "max_length": 64,
            "auto_class": "AutoModelForSequenceClassification",
            "auto_tokenizer": "AutoTokenizer",
        }
    if family == "whisper":
        return {
            "type": "hf_audio_classification",
            "kwarg": "input_features",
            "shape": [32, 64],
            "sample_rate_hz": 16000,
            "auto_class": "AutoModelForAudioClassification",
        }
    if family == "llama":
        return {
            "type": "hf_causal_lm",
            "kwarg": "input_ids",
            "vocab_size": 2048,
            "max_length": 256,
            "auto_class": "AutoModelForCausalLM",
            "auto_tokenizer": "AutoTokenizer",
        }
    return {"type": "hf_model"}


def instantiate_hf_model(config: PretrainedConfig) -> nn.Module:
    mt = config.model_type
    if mt == "vit":
        return ViTForImageClassification(config)
    if mt == "convnextv2":
        return ConvNextV2ForImageClassification(config)
    if mt == "bert":
        return BertForSequenceClassification(config)
    if mt == "whisper":
        return WhisperForAudioClassification(config)
    if mt == "llama":
        return LlamaForCausalLM(config)
    raise ValueError(f"Unsupported PretrainedConfig model_type={mt!r}")


def build_bundled_hf_tokenizer(family: str = "llama") -> PreTrainedTokenizerFast:
    """Build an offline PreTrainedTokenizerFast from assets/chat_lm_11m_bpe.json (vocab_size=2048)."""
    from tokenizers import Tokenizer
    from tokenizers.processors import TemplateProcessing

    tok_obj = Tokenizer.from_file(str(BUNDLED_BPE_PATH))
    if family == "bert":
        tok_obj.post_processor = TemplateProcessing(
            single="<|endofturn|> $A",
            pair="<|endofturn|> $A <|endofturn|> $B",
            special_tokens=[("<|endofturn|>", 0)],
        )
        return PreTrainedTokenizerFast(
            tokenizer_object=tok_obj,
            cls_token="<|endofturn|>",
            sep_token="<|endofturn|>",
            pad_token="<|endofturn|>",
            unk_token="<|endofturn|>",
            eos_token="<|endofturn|>",
            padding_side="right",
            model_max_length=128,
        )
    return PreTrainedTokenizerFast(
        tokenizer_object=tok_obj,
        bos_token="<|endofturn|>",
        eos_token="<|endofturn|>",
        pad_token="<|endofturn|>",
        unk_token="<|endofturn|>",
        padding_side="left",
        model_max_length=256,
    )


def save_hf_companion_artifacts(out_dir: Path, family: str) -> dict[str, str]:
    """Write standard Hugging Face tokenizer / preprocessor files so AutoTokenizer/AutoImageProcessor work natively."""
    out_dir.mkdir(parents=True, exist_ok=True)
    written: dict[str, str] = {}
    if family in ("bert", "llama"):
        tok = build_bundled_hf_tokenizer(family=family)
        tok.save_pretrained(out_dir)
        written["tokenizer_json"] = str(out_dir / "tokenizer.json")
        written["tokenizer_config"] = str(out_dir / "tokenizer_config.json")
    elif family in ("vit", "convnextv2"):
        proc_cls = "ViTImageProcessor" if family == "vit" else "ConvNextImageProcessor"
        payload = {
            "do_normalize": True,
            "do_rescale": True,
            "do_resize": True,
            "image_mean": [0.4914, 0.4822, 0.4465],
            "image_std": [0.2470, 0.2435, 0.2616],
            "image_processor_type": proc_cls,
            "rescale_factor": 1.0 / 255.0,
            "size": {"height": 32, "width": 32} if family == "vit" else {"shortest_edge": 32},
        }
        p_path = out_dir / "preprocessor_config.json"
        p_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        written["preprocessor_config"] = str(p_path)
    elif family == "whisper":
        payload = {
            "chunk_length": 4,
            "feature_extractor_type": "WhisperFeatureExtractor",
            "feature_size": 32,
            "hop_length": 160,
            "n_fft": 512,
            "n_samples": 10240,
            "nb_max_frames": 64,
            "padding_side": "right",
            "padding_value": 0.0,
            "return_attention_mask": False,
            "sampling_rate": 16000,
        }
        p_path = out_dir / "preprocessor_config.json"
        p_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        written["preprocessor_config"] = str(p_path)
    return written


def load_hf_auto_dir(model_dir: str | Path) -> tuple[nn.Module, dict[str, Any]]:
    """Load a vended Hugging Face AutoConfig directory strictly with trust_remote_code=False."""
    directory = Path(model_dir)
    hf_cfg = AutoConfig.from_pretrained(directory, trust_remote_code=False)
    mt = hf_cfg.model_type
    if mt in ("vit", "convnextv2"):
        model = AutoModelForImageClassification.from_pretrained(
            directory, config=hf_cfg, trust_remote_code=False
        )
    elif mt == "bert":
        model = AutoModelForSequenceClassification.from_pretrained(
            directory, config=hf_cfg, trust_remote_code=False
        )
    elif mt == "whisper":
        model = AutoModelForAudioClassification.from_pretrained(
            directory, config=hf_cfg, trust_remote_code=False
        )
    elif mt == "llama":
        model = AutoModelForCausalLM.from_pretrained(
            directory, config=hf_cfg, trust_remote_code=False
        )
    else:
        raise ValueError(f"Unsupported Hugging Face model_type {mt!r} in {directory}")

    raw_cfg = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    meta_path = directory / "mvm_metadata.json"
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    else:
        meta = raw_cfg
    return model.eval(), meta


def convert_minillama11m_sd_to_hf_llama(
    sd: dict[str, torch.Tensor],
    num_heads: int = 8,
) -> dict[str, torch.Tensor]:
    """Convert interleaved-RoPE MiniLlamaChat11M state_dict to bit-identical HF LlamaForCausalLM state_dict."""
    converted: dict[str, torch.Tensor] = {}
    for k, v in sd.items():
        t = v.detach().cpu().clone()
        if k.endswith(("self_attn.q_proj.weight", "self_attn.k_proj.weight")):
            d_out, d_in = t.shape
            head_dim = d_out // num_heads
            perm = torch.cat(
                [torch.arange(0, head_dim, 2), torch.arange(1, head_dim, 2)]
            )
            t = t.view(num_heads, head_dim, d_in)[:, perm, :].reshape(d_out, d_in)
        converted[k] = t.contiguous()

    # Emit keys in exact LlamaForCausalLM.state_dict() insertion order so ThetaTokenizer layer indices match!
    with torch.device("meta"):
        ref_keys = list(
            instantiate_hf_model(build_anchor_hf_config("llama")).state_dict().keys()
        )
    if set(ref_keys) == set(converted.keys()):
        return {k: converted[k] for k in ref_keys}
    return converted
