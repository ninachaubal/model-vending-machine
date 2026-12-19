from __future__ import annotations

import copy
import importlib.resources as pkg_resources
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
    AutoTokenizer,
    PretrainedConfig,
)
from transformers.models.auto.configuration_auto import CONFIG_MAPPING

from .blueprints import _infer_labels_and_outputs, _infer_slot_from_prompt

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PKG_TRUNK_CONFIGS_PATH = Path(str(pkg_resources.files("mvm").joinpath("assets/v6_trunk_configs.json")))
TRUNK_CONFIGS_PATH = (
    PKG_TRUNK_CONFIGS_PATH
    if PKG_TRUNK_CONFIGS_PATH.is_file()
    else PROJECT_ROOT / "assets" / "v6_trunk_configs.json"
)

HF_SUPPORTED_FAMILIES: tuple[str, ...] = (
    "llama",
    "gemma",
    "qwen",
    "olmo",
    "vit",
    "modernbert",
    "whisper",
)

HF_CAUSAL_LM_FAMILIES: frozenset[str] = frozenset({"llama", "gemma", "qwen", "olmo"})

HF_FAMILY_TO_ANCHOR_BLUEPRINT: dict[str, str] = {
    "llama": "hf_llama_1b",
    "gemma": "hf_gemma_1b",
    "qwen": "hf_qwen_1b",
    "olmo": "hf_olmo_1b",
    "vit": "hf_vit_base",
    "modernbert": "hf_modernbert_base",
    "whisper": "hf_whisper_small",
}

ANCHOR_BLUEPRINT_TO_HF_FAMILY: dict[str, str] = {
    v: k for k, v in HF_FAMILY_TO_ANCHOR_BLUEPRINT.items()
}

HF_FAMILY_TRUNK_REPO: dict[str, str] = {
    "llama": "unsloth/Llama-3.2-1B-Instruct",
    "gemma": "unsloth/gemma-3-1b-it",
    "qwen": "Qwen/Qwen3-0.6B",
    "olmo": "allenai/OLMo-2-0425-1B",
    "vit": "google/vit-base-patch16-224",
    "modernbert": "answerdotai/ModernBERT-base",
    "whisper": "openai/whisper-small",
}

HF_FAMILY_LAYER_PREFIX: dict[str, str] = {
    "llama": "model.layers.",
    "gemma": "model.layers.",
    "qwen": "model.layers.",
    "olmo": "model.layers.",
    "vit": "vit.layers.",
    "modernbert": "model.layers.",
    "whisper": "encoder.layers.",
}

HF_FAMILY_SLOT: dict[str, str] = {
    "llama": "llm",
    "gemma": "llm",
    "qwen": "llm",
    "olmo": "llm",
    "vit": "vision",
    "modernbert": "text",
    "whisper": "audio",
}

HF_FAMILY_AUTO_CLASS_NAME: dict[str, str] = {
    "llama": "AutoModelForCausalLM",
    "gemma": "AutoModelForCausalLM",
    "qwen": "AutoModelForCausalLM",
    "olmo": "AutoModelForCausalLM",
    "vit": "AutoModelForImageClassification",
    "modernbert": "AutoModelForSequenceClassification",
    "whisper": "AutoModelForAudioClassification",
}

_TRUNK_JSON_CACHE: dict[str, dict[str, Any]] | None = None
_TOKENIZER_CACHE: dict[str, Any] = {}


def _load_trunk_specs() -> dict[str, dict[str, Any]]:
    global _TRUNK_JSON_CACHE
    if _TRUNK_JSON_CACHE is None:
        _TRUNK_JSON_CACHE = json.loads(TRUNK_CONFIGS_PATH.read_text(encoding="utf-8"))
    return _TRUNK_JSON_CACHE


@dataclass
class PlannedAutoConfig:
    family: str
    guide_family: str
    anchor_blueprint: str
    trunk_repo: str
    layer_prefix: str
    slot: str
    tier: str
    auto_class_name: str
    num_outputs: int
    labels: list[str]
    target_config: PretrainedConfig
    guide_config: PretrainedConfig
    needs_morph: bool
    sliding_window_blocks: bool = True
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
            "trunk_repo": self.trunk_repo,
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
    """Parse human parameter strings like '85M', '450M', '1B', '1.5B', or '850000000'."""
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
            f"Could not parse --params budget {spec!r}; expected e.g. '90M', '500M', '1B', or '1.5B'."
        )
    num = float(m.group(1))
    mult = {"k": 1_000.0, "m": 1_000_000.0, "b": 1_000_000_000.0}.get(m.group(2) or "", 1.0)
    out = int(round(num * mult))
    return out if out > 0 else None


def extract_topology_hints_from_prompt(
    prompt: str,
) -> tuple[int | None, int | None, int | None]:
    """Extract optional explicit (target_params, target_layers, target_hidden_size) overrides from prompt text."""
    # Only scan the header / first 500 chars so code blocks in 8K spec files aren't misread as layer overrides
    p = prompt[:500].lower()
    # Strip canonical model names like "1B Llama", "Llama-3.2-1B", "Gemma 1B", "Qwen3-0.6B", "OLMo 1B"
    p_clean = re.sub(
        r"\b(?:llama[- ]?(?:3(?:\.\d+)?)?[- ]?1b|1b[- ]?llama|gemma[- ]?3?[- ]?1b|1b[- ]?gemma|qwen[- ]?3?[- ]?0\.6b|0\.6b[- ]?qwen|1b[- ]?qwen|qwen[- ]?1b|olmo[- ]?2?[- ]?1b|1b[- ]?olmo|theta[- ]?3b)\b",
        "",
        p,
    )

    target_params: int | None = None
    m_p = re.search(
        r"\b([0-9]+(?:\.[0-9]+)?)\s*([mb])\s*[- ]?(?:param|parameter|parameters)\b",
        p_clean,
    )
    if m_p:
        num = float(m_p.group(1))
        mult = 1_000_000_000.0 if m_p.group(2) == "b" else 1_000_000.0
        cand = int(round(num * mult))
        if 5_000_000 <= cand <= 4_000_000_000:
            target_params = cand

    target_layers: int | None = None
    m_l = re.search(r"\b(\d{1,2})\s*[- ]?\s*layers?\b", p_clean)
    if m_l:
        lv = int(m_l.group(1))
        if 2 <= lv <= 48:
            target_layers = lv

    target_hidden: int | None = None
    m_h = re.search(
        r"\b(?:hidden[-_ ]size|d_model)\s*[=:]\s*(\d{3,4})\b", p_clean
    )
    if m_h:
        hv = int(m_h.group(1))
        if 128 <= hv <= 4096:
            target_hidden = hv

    return target_params, target_layers, target_hidden


def normalize_hf_family_name(arch: str) -> str:
    norm = arch.lower().strip().replace("-", "").replace("_", "").replace(".", "")
    alias = {
        "llama": "llama",
        "llama3": "llama",
        "llama32": "llama",
        "llama1b": "llama",
        "causallm": "llama",
        "llm": "llama",
        "gemma": "gemma",
        "gemma2": "gemma",
        "gemma3": "gemma",
        "gemma3text": "gemma",
        "gemma1b": "gemma",
        "qwen": "qwen",
        "qwen3": "qwen",
        "qwen06b": "qwen",
        "qwen1b": "qwen",
        "olmo": "olmo",
        "olmo2": "olmo",
        "olmo1b": "olmo",
        "vit": "vit",
        "vitbase": "vit",
        "visiontransformer": "vit",
        "modernbert": "modernbert",
        "modernbertbase": "modernbert",
        "bert": "modernbert",
        "whisper": "whisper",
        "whispersmall": "whisper",
        "audio": "whisper",
    }.get(norm)
    if alias is None:
        raise ValueError(
            f"Unknown --arch {arch!r}. Supported families: auto, {', '.join(HF_SUPPORTED_FAMILIES)} (alias: bert -> modernbert)."
        )
    return alias


def has_explicit_llm_family_in_prompt(prompt: str) -> bool:
    header = prompt[:600].lower()
    if re.search(r"\bolmo(?:[- ]?2)?\b", header):
        return True
    if re.search(r"\bgemma(?:[- ]?3)?\b", header) and "embeddinggemma" not in header:
        return True
    if re.search(r"\bqwen(?:[- ]?3)?\b", header):
        return True
    if re.search(r"\bllama\b", header):
        return True
    return False


def infer_hf_family(
    prompt: str,
    slot: str = "auto",
    arch: str = "auto",
) -> str:
    if arch and arch.lower() != "auto":
        return normalize_hf_family_name(arch)

    # Check explicit family mentions in the opening specification header first
    header = prompt[:600].lower()
    if re.search(r"\bolmo(?:[- ]?2)?\b", header):
        return "olmo"
    if re.search(r"\bgemma(?:[- ]?3)?\b", header) and "embeddinggemma" not in header:
        return "gemma"
    if re.search(r"\bqwen(?:[- ]?3)?\b", header):
        return "qwen"
    if re.search(r"\b(?:modernbert|bert)\b", header):
        return "modernbert"
    if re.search(r"\bwhisper\b", header):
        return "whisper"
    if re.search(r"\b(?:vit|vision transformer)\b", header):
        return "vit"
    if re.search(r"\bllama\b", header):
        return "llama"

    resolved_slot = _infer_slot_from_prompt(prompt) if slot == "auto" else slot
    if resolved_slot == "vision":
        return "vit"
    if resolved_slot == "text":
        return "modernbert"
    if resolved_slot == "audio":
        return "whisper"
    if resolved_slot in ("llm", "tiny_lm"):
        return "llama"
    raise ValueError(
        f"Standalone AutoModel synthesis supports llm (llama, gemma, qwen, olmo), "
        f"vision (vit), text (modernbert), and audio (whisper); got slot={resolved_slot!r}."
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


def _config_from_dict(cfg_dict: dict[str, Any]) -> PretrainedConfig:
    d = copy.deepcopy(cfg_dict)
    mt = str(d["model_type"])
    d.pop("layer_types", None)
    cfg_cls = CONFIG_MAPPING[mt]
    cfg, _ = cfg_cls.from_dict(d, return_unused_kwargs=True)
    return cfg


def build_anchor_hf_config(
    family: str,
    num_outputs: int = 2,
    labels: list[str] | None = None,
) -> PretrainedConfig:
    fam = normalize_hf_family_name(family)
    specs = _load_trunk_specs()
    cfg_dict = copy.deepcopy(specs[fam]["config"])
    if fam not in HF_CAUSAL_LM_FAMILIES:
        id2label, label2id = _build_label_maps(num_outputs, labels)
        cfg_dict["num_labels"] = int(num_outputs)
        cfg_dict["id2label"] = {str(k): v for k, v in id2label.items()}
        cfg_dict["label2id"] = label2id
    cfg = _config_from_dict(cfg_dict)
    if fam not in HF_CAUSAL_LM_FAMILIES:
        id2label, label2id = _build_label_maps(num_outputs, labels)
        cfg.num_labels = int(num_outputs)
        cfg.id2label = id2label
        cfg.label2id = label2id
    return cfg


def estimate_config_params(config: PretrainedConfig, *, active_only: bool = True) -> int:
    """Return exact floating-point parameter count of a stock HF config on meta device (zero RAM)."""
    with torch.device("meta"):
        model = instantiate_hf_model(config)
        sd = model.state_dict()
        tied = bool(getattr(config, "tie_word_embeddings", False))
        total = 0
        for k, v in sd.items():
            if not v.is_floating_point():
                continue
            if active_only and tied and k == "lm_head.weight" and "model.embed_tokens.weight" in sd:
                continue
            total += int(v.numel())
        return total


def _choose_num_heads(hidden_size: int, preferred_head_dim: int = 64) -> int:
    for hd in (preferred_head_dim, 128, 64, 48, 32):
        if hidden_size >= hd and hidden_size % hd == 0:
            heads = hidden_size // hd
            if heads >= 1 and (hd % 2 == 0):
                return heads
    for heads in (16, 12, 8, 6, 4, 2, 1):
        if hidden_size % heads == 0 and ((hidden_size // heads) % 2 == 0):
            return heads
    return 1


def solve_family_topology(
    family: str,
    *,
    num_outputs: int = 2,
    labels: list[str] | None = None,
    target_params: int | None = None,
    target_layers: int | None = None,
    target_hidden_size: int | None = None,
) -> PretrainedConfig:
    """Solve for a valid stock Hugging Face PretrainedConfig matching user depth/width/param constraints."""
    fam = normalize_hf_family_name(family)
    anchor = build_anchor_hf_config(fam, num_outputs=num_outputs, labels=labels)
    if target_params is None and target_layers is None and target_hidden_size is None:
        return anchor

    specs = _load_trunk_specs()
    base_dict = copy.deepcopy(specs[fam]["config"])
    id2label, label2id = _build_label_maps(num_outputs, labels)
    if fam not in HF_CAUSAL_LM_FAMILIES:
        base_dict["num_labels"] = int(num_outputs)

    anchor_l = int(anchor.encoder_layers if fam == "whisper" else anchor.num_hidden_layers)
    anchor_d = int(anchor.d_model if fam == "whisper" else anchor.hidden_size)
    anchor_heads = int(
        anchor.encoder_attention_heads if fam == "whisper" else anchor.num_attention_heads
    )
    anchor_inter = int(anchor.encoder_ffn_dim if fam == "whisper" else anchor.intermediate_size)
    anchor_ratio = anchor_inter / float(max(anchor_d, 1))

    anchor_p = estimate_config_params(anchor, active_only=True)

    # Minimum layers = 2 on ModernBERT (layer 0 stem + >=1 repeater block), >=1 elsewhere
    min_l = 2 if fam == "modernbert" else 1
    if target_layers is not None:
        layer_grid = [max(min_l, int(target_layers))]
    elif fam == "gemma" and target_params is not None and target_params >= int(anchor_p * 1.05):
        # Snap Gemma-3 `--params` scale-ups to full 6-layer hybrid RoPE epochs (`26 + 6k`: 26, 32, 38, 44)
        # so new `[5 local + 1 global]` blocks splice cleanly into the middle reasoning band!
        layer_grid = [anchor_l + 6 * k for k in range(4)]
    else:
        layer_grid = sorted(
            {
                max(min_l, lv)
                for lv in (2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 32, 36, 40, anchor_l)
            }
        )
        if target_params is not None:
            if target_params >= int(anchor_p * 1.05):
                layer_grid = [lv for lv in layer_grid if lv >= anchor_l] or [anchor_l]
            elif target_params <= int(anchor_p * 0.92):
                layer_grid = [lv for lv in layer_grid if lv <= anchor_l] or [min_l]

    if target_hidden_size is not None:
        d_aligned = max(64, (int(target_hidden_size) // 32) * 32)
        width_grid = [d_aligned]
    elif target_params is None:
        # Only --layers was requested: preserve exact trunk width for direct zero-morph latent block sliding!
        width_grid = [anchor_d]
    else:
        width_grid = sorted(
            {
                256,
                384,
                512,
                640,
                768,
                896,
                1024,
                1152,
                1280,
                1536,
                1664,
                1792,
                1856,
                1920,
                2048,
                2176,
                2304,
                2560,
                3072,
                3584,
                4096,
                anchor_d,
            }
        )
        if target_params >= int(anchor_p * 1.05):
            width_grid = [dv for dv in width_grid if dv >= anchor_d] or [anchor_d]
        elif target_params <= int(anchor_p * 0.92):
            width_grid = [dv for dv in width_grid if dv <= anchor_d] or [width_grid[0]]

    best_cfg: PretrainedConfig | None = None
    best_score = float("inf")

    for l_cand in layer_grid:
        for d_cand in width_grid:
            d_dict = copy.deepcopy(base_dict)
            if d_cand == anchor_d:
                inter = anchor_inter
                n_heads = anchor_heads
                kv_heads = getattr(anchor, "num_key_value_heads", anchor_heads)
                head_dim = getattr(anchor, "head_dim", d_cand // max(n_heads, 1))
            else:
                inter = max(d_cand, int(round((d_cand * anchor_ratio) / 64.0)) * 64)
                pref_hd = int(getattr(anchor, "head_dim", anchor_d // max(anchor_heads, 1)))
                orig_kv = int(getattr(anchor, "num_key_value_heads", anchor_heads))
                gqa_group = max(1, anchor_heads // max(orig_kv, 1))
                if fam in HF_CAUSAL_LM_FAMILIES and d_cand < anchor_d:
                    # Preserve 100% of pretrained attention heads via stock HF decoupled `head_dim`
                    # (supported natively across Llama, Qwen3, Gemma-3, and OLMo-2 with trust_remote_code=False).
                    head_dim = pref_hd
                    n_heads = anchor_heads
                    kv_heads = orig_kv
                elif "head_dim" in base_dict and (anchor_heads * pref_hd) != anchor_d:
                    # Decoupled head_dim architectures (e.g. Qwen3 head_dim=128, Gemma-3 head_dim=256):
                    # keep pretrained RoPE head_dim fixed and scale KV groups proportionally with width.
                    head_dim = pref_hd
                    ideal_kv = max(1.0, orig_kv * (d_cand / float(max(anchor_d, 1))))
                    if fam == "gemma":
                        # Gemma3TextConfig enforces `hidden_size % num_attention_heads == 0`, and official Gemma-3
                        # models always keep `num_attention_heads * head_dim <= hidden_size` so `o_proj` never bottlenecks!
                        max_kv = max(1, d_cand // max(gqa_group, 1))
                        valid_kvs = [
                            k
                            for k in range(1, max_kv + 1)
                            if d_cand % (k * gqa_group) == 0 and (k * gqa_group * head_dim <= d_cand)
                        ]
                        if not valid_kvs:
                            valid_kvs = [k for k in range(1, max_kv + 1) if d_cand % (k * gqa_group) == 0]
                        if valid_kvs:
                            kv_heads = min(valid_kvs, key=lambda k: abs(k - ideal_kv))
                            n_heads = kv_heads * gqa_group
                        else:
                            n_heads = _choose_num_heads(d_cand, preferred_head_dim=min(pref_hd, 128))
                            kv_heads = n_heads // gqa_group if (n_heads % gqa_group == 0) else 1
                    else:
                        kv_heads = max(1, int(round(ideal_kv)))
                        n_heads = kv_heads * gqa_group
                elif d_cand >= pref_hd * gqa_group and d_cand % (pref_hd * gqa_group) == 0:
                    head_dim = pref_hd
                    n_heads = d_cand // pref_hd
                    kv_heads = n_heads // gqa_group
                else:
                    n_heads = _choose_num_heads(d_cand, preferred_head_dim=min(pref_hd, 128))
                    head_dim = d_cand // max(n_heads, 1)
                    kv_heads = n_heads // gqa_group if (n_heads % gqa_group == 0) else n_heads

            if fam == "whisper":
                d_dict["d_model"] = d_cand
                d_dict["encoder_layers"] = l_cand
                d_dict["num_hidden_layers"] = l_cand
                d_dict["encoder_attention_heads"] = n_heads
                d_dict["encoder_ffn_dim"] = inter
            else:
                d_dict["hidden_size"] = d_cand
                d_dict["num_hidden_layers"] = l_cand
                d_dict["num_attention_heads"] = n_heads
                d_dict["intermediate_size"] = inter
                if "num_key_value_heads" in d_dict:
                    d_dict["num_key_value_heads"] = int(kv_heads)
                if "head_dim" in d_dict or (fam in HF_CAUSAL_LM_FAMILIES and (n_heads * int(head_dim)) != d_cand):
                    d_dict["head_dim"] = int(head_dim)
                if fam == "gemma" and "query_pre_attn_scalar" in d_dict:
                    d_dict["query_pre_attn_scalar"] = int(head_dim)
                if fam == "qwen" and "max_window_layers" in d_dict:
                    d_dict["max_window_layers"] = int(l_cand)

            try:
                cfg = _config_from_dict(d_dict)
            except ValueError:
                continue
            if fam not in HF_CAUSAL_LM_FAMILIES:
                cfg.num_labels = int(num_outputs)
                cfg.id2label = id2label
                cfg.label2id = label2id

            n_p = estimate_config_params(cfg, active_only=True)
            if target_params is not None:
                rel_err = abs(math.log(max(n_p, 1) / float(target_params)))
                aspect_pen = 0.015 * abs(
                    math.log((d_cand / max(l_cand, 1)) / (anchor_d / max(anchor_l, 1)))
                )
                # Strongly prefer pure latent block-sliding at anchor width whenever within ~12% of requested params!
                slide_bonus = -0.10 if (d_cand == anchor_d and inter == anchor_inter) else 0.0
                score = rel_err + aspect_pen + slide_bonus
            else:
                d_t = target_hidden_size if target_hidden_size is not None else anchor_d
                l_t = target_layers if target_layers is not None else anchor_l
                score = abs(d_cand - d_t) / float(max(anchor_d, 1)) + abs(l_cand - l_t)

            if score < best_score:
                best_score = score
                best_cfg = cfg

    if best_cfg is None:
        raise ValueError(
            f"No valid {fam!r} topology found for target_params={target_params!r}, "
            f"target_layers={target_layers!r}, target_hidden_size={target_hidden_size!r}."
        )
    return best_cfg


def configs_have_same_topology(a: PretrainedConfig, b: PretrainedConfig) -> bool:
    if a.model_type != b.model_type:
        return False
    if a.model_type == "whisper":
        return (
            int(a.d_model) == int(b.d_model)
            and int(a.encoder_layers) == int(b.encoder_layers)
            and int(a.encoder_attention_heads) == int(b.encoder_attention_heads)
            and int(a.encoder_ffn_dim) == int(b.encoder_ffn_dim)
        )
    return (
        int(a.hidden_size) == int(b.hidden_size)
        and int(a.num_hidden_layers) == int(b.num_hidden_layers)
        and int(a.num_attention_heads) == int(b.num_attention_heads)
        and int(a.intermediate_size) == int(b.intermediate_size)
    )


def configs_share_repeater_block_shape(a: PretrainedConfig, b: PretrainedConfig) -> bool:
    """Return True when `a` and `b` share identical per-layer block widths/heads (differing only in layer count)."""
    if a.model_type != b.model_type:
        return False
    if a.model_type == "whisper":
        return (
            int(a.d_model) == int(b.d_model)
            and int(a.encoder_attention_heads) == int(b.encoder_attention_heads)
            and int(a.encoder_ffn_dim) == int(b.encoder_ffn_dim)
        )
    return (
        int(a.hidden_size) == int(b.hidden_size)
        and int(a.num_attention_heads) == int(b.num_attention_heads)
        and int(a.intermediate_size) == int(b.intermediate_size)
        and int(getattr(a, "num_key_value_heads", a.num_attention_heads))
        == int(getattr(b, "num_key_value_heads", b.num_attention_heads))
        and int(getattr(a, "head_dim", a.hidden_size // a.num_attention_heads))
        == int(getattr(b, "head_dim", b.hidden_size // b.num_attention_heads))
    )


def describe_config_topology(config: PretrainedConfig) -> dict[str, Any]:
    mt = config.model_type
    if mt == "whisper":
        return {
            "model_type": mt,
            "layers": int(config.encoder_layers),
            "hidden_size": int(config.d_model),
            "num_attention_heads": int(config.encoder_attention_heads),
            "intermediate_size": int(config.encoder_ffn_dim),
        }
    return {
        "model_type": mt,
        "layers": int(config.num_hidden_layers),
        "hidden_size": int(config.hidden_size),
        "num_attention_heads": int(config.num_attention_heads),
        "intermediate_size": int(config.intermediate_size),
        **(
            {"vocab_size": int(config.vocab_size)}
            if hasattr(config, "vocab_size")
            else {}
        ),
    }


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
    eff_arch = arch or "auto"
    if eff_arch.lower().strip().replace("-", "").replace("_", "") in ("theseus", "networkoftheseus"):
        eff_arch = morph_from or "auto"
    family = infer_hf_family(prompt, slot=slot, arch=eff_arch)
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
    if (family in HF_CAUSAL_LM_FAMILIES or guide_family in HF_CAUSAL_LM_FAMILIES) and guide_family != family:
        raise ValueError(
            f"Cross-family CausalLM morphing ({guide_family!r} -> {family!r}) is not supported because "
            "each causal LM family uses a distinct BPE vocabulary and tokenizer. "
            f"Use '--arch {family}' with '--layers', '--hidden-size', or '--params' instead."
        )

    fam_slot = HF_FAMILY_SLOT[family]
    anchor_cfg = build_anchor_hf_config(guide_family, num_outputs=2)
    if family in HF_CAUSAL_LM_FAMILIES:
        tgt_anchor = build_anchor_hf_config(family)
        k = int(tgt_anchor.vocab_size)
        resolved_labels = [f"{family}_vocab_{k}"]
    else:
        k, resolved_labels = _infer_labels_and_outputs(
            prompt, fam_slot, num_outputs, labels
        )
        anchor_cfg = build_anchor_hf_config(
            guide_family, num_outputs=k, labels=resolved_labels
        )

    p_hint, l_hint, h_hint = extract_topology_hints_from_prompt(prompt)
    req_params = parse_param_budget(params) if params is not None else p_hint
    req_layers = int(layers) if layers is not None else l_hint
    req_hidden = int(hidden_size) if hidden_size is not None else h_hint
    if (
        req_params is None
        and req_layers is None
        and req_hidden is None
        and size
        and size.lower() not in ("auto", "base")
    ):
        size_mult = {
            "micro": 0.35,
            "mini": 0.55,
            "compact": 0.60,
            "small": 0.75,
            "large": 1.50,
        }.get(size.lower())
        if size_mult is not None:
            req_params = int(round(estimate_config_params(anchor_cfg, active_only=True) * size_mult))

    target_cfg = solve_family_topology(
        family,
        num_outputs=k,
        labels=resolved_labels,
        target_params=req_params,
        target_layers=req_layers,
        target_hidden_size=req_hidden,
    )

    anchor_bp = HF_FAMILY_TO_ANCHOR_BLUEPRINT[guide_family]
    trunk_repo = HF_FAMILY_TRUNK_REPO[family]
    layer_prefix = HF_FAMILY_LAYER_PREFIX[guide_family]
    anchor_layers = int(
        anchor_cfg.encoder_layers
        if anchor_cfg.model_type == "whisper"
        else anchor_cfg.num_hidden_layers
    )

    if guide_family == family and configs_share_repeater_block_shape(anchor_cfg, target_cfg):
        guide_cfg = target_cfg
        needs_morph = False
        sliding_blocks = True
    else:
        guide_cfg = anchor_cfg
        needs_morph = (guide_family != family) or (
            not configs_have_same_topology(guide_cfg, target_cfg)
        )
        sliding_blocks = True

    tier = "1b_base" if family in HF_CAUSAL_LM_FAMILIES else "wild_base"
    input_spec = _build_hf_input_spec(family, target_cfg)
    return PlannedAutoConfig(
        family=family,
        guide_family=guide_family,
        anchor_blueprint=anchor_bp,
        trunk_repo=trunk_repo,
        layer_prefix=layer_prefix,
        slot=fam_slot,
        tier=tier,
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


def _build_hf_input_spec(family: str, cfg: PretrainedConfig) -> dict[str, Any]:
    if family == "vit":
        img_sz = int(getattr(cfg, "image_size", 224))
        return {
            "type": "hf_image_classification",
            "kwarg": "pixel_values",
            "shape": [3, img_sz, img_sz],
            "normalization": "imagenet_0.5_rgb",
            "auto_class": "AutoModelForImageClassification",
            "auto_processor": "AutoImageProcessor",
        }
    if family == "modernbert":
        return {
            "type": "hf_sequence_classification",
            "kwarg": "input_ids",
            "vocab_size": int(cfg.vocab_size),
            "max_length": int(getattr(cfg, "max_position_embeddings", 8192)),
            "auto_class": "AutoModelForSequenceClassification",
            "auto_tokenizer": "AutoTokenizer",
        }
    if family == "whisper":
        return {
            "type": "hf_audio_classification",
            "kwarg": "input_features",
            "shape": [int(cfg.num_mel_bins), int(cfg.max_source_positions) * 2],
            "sample_rate_hz": 16000,
            "auto_class": "AutoModelForAudioClassification",
            "auto_processor": "AutoFeatureExtractor",
        }
    return {
        "type": "hf_causal_lm",
        "kwarg": "input_ids",
        "vocab_size": int(cfg.vocab_size),
        "max_length": int(getattr(cfg, "max_position_embeddings", 4096)),
        "auto_class": "AutoModelForCausalLM",
        "auto_tokenizer": "AutoTokenizer",
    }


def instantiate_hf_model(
    config: PretrainedConfig,
    *,
    dtype: torch.dtype | None = None,
) -> nn.Module:
    mt = config.model_type
    prev_dt = torch.get_default_dtype()
    if dtype is not None:
        torch.set_default_dtype(dtype)
    try:
        if mt in ("llama", "gemma3_text", "qwen3", "olmo2"):
            return AutoModelForCausalLM.from_config(config, trust_remote_code=False)
        if mt == "vit":
            return AutoModelForImageClassification.from_config(config, trust_remote_code=False)
        if mt in ("modernbert", "bert"):
            return AutoModelForSequenceClassification.from_config(config, trust_remote_code=False)
        if mt == "whisper":
            return AutoModelForAudioClassification.from_config(config, trust_remote_code=False)
    finally:
        if dtype is not None:
            torch.set_default_dtype(prev_dt)
    raise ValueError(f"Unsupported PretrainedConfig model_type={mt!r}")


def load_family_tokenizer(family: str) -> Any:
    fam = normalize_hf_family_name(family)
    if fam in _TOKENIZER_CACHE:
        return _TOKENIZER_CACHE[fam]
    repo = HF_FAMILY_TRUNK_REPO[fam]
    try:
        tok = AutoTokenizer.from_pretrained(repo, local_files_only=True, trust_remote_code=False)
    except Exception:
        tok = AutoTokenizer.from_pretrained(repo, local_files_only=False, trust_remote_code=False)
    if getattr(tok, "pad_token_id", None) is None:
        tok.pad_token = tok.eos_token or tok.unk_token
    _TOKENIZER_CACHE[fam] = tok
    return tok


def build_bundled_hf_tokenizer(family: str = "llama") -> Any:
    """Backwards-compatible alias returning the official family AutoTokenizer."""
    return load_family_tokenizer(family)


def save_hf_companion_artifacts(out_dir: Path, family: str) -> dict[str, str]:
    """Write official Hugging Face tokenizer / preprocessor files so AutoTokenizer/AutoImageProcessor work natively."""
    fam = normalize_hf_family_name(family)
    out_dir.mkdir(parents=True, exist_ok=True)
    written: dict[str, str] = {}
    if fam in ("llama", "gemma", "qwen", "olmo", "modernbert"):
        tok = load_family_tokenizer(fam)
        tok.save_pretrained(out_dir)
        tcfg_path = out_dir / "tokenizer_config.json"
        if tcfg_path.is_file():
            try:
                tcfg = json.loads(tcfg_path.read_text(encoding="utf-8"))
                if isinstance(tcfg, dict) and tcfg.get("clean_up_tokenization_spaces") is True:
                    tcfg["clean_up_tokenization_spaces"] = False
                    tcfg_path.write_text(json.dumps(tcfg, indent=2) + "\n", encoding="utf-8")
            except Exception:
                pass
        if (out_dir / "tokenizer.json").is_file():
            written["tokenizer_json"] = "tokenizer.json"
        if tcfg_path.is_file():
            written["tokenizer_config"] = "tokenizer_config.json"
    elif fam == "vit":
        payload = {
            "do_normalize": True,
            "do_rescale": True,
            "do_resize": True,
            "image_mean": [0.5, 0.5, 0.5],
            "image_std": [0.5, 0.5, 0.5],
            "image_processor_type": "ViTImageProcessor",
            "rescale_factor": 1.0 / 255.0,
            "size": {"height": 224, "width": 224},
        }
        p_path = out_dir / "preprocessor_config.json"
        p_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        written["preprocessor_config"] = "preprocessor_config.json"
    elif fam == "whisper":
        payload = {
            "chunk_length": 30,
            "feature_extractor_type": "WhisperFeatureExtractor",
            "feature_size": 80,
            "hop_length": 160,
            "n_fft": 400,
            "n_samples": 480000,
            "nb_max_frames": 3000,
            "padding_side": "right",
            "padding_value": 0.0,
            "return_attention_mask": False,
            "sampling_rate": 16000,
        }
        p_path = out_dir / "preprocessor_config.json"
        p_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        written["preprocessor_config"] = "preprocessor_config.json"
    return written


def load_hf_auto_dir(
    model_dir: str | Path,
    *,
    dtype: torch.dtype | None = None,
) -> tuple[nn.Module, dict[str, Any]]:
    """Load a vended Hugging Face AutoConfig directory strictly with trust_remote_code=False."""
    directory = Path(model_dir)
    hf_cfg = AutoConfig.from_pretrained(directory, trust_remote_code=False)
    mt = hf_cfg.model_type
    load_kw: dict[str, Any] = {"config": hf_cfg, "trust_remote_code": False}
    if dtype is not None:
        load_kw["dtype"] = dtype

    if mt in ("vit", "convnextv2"):
        model = AutoModelForImageClassification.from_pretrained(directory, **load_kw)
    elif mt in ("modernbert", "bert"):
        model = AutoModelForSequenceClassification.from_pretrained(directory, **load_kw)
    elif mt == "whisper":
        model = AutoModelForAudioClassification.from_pretrained(directory, **load_kw)
    elif mt in ("llama", "gemma3_text", "qwen3", "olmo2"):
        model = AutoModelForCausalLM.from_pretrained(directory, **load_kw)
    else:
        raise ValueError(f"Unsupported Hugging Face model_type {mt!r} in {directory}")

    raw_cfg = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    meta_path = directory / "mvm_metadata.json"
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    else:
        meta = raw_cfg
    return model.eval(), meta
