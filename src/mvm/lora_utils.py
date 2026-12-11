from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn


def _gemma4_31b_layer_projs(l_idx: int) -> dict[str, tuple[str, int, int]]:
    h = 5376
    inter = 21504
    # Every 6th layer (5, 11, ..., 59) is global full_attention with attention_k_eq_v=True (head_dim=512, q=32h, k=4h, no v_proj)
    if l_idx % 6 == 5:
        return {
            "q_proj": ("self_attn", h, 16384),
            "k_proj": ("self_attn", h, 2048),
            "o_proj": ("self_attn", 16384, h),
            "gate_proj": ("mlp", h, inter),
            "up_proj": ("mlp", h, inter),
            "down_proj": ("mlp", inter, h),
        }
    return {
        "q_proj": ("self_attn", h, 8192),
        "k_proj": ("self_attn", h, 4096),
        "v_proj": ("self_attn", h, 4096),
        "o_proj": ("self_attn", 8192, h),
        "gate_proj": ("mlp", h, inter),
        "up_proj": ("mlp", h, inter),
        "down_proj": ("mlp", inter, h),
    }


def _inkling2_mini_layer_projs(_l_idx: int) -> dict[str, tuple[str, int, int]]:
    h = 2304
    return {
        "wq_du": ("attn", h, 3072),
        "wk_dv": ("attn", h, 1024),
        "wv_dv": ("attn", h, 1024),
        "wo_ud": ("attn", 3072, h),
        "gate_attn": ("attn", h, 3072),
        "wr_du": ("attn", h, 384),
    }


def _qwen4_35b_a3b_layer_projs(l_idx: int) -> dict[str, tuple[str, int, int]]:
    h = 2048
    shared_inter = 512
    # Every 4th layer (3, 7, ..., 39) is QSA gated full_attention; the other 30 layers are Gated-DeltaNet linear_attention
    if l_idx % 4 == 3:
        return {
            "q_proj": ("self_attn", h, 8192),
            "k_proj": ("self_attn", h, 512),
            "v_proj": ("self_attn", h, 512),
            "o_proj": ("self_attn", 4096, h),
            "gate_proj": ("mlp.shared_expert", h, shared_inter),
            "up_proj": ("mlp.shared_expert", h, shared_inter),
            "down_proj": ("mlp.shared_expert", shared_inter, h),
        }
    return {
        "in_proj_qkv": ("linear_attn", h, 8192),
        "in_proj_z": ("linear_attn", h, 4096),
        "out_proj": ("linear_attn", 4096, h),
        "gate_proj": ("mlp.shared_expert", h, shared_inter),
        "up_proj": ("mlp.shared_expert", h, shared_inter),
        "down_proj": ("mlp.shared_expert", shared_inter, h),
    }


QWEN3_LORA_SPECS: dict[str, dict[str, Any]] = {
    "Qwen/Qwen3-0.6B": {
        "num_layers": 28,
        "layer_stride": 1,
        "hidden_size": 1024,
        "intermediate_size": 3072,
        "q_out": 2048,
        "kv_out": 1024,
        "v_out": 1024,
        "rank": 2,
        "lora_alpha": 8.0,
        "peft_layer_prefix": "base_model.model.model.layers",
    },
    "Qwen/Qwen3-1.7B": {
        "num_layers": 28,
        "layer_stride": 1,
        "hidden_size": 2048,
        "intermediate_size": 6144,
        "q_out": 2048,
        "kv_out": 1024,
        "v_out": 1024,
        "rank": 2,
        "lora_alpha": 8.0,
        "peft_layer_prefix": "base_model.model.model.layers",
    },
    "Qwen/Qwen3-4B": {
        "num_layers": 36,
        "layer_stride": 2,
        "hidden_size": 2560,
        "intermediate_size": 9728,
        "q_out": 4096,
        "kv_out": 1024,
        "v_out": 1024,
        "rank": 2,
        "lora_alpha": 8.0,
        "peft_layer_prefix": "base_model.model.model.layers",
    },
    "Qwen/Qwen3-8B": {
        "num_layers": 36,
        "layer_stride": 2,
        "hidden_size": 4096,
        "intermediate_size": 12288,
        "q_out": 4096,
        "kv_out": 1024,
        "v_out": 1024,
        "rank": 2,
        "lora_alpha": 8.0,
        "peft_layer_prefix": "base_model.model.model.layers",
    },
    "google/gemma-4-31B-it": {
        "num_layers": 60,
        "layer_stride": 1,
        "hidden_size": 5376,
        "intermediate_size": 21504,
        "rank": 2,
        "lora_alpha": 8.0,
        "peft_layer_prefix": "base_model.model.model.language_model.layers",
        "layer_proj_fn": _gemma4_31b_layer_projs,
        "k_eq_v_fallback": True,
    },
    "thinkingmachines/Inkling-2-Mini": {
        "num_layers": 24,
        "layer_stride": 1,
        "hidden_size": 2304,
        "intermediate_size": 1152,
        "rank": 2,
        "lora_alpha": 8.0,
        "peft_layer_prefix": "base_model.model.model.llm.layers",
        "layer_proj_fn": _inkling2_mini_layer_projs,
    },
    "Qwen/Qwen4-35B-A3B": {
        "num_layers": 40,
        "layer_stride": 1,
        "hidden_size": 2048,
        "intermediate_size": 512,
        "rank": 2,
        "lora_alpha": 8.0,
        "peft_layer_prefix": "base_model.model.model.language_model.layers",
        "layer_proj_fn": _qwen4_35b_a3b_layer_projs,
        "skip_missing_layer_projs": True,
    },
}

LORA_MODEL_SPECS = QWEN3_LORA_SPECS

COMPACT_LORA_MODULES: tuple[str, ...] = ("q_proj", "v_proj")
ATTN_ALL_LORA_MODULES: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj")
FULL_LORA_MODULES: tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)
INKLING2_QV_LORA_MODULES: tuple[str, ...] = ("wq_du", "wv_dv")
INKLING2_ATTN_LORA_MODULES: tuple[str, ...] = (
    "wq_du",
    "wk_dv",
    "wv_dv",
    "wo_ud",
    "gate_attn",
)
QWEN4_ATTN_LORA_MODULES: tuple[str, ...] = (
    "in_proj_qkv",
    "out_proj",
    "q_proj",
    "v_proj",
)
QWEN4_HYBRID_LORA_MODULES: tuple[str, ...] = (
    "in_proj_qkv",
    "in_proj_z",
    "out_proj",
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)
XL_LORA_MODULES = FULL_LORA_MODULES
_MLP_PROJS: frozenset[str] = frozenset({"gate_proj", "up_proj", "down_proj"})


def _default_layer_projs(spec: dict[str, Any]) -> dict[str, tuple[str, int, int]]:
    h = int(spec["hidden_size"])
    inter = int(spec["intermediate_size"])
    q_out = int(spec["q_out"])
    kv_out = int(spec["kv_out"])
    return {
        "q_proj": ("self_attn", h, q_out),
        "k_proj": ("self_attn", h, kv_out),
        "v_proj": ("self_attn", h, kv_out),
        "o_proj": ("self_attn", q_out, h),
        "gate_proj": ("mlp", h, inter),
        "up_proj": ("mlp", h, inter),
        "down_proj": ("mlp", inter, h),
    }


class QwenLoRACartridge(nn.Module):
    """Standalone PEFT-compatible LoRA parameter container for Qwen3, Gemma-4, and Inkling-2 models.

    Keys follow standard Hugging Face PEFT naming:
      `<peft_layer_prefix>.{l}.{submod}.{proj}.lora_{A|B}.weight`
    so the vended `model.safetensors` + `adapter_config.json` is directly PEFT-compatible.
    """

    def __init__(
        self,
        base_model_id: str = "Qwen/Qwen3-1.7B",
        *,
        target_modules: tuple[str, ...] | list[str] = COMPACT_LORA_MODULES,
        rank: int | None = None,
        layer_stride: int | None = None,
        lora_alpha: float | None = None,
    ) -> None:
        super().__init__()
        if base_model_id not in LORA_MODEL_SPECS:
            raise ValueError(f"Unsupported base_model_id {base_model_id!r}")
        spec = LORA_MODEL_SPECS[base_model_id]
        self.base_model_id = base_model_id
        self.rank = int(rank if rank is not None else spec["rank"])
        self.lora_alpha = float(lora_alpha if lora_alpha is not None else spec["lora_alpha"])
        self.scaling = self.lora_alpha / self.rank
        stride = int(layer_stride if layer_stride is not None else spec["layer_stride"])
        self.target_layers = list(range(0, int(spec["num_layers"]), stride))
        self.target_modules = tuple(target_modules)
        self.peft_layer_prefix = str(
            spec.get("peft_layer_prefix", "base_model.model.model.layers")
        )
        layer_proj_fn = spec.get("layer_proj_fn")
        k_eq_v_fallback = bool(spec.get("k_eq_v_fallback", False))
        skip_missing_layer_projs = bool(spec.get("skip_missing_layer_projs", False))
        r = self.rank

        self._params = nn.ParameterDict()
        self._key_to_peft: dict[str, str] = {}
        self._peft_to_key: dict[str, str] = {}
        self._layer_projs: list[tuple[int, str, str, str, str]] = []
        used_modules: list[str] = []

        for l_idx in self.target_layers:
            proj_dims = (
                layer_proj_fn(l_idx)
                if layer_proj_fn is not None
                else _default_layer_projs(spec)
            )
            seen_in_layer: set[str] = set()
            for req_proj in self.target_modules:
                actual_proj = req_proj
                if actual_proj not in proj_dims:
                    if (
                        k_eq_v_fallback
                        and actual_proj == "v_proj"
                        and "k_proj" in proj_dims
                    ):
                        actual_proj = "k_proj"
                    elif skip_missing_layer_projs:
                        continue
                    else:
                        raise ValueError(
                            f"Unsupported LoRA projection {req_proj!r} on {base_model_id} layer {l_idx}"
                        )
                if actual_proj in seen_in_layer:
                    continue
                seen_in_layer.add(actual_proj)
                if actual_proj not in used_modules:
                    used_modules.append(actual_proj)

                submod, d_in, d_out = proj_dims[actual_proj]
                a = nn.Parameter(torch.randn(r, d_in) * 0.02)
                b = nn.Parameter(torch.zeros(d_out, r))
                k_a = f"L{l_idx}__{actual_proj}__lora_A"
                k_b = f"L{l_idx}__{actual_proj}__lora_B"
                peft_a = f"{self.peft_layer_prefix}.{l_idx}.{submod}.{actual_proj}.lora_A.weight"
                peft_b = f"{self.peft_layer_prefix}.{l_idx}.{submod}.{actual_proj}.lora_B.weight"
                self._params[k_a] = a
                self._params[k_b] = b
                self._key_to_peft[k_a] = peft_a
                self._key_to_peft[k_b] = peft_b
                self._peft_to_key[peft_a] = k_a
                self._peft_to_key[peft_b] = k_b
                self._layer_projs.append((l_idx, submod, actual_proj, k_a, k_b))

        self.effective_target_modules = tuple(used_modules)

    def state_dict(self, *args: Any, **kwargs: Any) -> dict[str, torch.Tensor]:
        raw = super().state_dict(*args, **kwargs)
        out: dict[str, torch.Tensor] = {}
        for k, v in raw.items():
            short = k.removeprefix("_params.")
            out[self._key_to_peft.get(short, k)] = v
        return out

    def load_state_dict(self, state_dict: dict[str, torch.Tensor], strict: bool = True) -> Any:
        mapped: dict[str, torch.Tensor] = {}
        for k, v in state_dict.items():
            if k in self._peft_to_key:
                mapped[f"_params.{self._peft_to_key[k]}"] = v
            else:
                mapped[k] = v
        return super().load_state_dict(mapped, strict=strict)

    def peft_adapter_config(self) -> dict[str, Any]:
        return {
            "peft_type": "LORA",
            "base_model_name_or_path": self.base_model_id,
            "r": self.rank,
            "lora_alpha": self.lora_alpha,
            "lora_dropout": 0.0,
            "bias": "none",
            "task_type": "CAUSAL_LM",
            "target_modules": list(self.effective_target_modules),
            "layers_to_transform": self.target_layers,
        }


CausalLMLoRACartridge = QwenLoRACartridge


@torch.no_grad()
def canonicalize_lora_svd(
    state_dict: dict[str, torch.Tensor],
    ref_state_dict: dict[str, torch.Tensor] | None = None,
) -> dict[str, torch.Tensor]:
    """Canonicalize rank-r LoRA (B, A) pairs via exact thin QR+SVD so:
      1) B_c @ A_c == B @ A identically (zero functional change!),
      2) ||B_c|| == ||A_c|| (balanced scales for Theta-3B batch standardization),
      3) Singular directions are ordered sigma_1 >= sigma_2 with deterministic sign aligned
         to `ref_state_dict` (if provided) so fine-tuned specialists share a coherent half-space.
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

        # Fast exact rank-r SVD via QR without forming [d_out, d_in] dense matrix!
        qb, rb = torch.linalg.qr(b, mode="reduced")        # qb: [d_out, r], rb: [r, r]
        qa, ra = torch.linalg.qr(a.T, mode="reduced")      # qa: [d_in, r],  ra: [r, r]
        core = rb @ ra.T                                    # [r, r] tiny 2x2 matrix!
        u_c, s_vals, vh_c = torch.linalg.svd(core)          # exact on r x r
        u = qb @ u_c[:, :r]                                 # [d_out, r]
        vh = vh_c[:r, :] @ qa.T                             # [r, d_in]

        # Deterministic sign canonicalization: align to ref_state_dict half-space when available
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


class _LoRALinearHook:
    def __init__(self, a: nn.Parameter, b: nn.Parameter, scaling: float) -> None:
        self.a = a
        self.b = b
        self.scaling = scaling

    def __call__(self, module: nn.Module, inputs: tuple[torch.Tensor, ...], output: torch.Tensor) -> torch.Tensor:
        x = inputs[0]
        delta = (x.to(self.a.dtype) @ self.a.T) @ self.b.T
        return output + (delta * self.scaling).to(output.dtype)


def _resolve_causal_lm_layers(base_lm: nn.Module) -> Any:
    if hasattr(base_lm, "model"):
        inner = base_lm.model
        if hasattr(inner, "language_model") and hasattr(inner.language_model, "layers"):
            return inner.language_model.layers
        if hasattr(inner, "llm") and hasattr(inner.llm, "layers"):
            return inner.llm.layers
        if hasattr(inner, "layers"):
            return inner.layers
    if hasattr(base_lm, "language_model") and hasattr(base_lm.language_model, "layers"):
        return base_lm.language_model.layers
    if hasattr(base_lm, "llm") and hasattr(base_lm.llm, "layers"):
        return base_lm.llm.layers
    if hasattr(base_lm, "layers"):
        return base_lm.layers
    raise AttributeError(f"Cannot locate transformer layers on {type(base_lm).__name__}")


_INKLING2_HF_SUBPATHS: dict[str, str] = {
    "wq_du": "self_attn.q_proj.linear",
    "wk_dv": "self_attn.k_proj.linear",
    "wv_dv": "self_attn.v_proj.linear",
    "wo_ud": "self_attn.o_proj.linear",
    "gate_attn": "self_attn.o_proj.gate_proj",
    "wr_du": "self_attn.relative_position_bias.linear",
}


def _get_dotted_attr(obj: Any, dotted: str) -> Any:
    cur = obj
    for part in dotted.split("."):
        cur = getattr(cur, part)
    return cur


def attach_lora_to_causal_lm(
    base_lm: nn.Module,
    cartridge: QwenLoRACartridge,
) -> list[torch.utils.hooks.RemovableHandle]:
    """Attach a LoRA cartridge live to a frozen Qwen3, Gemma-4, or Inkling-2 model via forward hooks."""
    handles: list[torch.utils.hooks.RemovableHandle] = []
    layers = _resolve_causal_lm_layers(base_lm)
    for l_idx, submod, proj_name, ka, kb in cartridge._layer_projs:
        blk = layers[l_idx]
        proj_mod = None
        try:
            proj_mod = _get_dotted_attr(blk, f"{submod}.{proj_name}")
        except AttributeError:
            if proj_name in _INKLING2_HF_SUBPATHS:
                proj_mod = _get_dotted_attr(blk, _INKLING2_HF_SUBPATHS[proj_name])
        if proj_mod is None:
            raise AttributeError(
                f"Layer {l_idx} ({type(blk).__name__}) has no {submod}.{proj_name}"
            )
        hook = _LoRALinearHook(cartridge._params[ka], cartridge._params[kb], cartridge.scaling)
        handles.append(proj_mod.register_forward_hook(hook))
    return handles


def write_peft_companion_files(out_dir: Path, cartridge: QwenLoRACartridge) -> None:
    """Write standard PEFT adapter_config.json and adapter_model.safetensors symlink/copy."""
    cfg_path = out_dir / "adapter_config.json"
    cfg_path.write_text(json.dumps(cartridge.peft_adapter_config(), indent=2) + "\n", encoding="utf-8")
    src = out_dir / "model.safetensors"
    dst = out_dir / "adapter_model.safetensors"
    if src.is_file() and not dst.exists():
        try:
            dst.symlink_to("model.safetensors")
        except OSError:
            dst.write_bytes(src.read_bytes())
