from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn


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
    },
}

COMPACT_LORA_MODULES: tuple[str, ...] = ("q_proj", "v_proj")
FULL_LORA_MODULES: tuple[str, ...] = (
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


class QwenLoRACartridge(nn.Module):
    """Standalone PEFT-compatible LoRA parameter container for Qwen3 models (compact & XL tiers).

    Keys follow standard Hugging Face PEFT naming:
      `base_model.model.model.layers.{l}.{self_attn|mlp}.{proj}.lora_{A|B}.weight`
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
        if base_model_id not in QWEN3_LORA_SPECS:
            raise ValueError(f"Unsupported base_model_id {base_model_id!r}")
        spec = QWEN3_LORA_SPECS[base_model_id]
        self.base_model_id = base_model_id
        self.rank = int(rank if rank is not None else spec["rank"])
        self.lora_alpha = float(lora_alpha if lora_alpha is not None else spec["lora_alpha"])
        self.scaling = self.lora_alpha / self.rank
        stride = int(layer_stride if layer_stride is not None else spec["layer_stride"])
        self.target_layers = list(range(0, int(spec["num_layers"]), stride))
        self.target_modules = tuple(target_modules)

        h = int(spec["hidden_size"])
        inter = int(spec["intermediate_size"])
        q_out = int(spec["q_out"])
        kv_out = int(spec["kv_out"])
        r = self.rank

        proj_dims: dict[str, tuple[str, int, int]] = {
            "q_proj": ("self_attn", h, q_out),
            "k_proj": ("self_attn", h, kv_out),
            "v_proj": ("self_attn", h, kv_out),
            "o_proj": ("self_attn", q_out, h),
            "gate_proj": ("mlp", h, inter),
            "up_proj": ("mlp", h, inter),
            "down_proj": ("mlp", inter, h),
        }

        self._params = nn.ParameterDict()
        self._key_to_peft: dict[str, str] = {}
        self._peft_to_key: dict[str, str] = {}
        for l_idx in self.target_layers:
            for proj_name in self.target_modules:
                if proj_name not in proj_dims:
                    raise ValueError(f"Unsupported Qwen3 LoRA projection {proj_name!r}")
                submod, d_in, d_out = proj_dims[proj_name]
                a = nn.Parameter(torch.randn(r, d_in) * 0.02)
                b = nn.Parameter(torch.zeros(d_out, r))
                k_a = f"L{l_idx}__{proj_name}__lora_A"
                k_b = f"L{l_idx}__{proj_name}__lora_B"
                peft_a = f"base_model.model.model.layers.{l_idx}.{submod}.{proj_name}.lora_A.weight"
                peft_b = f"base_model.model.model.layers.{l_idx}.{submod}.{proj_name}.lora_B.weight"
                self._params[k_a] = a
                self._params[k_b] = b
                self._key_to_peft[k_a] = peft_a
                self._key_to_peft[k_b] = peft_b
                self._peft_to_key[peft_a] = k_a
                self._peft_to_key[peft_b] = k_b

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
            "target_modules": list(self.target_modules),
            "layers_to_transform": self.target_layers,
        }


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


def attach_lora_to_causal_lm(
    base_lm: nn.Module,
    cartridge: QwenLoRACartridge,
) -> list[torch.utils.hooks.RemovableHandle]:
    """Attach a QwenLoRACartridge live to a frozen Hugging Face Qwen3ForCausalLM via forward hooks."""
    handles: list[torch.utils.hooks.RemovableHandle] = []
    layers = base_lm.model.layers
    for l_idx in cartridge.target_layers:
        blk = layers[l_idx]
        for proj_name in cartridge.target_modules:
            ka = f"L{l_idx}__{proj_name}__lora_A"
            kb = f"L{l_idx}__{proj_name}__lora_B"
            parent = blk.mlp if proj_name in _MLP_PROJS else blk.self_attn
            proj_mod = getattr(parent, proj_name)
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
