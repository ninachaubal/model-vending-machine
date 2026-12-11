from __future__ import annotations

import gc
import json
import re
import sys
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from transformers import AutoTokenizer
from transformers.models.gemma4 import Gemma4ForCausalLM, Gemma4TextConfig

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from _inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig  # noqa: E402
from _inkling2_loop.modeling_inkling2_loop import (  # noqa: E402
    Inkling2LoopForCausalLM,
    Inkling2LoopSoftcappedSwiGLU,
)


def mem_available_gb() -> float:
    with open("/proc/meminfo", encoding="utf-8") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                kb = int(line.split()[1])
                return kb / (1024.0 * 1024.0)
    return 64.0


def gtt_available_gb() -> float:
    gtt_dir = Path("/sys/class/drm/card1/device")
    tot_p = gtt_dir / "mem_info_gtt_total"
    used_p = gtt_dir / "mem_info_gtt_used"
    if tot_p.is_file() and used_p.is_file():
        tot = int(tot_p.read_text(encoding="utf-8").strip())
        used = int(used_p.read_text(encoding="utf-8").strip())
        return (tot - used) / (1024.0**3)
    return 64.0


def assert_mem_headroom(min_gb: float = 18.0, stage: str = "") -> float:
    avail_ram = mem_available_gb()
    avail_gtt = gtt_available_gb()
    avail = min(avail_ram, avail_gtt)
    if avail < min_gb:
        raise MemoryError(
            f"[MemoryGuard] Aborting at {stage}: MemAvail={avail_ram:.2f} GiB, GTTAvail={avail_gtt:.2f} GiB < {min_gb:.2f} GiB floor"
        )
    return avail


def find_hf_snapshot(repo_id: str) -> Path:
    slug = "models--" + repo_id.replace("/", "--")
    hub = Path.home() / ".cache" / "huggingface" / "hub" / slug / "snapshots"
    snaps = sorted(hub.glob("*")) if hub.is_dir() else []
    if not snaps:
        raise FileNotFoundError(f"Cached HF snapshot not found for {repo_id} under {hub}")
    return snaps[-1]


def _set_dotted_module(root: nn.Module, dotted: str, new_mod: nn.Module) -> None:
    parts = dotted.split(".")
    parent = root
    for p in parts[:-1]:
        parent = parent[int(p)] if p.isdigit() else getattr(parent, p)
    last = parts[-1]
    if last.isdigit():
        parent[int(last)] = new_mod
    else:
        setattr(parent, last, new_mod)


def _set_dotted_param_or_buf(root: nn.Module, dotted: str, tensor: torch.Tensor) -> None:
    parts = dotted.split(".")
    parent = root
    for p in parts[:-1]:
        parent = parent[int(p)] if p.isdigit() else getattr(parent, p)
    pname = parts[-1]
    if pname in parent._parameters:
        old_p = parent._parameters[pname]
        req_grad = False if old_p is None else False
        parent._parameters[pname] = nn.Parameter(tensor, requires_grad=req_grad)
    elif pname in parent._buffers:
        parent._buffers[pname] = tensor
    else:
        raise KeyError(f"Unknown parameter/buffer {dotted!r} on {type(parent).__name__}")


# =============================================================================
# 1. Gemma-4-31B-it Memory-Safe Shard-Streamed Int8+BF16 Loader (~29.6 GiB)
# =============================================================================


class FrozenInt8Linear(nn.Module):
    """Per-row symmetric int8 + bf16 scale frozen Linear keeping 31B dense LLMs <30 GiB with full LoRA autograd."""

    def __init__(self, weight_cpu: torch.Tensor, device: torch.device) -> None:
        super().__init__()
        self.out_features, self.in_features = weight_cpu.shape
        with torch.no_grad():
            wb = weight_cpu.to(device=device)
            wf = wb.float()
            del wb
            row_max = wf.abs().amax(dim=1, keepdim=True).clamp(min=1e-8)
            q = torch.round(wf * (127.0 / row_max)).clamp(-127.0, 127.0).to(torch.int8).contiguous()
            scale = (row_max / 127.0).to(torch.bfloat16).contiguous()
            del wf, row_max
        self.register_buffer("weight_q", q, persistent=False)
        self.register_buffer("row_scale", scale, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.weight_q.to(x.dtype) * self.row_scale.to(x.dtype)
        return F.linear(x, w)


def load_gemma4_31b_for_lora(
    repo_id: str = "google/gemma-4-31B-it",
    device: str | torch.device = "cuda",
    enable_grad_ckpt: bool = True,
) -> tuple[Gemma4ForCausalLM, Any]:
    dev = torch.device(device)
    assert_mem_headroom(16.0, "before Gemma-4-31B load")
    snap = find_hf_snapshot(repo_id)
    tok = AutoTokenizer.from_pretrained(str(snap), local_files_only=True)
    raw_cfg = json.loads((snap / "config.json").read_text(encoding="utf-8"))
    tcfg = Gemma4TextConfig(**raw_cfg["text_config"])
    tcfg.use_cache = False
    tcfg._attn_implementation = "eager"

    with torch.device("meta"):
        model = Gemma4ForCausalLM(tcfg)

    wm: dict[str, str] = json.loads(
        (snap / "model.safetensors.index.json").read_text(encoding="utf-8")
    )["weight_map"]
    by_shard: dict[str, list[str]] = {}
    for ckpt_key, shard_fn in wm.items():
        if ckpt_key.startswith("model.language_model.") and not ckpt_key.startswith(
            "model.language_model.embed_vision."
        ):
            by_shard.setdefault(shard_fn, []).append(ckpt_key)

    loaded_count = 0
    for shard_fn in sorted(by_shard.keys()):
        with safe_open(snap / shard_fn, framework="pt", device="cpu") as reader:
            for ckpt_key in by_shard[shard_fn]:
                sub = ckpt_key.removeprefix("model.language_model.")
                target_key = f"model.{sub}"
                t_cpu = reader.get_tensor(ckpt_key)

                if target_key.startswith("model.layers.") and target_key.endswith(".weight") and t_cpu.ndim == 2:
                    mod_path = target_key.removesuffix(".weight")
                    q_lin = FrozenInt8Linear(t_cpu, device=dev)
                    _set_dotted_module(model, mod_path, q_lin)
                else:
                    dt = torch.bfloat16 if t_cpu.is_floating_point() else t_cpu.dtype
                    _set_dotted_param_or_buf(model, target_key, t_cpu.to(device=dev, dtype=dt).contiguous())
                del t_cpu
                loaded_count += 1

    # Materialize non-persistent Gemma-4 buffers (embed_scale = sqrt(hidden_size) & dual sliding/full RoPE inv_freq)
    emb_mod = model.model.embed_tokens
    emb_mod.register_buffer(
        "embed_scale",
        torch.tensor(float(emb_mod.scalar_embed_scale), dtype=torch.float32, device=dev),
        persistent=False,
    )
    model.model.rotary_emb = type(model.model.rotary_emb)(tcfg, device=dev)

    # Tie lm_head.weight directly to loaded model.embed_tokens.weight
    model.lm_head = nn.Linear(tcfg.hidden_size, tcfg.vocab_size, bias=False, device="meta")
    model.lm_head._parameters["weight"] = model.model.embed_tokens.weight

    meta_left = [
        n for n, p in list(model.named_parameters()) + list(model.named_buffers()) if p.is_meta
    ]
    if meta_left:
        raise RuntimeError(f"Gemma-4-31B still has uninitialized meta tensors: {meta_left[:10]}")

    model.requires_grad_(False)
    model.eval()
    if enable_grad_ckpt:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    assert_mem_headroom(12.0, f"after Gemma-4-31B load ({loaded_count} tensors)")
    return model, tok


# =============================================================================
# 2. Inkling-2-Mini Packed NVFP4 + MXFP8 GPU Loader (~19.2 GiB, 48 Loop Passes)
# =============================================================================

_E2M1_VALS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)


class PackedInkling2LoopExperts(nn.Module):
    """Keeps Inkling-2-Mini's 128 MoE experts packed in NVFP4 (layers 0..19) & MXFP8 (layers 20..23) on GPU."""

    def __init__(
        self,
        config: Inkling2LoopTextConfig,
        *,
        is_nvfp4: bool,
        w13_w: torch.Tensor,
        w13_s: torch.Tensor,
        w2_w: torch.Tensor,
        w2_s: torch.Tensor,
        w13_factor: torch.Tensor | None = None,
        w2_factor: torch.Tensor | None = None,
        byte_to_e2m1: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.num_experts = config.n_routed_experts
        self.hidden_dim = config.hidden_size
        self.intermediate_dim = config.moe_intermediate_size
        self.is_nvfp4 = is_nvfp4
        self.act_fn = Inkling2LoopSoftcappedSwiGLU(config)

        self.register_buffer("w13_w", w13_w, persistent=False)
        self.register_buffer("w13_s", w13_s, persistent=False)
        self.register_buffer("w2_w", w2_w, persistent=False)
        self.register_buffer("w2_s", w2_s, persistent=False)
        if is_nvfp4:
            assert w13_factor is not None and w2_factor is not None and byte_to_e2m1 is not None
            self.register_buffer("w13_factor", w13_factor, persistent=False)
            self.register_buffer("w2_factor", w2_factor, persistent=False)
            self.register_buffer("byte_to_e2m1", byte_to_e2m1, persistent=False)

    def _dequant_many(
        self,
        w_all: torch.Tensor,
        s_all: torch.Tensor,
        factor_all: torch.Tensor | None,
        e_ids: torch.Tensor,
        out_dtype: torch.dtype,
    ) -> torch.Tensor:
        if self.is_nvfp4:
            assert factor_all is not None
            codes = w_all[e_ids].long()                              # [M, rows, cols/2]
            bs = s_all[e_ids].float()                                # [M, rows, cols/16]
            vals = self.byte_to_e2m1[codes].reshape(*bs.shape, 16)   # [M, rows, cols/16, 16]
            fac = factor_all[e_ids]
            while fac.ndim < bs.ndim:
                fac = fac.unsqueeze(-1)
            vals = vals * (bs * fac)[..., None]
            return vals.reshape(bs.shape[0], bs.shape[1], -1).to(out_dtype)
        bs = torch.exp2(s_all[e_ids].float() - 127.0)                # [M, rows, cols/32]
        vals = w_all[e_ids].float().reshape(*bs.shape, 32) * bs[..., None]
        return vals.reshape(bs.shape[0], bs.shape[1], -1).to(out_dtype)

    def forward(
        self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor
    ) -> torch.Tensor:
        num_tokens, hidden_dim = hidden_states.shape
        top_k = top_k_index.shape[1]

        # Zero-sync batched BMM fast-path for single/small-batch autoregressive decode (T <= 8)
        if num_tokens <= 8:
            flat_idx = top_k_index.reshape(-1)
            x_rep = hidden_states.unsqueeze(1).expand(num_tokens, top_k, hidden_dim).reshape(num_tokens * top_k, 1, hidden_dim)
            w13 = self._dequant_many(
                self.w13_w,
                self.w13_s,
                self.w13_factor if self.is_nvfp4 else None,
                flat_idx,
                hidden_states.dtype,
            )
            gate_up = torch.bmm(x_rep, w13.transpose(1, 2)).squeeze(1)
            del w13
            act = self.act_fn(gate_up[:, 0::2], gate_up[:, 1::2]).unsqueeze(1)
            w2 = self._dequant_many(
                self.w2_w,
                self.w2_s,
                self.w2_factor if self.is_nvfp4 else None,
                flat_idx,
                act.dtype,
            )
            out = torch.bmm(act, w2.transpose(1, 2)).squeeze(1).view(num_tokens, top_k, hidden_dim)
            del w2
            weighted = (out.float() * top_k_weights.float().unsqueeze(-1)).sum(dim=1)
            return weighted.to(hidden_states.dtype)

        # Prefill / training path: 32-expert chunked sparse F.linear (avoids padded zero FLOPs, ~10s/step, >94 GiB free!)
        final_hidden_states = torch.zeros_like(hidden_states, dtype=torch.float32)
        with torch.no_grad():
            expert_mask = F.one_hot(top_k_index, num_classes=self.num_experts + 1).permute(2, 1, 0)
            hit_ids = torch.greater(expert_mask[: self.num_experts].sum(dim=(-1, -2)), 0).nonzero().squeeze(-1)

        for chunk_start in range(0, int(hit_ids.numel()), 32):
            c_ids = hit_ids[chunk_start : chunk_start + 32]
            w13_c = self._dequant_many(
                self.w13_w,
                self.w13_s,
                self.w13_factor if self.is_nvfp4 else None,
                c_ids,
                hidden_states.dtype,
            )
            w2_c = self._dequant_many(
                self.w2_w,
                self.w2_s,
                self.w2_factor if self.is_nvfp4 else None,
                c_ids,
                hidden_states.dtype,
            )
            for local_i in range(int(c_ids.numel())):
                e_idx = c_ids[local_i]
                top_k_pos, token_idx = torch.where(expert_mask[e_idx])
                current_state = hidden_states[token_idx]
                gate_up = F.linear(current_state, w13_c[local_i])
                act = self.act_fn(gate_up[:, 0::2], gate_up[:, 1::2])
                out = F.linear(act, w2_c[local_i]) * top_k_weights[token_idx, top_k_pos, None]
                final_hidden_states.index_add_(0, token_idx, out.to(final_hidden_states.dtype))
            del w13_c, w2_c

        return final_hidden_states.to(hidden_states.dtype)


def _map_inkling2_non_expert_key(k: str) -> str | None:
    if not k.startswith("model.llm.") or ".experts." in k or "middle_cycle_cross_pass" in k:
        return None
    if k == "model.llm.unembed.weight":
        return "lm_head.weight"
    s = "model." + k.removeprefix("model.llm.")
    s = s.replace("model.embed.weight", "model.embed_tokens.weight")
    s = s.replace("model.embed_norm.", "model.embed_tokens.embed_norm.")
    s = s.replace("model.attn_res.output_query", "model.final_input.query")
    s = re.sub(
        r"model\.attn_res\.attn_queries\.(\d+)",
        lambda m: f"model.layers.{int(m.group(1)) + 1}.attention_input.query",
        s,
    )
    s = re.sub(
        r"model\.attn_res\.mlp_queries\.(\d+)",
        lambda m: f"model.layers.{int(m.group(1))}.mlp_input.query",
        s,
    )
    s = s.replace(".controllers.attn.", ".q_message_gate.")
    s = s.replace(".controllers.k.", ".k_message_gate.")
    s = s.replace(".controllers.v.", ".v_message_gate.")
    s = s.replace(".controllers.mlp.", ".mlp_message_gate.")
    s = s.replace("_message_gate.down_weight", "_message_gate.down_proj.weight")
    s = s.replace("_message_gate.gain_weight", "_message_gate.message_gate_proj.weight")
    s = s.replace("_message_gate.forget_weight", "_message_gate.forget_gate_proj.weight")
    s = s.replace(".attn_norm.", ".input_layernorm.")
    s = s.replace(".mlp_norm.", ".post_attention_layernorm.")
    s = s.replace(".q_input_norm.", ".q_input_layernorm.")
    s = s.replace(".k_input_norm.", ".k_input_layernorm.")
    s = s.replace(".v_input_norm.", ".v_input_layernorm.")
    s = s.replace(".attn_sconv.weight", ".post_attention_convolution.conv1d.weight")
    s = s.replace(".mlp_sconv.weight", ".post_mlp_convolution.conv1d.weight")
    s = s.replace(".mlp.gate.bias", ".mlp.gate.e_score_correction_bias")
    s = s.replace(".attn.", ".self_attn.")
    s = s.replace(".self_attn.wq_du.", ".self_attn.q_proj.linear.")
    s = s.replace(".self_attn.wk_dv.", ".self_attn.k_proj.linear.")
    s = s.replace(".self_attn.wv_dv.", ".self_attn.v_proj.linear.")
    s = s.replace(".self_attn.wo_ud.", ".self_attn.o_proj.linear.")
    s = s.replace(".self_attn.gate_attn.", ".self_attn.o_proj.gate_proj.")
    s = s.replace(".self_attn.attn_sink_proj.", ".self_attn.sink_proj.")
    s = s.replace(".self_attn.wr_du.", ".self_attn.relative_position_bias.linear.")
    s = s.replace(".self_attn.rel_logits_proj.", ".self_attn.relative_position_bias.")
    s = s.replace(".self_attn.q_l2_clip.", ".self_attn.q_proj.norm.")
    s = s.replace(".self_attn.rel_l2_clip.", ".self_attn.relative_position_bias.norm.")
    if s.endswith(".self_attn.k_sconv.weight"):
        s = s[: -len(".self_attn.k_sconv.weight")] + ".self_attn.k_proj.sconv.conv1d.weight"
    elif s.endswith(".self_attn.v_sconv.weight"):
        s = s[: -len(".self_attn.v_sconv.weight")] + ".self_attn.v_proj.sconv.conv1d.weight"
    elif s.endswith(".self_attn.k_sconv.static_w"):
        s = s[: -len(".self_attn.k_sconv.static_w")] + ".self_attn.k_proj.sconv.static_weight"
    elif s.endswith(".self_attn.v_sconv.static_w"):
        s = s[: -len(".self_attn.v_sconv.static_w")] + ".self_attn.v_proj.sconv.static_weight"
    elif s.endswith(".self_attn.k_sconv.weight_proj"):
        s = s[: -len(".self_attn.k_sconv.weight_proj")] + ".self_attn.k_proj.sconv.weight_proj.weight"
    elif s.endswith(".self_attn.v_sconv.weight_proj"):
        s = s[: -len(".self_attn.v_sconv.weight_proj")] + ".self_attn.v_proj.sconv.weight_proj.weight"
    return s


_FP32_STRICT_SUBSTRINGS = (
    "e_score_correction_bias",
    "mlp.gate.weight",
    "post_attention_convolution",
    "post_mlp_convolution",
    "sconv.conv1d",
    "attention_input",
    "mlp_input",
    "final_input",
    "message_input",
    "message_gate_proj",
    "forget_gate_proj",
)


def load_inkling2_mini_for_lora(
    repo_id: str = "thinkingmachines/Inkling-2-Mini",
    device: str | torch.device = "cuda",
    enable_grad_ckpt: bool = True,
) -> tuple[Inkling2LoopForCausalLM, Any]:
    dev = torch.device(device)
    assert_mem_headroom(16.0, "before Inkling-2-Mini load")
    snap = find_hf_snapshot(repo_id)
    tok = AutoTokenizer.from_pretrained(str(snap), local_files_only=True)
    raw_cfg = json.loads((snap / "config.json").read_text(encoding="utf-8"))
    tcfg = Inkling2LoopTextConfig(**raw_cfg["text_config"])
    tcfg.use_cache = False

    with torch.device("meta"):
        model = Inkling2LoopForCausalLM(tcfg)

    wm: dict[str, str] = json.loads(
        (snap / "model.safetensors.index.json").read_text(encoding="utf-8")
    )["weight_map"]
    readers = {
        fn: safe_open(snap / fn, framework="pt", device="cpu")
        for fn in sorted(set(wm.values()))
    }

    def get_t(key: str) -> torch.Tensor:
        return readers[wm[key]].get_tensor(key)

    e2m1_t = torch.tensor(_E2M1_VALS, dtype=torch.float32, device=dev)
    b_idx = torch.arange(256, device=dev)
    byte_to_e2m1 = torch.stack((e2m1_t[b_idx & 0xF], e2m1_t[b_idx >> 4]), dim=-1).contiguous()

    # 1) Replace all 24 MoE expert blocks with PackedInkling2LoopExperts (13.5 GiB instead of 41 GiB!)
    for l_idx in range(tcfg.num_hidden_layers):
        epfx = f"model.llm.layers.{l_idx}.mlp.experts"
        is_nvfp4 = f"{epfx}.w13_weight_amax" in wm
        w13_w = get_t(f"{epfx}.w13_weight").to(dev).contiguous()
        w13_s = get_t(f"{epfx}.w13_weight_scale").to(dev).contiguous()
        w2_w = get_t(f"{epfx}.w2_weight").to(dev).contiguous()
        w2_s = get_t(f"{epfx}.w2_weight_scale").to(dev).contiguous()
        if is_nvfp4:
            w13_fac = (
                get_t(f"{epfx}.w13_weight_amax").float()
                / get_t(f"{epfx}.w13_weight_outer_scale_denominator").float()
            ).to(dev)
            w2_fac = (
                get_t(f"{epfx}.w2_weight_amax").float()
                / get_t(f"{epfx}.w2_weight_outer_scale_denominator").float()
            ).to(dev)
            packed_exp = PackedInkling2LoopExperts(
                tcfg,
                is_nvfp4=True,
                w13_w=w13_w,
                w13_s=w13_s,
                w2_w=w2_w,
                w2_s=w2_s,
                w13_factor=w13_fac,
                w2_factor=w2_fac,
                byte_to_e2m1=byte_to_e2m1,
            )
        else:
            packed_exp = PackedInkling2LoopExperts(
                tcfg,
                is_nvfp4=False,
                w13_w=w13_w,
                w13_s=w13_s,
                w2_w=w2_w,
                w2_s=w2_s,
            )
        model.model.layers[l_idx].mlp.experts = packed_exp

    # 2) Merge middle_cycle_cross_pass_queries + kv_queries -> model.message_input.query
    q_cp = get_t("model.llm.middle_cycle_cross_pass_queries").float().unflatten(0, (-1, 2))
    kv_cp = get_t("model.llm.middle_cycle_cross_pass_kv_queries").float().unflatten(0, (-1, 2))
    merged_q = torch.cat([q_cp[:, :1], kv_cp, q_cp[:, 1:]], dim=1).contiguous().to(dev)
    _set_dotted_param_or_buf(model, "model.message_input.query", merged_q)

    # 3) Stream all remaining 644 non-expert parameters
    loaded_non_exp = {"model.message_input.query"}
    for ckpt_key in wm:
        t_key = _map_inkling2_non_expert_key(ckpt_key)
        if t_key is None:
            continue
        t_cpu = get_t(ckpt_key)
        if t_key == "lm_head.weight":
            t_cpu = t_cpu[: tcfg.unpadded_vocab_size]
        keep_f32 = any(sub in t_key for sub in _FP32_STRICT_SUBSTRINGS)
        dt = torch.float32 if keep_f32 else torch.bfloat16
        _set_dotted_param_or_buf(model, t_key, t_cpu.to(device=dev, dtype=dt).contiguous())
        del t_cpu
        loaded_non_exp.add(t_key)

    # Verify zero remaining meta parameters or buffers
    meta_left = [
        n for n, p in list(model.named_parameters()) + list(model.named_buffers()) if p.is_meta
    ]
    if meta_left:
        raise RuntimeError(f"Inkling-2-Mini still has uninitialized meta tensors: {meta_left[:10]}")

    model.requires_grad_(False)
    model.eval()
    if enable_grad_ckpt:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    assert_mem_headroom(14.0, f"after Inkling-2-Mini load ({len(loaded_non_exp)} non-expert tensors)")
    return model, tok


def unload_model(*objs: Any) -> None:
    for _ in objs:
        pass
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
