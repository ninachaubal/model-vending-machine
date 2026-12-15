from __future__ import annotations

import gc
import json
import re
import struct
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from transformers import AutoTokenizer
from transformers.activations import ACT2FN


def _fast_causal_conv1d_fn(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    activation: str | None = None,
    dilation: int = 1,
    **kwargs: Any,
) -> torch.Tensor:
    """Zero-MIOpen exact depthwise causal conv1d (eliminates 25s/shape ROCm hiprtc JIT compiles)."""
    del kwargs
    in_dt = hidden_states.dtype
    x = hidden_states.to(weight.dtype)
    k_sz = int(weight.shape[-1])
    seq_len = int(x.shape[-1])
    pad = (k_sz - 1) * int(dilation)
    x_pad = F.pad(x, (pad, 0)) if pad > 0 else x
    acc = x_pad[:, :, 0:seq_len] * weight[:, 0].view(1, -1, 1)
    for k in range(1, k_sz):
        off = k * int(dilation)
        acc = acc + x_pad[:, :, off : off + seq_len] * weight[:, k].view(1, -1, 1)
    if bias is not None:
        acc = acc + bias.to(acc.dtype).view(1, -1, 1)
    if activation is not None:
        acc = ACT2FN[activation](acc)
    return acc.to(in_dt)


def _fast_causal_conv1d_update(
    hidden_states: torch.Tensor,
    conv_state: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    activation: str | None = None,
) -> torch.Tensor:
    """Zero-MIOpen exact single/multi-step depthwise causal conv1d state update."""
    in_dt = hidden_states.dtype
    seq_len = int(hidden_states.shape[-1])
    state_len = int(conv_state.shape[-1])
    x_new = torch.cat([conv_state, hidden_states], dim=-1).to(weight.dtype)
    conv_state.copy_(x_new[:, :, -state_len:])
    k_sz = int(weight.shape[-1])
    start0 = int(x_new.shape[-1]) - seq_len - (k_sz - 1)
    acc = x_new[:, :, start0 : start0 + seq_len] * weight[:, 0].view(1, -1, 1)
    for k in range(1, k_sz):
        s = start0 + k
        acc = acc + x_new[:, :, s : s + seq_len] * weight[:, k].view(1, -1, 1)
    if bias is not None:
        acc = acc + bias.to(acc.dtype).view(1, -1, 1)
    if activation is not None:
        acc = ACT2FN[activation](acc)
    return acc.to(in_dt)


def _install_zero_miopen_conv1d(mod: Any) -> None:
    if hasattr(mod, "causal_conv1d_fn"):
        fn_obj = getattr(mod, "causal_conv1d_fn")
        if isinstance(fn_obj, nn.Module):
            fn_obj.forward = _fast_causal_conv1d_fn  # type: ignore[method-assign]
        else:
            setattr(mod, "causal_conv1d_fn", _fast_causal_conv1d_fn)
    if hasattr(mod, "causal_conv1d_update"):
        up_obj = getattr(mod, "causal_conv1d_update")
        if isinstance(up_obj, nn.Module):
            up_obj.forward = _fast_causal_conv1d_update  # type: ignore[method-assign]
        else:
            setattr(mod, "causal_conv1d_update", _fast_causal_conv1d_update)


def mem_available_gb() -> float:
    try:
        with open("/proc/meminfo", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) / (1024.0 * 1024.0)
    except OSError:
        pass
    return 64.0


def gtt_available_gb() -> float:
    for card in ("card1", "card0"):
        gtt_dir = Path(f"/sys/class/drm/{card}/device")
        tot_p = gtt_dir / "mem_info_gtt_total"
        used_p = gtt_dir / "mem_info_gtt_used"
        if tot_p.is_file() and used_p.is_file():
            try:
                tot = int(tot_p.read_text(encoding="utf-8").strip())
                used = int(used_p.read_text(encoding="utf-8").strip())
                if tot > 0:
                    return (tot - used) / (1024.0**3)
            except (OSError, ValueError):
                continue
    return 64.0


def assert_mem_headroom(min_gb: float = 18.0, stage: str = "") -> float:
    avail_ram = mem_available_gb()
    avail_gtt = gtt_available_gb()
    avail = min(avail_ram, avail_gtt)
    if avail < min_gb:
        raise MemoryError(
            f"[mvm MemoryGuard] Aborting at {stage}: MemAvail={avail_ram:.2f} GiB, "
            f"GTTAvail={avail_gtt:.2f} GiB < {min_gb:.2f} GiB safety floor."
        )
    return avail


def unload_model(*objs: Any) -> None:
    del objs
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def resolve_hf_snapshot(repo_id: str) -> Path:
    p = Path(repo_id)
    if p.is_dir():
        return p
    slug = "models--" + repo_id.replace("/", "--")
    hub = Path.home() / ".cache" / "huggingface" / "hub" / slug / "snapshots"
    snaps = sorted(hub.glob("*")) if hub.is_dir() else []
    if snaps:
        return snaps[-1]
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(repo_id))


def _set_dotted_module(root: nn.Module, dotted: str, new_mod: nn.Module) -> None:
    parts = dotted.split(".")
    parent: Any = root
    for p in parts[:-1]:
        parent = parent[int(p)] if p.isdigit() else getattr(parent, p)
    last = parts[-1]
    if last.isdigit():
        parent[int(last)] = new_mod
    else:
        setattr(parent, last, new_mod)


def _set_dotted_param_or_buf(root: nn.Module, dotted: str, tensor: torch.Tensor) -> None:
    parts = dotted.split(".")
    parent: Any = root
    for p in parts[:-1]:
        parent = parent[int(p)] if p.isdigit() else getattr(parent, p)
    pname = parts[-1]
    if pname in parent._parameters:
        parent._parameters[pname] = nn.Parameter(tensor, requires_grad=False)
    elif pname in parent._buffers:
        parent._buffers[pname] = tensor
    else:
        raise KeyError(f"Unknown parameter/buffer {dotted!r} on {type(parent).__name__}")


def _enable_activation_ckpt(model: nn.Module) -> None:
    if hasattr(model, "activation_checkpointing_enable"):
        model.activation_checkpointing_enable(
            activation_checkpointing_kwargs={"use_reentrant": False}
        )
    elif hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )


def disable_activation_ckpt(model: nn.Module) -> None:
    if hasattr(model, "activation_checkpointing_disable"):
        model.activation_checkpointing_disable()
    elif hasattr(model, "gradient_checkpointing_disable"):
        model.gradient_checkpointing_disable()


# =============================================================================
# 1. Gemma-4-31B Memory-Safe Shard-Streamed Int8 + BF16 Loader (~29.6 GiB)
# =============================================================================


class FrozenInt8Linear(nn.Module):
    """Per-row symmetric int8 + bf16 scale frozen Linear keeping 31B dense LLMs <30 GiB with full LoRA autograd."""

    def __init__(self, weight_cpu: torch.Tensor, device: torch.device) -> None:
        super().__init__()
        self.out_features, self.in_features = int(weight_cpu.shape[0]), int(weight_cpu.shape[1])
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
        with torch.no_grad():
            w = self.weight_q.to(x.dtype)
            w.mul_(self.row_scale.to(x.dtype))
        return F.linear(x, w)


def load_gemma4_31b(
    repo_id: str = "google/gemma-4-31B-it",
    device: str | torch.device = "cuda",
    enable_grad_ckpt: bool = False,
) -> tuple[nn.Module, Any]:
    from transformers.models.gemma4 import Gemma4ForCausalLM, Gemma4TextConfig

    dev = torch.device(device)
    assert_mem_headroom(22.0, "before Gemma-4-31B load")
    snap = resolve_hf_snapshot(repo_id)
    tok = AutoTokenizer.from_pretrained(str(snap), local_files_only=True, trust_remote_code=False)
    raw_cfg = json.loads((snap / "config.json").read_text(encoding="utf-8"))
    tcfg = Gemma4TextConfig(**raw_cfg.get("text_config", raw_cfg))
    tcfg.use_cache = not enable_grad_ckpt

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
                if (
                    target_key.startswith("model.layers.")
                    and target_key.endswith(".weight")
                    and t_cpu.ndim == 2
                ):
                    mod_path = target_key.removesuffix(".weight")
                    _set_dotted_module(model, mod_path, FrozenInt8Linear(t_cpu, device=dev))
                else:
                    dt = torch.bfloat16 if t_cpu.is_floating_point() else t_cpu.dtype
                    _set_dotted_param_or_buf(
                        model, target_key, t_cpu.to(device=dev, dtype=dt).contiguous()
                    )
                del t_cpu
                loaded_count += 1

    emb_mod = model.model.embed_tokens
    emb_mod.register_buffer(
        "embed_scale",
        torch.tensor(float(emb_mod.scalar_embed_scale), dtype=torch.float32, device=dev),
        persistent=False,
    )
    model.model.rotary_emb = type(model.model.rotary_emb)(tcfg).to(dev)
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
        _enable_activation_ckpt(model)
    assert_mem_headroom(18.0, f"after Gemma-4-31B load ({loaded_count} tensors)")
    return model, tok


# =============================================================================
# 2. Inkling-2-Mini Packed NVFP4 + MXFP8 GPU Loader (~19.2 GiB, 48 Loop Passes)
# =============================================================================

_E2M1_VALS = (
    0.0,
    0.5,
    1.0,
    1.5,
    2.0,
    3.0,
    4.0,
    6.0,
    -0.0,
    -0.5,
    -1.0,
    -1.5,
    -2.0,
    -3.0,
    -4.0,
    -6.0,
)


class PackedInkling2LoopExperts(nn.Module):
    """Keeps Inkling-2-Mini's 128 MoE experts packed in NVFP4 (layers 0..19) & MXFP8 (layers 20..23) on GPU."""

    def __init__(
        self,
        config: Any,
        *,
        act_fn: nn.Module,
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
        self.act_fn = act_fn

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
            fac = factor_all[e_ids]
            bs_f = s_all[e_ids].float()
            while fac.ndim < bs_f.ndim:
                fac = fac.unsqueeze(-1)
            scale = (bs_f * fac).to(out_dtype).unsqueeze(-1)
            lut = self.byte_to_e2m1.to(out_dtype)
            vals = lut[w_all[e_ids].int()].reshape(*scale.shape[:-1], 16)
            vals.mul_(scale)
            return vals.view(scale.shape[0], scale.shape[1], -1)
        bs = torch.exp2(s_all[e_ids].float() - 127.0).to(out_dtype).unsqueeze(-1)
        vals = w_all[e_ids].to(out_dtype).reshape(*bs.shape[:-1], 32)
        vals.mul_(bs)
        return vals.view(bs.shape[0], bs.shape[1], -1)

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        num_tokens, hidden_dim = hidden_states.shape
        top_k = top_k_index.shape[1]

        if num_tokens <= 2:
            flat_idx = top_k_index.reshape(-1)
            x_rep = (
                hidden_states.unsqueeze(1)
                .expand(num_tokens, top_k, hidden_dim)
                .reshape(num_tokens * top_k, 1, hidden_dim)
            )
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
            return (out.float() * top_k_weights.float().unsqueeze(-1)).sum(dim=1).to(
                hidden_states.dtype
            )

        final_hidden_states = torch.zeros_like(hidden_states, dtype=torch.float32)
        with torch.no_grad():
            flat_exp = top_k_index.reshape(-1)
            perm = torch.argsort(flat_exp)
            tok_sorted = torch.div(perm, top_k, rounding_mode="floor")
            pos_sorted = perm - tok_sorted * top_k
            counts_cpu = torch.bincount(flat_exp, minlength=self.num_experts).cpu().tolist()

        active_spans: list[tuple[int, int, int]] = []
        cursor = 0
        for e_id in range(self.num_experts):
            cnt = int(counts_cpu[e_id]) if e_id < len(counts_cpu) else 0
            if cnt > 0:
                active_spans.append((e_id, cursor, cursor + cnt))
            cursor += cnt

        for chunk_start in range(0, len(active_spans), 16):
            span_chunk = active_spans[chunk_start : chunk_start + 16]
            c_ids = torch.tensor(
                [sp[0] for sp in span_chunk], dtype=torch.long, device=hidden_states.device
            )
            with torch.no_grad():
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
            for local_i, (_, s_off, e_off) in enumerate(span_chunk):
                token_idx = tok_sorted[s_off:e_off]
                top_k_pos = pos_sorted[s_off:e_off]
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


_INKLING_FP32_SUBSTRINGS = (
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


def load_inkling2_mini(
    repo_id: str = "thinkingmachines/Inkling-2-Mini",
    device: str | torch.device = "cuda",
    enable_grad_ckpt: bool = False,
) -> tuple[nn.Module, Any]:
    import transformers.models.inkling2_loop.modeling_inkling2_loop as ink_mod
    from transformers.models.inkling2_loop.modeling_inkling2_loop import (
        Inkling2LoopForCausalLM,
        Inkling2LoopSoftcappedSwiGLU,
        Inkling2LoopTextConfig,
    )

    _install_zero_miopen_conv1d(ink_mod)

    dev = torch.device(device)
    assert_mem_headroom(18.0, "before Inkling-2-Mini load")
    snap = resolve_hf_snapshot(repo_id)
    tok = AutoTokenizer.from_pretrained(str(snap), local_files_only=True, trust_remote_code=False)
    raw_cfg = json.loads((snap / "config.json").read_text(encoding="utf-8"))
    tcfg = Inkling2LoopTextConfig(**raw_cfg.get("text_config", raw_cfg))
    tcfg.use_cache = not enable_grad_ckpt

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

    for l_idx in range(tcfg.num_hidden_layers):
        epfx = f"model.llm.layers.{l_idx}.mlp.experts"
        is_nvfp4 = f"{epfx}.w13_weight_amax" in wm
        w13_w = get_t(f"{epfx}.w13_weight").to(dev).contiguous()
        w13_s = get_t(f"{epfx}.w13_weight_scale").to(dev).contiguous()
        w2_w = get_t(f"{epfx}.w2_weight").to(dev).contiguous()
        w2_s = get_t(f"{epfx}.w2_weight_scale").to(dev).contiguous()
        act_mod = Inkling2LoopSoftcappedSwiGLU(tcfg)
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
                act_fn=act_mod,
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
                act_fn=act_mod,
                is_nvfp4=False,
                w13_w=w13_w,
                w13_s=w13_s,
                w2_w=w2_w,
                w2_s=w2_s,
            )
        model.model.layers[l_idx].mlp.experts = packed_exp

    q_cp = get_t("model.llm.middle_cycle_cross_pass_queries").float().unflatten(0, (-1, 2))
    kv_cp = get_t("model.llm.middle_cycle_cross_pass_kv_queries").float().unflatten(0, (-1, 2))
    merged_q = torch.cat([q_cp[:, :1], kv_cp, q_cp[:, 1:]], dim=1).contiguous().to(dev)
    _set_dotted_param_or_buf(model, "model.message_input.query", merged_q)

    loaded_non_exp = {"model.message_input.query"}
    for ckpt_key in wm:
        t_key = _map_inkling2_non_expert_key(ckpt_key)
        if t_key is None:
            continue
        t_cpu = get_t(ckpt_key)
        if t_key == "lm_head.weight":
            t_cpu = t_cpu[: tcfg.unpadded_vocab_size]
        keep_f32 = any(sub in t_key for sub in _INKLING_FP32_SUBSTRINGS)
        dt = torch.float32 if keep_f32 else torch.bfloat16
        _set_dotted_param_or_buf(model, t_key, t_cpu.to(device=dev, dtype=dt).contiguous())
        del t_cpu
        loaded_non_exp.add(t_key)
    del readers

    meta_left = [
        n for n, p in list(model.named_parameters()) + list(model.named_buffers()) if p.is_meta
    ]
    if meta_left:
        raise RuntimeError(f"Inkling-2-Mini still has uninitialized meta tensors: {meta_left[:10]}")

    model.requires_grad_(False)
    model.eval()
    if enable_grad_ckpt:
        _enable_activation_ckpt(model)
    assert_mem_headroom(16.0, f"after Inkling-2-Mini load ({len(loaded_non_exp)} dense tensors)")
    return model, tok


# =============================================================================
# 3. Qwen4-35B-A3B Zero-RAM Mmap PLE + Int8 256-Expert MoE Loader (~35.3 GiB)
# =============================================================================


class MmapShardedNGramEmbedding(nn.Module):
    """Zero-VRAM, zero-RSS OS-mmap lookup over Qwen4-35B-A3B's 128 x [1,250,028 x 128] (38.2 GiB) PLE n-gram shards."""

    def __init__(self, shard_tensors: list[torch.Tensor]) -> None:
        super().__init__()
        self.shards = shard_tensors
        self.num_shards = len(shard_tensors)
        self.rows_per_shard = int(shard_tensors[0].shape[0])
        self.embed_dim = int(shard_tensors[0].shape[1])

    @property
    def weight(self) -> torch.Tensor:
        # Expose CPU device metadata for Qwen4MoeTextNGramEmbedding.forward without registering a 38 GiB buffer
        return self.shards[0]

    def _apply(self, fn: Any, recurse: bool = True) -> "MmapShardedNGramEmbedding":
        # Keep OS-mmap CPU views pinned off GPU even if parent model calls `.to("cuda")`
        del fn, recurse
        return self

    @classmethod
    def from_snapshot(
        cls, snap: Path, wm: dict[str, str], layer_idx: int = 1
    ) -> "MmapShardedNGramEmbedding":
        prefix = f"model.language_model.layers.{layer_idx}.ple.ple_embedding.ngram_embedding.shard_"
        shard_keys = [k for k in wm if k.startswith(prefix) and k.endswith(".weight")]
        shard_keys.sort(key=lambda k: int(k.removeprefix(prefix).removesuffix(".weight")))

        file_storages: dict[str, tuple[torch.UntypedStorage, int, dict[str, Any]]] = {}
        views: list[torch.Tensor] = []
        for sk in shard_keys:
            fn = wm[sk]
            if fn not in file_storages:
                fp = snap / fn
                with open(fp, "rb") as f:
                    hlen = struct.unpack("<Q", f.read(8))[0]
                    hdr = json.loads(f.read(hlen).decode("utf-8"))
                nbytes = fp.stat().st_size
                st = torch.UntypedStorage.from_file(str(fp), shared=False, nbytes=nbytes)
                file_storages[fn] = (st, 8 + hlen, hdr)
            st, data_base, hdr = file_storages[fn]
            info = hdr[sk]
            start_b, _ = info["data_offsets"]
            byte_off = data_base + int(start_b)
            rows, cols = int(info["shape"][0]), int(info["shape"][1])
            view = torch.empty(0, dtype=torch.bfloat16).set_(st, byte_off // 2, (rows, cols))
            views.append(view)
        return cls(views)

    def forward(self, ngram_ids: torch.Tensor) -> torch.Tensor:
        orig_dev = ngram_ids.device
        orig_shape = ngram_ids.shape
        flat = ngram_ids.detach().to("cpu", dtype=torch.long).reshape(-1)
        s_idx = torch.div(flat, self.rows_per_shard, rounding_mode="floor")
        r_idx = flat - s_idx * self.rows_per_shard

        out_cpu = torch.empty((flat.numel(), self.embed_dim), dtype=torch.bfloat16)
        for sid in torch.unique(s_idx).tolist():
            mask = s_idx == sid
            out_cpu[mask] = self.shards[sid][r_idx[mask]]
        return out_cpu.view(*orig_shape, self.embed_dim).to(orig_dev)


class PackedInt8Qwen4MoeExperts(nn.Module):
    """Per-row symmetric int8 + bf16 scale packed 256-expert MoE block (cuts 60 GiB -> 30 GiB on GPU)."""

    def __init__(
        self,
        config: Any,
        gate_up_cpu: torch.Tensor,
        down_cpu: torch.Tensor,
        device: torch.device,
    ) -> None:
        super().__init__()
        self.num_experts = config.num_experts
        self.hidden_dim = config.hidden_size
        self.intermediate_dim = config.moe_intermediate_size
        self.act_fn = F.silu if getattr(config, "hidden_act", "silu") == "silu" else nn.SiLU()

        gu_q, gu_s = self._quantize_3d_on_gpu(gate_up_cpu, device)
        dn_q, dn_s = self._quantize_3d_on_gpu(down_cpu, device)
        self.register_buffer("gate_up_q", gu_q, persistent=False)
        self.register_buffer("gate_up_scale", gu_s, persistent=False)
        self.register_buffer("down_q", dn_q, persistent=False)
        self.register_buffer("down_scale", dn_s, persistent=False)

    @staticmethod
    def _quantize_3d_on_gpu(
        w_cpu: torch.Tensor, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        e_tot, rows, cols = w_cpu.shape
        q_out = torch.empty((e_tot, rows, cols), dtype=torch.int8, device=device)
        s_out = torch.empty((e_tot, rows, 1), dtype=torch.bfloat16, device=device)
        with torch.no_grad():
            for s in range(0, e_tot, 64):
                e = min(s + 64, e_tot)
                wb = w_cpu[s:e].to(device=device)
                wf = wb.float()
                del wb
                rmax = wf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
                q_out[s:e] = torch.round(wf * (127.0 / rmax)).clamp(-127.0, 127.0).to(torch.int8)
                s_out[s:e] = (rmax / 127.0).to(torch.bfloat16)
                del wf, rmax
        return q_out, s_out

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        num_tokens, hidden_dim = hidden_states.shape
        top_k = top_k_index.shape[1]

        if num_tokens <= 2:
            flat_idx = top_k_index.reshape(-1)
            x_rep = (
                hidden_states.unsqueeze(1)
                .expand(num_tokens, top_k, hidden_dim)
                .reshape(num_tokens * top_k, 1, hidden_dim)
            )
            with torch.no_grad():
                gu_w = self.gate_up_q[flat_idx].to(hidden_states.dtype)
                gu_w.mul_(self.gate_up_scale[flat_idx].to(hidden_states.dtype))
            gate, up = torch.bmm(x_rep, gu_w.transpose(1, 2)).squeeze(1).chunk(2, dim=-1)
            del gu_w
            act = (self.act_fn(gate) * up).unsqueeze(1)
            with torch.no_grad():
                dn_w = self.down_q[flat_idx].to(act.dtype)
                dn_w.mul_(self.down_scale[flat_idx].to(act.dtype))
            out = torch.bmm(act, dn_w.transpose(1, 2)).squeeze(1).view(num_tokens, top_k, hidden_dim)
            del dn_w
            return (out.float() * top_k_weights.float().unsqueeze(-1)).sum(dim=1).to(
                hidden_states.dtype
            )

        final_hidden_states = torch.zeros_like(hidden_states, dtype=torch.float32)
        with torch.no_grad():
            flat_exp = top_k_index.reshape(-1)
            perm = torch.argsort(flat_exp)
            tok_sorted = torch.div(perm, top_k, rounding_mode="floor")
            pos_sorted = perm - tok_sorted * top_k
            counts_cpu = torch.bincount(flat_exp, minlength=self.num_experts).cpu().tolist()

        active_spans: list[tuple[int, int, int]] = []
        cursor = 0
        for e_id in range(self.num_experts):
            cnt = int(counts_cpu[e_id]) if e_id < len(counts_cpu) else 0
            if cnt > 0:
                active_spans.append((e_id, cursor, cursor + cnt))
            cursor += cnt

        for chunk_start in range(0, len(active_spans), 32):
            span_chunk = active_spans[chunk_start : chunk_start + 32]
            c_ids = torch.tensor(
                [sp[0] for sp in span_chunk], dtype=torch.long, device=hidden_states.device
            )
            with torch.no_grad():
                gu_c = self.gate_up_q[c_ids].to(hidden_states.dtype)
                gu_c.mul_(self.gate_up_scale[c_ids].to(hidden_states.dtype))
                dn_c = self.down_q[c_ids].to(hidden_states.dtype)
                dn_c.mul_(self.down_scale[c_ids].to(hidden_states.dtype))
            for local_i, (_, s_off, e_off) in enumerate(span_chunk):
                token_idx = tok_sorted[s_off:e_off]
                top_k_pos = pos_sorted[s_off:e_off]
                current_state = hidden_states[token_idx]
                gate, up = F.linear(current_state, gu_c[local_i]).chunk(2, dim=-1)
                act = self.act_fn(gate) * up
                out = F.linear(act, dn_c[local_i]) * top_k_weights[token_idx, top_k_pos, None]
                final_hidden_states.index_add_(0, token_idx, out.to(final_hidden_states.dtype))
            del gu_c, dn_c

        return final_hidden_states.to(hidden_states.dtype)


def load_qwen4_35b(
    repo_id: str = "Qwen/Qwen4-35B-A3B",
    device: str | torch.device = "cuda",
    enable_grad_ckpt: bool = False,
) -> tuple[nn.Module, Any]:
    import transformers.models.qwen4_moe.modeling_qwen4_moe as q4_mod
    from transformers.models.qwen4_moe.modeling_qwen4_moe import (
        Qwen4MoeForCausalLM,
        Qwen4MoeTextConfig,
        _build_layer_multipliers,
    )

    _install_zero_miopen_conv1d(q4_mod)

    dev = torch.device(device)
    assert_mem_headroom(24.0, "before Qwen4-35B-A3B load")
    snap = resolve_hf_snapshot(repo_id)
    tok_dir = snap / "tokenizer-compat" if (snap / "tokenizer-compat").is_dir() else snap
    tok = AutoTokenizer.from_pretrained(
        str(tok_dir), local_files_only=True, trust_remote_code=False
    )

    raw_cfg = json.loads((snap / "config.json").read_text(encoding="utf-8"))
    tcfg = Qwen4MoeTextConfig(**raw_cfg.get("text_config", raw_cfg))
    tcfg.use_cache = not enable_grad_ckpt

    with torch.device("meta"):
        model = Qwen4MoeForCausalLM(tcfg)

    wm: dict[str, str] = json.loads(
        (snap / "model.safetensors.index.json").read_text(encoding="utf-8")
    )["weight_map"]

    for ple_idx, ple_1idx in enumerate(tcfg.ple_layer_ids):
        l_idx = ple_1idx - 1
        ple_emb = model.model.layers[l_idx].ple.ple_embedding
        ple_emb.layer_multipliers = nn.Buffer(
            _build_layer_multipliers(
                ple_emb.unigram_vocab_size, ple_emb.ngram_size, ple_idx, ple_emb.seed
            ).to(dev),
            persistent=False,
        )
        ple_emb.ngram_heads_vocab_sizes = nn.Buffer(
            torch.tensor(ple_emb.head_vocab_sizes, dtype=torch.long, device=dev),
            persistent=False,
        )
        ple_emb.ngram_heads_offsets = nn.Buffer(
            torch.tensor(ple_emb.head_offsets, dtype=torch.long, device=dev),
            persistent=False,
        )
        ple_emb.ngram_embedding = MmapShardedNGramEmbedding.from_snapshot(
            snap, wm, layer_idx=l_idx
        )

    unique_exp_shards = sorted(
        {
            wm[f"model.language_model.layers.{l}.mlp.experts.{p}"]
            for l in range(tcfg.num_hidden_layers)
            for p in ("gate_up_proj", "down_proj")
        }
    )
    exp_readers = {fn: safe_open(snap / fn, framework="pt", device="cpu") for fn in unique_exp_shards}
    for l_idx in range(tcfg.num_hidden_layers):
        gu_k = f"model.language_model.layers.{l_idx}.mlp.experts.gate_up_proj"
        dn_k = f"model.language_model.layers.{l_idx}.mlp.experts.down_proj"
        gu_cpu = exp_readers[wm[gu_k]].get_tensor(gu_k)
        dn_cpu = exp_readers[wm[dn_k]].get_tensor(dn_k)
        model.model.layers[l_idx].mlp.experts = PackedInt8Qwen4MoeExperts(
            tcfg, gu_cpu, dn_cpu, device=dev
        )
        del gu_cpu, dn_cpu
    del exp_readers

    dense_by_shard: dict[str, list[tuple[str, str]]] = {}
    for ckpt_key, shard_fn in wm.items():
        if ckpt_key == "lm_head.weight":
            dense_by_shard.setdefault(shard_fn, []).append((ckpt_key, "lm_head.weight"))
        elif ckpt_key.startswith("model.language_model."):
            if ".mlp.experts." in ckpt_key or ".ngram_embedding.shard_" in ckpt_key:
                continue
            t_key = "model." + ckpt_key.removeprefix("model.language_model.")
            dense_by_shard.setdefault(shard_fn, []).append((ckpt_key, t_key))

    loaded_dense = 0
    for shard_fn in sorted(dense_by_shard.keys()):
        with safe_open(snap / shard_fn, framework="pt", device="cpu") as reader:
            for ckpt_key, t_key in dense_by_shard[shard_fn]:
                t_cpu = reader.get_tensor(ckpt_key)
                if t_cpu.is_floating_point():
                    dt = (
                        torch.float32
                        if any(s in t_key for s in ("A_log", "dt_bias"))
                        else torch.bfloat16
                    )
                else:
                    dt = t_cpu.dtype
                _set_dotted_param_or_buf(
                    model, t_key, t_cpu.to(device=dev, dtype=dt).contiguous()
                )
                del t_cpu
                loaded_dense += 1

    model.model.rotary_emb = type(model.model.rotary_emb)(tcfg).to(dev)

    meta_left = [
        n for n, p in list(model.named_parameters()) + list(model.named_buffers()) if p.is_meta
    ]
    if meta_left:
        raise RuntimeError(f"Qwen4-35B-A3B still has uninitialized meta tensors: {meta_left[:10]}")

    model.requires_grad_(False)
    model.eval()
    if enable_grad_ckpt:
        _enable_activation_ckpt(model)
    assert_mem_headroom(18.0, f"after Qwen4-35B-A3B load ({loaded_dense} dense tensors)")
    return model, tok


def maybe_load_large_causal_lm(
    repo_id: str,
    *,
    device: str | torch.device = "cuda",
    enable_grad_ckpt: bool = False,
) -> tuple[nn.Module, Any] | None:
    """Dispatch memory-safe single-GPU loaders for 26B-35B open-weight architectures."""
    low = repo_id.lower()
    if "inkling-2-mini" in low or "inkling2-mini" in low:
        return load_inkling2_mini(repo_id=repo_id, device=device, enable_grad_ckpt=enable_grad_ckpt)
    if "gemma-4-31b" in low or "gemma4-31b" in low:
        return load_gemma4_31b(repo_id=repo_id, device=device, enable_grad_ckpt=enable_grad_ckpt)
    if "qwen4-35b" in low or "qwen-4-35b" in low:
        return load_qwen4_35b(repo_id=repo_id, device=device, enable_grad_ckpt=enable_grad_ckpt)
    return None
