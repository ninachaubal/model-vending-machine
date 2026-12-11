from __future__ import annotations

import json
import struct
import sys
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from transformers import AutoTokenizer

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from _large_lora_loaders import (  # noqa: E402
     _set_dotted_param_or_buf,
    assert_mem_headroom,
    find_hf_snapshot,
)
from _qwen4_moe import Qwen4MoeForCausalLM, Qwen4MoeTextConfig  # noqa: E402


class MmapShardedNGramEmbedding(nn.Module):
    """Zero-VRAM, zero-RSS OS-mmap lookup over Qwen4-35B-A3B's 128 x [1,250,028 x 128] (38.2 GiB) PLE n-gram shards."""

    def __init__(self, shard_tensors: list[torch.Tensor]) -> None:
        super().__init__()
        self.shards = shard_tensors
        self.num_shards = len(shard_tensors)
        self.rows_per_shard = int(shard_tensors[0].shape[0])
        self.embed_dim = int(shard_tensors[0].shape[1])

    @classmethod
    def from_snapshot(cls, snap: Path, wm: dict[str, str], layer_idx: int = 1) -> "MmapShardedNGramEmbedding":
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
        config: Qwen4MoeTextConfig,
        gate_up_cpu: torch.Tensor,
        down_cpu: torch.Tensor,
        device: torch.device,
    ) -> None:
        super().__init__()
        self.num_experts = config.num_experts
        self.hidden_dim = config.hidden_size
        self.intermediate_dim = config.moe_intermediate_size
        self.act_fn = F.silu if config.hidden_act == "silu" else nn.SiLU()

        gu_q, gu_s = self._quantize_3d_on_gpu(gate_up_cpu, device)
        dn_q, dn_s = self._quantize_3d_on_gpu(down_cpu, device)
        self.register_buffer("gate_up_q", gu_q, persistent=False)
        self.register_buffer("gate_up_scale", gu_s, persistent=False)
        self.register_buffer("down_q", dn_q, persistent=False)
        self.register_buffer("down_scale", dn_s, persistent=False)

    @staticmethod
    def _quantize_3d_on_gpu(w_cpu: torch.Tensor, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        # Quantize in 64-expert slices on GPU so temporary memory stays < 256 MiB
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

        # Zero-sync batched BMM fast-path for single/small-batch autoregressive decode (T <= 8)
        if num_tokens <= 8:
            flat_idx = top_k_index.reshape(-1)
            x_rep = hidden_states.unsqueeze(1).expand(num_tokens, top_k, hidden_dim).reshape(num_tokens * top_k, 1, hidden_dim)
            gu_w = self.gate_up_q[flat_idx].to(hidden_states.dtype) * self.gate_up_scale[flat_idx].to(hidden_states.dtype)
            gate, up = torch.bmm(x_rep, gu_w.transpose(1, 2)).squeeze(1).chunk(2, dim=-1)
            del gu_w
            act = (self.act_fn(gate) * up).unsqueeze(1)
            dn_w = self.down_q[flat_idx].to(act.dtype) * self.down_scale[flat_idx].to(act.dtype)
            out = torch.bmm(act, dn_w.transpose(1, 2)).squeeze(1).view(num_tokens, top_k, hidden_dim)
            del dn_w
            return (out.float() * top_k_weights.float().unsqueeze(-1)).sum(dim=1).to(hidden_states.dtype)

        # Prefill / training path: 64-expert chunked sparse F.linear (< 260 MiB temp buffer!)
        final_hidden_states = torch.zeros_like(hidden_states, dtype=torch.float32)
        with torch.no_grad():
            expert_mask = F.one_hot(top_k_index, num_classes=self.num_experts + 1).permute(2, 1, 0)
            hit_ids = torch.greater(expert_mask[: self.num_experts].sum(dim=(-1, -2)), 0).nonzero().squeeze(-1)

        for chunk_start in range(0, int(hit_ids.numel()), 64):
            c_ids = hit_ids[chunk_start : chunk_start + 64]
            gu_c = self.gate_up_q[c_ids].to(hidden_states.dtype) * self.gate_up_scale[c_ids].to(hidden_states.dtype)
            dn_c = self.down_q[c_ids].to(hidden_states.dtype) * self.down_scale[c_ids].to(hidden_states.dtype)
            for local_i in range(int(c_ids.numel())):
                e_idx = c_ids[local_i]
                top_k_pos, token_idx = torch.where(expert_mask[e_idx])
                current_state = hidden_states[token_idx]
                gate, up = F.linear(current_state, gu_c[local_i]).chunk(2, dim=-1)
                act = self.act_fn(gate) * up
                out = F.linear(act, dn_c[local_i]) * top_k_weights[token_idx, top_k_pos, None]
                final_hidden_states.index_add_(0, token_idx, out.to(final_hidden_states.dtype))
            del gu_c, dn_c

        return final_hidden_states.to(hidden_states.dtype)


def load_qwen4_35b_for_lora(
    repo_id: str = "Qwen/Qwen4-35B-A3B",
    device: str | torch.device = "cuda",
    enable_grad_ckpt: bool = True,
) -> tuple[Qwen4MoeForCausalLM, Any]:
    dev = torch.device(device)
    assert_mem_headroom(24.0, "before Qwen4-35B-A3B load")
    snap = find_hf_snapshot(repo_id)
    tok_dir = snap / "tokenizer-compat" if (snap / "tokenizer-compat").is_dir() else snap
    tok = AutoTokenizer.from_pretrained(str(tok_dir), local_files_only=True)

    raw_cfg = json.loads((snap / "config.json").read_text(encoding="utf-8"))
    tcfg = Qwen4MoeTextConfig(**raw_cfg["text_config"])
    tcfg.use_cache = False

    with torch.device("meta"):
        model = Qwen4MoeForCausalLM(tcfg)

    wm: dict[str, str] = json.loads(
        (snap / "model.safetensors.index.json").read_text(encoding="utf-8")
    )["weight_map"]

    # 1) Attach zero-VRAM OS-mmap 128-shard PLE n-gram embedding on all PLE layers (saves 38.2 GiB VRAM!)
    for ple_1idx in tcfg.ple_layer_ids:
        l_idx = ple_1idx - 1
        mmap_emb = MmapShardedNGramEmbedding.from_snapshot(snap, wm, layer_idx=l_idx)
        model.model.layers[l_idx].ple.ple_embedding.ngram_embedding = mmap_emb

    # 2) Pack all 40 layers x 256 routed MoE experts into per-row Int8 on GPU (30.0 GiB instead of 60.0 GiB!)
    exp_by_shard: dict[str, list[tuple[int, str, str]]] = {}
    for l_idx in range(tcfg.num_hidden_layers):
        gu_k = f"model.language_model.layers.{l_idx}.mlp.experts.gate_up_proj"
        dn_k = f"model.language_model.layers.{l_idx}.mlp.experts.down_proj"
        exp_by_shard.setdefault(wm[gu_k], []).append((l_idx, "gu", gu_k))
        exp_by_shard.setdefault(wm[dn_k], []).append((l_idx, "dn", dn_k))

    # Stream layer-by-layer reading sequentially from open shard handles
    unique_exp_shards = sorted({wm[f"model.language_model.layers.{l}.mlp.experts.{p}"] for l in range(tcfg.num_hidden_layers) for p in ("gate_up_proj", "down_proj")})
    exp_readers = {fn: safe_open(snap / fn, framework="pt", device="cpu") for fn in unique_exp_shards}
    for l_idx in range(tcfg.num_hidden_layers):
        gu_k = f"model.language_model.layers.{l_idx}.mlp.experts.gate_up_proj"
        dn_k = f"model.language_model.layers.{l_idx}.mlp.experts.down_proj"
        gu_cpu = exp_readers[wm[gu_k]].get_tensor(gu_k)
        dn_cpu = exp_readers[wm[dn_k]].get_tensor(dn_k)
        model.model.layers[l_idx].mlp.experts = PackedInt8Qwen4MoeExperts(tcfg, gu_cpu, dn_cpu, device=dev)
        del gu_cpu, dn_cpu
    del exp_readers

    # 3) Stream all remaining dense parameters & buffers sequentially by shard (~5.22 GiB BF16)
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
                    dt = torch.float32 if any(s in t_key for s in ("A_log", "dt_bias")) else torch.bfloat16
                else:
                    dt = t_cpu.dtype
                _set_dotted_param_or_buf(model, t_key, t_cpu.to(device=dev, dtype=dt).contiguous())
                del t_cpu
                loaded_dense += 1

    # 4) Re-instantiate non-persistent rotary_emb buffers directly on dev
    model.model.rotary_emb = type(model.model.rotary_emb)(tcfg, device=dev)

    meta_left = [
        n for n, p in list(model.named_parameters()) + list(model.named_buffers()) if p.is_meta
    ]
    if meta_left:
        raise RuntimeError(f"Qwen4-35B-A3B still has uninitialized meta tensors: {meta_left[:10]}")

    model.requires_grad_(False)
    model.eval()
    if enable_grad_ckpt:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    assert_mem_headroom(18.0, f"after Qwen4-35B-A3B load ({loaded_dense} dense tensors)")
    return model, tok
