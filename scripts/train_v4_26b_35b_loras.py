#!/usr/bin/env python3
"""Train & evaluate 26.4B-35B Open-Weights LLM LoRA Cartridges in Unified 18-Blueprint mvm v0.4!

Adds three 26.4B-35B open-weights LLM PEFT LoRA blueprints to mvm v0.4:
  1. lora_inkling2_mini (1,093,632 params,  4,272 stretched Theta tokens):
       thinkingmachines/Inkling-2-Mini (26.4B total / 5.4B 3-pass looped active MoE,
       all 24 physical layers x 5 gated-attention projections steering all 48 looped passes)
  2. lora_gemma4_31b    (2,887,680 params, 11,280 stretched Theta tokens):
       google/gemma-4-31B-it (31B dense Gemma 4, all 60 layers across
       50 sliding-attention q+v layers and 10 attention_k_eq_v global full-attention q+k layers)
  3. lora_qwen4_35b_a3b (2,396,160 params,  9,360 stretched Theta tokens):
       Qwen/Qwen4-35B-A3B (35B total / 3B active 40-layer hybrid Gated-DeltaNet + QSA + 256-expert MoE + PLE)

Phases (each phase saves a resumable cache under runs/ and frees GPU memory completely before the next):
  Phase 1: Train 20 SVD-aligned Inkling-2-Mini LoRA specialists -> runs/pending_v4_inkling2_loras.pt
  Phase 2: Train 20 SVD-aligned Gemma-4-31B-it LoRA specialists -> runs/pending_v4_gemma4_loras.pt
  Phase 2b: Train 20 SVD-aligned Qwen4-35B-A3B LoRA specialists -> runs/pending_v4_qwen4_loras.pt
  Phase 3: Stretched-window Theta-3B batch encoding (60 cartridges) -> runs/zoo_v4_26b_31b_loras.pt + zoo_v4_qwen4_loras.pt
  Phase 4: Train unified 18-blueprint / 812-model Dual-Flow mvm v0.4 -> checkpoints/mvm-theta3b-v0.4
           and zero-shot vend all 12 held-out unseen 26.4B-35B LoRA cartridges (K=0 gradient steps!)
  Phase 5: Live zero-shot (K=0) evaluation on frozen Inkling-2-Mini (26.4B), Gemma-4-31B-it (31B) & Qwen4-35B-A3B (35B)
           comparing unadapted base models vs zero-shot vended mvm LoRA cartridges!
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import os
import random
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import train_v3_mvm as tv3  # noqa: E402
from _large_lora_loaders import (  # noqa: E402
    assert_mem_headroom,
    gtt_available_gb,
    load_gemma4_31b_for_lora,
    load_inkling2_mini_for_lora,
    mem_available_gb,
    unload_model,
)
from _qwen4_lora_loader import load_qwen4_35b_for_lora  # noqa: E402
from _qwen4_moe import Qwen4DynamicCache  # noqa: E402
from train_v4_mini_mvm import batch_encode_stretched, build_prior_bank_v4  # noqa: E402

EncodedZooItem = tv3.EncodedZooItem
PendingSpec = tv3.PendingSpec
sys.modules["__main__"].EncodedZooItem = EncodedZooItem
sys.modules["__main__"].PendingSpec = PendingSpec

from mvm.blueprints import build_blueprint_model  # noqa: E402
from mvm.engine import load_vended_model, vend_model  # noqa: E402
from mvm.flow_generator import (  # noqa: E402
    FlowGeneratorConfig,
    LapeFlowTransformer,
    build_token_semantic_conditioning,
    resolve_blueprint_token_prior,
    split_body_and_head_masks,
)
from mvm.lora_utils import (  # noqa: E402
    COMPACT_LORA_MODULES,
    INKLING2_ATTN_LORA_MODULES,
    QWEN4_HYBRID_LORA_MODULES,
    QwenLoRACartridge,
    attach_lora_to_causal_lm,
    canonicalize_lora_svd,
)
from mvm.prompt_encoder import PromptEncoder  # noqa: E402
import mvm.theta_bridge as tb_mod  # noqa: E402
from mvm.theta_bridge import get_theta_bridge  # noqa: E402


HELDOUT_LORA_PAIRS: list[tuple[str, str]] = [
    ("xml_packet", "aloha"),
    ("json_card", "pirate"),
    ("yaml_block", "mission"),
    ("kv_badge", "scholar"),
]
HELDOUT_LORA_SET = set(HELDOUT_LORA_PAIRS)


def log(msg: str) -> None:
    print(msg, flush=True)


def build_tok_lora_batch(
    tok: Any,
    fmt: str,
    style: str,
    topics: list[str],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    eos_id = int(tok.eos_token_id)
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else eos_id)
    seqs, lbls = [], []
    for tp in topics:
        p_ids = tok.encode(f"Input: {tp}\nResponse:", add_special_tokens=False)
        t_ids = tok.encode(tv3.format_lora_target(fmt, style, tp), add_special_tokens=False) + [eos_id]
        seqs.append(p_ids + t_ids)
        lbls.append([-100] * len(p_ids) + t_ids)
    max_l = max(len(s) for s in seqs)
    inp_t = torch.full((len(seqs), max_l), pad_id, dtype=torch.long, device=device)
    att_t = torch.zeros((len(seqs), max_l), dtype=torch.long, device=device)
    lbl_t = torch.full((len(seqs), max_l), -100, dtype=torch.long, device=device)
    for i_s, (s, l) in enumerate(zip(seqs, lbls)):
        inp_t[i_s, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
        att_t[i_s, : len(s)] = 1
        lbl_t[i_s, : len(l)] = torch.tensor(l, dtype=torch.long, device=device)
    return inp_t, att_t, lbl_t


def prompts_for_inkling2_lora(fmt_desc: str, style_desc: str) -> list[str]:
    return [
        f"Inkling-2-Mini PEFT LoRA adapter cartridge emitting {fmt_desc} in {style_desc}",
        f"26.4B looped-MoE Inkling-2-Mini PEFT LoRA cartridge formatting responses as {fmt_desc} with {style_desc}",
        f"Mini-tier 1.09M Inkling-2-Mini 48-pass attention LoRA adapter: {fmt_desc} + {style_desc}",
    ]


def prompts_for_gemma4_lora(fmt_desc: str, style_desc: str) -> list[str]:
    return [
        f"Gemma-4-31B PEFT LoRA adapter cartridge emitting {fmt_desc} in {style_desc}",
        f"31B 60-layer Gemma-4-31B-it PEFT LoRA cartridge formatting responses as {fmt_desc} with {style_desc}",
        f"Mini-tier 2.89M Gemma-4-31B LoRA adapter: {fmt_desc} + {style_desc}",
    ]


def prompts_for_qwen4_lora(fmt_desc: str, style_desc: str) -> list[str]:
    return [
        f"Qwen4-35B-A3B PEFT LoRA adapter cartridge emitting {fmt_desc} in {style_desc}",
        f"35B hybrid DeltaNet+QSA MoE Qwen4-35B-A3B PEFT LoRA cartridge formatting responses as {fmt_desc} with {style_desc}",
        f"Mini-tier 2.40M Qwen4-35B-A3B 40-layer hybrid LoRA adapter: {fmt_desc} + {style_desc}",
    ]


def train_large_lora_family(
    *,
    family_label: str,
    base_model_id: str,
    blueprint_name: str,
    target_modules: tuple[str, ...],
    loader_fn: Any,
    prompt_builder: Any,
    cache_path: Path,
    base_steps: int,
    spec_steps: int,
    batch_size: int,
    base_lr: float,
    spec_lr: float,
    seed_offset: int,
    min_headroom_gb: float,
    device: torch.device,
) -> list[PendingSpec]:
    log(f"\n=== [{family_label}] Loading frozen {base_model_id} (MemAvail={mem_available_gb():.1f} GiB, GTTAvail={gtt_available_gb():.1f} GiB) ===")
    t0 = time.time()
    lm, tok = loader_fn(repo_id=base_model_id, device=device, enable_grad_ckpt=True)
    log(
        f"  Loaded {base_model_id} in {time.time() - t0:.1f}s | "
        f"MemAvail={mem_available_gb():.2f} GiB | GTTAvail={gtt_available_gb():.2f} GiB"
    )

    tr_batches = {
        (f, s): build_tok_lora_batch(tok, f, s, tv3.LORA_TOPICS_TRAIN, device)
        for f in tv3.LORA_FORMATS
        for s in tv3.LORA_STYLES
    }
    te_batches = {
        (f, s): build_tok_lora_batch(tok, f, s, tv3.LORA_TOPICS_TEST, device)
        for f in tv3.LORA_FORMATS
        for s in tv3.LORA_STYLES
    }
    train_keys = [
        (f, s)
        for f in tv3.LORA_FORMATS
        for s in tv3.LORA_STYLES
        if (f, s) not in HELDOUT_LORA_SET
    ]

    # Measure unadapted base NLL on unseen xml_packet+aloha for reference
    lm.eval()
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        bi_0, ba_0, bl_0 = te_batches[("xml_packet", "aloha")]
        unadapted_nll = float(lm(input_ids=bi_0, attention_mask=ba_0, labels=bl_0, use_cache=False).loss.item())
    log(f"  [Baseline Check] Unadapted {base_model_id} NLL on unseen xml_packet+aloha = {unadapted_nll:.4f}")

    # 1. Shared base LoRA pretraining across all 20 training (format, style) pairs
    torch.manual_seed(42)
    base_cart = QwenLoRACartridge(base_model_id, target_modules=target_modules, layer_stride=1).to(
        device=device, dtype=torch.float32
    )
    bh = attach_lora_to_causal_lm(lm, base_cart)
    b_opt = torch.optim.AdamW(base_cart.parameters(), lr=base_lr, weight_decay=1e-3)
    b_sch = torch.optim.lr_scheduler.CosineAnnealingLR(b_opt, T_max=base_steps, eta_min=base_lr * 0.25)
    lm.train()
    t_b0 = time.time()
    for st_b in range(1, base_steps + 1):
        assert_mem_headroom(min_headroom_gb, f"{blueprint_name} base step {st_b}")
        fk, sk = train_keys[(st_b - 1) % len(train_keys)]
        inp_a, att_a, lbl_a = tr_batches[(fk, sk)]
        bidx = torch.randint(0, inp_a.shape[0], (min(batch_size, inp_a.shape[0]),), device=device)
        b_opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            loss = lm(input_ids=inp_a[bidx], attention_mask=att_a[bidx], labels=lbl_a[bidx], use_cache=False).loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(base_cart.parameters(), 1.0)
        b_opt.step()
        b_sch.step()
        if st_b == 1 or st_b % 20 == 0 or st_b == base_steps:
            log(
                f"  [{blueprint_name} shared base {st_b:3d}/{base_steps}] loss={loss.item():.4f} | "
                f"elapsed={time.time() - t_b0:.1f}s | MemAvail={mem_available_gb():.1f} GiB"
            )
    for h in bh:
        h.remove()
    ref_sd = canonicalize_lora_svd({k: v.detach().cpu() for k, v in base_cart.state_dict().items()})
    del base_cart, b_opt, b_sch

    # 2. Branch & fine-tune 20 SVD-aligned specialists
    out_specs: list[PendingSpec] = []
    sd_by_pair: dict[tuple[str, str], dict[str, torch.Tensor]] = {}
    t_s0 = time.time()
    for idx_l, (fmt, style) in enumerate(train_keys):
        torch.manual_seed(seed_offset + idx_l)
        cart = QwenLoRACartridge(base_model_id, target_modules=target_modules, layer_stride=1).to(
            device=device, dtype=torch.float32
        )
        cart.load_state_dict({k: v.to(device=device, dtype=torch.float32) for k, v in ref_sd.items()}, strict=True)
        hs = attach_lora_to_causal_lm(lm, cart)
        opt_l = torch.optim.AdamW(cart.parameters(), lr=spec_lr, weight_decay=1e-3)
        sch_l = torch.optim.lr_scheduler.CosineAnnealingLR(opt_l, T_max=spec_steps, eta_min=spec_lr * 0.25)
        inp_a, att_a, lbl_a = tr_batches[(fmt, style)]
        lm.train()
        for st_s in range(spec_steps):
            assert_mem_headroom(min_headroom_gb, f"{blueprint_name} spec {idx_l} step {st_s}")
            bidx = torch.randint(0, inp_a.shape[0], (min(batch_size, inp_a.shape[0]),), device=device)
            opt_l.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss = lm(input_ids=inp_a[bidx], attention_mask=att_a[bidx], labels=lbl_a[bidx], use_cache=False).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(cart.parameters(), 1.0)
            opt_l.step()
            sch_l.step()

        lm.eval()
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            te_inp, te_att, te_lbl = te_batches[(fmt, style)]
            te_nll = float(lm(input_ids=te_inp, attention_mask=te_att, labels=te_lbl, use_cache=False).loss.item())
        for h in hs:
            h.remove()

        aligned_sd = canonicalize_lora_svd(
            {k: v.detach().cpu() for k, v in cart.state_dict().items()},
            ref_state_dict=ref_sd,
        )
        sd_by_pair[(fmt, style)] = aligned_sd
        style_desc, _ = tv3.LORA_STYLES[style]
        fmt_desc = tv3.LORA_FORMATS[fmt]
        out_specs.append(
            PendingSpec(
                task_id=f"{blueprint_name}_{fmt}_{style}",
                slot="lora",
                blueprint=blueprint_name,
                num_outputs=1,
                labels=["peft_lora_cartridge"],
                prompts=prompt_builder(fmt_desc, style_desc),
                state_dict=aligned_sd,
                oracle_metric=round(te_nll, 4),
            )
        )
        log(
            f"  [{blueprint_name} {idx_l + 1:2d}/20 {fmt + '+' + style:18s}] "
            f"oracle_test_NLL={te_nll:.4f} (vs unadapted {unadapted_nll:.2f}) | "
            f"elapsed={time.time() - t_s0:.1f}s | MemAvail={mem_available_gb():.1f} GiB"
        )
        del cart, opt_l, sch_l
        torch.save(
            {
                "pending_specs": out_specs,
                "partial": len(out_specs) < len(train_keys),
                "unadapted_xml_aloha_nll": unadapted_nll,
            },
            cache_path,
        )

    # 3. Pre-Theta SVD gauge barycenter check on unseen ("xml_packet", "aloha")
    #    using in-zoo ("xml_packet", "cyber") + ("json_card", "aloha") - ("json_card", "cyber")
    bary_nll: float | None = None
    try:
        bary_sd = {
            k: (
                0.55 * sd_by_pair[("xml_packet", "cyber")][k]
                + 0.55 * sd_by_pair[("json_card", "aloha")][k]
                - 0.10 * sd_by_pair[("json_card", "cyber")][k]
            )
            for k in ref_sd
        }
        bary_cart = QwenLoRACartridge(base_model_id, target_modules=target_modules, layer_stride=1).to(
            device=device, dtype=torch.float32
        )
        bary_cart.load_state_dict({k: v.to(device=device, dtype=torch.float32) for k, v in bary_sd.items()}, strict=True)
        bhs = attach_lora_to_causal_lm(lm, bary_cart)
        lm.eval()
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            bi_0, ba_0, bl_0 = te_batches[("xml_packet", "aloha")]
            bary_nll = float(lm(input_ids=bi_0, attention_mask=ba_0, labels=bl_0, use_cache=False).loss.item())
        for h in bhs:
            h.remove()
        del bary_cart
        mean_oracle = sum(sp.oracle_metric for sp in out_specs) / len(out_specs)
        log(
            f"  [Gauge Check {blueprint_name}] Pre-Theta linear barycenter NLL on unseen xml_packet+aloha = {bary_nll:.4f} "
            f"(unadapted={unadapted_nll:.4f}, mean_oracle={mean_oracle:.4f})"
        )
    except Exception as exc:
        log(f"  [Gauge Check {blueprint_name}] Skipped ({exc})")

    torch.save(
        {
            "pending_specs": out_specs,
            "partial": False,
            "unadapted_xml_aloha_nll": unadapted_nll,
            "barycenter_xml_aloha_nll": bary_nll,
        },
        cache_path,
    )
    log(f"  Saved 20 {blueprint_name} cartridges to {cache_path}")

    del sd_by_pair, tr_batches, te_batches, lm, tok
    unload_model()
    log(f"  [Unloaded {base_model_id}] MemAvail={mem_available_gb():.2f} GiB, GTTAvail={gtt_available_gb():.2f} GiB")
    return out_specs


def evaluate_large_lora_family_live(
    *,
    family_label: str,
    base_model_id: str,
    blueprint_name: str,
    loader_fn: Any,
    vended_dirs: dict[tuple[str, str], tuple[Path, dict[str, Any]]],
    device: torch.device,
    cache_factory: Any = None,
) -> list[dict[str, Any]]:
    log(f"\n=== [Live Zero-Shot (K=0) Eval: {family_label}] Loading frozen {base_model_id} ===")
    t0 = time.time()
    lm, tok = loader_fn(repo_id=base_model_id, device=device, enable_grad_ckpt=False)
    lm.eval()
    eos_id = int(tok.eos_token_id)
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else eos_id)
    log(
        f"  Loaded {base_model_id} for inference in {time.time() - t0:.1f}s | "
        f"MemAvail={mem_available_gb():.2f} GiB | GTTAvail={gtt_available_gb():.2f} GiB"
    )

    def _gen_extra() -> dict[str, Any]:
        return {"past_key_values": cache_factory(lm.config)} if cache_factory is not None else {}

    # Pre-generate unadapted frozen base model replies once across LORA_TOPICS_TEST
    unadapted_replies: list[str] = []
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for tp in tv3.LORA_TOPICS_TEST:
            p_ids = torch.tensor(
                [tok.encode(f"Input: {tp}\nResponse:", add_special_tokens=False)],
                dtype=torch.long,
                device=device,
            )
            gen_ids = lm.generate(
                p_ids,
                max_new_tokens=36,
                do_sample=False,
                pad_token_id=pad_id,
                eos_token_id=eos_id,
                use_cache=True,
                **_gen_extra(),
            )
            unadapted_replies.append(tok.decode(gen_ids[0, p_ids.shape[1] :], skip_special_tokens=True))

    rows: list[dict[str, Any]] = []
    for fmt, style in HELDOUT_LORA_PAIRS:
        inp_t, att_t, lbl_t = build_tok_lora_batch(tok, fmt, style, tv3.LORA_TOPICS_TEST, device)

        # 1. Unadapted frozen base model metrics on held-out test topics
        base_fmt_hits, base_joint_hits = 0, 0
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            base_nll = float(lm(input_ids=inp_t, attention_mask=att_t, labels=lbl_t, use_cache=False).loss.item())
        for tp, reply in zip(tv3.LORA_TOPICS_TEST, unadapted_replies):
            ok_f, ok_j = tv3.check_lora_output(reply, fmt, style, tp)
            base_fmt_hits += int(ok_f)
            base_joint_hits += int(ok_j)
        base_sample = unadapted_replies[0].strip().replace("\n", " ")[:110] if unadapted_replies else ""

        # 2. Zero-shot vended mvm LoRA cartridge (K=0 gradient steps!)
        v_dir, v_res = vended_dirs[(fmt, style)]
        cart, _ = load_vended_model(v_dir)
        cart = cart.to(device=device, dtype=torch.float32).eval()
        hs = attach_lora_to_causal_lm(lm, cart)
        vend_fmt_hits, vend_joint_hits = 0, 0
        vend_sample = ""
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            vend_nll = float(lm(input_ids=inp_t, attention_mask=att_t, labels=lbl_t, use_cache=False).loss.item())
            for ti, tp in enumerate(tv3.LORA_TOPICS_TEST):
                p_ids = torch.tensor(
                    [tok.encode(f"Input: {tp}\nResponse:", add_special_tokens=False)],
                    dtype=torch.long,
                    device=device,
                )
                gen_ids = lm.generate(
                    p_ids,
                    max_new_tokens=36,
                    do_sample=False,
                    pad_token_id=pad_id,
                    eos_token_id=eos_id,
                    use_cache=True,
                    **_gen_extra(),
                )
                reply = tok.decode(gen_ids[0, p_ids.shape[1] :], skip_special_tokens=True)
                ok_f, ok_j = tv3.check_lora_output(reply, fmt, style, tp)
                vend_fmt_hits += int(ok_f)
                vend_joint_hits += int(ok_j)
                if ti == 0 or (ok_f and not vend_sample):
                    vend_sample = reply.strip().replace("\n", " ")[:120]
        for h in hs:
            h.remove()
        del cart

        n_te = len(tv3.LORA_TOPICS_TEST)
        ver = v_res["summary"]["verification"]
        row = {
            "pair": f"{fmt}+{style}",
            "blueprint": blueprint_name,
            "base_model": base_model_id,
            "lora_params": int(v_res["summary"]["n_params"]),
            "theta_tokens": int(v_res["summary"]["n_theta_tokens"]),
            "on_theta_manifold": bool(ver["on_theta_manifold"]),
            "roundtrip_r2": round(float(ver["roundtrip_global_r2"]), 4),
            "unadapted_base": {
                "nll": round(base_nll, 4),
                "format_hit_pct": round(100.0 * base_fmt_hits / n_te, 2),
                "joint_hit_pct": round(100.0 * base_joint_hits / n_te, 2),
                "sample_reply": base_sample,
            },
            "zero_shot_mvm_lora": {
                "nll": round(vend_nll, 4),
                "nll_improvement_x": round(base_nll / max(vend_nll, 1e-4), 2),
                "format_hit_pct": round(100.0 * vend_fmt_hits / n_te, 2),
                "joint_hit_pct": round(100.0 * vend_joint_hits / n_te, 2),
                "sample_reply": vend_sample,
            },
        }
        rows.append(row)
        log(
            f"  [{blueprint_name} {fmt + '+' + style:18s}] "
            f"Unadapted NLL={base_nll:.3f} (fmt={row['unadapted_base']['format_hit_pct']:.1f}%) -> "
            f"Zero-Shot mvm LoRA NLL={vend_nll:.3f} ({row['zero_shot_mvm_lora']['nll_improvement_x']:.2f}x better, "
            f"fmt={row['zero_shot_mvm_lora']['format_hit_pct']:.1f}%, joint={row['zero_shot_mvm_lora']['joint_hit_pct']:.1f}%) | "
            f"R2={row['roundtrip_r2']:.3f}"
        )
        log(f"    sample: {vend_sample}")

    del lm, tok
    unload_model()
    log(f"  [Unloaded {base_model_id}] MemAvail={mem_available_gb():.2f} GiB")
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--flow-steps-train", type=int, default=9000)
    ap.add_argument("--micro-batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=8.5e-4)
    ap.add_argument("--inkling-base-steps", type=int, default=45)
    ap.add_argument("--inkling-spec-steps", type=int, default=9)
    ap.add_argument("--gemma-base-steps", type=int, default=60)
    ap.add_argument("--gemma-spec-steps", type=int, default=16)
    ap.add_argument("--qwen4-base-steps", type=int, default=50)
    ap.add_argument("--qwen4-spec-steps", type=int, default=12)
    ap.add_argument("--rebuild-large-lora-zoo", action="store_true")
    ap.add_argument("--skip-flow-train", action="store_true")
    ap.add_argument(
        "--out-checkpoint",
        type=Path,
        default=ROOT / "checkpoints" / "mvm-theta3b-v0.4",
    )
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t_all0 = time.time()

    runs_dir = ROOT / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    v3_zoo_path = runs_dir / "zoo_v3_10slot.pt"
    mini_zoo_path = runs_dir / "zoo_v4_mini_addon.pt"
    ink_pending_path = runs_dir / "pending_v4_inkling2_loras.pt"
    gem_pending_path = runs_dir / "pending_v4_gemma4_loras.pt"
    qwen4_pending_path = runs_dir / "pending_v4_qwen4_loras.pt"
    ink_gem_zoo_path = runs_dir / "zoo_v4_26b_31b_loras.pt"
    qwen4_zoo_path = runs_dir / "zoo_v4_qwen4_loras.pt"

    if not v3_zoo_path.is_file() or not mini_zoo_path.is_file():
        raise FileNotFoundError(f"Expected cached zoos at {v3_zoo_path} and {mini_zoo_path}")

    # =========================================================================
    # Phases 1-2: Reload or Build the 40 Inkling-2-Mini + Gemma-4-31B Specialists
    # =========================================================================
    if ink_gem_zoo_path.is_file() and not args.rebuild_large_lora_zoo:
        log(f"[Phase 1-2 Cache] Loading 40 encoded Inkling-2-Mini & Gemma-4-31B LoRAs from {ink_gem_zoo_path}...")
        ink_gem_items: list[EncodedZooItem] = torch.load(
            ink_gem_zoo_path, map_location="cpu", weights_only=False
        )["large_lora_items"]
    else:
        if ink_pending_path.is_file() and not args.rebuild_large_lora_zoo:
            ink_blob = torch.load(ink_pending_path, map_location="cpu", weights_only=False)
        else:
            ink_blob = None
        if ink_blob is not None and not ink_blob.get("partial", False) and len(ink_blob["pending_specs"]) == 20:
            log(f"[Phase 1 Cache] Reloading 20 trained Inkling-2-Mini LoRAs from {ink_pending_path}...")
            ink_specs = ink_blob["pending_specs"]
        else:
            ink_specs = train_large_lora_family(
                family_label="Phase 1: Inkling-2-Mini (26.4B / 48 Looped Passes)",
                base_model_id="thinkingmachines/Inkling-2-Mini",
                blueprint_name="lora_inkling2_mini",
                target_modules=INKLING2_ATTN_LORA_MODULES,
                loader_fn=load_inkling2_mini_for_lora,
                prompt_builder=prompts_for_inkling2_lora,
                cache_path=ink_pending_path,
                base_steps=args.inkling_base_steps,
                spec_steps=args.inkling_spec_steps,
                batch_size=6,
                base_lr=2.4e-3,
                spec_lr=2.2e-3,
                seed_offset=10100,
                min_headroom_gb=35.0,
                device=device,
            )

        if gem_pending_path.is_file() and not args.rebuild_large_lora_zoo:
            gem_blob = torch.load(gem_pending_path, map_location="cpu", weights_only=False)
        else:
            gem_blob = None
        if gem_blob is not None and not gem_blob.get("partial", False) and len(gem_blob["pending_specs"]) == 20:
            log(f"[Phase 2 Cache] Reloading 20 trained Gemma-4-31B-it LoRAs from {gem_pending_path}...")
            gem_specs = gem_blob["pending_specs"]
        else:
            gem_specs = train_large_lora_family(
                family_label="Phase 2: Gemma-4-31B-it (31B / 60 Heterogeneous Layers)",
                base_model_id="google/gemma-4-31B-it",
                blueprint_name="lora_gemma4_31b",
                target_modules=COMPACT_LORA_MODULES,
                loader_fn=load_gemma4_31b_for_lora,
                prompt_builder=prompts_for_gemma4_lora,
                cache_path=gem_pending_path,
                base_steps=args.gemma_base_steps,
                spec_steps=args.gemma_spec_steps,
                batch_size=8,
                base_lr=2.2e-3,
                spec_lr=2.0e-3,
                seed_offset=10500,
                min_headroom_gb=30.0,
                device=device,
            )

        bridge = get_theta_bridge(device=str(device))
        ink_gem_items = batch_encode_stretched(bridge, list(ink_specs) + list(gem_specs))
        torch.save({"large_lora_items": ink_gem_items}, ink_gem_zoo_path)
        del bridge
        if hasattr(tb_mod, "_BRIDGE_CACHE"):
            tb_mod._BRIDGE_CACHE.clear()
        unload_model()

    # =========================================================================
    # Phase 2b & 3: Build or Reload the 20 Qwen4-35B-A3B Hybrid LoRA Specialists
    # =========================================================================
    if qwen4_zoo_path.is_file() and not args.rebuild_large_lora_zoo:
        log(f"[Phase 2b-3 Cache] Loading 20 encoded Qwen4-35B-A3B LoRAs from {qwen4_zoo_path}...")
        qwen4_items: list[EncodedZooItem] = torch.load(
            qwen4_zoo_path, map_location="cpu", weights_only=False
        )["qwen4_items"]
    else:
        if qwen4_pending_path.is_file() and not args.rebuild_large_lora_zoo:
            q4_blob = torch.load(qwen4_pending_path, map_location="cpu", weights_only=False)
        else:
            q4_blob = None
        if q4_blob is not None and not q4_blob.get("partial", False) and len(q4_blob["pending_specs"]) == 20:
            log(f"[Phase 2b Cache] Reloading 20 trained Qwen4-35B-A3B LoRAs from {qwen4_pending_path}...")
            q4_specs = q4_blob["pending_specs"]
        else:
            q4_specs = train_large_lora_family(
                family_label="Phase 2b: Qwen4-35B-A3B (35B Hybrid Gated-DeltaNet + QSA + 256-Expert MoE)",
                base_model_id="Qwen/Qwen4-35B-A3B",
                blueprint_name="lora_qwen4_35b_a3b",
                target_modules=QWEN4_HYBRID_LORA_MODULES,
                loader_fn=load_qwen4_35b_for_lora,
                prompt_builder=prompts_for_qwen4_lora,
                cache_path=qwen4_pending_path,
                base_steps=args.qwen4_base_steps,
                spec_steps=args.qwen4_spec_steps,
                batch_size=6,
                base_lr=2.4e-3,
                spec_lr=2.2e-3,
                seed_offset=10900,
                min_headroom_gb=28.0,
                device=device,
            )
        log("\n=== [Phase 3: Stretched-Window Theta-3B Encoding] Encoding 20 Qwen4-35B-A3B LoRA Cartridges ===")
        t_e0 = time.time()
        bridge = get_theta_bridge(device=str(device))
        qwen4_items = batch_encode_stretched(bridge, list(q4_specs))
        torch.save({"qwen4_items": qwen4_items}, qwen4_zoo_path)
        log(f"  Encoded & cached {len(qwen4_items)} Qwen4-35B-A3B LoRAs in {time.time() - t_e0:.1f}s -> {qwen4_zoo_path}")

    large_lora_items = list(ink_gem_items) + list(qwen4_items)

    # =========================================================================
    # Phase 4: Train Unified 18-Blueprint / 812-Model Dual-Flow mvm v0.4
    # =========================================================================
    if not args.skip_flow_train:
        bridge = get_theta_bridge(device=str(device))
        prompt_enc = PromptEncoder(device=str(device))

        micro_items: list[EncodedZooItem] = torch.load(v3_zoo_path, map_location="cpu", weights_only=False)["zoo_items"]
        mini_items: list[EncodedZooItem] = torch.load(mini_zoo_path, map_location="cpu", weights_only=False)["mini_items"]
        zoo_items: list[EncodedZooItem] = list(micro_items) + list(mini_items) + list(large_lora_items)

        slot_counts: dict[str, int] = defaultdict(int)
        bp_counts: dict[str, int] = defaultdict(int)
        for it in zoo_items:
            slot_counts[it.slot] += 1
            bp_counts[it.blueprint] += 1
        log(f"\n=== [Phase 4/5: Unified 17-Blueprint v0.4 Zoo] Total models={len(zoo_items)} across {len(bp_counts)} blueprints ===")
        for bp_k, cnt in sorted(bp_counts.items()):
            log(f"  {bp_k:23s}: {cnt:3d} models")

        ref_zoo_embs: dict[str, list[float]] = {}
        for bp_k in sorted(bp_counts.keys()):
            vecs = [it.latents.mean(dim=0) for it in zoo_items if it.blueprint == bp_k]
            if vecs:
                ref_zoo_embs[bp_k] = torch.stack(vecs).mean(dim=0).tolist()

        cfg = FlowGeneratorConfig(
            latent_dim=128,
            lape_dim=512,
            prompt_dim=384,
            max_prompt_tokens=48,
            d_model=384,
            num_layers=6,
            num_heads=6,
            mlp_ratio=4,
            prompt_dropout=0.10,
            subspace_rank=48,
            subspace_layers=5,
            max_blueprints=32,
        )
        generator = LapeFlowTransformer(cfg).to(device)
        sampled_lat = torch.cat([it.latents[: min(512, it.latents.shape[0])] for it in zoo_items], dim=0)
        generator.set_latent_stats(sampled_lat.mean(dim=0), sampled_lat.std(dim=0).clamp(min=0.05))
        generator.prior_bank = build_prior_bank_v4(zoo_items, micro_max_rank=cfg.subspace_rank, mini_max_rank=42)

        item_pconds: list[list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]] = []
        item_sub_targets: list[tuple[torch.Tensor, int, torch.Tensor, torch.Tensor]] = []
        item_head_slices: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        head_buckets: dict[int, list[int]] = defaultdict(list)

        r_max = cfg.subspace_rank
        for idx_it, it in enumerate(zoo_items):
            pcond = prompt_enc.encode_with_tokens(it.prompts, max_tokens=cfg.max_prompt_tokens)
            lbl_vecs = prompt_enc.encode([f"{it.slot} class: {lbl}" for lbl in it.labels])
            b_mask, h_mask = split_body_and_head_masks(it.pos, it.reference_state_dict)
            has_head = bool(h_mask.any())

            plist = []
            for k in range(len(it.prompts)):
                if has_head:
                    t_sem_full = build_token_semantic_conditioning(
                        pos=it.pos,
                        reference_state_dict=it.reference_state_dict,
                        pooled_prompt=pcond.pooled[k],
                        label_vecs=lbl_vecs,
                    )
                    t_sem_h = t_sem_full[h_mask]
                else:
                    t_sem_h = pcond.pooled[k].unsqueeze(0)
                plist.append((pcond.pooled[k], pcond.tokens[k], pcond.mask[k], t_sem_h))
            item_pconds.append(plist)

            sub_spec = generator.prior_bank[it.blueprint]["subspace"]
            r_eff = int(sub_spec["r_eff"])
            bp_id = int(sub_spec["bp_id"])
            z_body_flat = it.latents[b_mask].float().reshape(-1)
            mean_flat = sub_spec["mean_body"].float().reshape(-1)
            basis_vh = sub_spec["basis_vh"].float()[:r_eff]
            scales = sub_spec["scales"].float()[:r_eff]
            c_act = ((z_body_flat - mean_flat) @ basis_vh.T) / scales
            c_pad = torch.zeros(r_max, dtype=torch.float32)
            c_pad[:r_eff] = c_act
            m_pad = torch.zeros(r_max, dtype=torch.bool)
            m_pad[:r_eff] = True
            item_sub_targets.append((c_pad, bp_id, m_pad, sub_spec["mode_weights"].float()))

            if has_head:
                tm, ts = resolve_blueprint_token_prior(
                    generator.prior_bank,
                    it.blueprint,
                    it.pos,
                    it.reference_state_dict,
                    generator.z_mean.cpu(),
                    generator.z_std.cpu(),
                )
                z_h = it.latents[h_mask]
                pos_h = it.pos[h_mask]
                lape_h = it.lape[h_mask]
                item_head_slices[idx_it] = (z_h, pos_h, lape_h, tm[h_mask], ts[h_mask])
                head_buckets[int(z_h.shape[0])].append(idx_it)

        pure_sub_bps = {
            "diffusion_unet_32",
            "diffusion_unet_64",
            "tiny_chargpt_2l",
            "chargpt_4l",
            "lora_qwen3_1p7b",
            "lora_qwen3_1p7b_full",
            "lora_inkling2_mini",
            "lora_gemma4_31b",
            "lora_qwen4_35b_a3b",
            "embed_miniclip",
        }
        large_lora_bps = {"lora_inkling2_mini", "lora_gemma4_31b", "lora_qwen4_35b_a3b"}
        item_bp_weights = torch.tensor(
            [
                (1.55 if it.blueprint in large_lora_bps else (1.30 if it.blueprint in pure_sub_bps else 1.0))
                / (bp_counts[it.blueprint] ** 0.90)
                for it in zoo_items
            ],
            dtype=torch.float32,
        )
        item_bp_weights = item_bp_weights / item_bp_weights.sum()

        head_bkeys = sorted(head_buckets.keys())
        head_bweights = torch.tensor(
            [sum(1.0 / (bp_counts[zoo_items[i].blueprint] ** 0.85) for i in head_buckets[hk]) for hk in head_bkeys],
            dtype=torch.float32,
        )
        head_bweights = head_bweights / head_bweights.sum()
        bucket_inner_weights = {
            hk: torch.tensor(
                [1.0 / (bp_counts[zoo_items[i].blueprint] ** 0.85) for i in head_buckets[hk]],
                dtype=torch.float32,
            )
            for hk in head_bkeys
        }

        ema_gen = copy.deepcopy(generator).eval()
        ema_gen.requires_grad_(False)
        ema_decay = 0.994

        opt = torch.optim.AdamW(generator.parameters(), lr=args.lr, weight_decay=1e-2, betas=(0.9, 0.95))
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.flow_steps_train, eta_min=2e-5)

        generator.train()
        t_tr0 = time.time()
        loss_hist: list[float] = []
        for step in range(1, args.flow_steps_train + 1):
            opt.zero_grad(set_to_none=True)
            sub_chosen = torch.multinomial(item_bp_weights, args.micro_batch, replacement=True).tolist()
            c_b = torch.stack([item_sub_targets[i][0] for i in sub_chosen]).to(device)
            bp_b = torch.tensor([item_sub_targets[i][1] for i in sub_chosen], dtype=torch.long, device=device)
            mm_b = torch.stack([item_sub_targets[i][2] for i in sub_chosen]).to(device)
            mw_b = torch.stack([item_sub_targets[i][3] for i in sub_chosen]).to(device)

            spp_l, spt_l, spm_l = [], [], []
            for i in sub_chosen:
                pp, pt, pm, _ = random.choice(item_pconds[i])
                spp_l.append(pp)
                spt_l.append(pt)
                spm_l.append(pm)

            hb_idx = int(torch.multinomial(head_bweights, 1).item())
            hk = head_bkeys[hb_idx]
            inner_idx = torch.multinomial(bucket_inner_weights[hk], args.micro_batch, replacement=True).tolist()
            h_chosen = [head_buckets[hk][j] for j in inner_idx]

            zh_b = torch.stack([item_head_slices[i][0] for i in h_chosen]).to(device)
            posh_b = torch.stack([item_head_slices[i][1] for i in h_chosen]).to(device)
            lapeh_b = torch.stack([item_head_slices[i][2] for i in h_chosen]).to(device)
            tmh_b = torch.stack([item_head_slices[i][3] for i in h_chosen]).to(device)
            tsh_b = torch.stack([item_head_slices[i][4] for i in h_chosen]).to(device)
            vmh_b = torch.ones((args.micro_batch, hk), dtype=torch.bool, device=device)

            hpp_l, hpt_l, hpm_l, hsem_l = [], [], [], []
            for i in h_chosen:
                pp, pt, pm, tsem_h = random.choice(item_pconds[i])
                hpp_l.append(pp)
                hpt_l.append(pt)
                hpm_l.append(pm)
                hsem_l.append(tsem_h)

            with torch.autocast("cuda", enabled=(device.type == "cuda"), dtype=torch.bfloat16):
                loss_sub = generator.compute_subspace_flow_loss(
                    c_target=c_b,
                    bp_ids=bp_b,
                    mode_mask=mm_b,
                    prompt_emb=torch.stack(spp_l).to(device),
                    prompt_tokens=torch.stack(spt_l).to(device),
                    prompt_mask=torch.stack(spm_l).to(device),
                    mode_weights=mw_b,
                )
                loss_head = generator.compute_flow_loss(
                    z_target_raw=zh_b,
                    pos=posh_b,
                    lape=lapeh_b,
                    prompt_emb=torch.stack(hpp_l).to(device),
                    valid_mask=vmh_b,
                    prompt_tokens=torch.stack(hpt_l).to(device),
                    prompt_mask=torch.stack(hpm_l).to(device),
                    token_sem=torch.stack(hsem_l).to(device),
                    tok_mean=tmh_b,
                    tok_std=tsh_b,
                )
                loss = loss_sub + loss_head
            loss.backward()
            torch.nn.utils.clip_grad_norm_(generator.parameters(), 1.0)
            opt.step()
            sched.step()
            with torch.no_grad():
                for p_ema, p_cur in zip(ema_gen.parameters(), generator.parameters()):
                    p_ema.mul_(ema_decay).add_(p_cur, alpha=1.0 - ema_decay)

            loss_hist.append(float(loss.item()))
            if step % 600 == 0 or step == 1 or step == args.flow_steps_train:
                rec = sum(loss_hist[-80:]) / len(loss_hist[-80:])
                log(
                    f"  [Dual-Flow 17-BP v0.4 step {step:4d}/{args.flow_steps_train}] "
                    f"loss={rec:.4f} | elapsed={time.time() - t_tr0:.1f}s"
                )

        slot_bps = {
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
        }
        flow_train_sec = round(time.time() - t_tr0, 2)
        final_flow_loss = round(sum(loss_hist[-80:]) / len(loss_hist[-80:]), 5)
        ema_gen.save_checkpoint(
            args.out_checkpoint,
            metadata={
                "version": "0.4.0",
                "scale_ladder": [
                    "micro (<1M)",
                    "mini (1M-25M)",
                    "small (25M-300M)",
                    "base (300M-3B)",
                    "large (3B-30B)",
                ],
                "trained_steps": args.flow_steps_train,
                "zoo_size": len(zoo_items),
                "slot_counts": dict(slot_counts),
                "blueprint_counts": dict(bp_counts),
                "slot_blueprints": slot_bps,
                "mini_slot_blueprints": {
                    "vision": "vision_vit_6l",
                    "diffusion": "diffusion_unet_64",
                    "tiny_lm": "chargpt_4l",
                    "lora": "lora_qwen3_1p7b_full",
                    "lora_inkling2_mini": "lora_inkling2_mini",
                    "lora_gemma4_31b": "lora_gemma4_31b",
                    "lora_qwen4_35b_a3b": "lora_qwen4_35b_a3b",
                },
                "large_lora_targets": [
                    "Qwen/Qwen3-1.7B",
                    "thinkingmachines/Inkling-2-Mini",
                    "google/gemma-4-31B-it",
                    "Qwen/Qwen4-35B-A3B",
                ],
                "prompt_encoder": PromptEncoder.DEFAULT_MODEL_ID,
                "reference_zoo_embeddings": ref_zoo_embs,
                "flow_train_seconds": flow_train_sec,
                "final_flow_loss": final_flow_loss,
            },
        )
        del generator, ema_gen, prompt_enc, bridge, micro_items, mini_items, zoo_items
        del item_pconds, item_sub_targets, item_head_slices
        unload_model()

    shards = sorted(p for p in args.out_checkpoint.iterdir() if p.is_file())
    ckpt_mib = sum(p.stat().st_size for p in shards) / (1024**2)
    log(f"\n[Checkpoint Ready] {args.out_checkpoint} ({ckpt_mib:.2f} MiB across {len(shards)} files)")

    # =========================================================================
    # Zero-Shot (K=0) Vending of All 12 Held-Out Unseen 26.4B-35B Cartridges
    # =========================================================================
    log("\n=== [Zero-Shot Vending] Dispensing 4 Unseen Inkling-2-Mini + 4 Unseen Gemma-4-31B + 4 Unseen Qwen4-35B LoRAs (K=0) ===")
    eval_dir = runs_dir / "evaluation_v4_26b_35b_loras"
    eval_dir.mkdir(parents=True, exist_ok=True)

    vended_ink: dict[tuple[str, str], tuple[Path, dict[str, Any]]] = {}
    vended_gem: dict[tuple[str, str], tuple[Path, dict[str, Any]]] = {}
    vended_q4: dict[tuple[str, str], tuple[Path, dict[str, Any]]] = {}
    for fmt, style in HELDOUT_LORA_PAIRS:
        s_desc, _ = tv3.LORA_STYLES[style]
        f_desc = tv3.LORA_FORMATS[fmt]

        ink_dir = eval_dir / f"lora_inkling2_mini_{fmt}_{style}"
        r_ink = vend_model(
            f"Inkling-2-Mini PEFT LoRA adapter cartridge emitting {f_desc} in {s_desc}",
            ink_dir,
            checkpoint_path=args.out_checkpoint,
            cfg_scale=1.8,
            verify=True,
        )
        assert r_ink["summary"]["blueprint"] == "lora_inkling2_mini", r_ink["summary"]
        vended_ink[(fmt, style)] = (ink_dir, r_ink)
        log(
            f"  [Vended lora_inkling2_mini {fmt + '+' + style:18s}] "
            f"params={r_ink['summary']['n_params']:,} | tokens={r_ink['summary']['n_theta_tokens']:,} | "
            f"on_manifold={r_ink['summary']['verification']['on_theta_manifold']} | "
            f"R2={r_ink['summary']['verification']['roundtrip_global_r2']:.4f}"
        )

        gem_dir = eval_dir / f"lora_gemma4_31b_{fmt}_{style}"
        r_gem = vend_model(
            f"Gemma-4-31B PEFT LoRA adapter cartridge emitting {f_desc} in {s_desc}",
            gem_dir,
            checkpoint_path=args.out_checkpoint,
            cfg_scale=1.8,
            verify=True,
        )
        assert r_gem["summary"]["blueprint"] == "lora_gemma4_31b", r_gem["summary"]
        vended_gem[(fmt, style)] = (gem_dir, r_gem)
        log(
            f"  [Vended lora_gemma4_31b    {fmt + '+' + style:18s}] "
            f"params={r_gem['summary']['n_params']:,} | tokens={r_gem['summary']['n_theta_tokens']:,} | "
            f"on_manifold={r_gem['summary']['verification']['on_theta_manifold']} | "
            f"R2={r_gem['summary']['verification']['roundtrip_global_r2']:.4f}"
        )

        q4_dir = eval_dir / f"lora_qwen4_35b_a3b_{fmt}_{style}"
        r_q4 = vend_model(
            f"Qwen4-35B-A3B PEFT LoRA adapter cartridge emitting {f_desc} in {s_desc}",
            q4_dir,
            checkpoint_path=args.out_checkpoint,
            cfg_scale=1.8,
            verify=True,
        )
        assert r_q4["summary"]["blueprint"] == "lora_qwen4_35b_a3b", r_q4["summary"]
        vended_q4[(fmt, style)] = (q4_dir, r_q4)
        log(
            f"  [Vended lora_qwen4_35b_a3b {fmt + '+' + style:18s}] "
            f"params={r_q4['summary']['n_params']:,} | tokens={r_q4['summary']['n_theta_tokens']:,} | "
            f"on_manifold={r_q4['summary']['verification']['on_theta_manifold']} | "
            f"R2={r_q4['summary']['verification']['roundtrip_global_r2']:.4f}"
        )

    # Free cached Theta-3B bridge completely before loading 26.4B, 31B & 35B base LLMs!
    bridge = None  # noqa: F841
    if hasattr(tb_mod, "_BRIDGE_CACHE"):
        tb_mod._BRIDGE_CACHE.clear()
    unload_model()
    log(f"[Freed Theta-3B before 26.4B/31B/35B live eval] MemAvail={mem_available_gb():.2f} GiB, GTTAvail={gtt_available_gb():.2f} GiB")

    # =========================================================================
    # Phase 5: Sequential Live Zero-Shot Evaluation on Inkling-2-Mini, Gemma-4-31B-it & Qwen4-35B-A3B
    # =========================================================================
    ink_rows = evaluate_large_lora_family_live(
        family_label="Inkling-2-Mini (26.4B Total / 5.4B 48-Pass Looped MoE)",
        base_model_id="thinkingmachines/Inkling-2-Mini",
        blueprint_name="lora_inkling2_mini",
        loader_fn=load_inkling2_mini_for_lora,
        vended_dirs=vended_ink,
        device=device,
    )
    gem_rows = evaluate_large_lora_family_live(
        family_label="Gemma-4-31B-it (31B Dense 60-Layer)",
        base_model_id="google/gemma-4-31B-it",
        blueprint_name="lora_gemma4_31b",
        loader_fn=load_gemma4_31b_for_lora,
        vended_dirs=vended_gem,
        device=device,
    )
    q4_rows = evaluate_large_lora_family_live(
        family_label="Qwen4-35B-A3B (35B Hybrid Gated-DeltaNet + QSA + 256-Expert MoE)",
        base_model_id="Qwen/Qwen4-35B-A3B",
        blueprint_name="lora_qwen4_35b_a3b",
        loader_fn=load_qwen4_35b_for_lora,
        vended_dirs=vended_q4,
        device=device,
        cache_factory=Qwen4DynamicCache,
    )

    ckpt_cfg = json.loads((args.out_checkpoint / "config.json").read_text(encoding="utf-8"))
    meta = ckpt_cfg.get("metadata", {})

    def _family_summary(base_id: str, bp_name: str, n_p: int, n_t: int, rows_f: list[dict[str, Any]]) -> dict[str, Any]:
        u_nll = sum(r["unadapted_base"]["nll"] for r in rows_f) / len(rows_f)
        z_nll = sum(r["zero_shot_mvm_lora"]["nll"] for r in rows_f) / len(rows_f)
        return {
            "base_model": base_id,
            "blueprint": bp_name,
            "lora_params": n_p,
            "theta_tokens": n_t,
            "unadapted_mean_nll": round(u_nll, 4),
            "zero_shot_mvm_mean_nll": round(z_nll, 4),
            "nll_improvement_x": round(u_nll / max(z_nll, 1e-4), 2),
            "unadapted_mean_format_hit_pct": round(
                sum(r["unadapted_base"]["format_hit_pct"] for r in rows_f) / len(rows_f), 2
            ),
            "zero_shot_mvm_mean_format_hit_pct": round(
                sum(r["zero_shot_mvm_lora"]["format_hit_pct"] for r in rows_f) / len(rows_f), 2
            ),
            "zero_shot_mvm_mean_joint_hit_pct": round(
                sum(r["zero_shot_mvm_lora"]["joint_hit_pct"] for r in rows_f) / len(rows_f), 2
            ),
            "mean_roundtrip_r2": round(sum(r["roundtrip_r2"] for r in rows_f) / len(rows_f), 4),
            "all_on_theta_manifold": all(r["on_theta_manifold"] for r in rows_f),
        }

    summary = {
        "version": "0.4.0",
        "checkpoint_mib": round(ckpt_mib, 2),
        "zoo_size": meta.get("zoo_size", 812),
        "blueprint_count": len(meta.get("blueprint_counts", {})) or 18,
        "final_flow_loss": meta.get("final_flow_loss"),
        "inkling2_mini_26p4b": _family_summary(
            "thinkingmachines/Inkling-2-Mini", "lora_inkling2_mini", 1093632, 4272, ink_rows
        ),
        "gemma4_31b_it": _family_summary(
            "google/gemma-4-31B-it", "lora_gemma4_31b", 2887680, 11280, gem_rows
        ),
        "qwen4_35b_a3b": _family_summary(
            "Qwen/Qwen4-35B-A3B", "lora_qwen4_35b_a3b", 2396160, 9360, q4_rows
        ),
        "total_seconds": round(time.time() - t_all0, 2),
    }
    report = {
        "summary": summary,
        "lora_inkling2_mini": ink_rows,
        "lora_gemma4_31b": gem_rows,
        "lora_qwen4_35b_a3b": q4_rows,
    }
    bench_dir = ROOT / "benchmarks"
    bench_dir.mkdir(parents=True, exist_ok=True)
    rep_path = bench_dir / "zero_shot_report_v4_26b_35b_loras.json"
    rep_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (eval_dir / "zero_shot_report_v4_26b_35b_loras.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    log("\n=== [26.4B-35B Open-Weights LLM LoRA v0.4 Summary] ===")
    log(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
