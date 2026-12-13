#!/usr/bin/env python3
"""Train & evaluate mvm v0.5: Blueprint-Free Native Hugging Face AutoConfig Synthesis,
Zero-Data Network-of-Theseus CKA Morphing, AND Sliding-Window `small`-Tier (25M-50M+) Scale-Up!

Stocks 7 native Hugging Face `transformers` AutoConfig anchor families (`trust_remote_code=False`,
zero BatchNorm, zero stateful persistent buffers) alongside all 19 stocked v0.4 blueprints
(26 stocked families / 1,072 encoded models in one unified checkpoint `checkpoints/mvm-theta3b-v0.5`):

  Mini-Tier Native HF AutoConfig Anchors (SubspaceModeFlowNet + Arbitrary-K Head DiT):
    1. `hf_vit`         (`ViTForImageClassification`,        1.80M,   8,746 tok, K=2..10, 48 specialists)
    2. `hf_convnextv2`  (`ConvNextV2ForImageClassification`, 2.68M,  12,594 tok, K=2..10, 44 specialists)
    3. `hf_bert`        (`BertForSequenceClassification`,    3.82M,  14,910 tok, K=2..10, 42 specialists)
    4. `hf_whisper`     (`WhisperForAudioClassification`,    3.46M,  13,658 tok, K=2..10, 42 specialists)
    5. `hf_llama`       (`LlamaForCausalLM`,                11.01M,  43,026 tok, V=2048,  20 specialists)

  Small-Tier (25M-300M) Sliding-Window Native HF Anchors (SlidingBlockFlowNet + Arbitrary-K Head DiT):
    6. `hf_vit_small`   (`ViTForImageClassification`,       25.28M,  99,173 tok, 8L d=512, 24 specialists; slides to 10L 31.6M & 12L 37.9M+)
    7. `hf_llama_small` (`LlamaForCausalLM`,                38.55M, 150,567 tok, 6L d=768, 20 specialists; slides to 8L 50.35M / 196.7K tok!)

Evaluates strict zero-shot ($K=0$ target-task data) dispensing via pure
`transformers.AutoModel*.from_pretrained(out_dir, trust_remote_code=False)` across:
  - Part 4A: Native HF AutoModel zero-shot dispensing (K=2..8)
  - Part 4B: Unseen topologies via Zero-Data Network-of-Theseus Stage-Wise CKA Morphing
  - Part 4C: Sliding-Window `small`-Tier (25.28M - 50.35M params, up to 196,659 Theta tokens / 96x windows)
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import os
import random
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from transformers import (
    AutoConfig,
    AutoModelForAudioClassification,
    AutoModelForCausalLM,
    AutoModelForImageClassification,
    AutoModelForSequenceClassification,
    AutoTokenizer,
)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import train_v3_mvm as tv3  # noqa: E402
import train_v4_11m_chat_lm as tv4_chat  # noqa: E402
import train_v4_mini_mvm as tv4_mini  # noqa: E402
from mvm.autoconfig_planner import (  # noqa: E402
    build_anchor_hf_config,
    build_bundled_hf_tokenizer,
    convert_minillama11m_sd_to_hf_llama,
    instantiate_hf_model,
)
from mvm.engine import vend_model  # noqa: E402
from mvm.flow_generator import (  # noqa: E402
    FlowGeneratorConfig,
    LapeFlowTransformer,
    build_token_semantic_conditioning,
    partition_sliding_block_masks,
    resolve_blueprint_token_prior,
    split_body_and_head_masks,
)
from mvm.prompt_encoder import PromptEncoder  # noqa: E402
from mvm.theta_bridge import ThetaBridge, _stretched_window_qk_scale, get_theta_bridge  # noqa: E402

EncodedZooItem = tv3.EncodedZooItem
PendingSpec = tv3.PendingSpec
sys.modules["__main__"].EncodedZooItem = EncodedZooItem


def log(msg: str) -> None:
    print(msg, flush=True)


# =============================================================================
# Strict Held-Out Zero-Shot Evaluation Task Definitions (Excluded from Zoo!)
# =============================================================================

HELDOUT_VISION_BINARY: list[tuple[str, str]] = [
    ("rocket", "tiger"),
    ("tiger", "rocket"),
    ("sunflower", "oak tree"),
    ("whale", "skyscraper"),
    ("sneaker", "dress"),
    ("airplane", "cat"),
]
HELDOUT_VISION_MULTI: list[list[str]] = [
    ["rocket", "tiger", "sunflower", "whale", "skyscraper"],  # Unseen K=5
    ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "ship"],  # Unseen high-arity K=8
]
HELDOUT_VISION_UNORDERED_PAIRS = {frozenset(p) for p in HELDOUT_VISION_BINARY}
HELDOUT_VISION_SETS = {frozenset(m) for m in HELDOUT_VISION_MULTI}

HELDOUT_TEXT_TASKS: list[list[str]] = [
    ["sports", "science and technology"],
    ["joy", "sadness"],
    ["anger", "fear"],
    ["world news", "sports", "joy", "anger"],  # Cross-domain K=4
    ["joy", "anger", "sadness", "fear", "love", "surprise"],  # High-arity K=6
]
HELDOUT_TEXT_SETS = {tuple(t) for t in HELDOUT_TEXT_TASKS} | {
    tuple(reversed(t)) for t in HELDOUT_TEXT_TASKS if len(t) == 2
}

HELDOUT_AUDIO_TASKS: list[list[str]] = [
    ["spoken digit three", "spoken digit eight"],
    ["spoken digit one", "spoken digit seven"],
    ["dog", "rain", "helicopter", "clock tick"],  # K=4 environmental
    [
        "spoken digit zero",
        "spoken digit five",
        "spoken digit nine",
        "dog",
        "rain",
        "helicopter",
        "rooster",
        "sea waves",
    ],  # Unseen high-arity K=8 speech + environmental
]
HELDOUT_AUDIO_SETS = {tuple(t) for t in HELDOUT_AUDIO_TASKS} | {
    tuple(reversed(t)) for t in HELDOUT_AUDIO_TASKS if len(t) == 2
}

SLIDING_BLOCK_FAMILIES: dict[str, str] = {
    "hf_vit_small": "vit.layers.",
    "hf_llama_small": "model.layers.",
}


# =============================================================================
# Raw Tokenized Text & Audio Data Loaders
# =============================================================================


def load_bpe_text_10class(device: torch.device, max_len: int = 56) -> dict[str, Any]:
    tok = build_bundled_hf_tokenizer("bert")
    ag_names = ["world news", "sports", "business", "science and technology"]
    em_names = ["sadness", "joy", "love", "anger", "fear", "surprise"]
    all_names = ag_names + em_names

    p_ag_tr = hf_hub_download("fancyzhx/ag_news", "data/train-00000-of-00001.parquet", repo_type="dataset", local_files_only=True)
    p_ag_te = hf_hub_download("fancyzhx/ag_news", "data/test-00000-of-00001.parquet", repo_type="dataset", local_files_only=True)
    p_em_tr = hf_hub_download("dair-ai/emotion", "split/train-00000-of-00001.parquet", repo_type="dataset", local_files_only=True)
    p_em_te = hf_hub_download("dair-ai/emotion", "split/test-00000-of-00001.parquet", repo_type="dataset", local_files_only=True)

    tab_ag_tr = pq.read_table(p_ag_tr)
    ag_txts = tab_ag_tr.column("text").to_pylist()
    ag_lbls = np.array(tab_ag_tr.column("label").to_pylist(), dtype=np.int64)
    rng = np.random.default_rng(42)
    keep = np.concatenate([rng.choice(np.where(ag_lbls == c)[0], size=4500, replace=False) for c in range(4)])
    rng.shuffle(keep)

    tr_texts = [str(ag_txts[i]) for i in keep]
    tr_y_list = [int(ag_lbls[i]) for i in keep]

    tab_em_tr = pq.read_table(p_em_tr)
    tr_texts.extend(str(x) for x in tab_em_tr.column("text").to_pylist())
    tr_y_list.extend(int(x) + 4 for x in tab_em_tr.column("label").to_pylist())

    tab_ag_te = pq.read_table(p_ag_te)
    te_texts = [str(x) for x in tab_ag_te.column("text").to_pylist()]
    te_y_list = [int(x) for x in tab_ag_te.column("label").to_pylist()]

    tab_em_te = pq.read_table(p_em_te)
    te_texts.extend(str(x) for x in tab_em_te.column("text").to_pylist())
    te_y_list.extend(int(x) + 4 for x in tab_em_te.column("label").to_pylist())

    def encode_batch(texts: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
        ids_chunks, mask_chunks = [], []
        for s in range(0, len(texts), 4096):
            enc = tok(
                texts[s : s + 4096],
                padding="max_length",
                truncation=True,
                max_length=max_len,
                return_tensors="pt",
            )
            ids_chunks.append(enc["input_ids"].to(torch.int32))
            mask_chunks.append(enc["attention_mask"].to(torch.int32))
        return torch.cat(ids_chunks, dim=0).to(device), torch.cat(mask_chunks, dim=0).to(device)

    tr_ids, tr_mask = encode_batch(tr_texts)
    te_ids, te_mask = encode_batch(te_texts)
    return {
        "tr_ids": tr_ids,
        "tr_mask": tr_mask,
        "tr_y": torch.tensor(tr_y_list, dtype=torch.long, device=device),
        "te_ids": te_ids,
        "te_mask": te_mask,
        "te_y": torch.tensor(te_y_list, dtype=torch.long, device=device),
        "te_texts": te_texts,
        "names": all_names,
    }


def load_unified_audio_60(device: torch.device) -> dict[str, Any]:
    blob = torch.load(ROOT / "data" / "audio_real_fast.pt", map_location="cpu", weights_only=False)
    fsdd = blob["fsdd"]
    esc = blob["esc50"]
    names = list(fsdd["class_names"]) + list(esc["class_names"])
    x_tr = torch.cat([fsdd["x_train"].float(), esc["x_train"].float()], dim=0).to(device)
    y_tr = torch.cat([fsdd["y_train"].long(), esc["y_train"].long() + 10], dim=0).to(device)
    x_te = torch.cat([fsdd["x_test"].float(), esc["x_test"].float()], dim=0).to(device)
    y_te = torch.cat([fsdd["y_test"].long(), esc["y_test"].long() + 10], dim=0).to(device)
    return {"x_tr": x_tr, "y_tr": y_tr, "x_te": x_te, "y_te": y_te, "names": names}


def prompts_for_hf_classifier(family: str, slot: str, labels: list[str], size: str = "mini") -> list[str]:
    k = len(labels)
    joined = ", ".join(labels)
    if size == "small" and family == "vit":
        arch_tag = "25M Small-tier Hugging Face ViT-Small vision classifier"
        short_tag = "8-layer d=512 sliding-window ViT-Small vision classifier"
    else:
        arch_tag = {
            "vit": "Hugging Face ViT vision classifier",
            "convnextv2": "Hugging Face ConvNeXtV2 vision classifier",
            "bert": "Hugging Face BERT text NLP classifier",
            "whisper": "Hugging Face Whisper 16kHz audio classifier",
        }[family]
        short_tag = {
            "vit": "32x32 ViT vision classifier",
            "convnextv2": "32x32 ConvNeXtV2 vision classifier",
            "bert": "text NLP sequence classifier",
            "whisper": "16kHz audio spectrogram classifier",
        }[family]
    if k == 2:
        a, b = labels
        return [
            f"Binary {arch_tag}: distinguish {a} from {b}",
            f"Binary {short_tag}: classify {a} vs {b}",
            f"AutoModel {slot} detector separating {a} versus {b}",
        ]
    return [
        f"{k}-class {arch_tag}: {joined}",
        f"{k}-class {short_tag}: {joined}",
        f"AutoModel {k}-way {slot} classifier for: {joined}",
    ]


def _sample_diverse_label_subsets(
    all_names: list[str],
    forbidden_pairs: set[frozenset[str]] | None,
    forbidden_tuples: set[ Any] | None,
    counts_by_k: dict[int, int],
    seed: int,
    priority_pool: list[str] | None = None,
) -> list[list[str]]:
    rng = random.Random(seed)
    pool = list(priority_pool) if priority_pool else list(all_names)
    chosen: list[list[str]] = []
    seen_tuples: set[tuple[str, ...]] = set()

    for k, target_n in counts_by_k.items():
        tries = 0
        got = 0
        while got < target_n and tries < 4000:
            tries += 1
            src = pool if (len(pool) >= k and rng.random() < 0.78) else all_names
            sub = rng.sample(src, k)
            tup = tuple(sub)
            if tup in seen_tuples:
                continue
            if k == 2 and forbidden_pairs and frozenset(sub) in forbidden_pairs:
                continue
            if forbidden_tuples and (tup in forbidden_tuples or frozenset(sub) in forbidden_tuples):
                continue
            seen_tuples.add(tup)
            chosen.append(sub)
            got += 1
    return chosen


# =============================================================================
# Phase 1: Cached-Prefix Fast Gauge-Locked Specialist Builders
# =============================================================================


def build_or_load_family_specs(
    cache_path: Path,
    rebuild: bool,
    builder_fn: Any,
) -> list[PendingSpec]:
    if cache_path.is_file() and not rebuild:
        specs = torch.load(cache_path, map_location="cpu", weights_only=False)["pending_specs"]
        log(f"  [Cached] Loaded {len(specs)} specs from {cache_path.name}")
        return specs
    specs = builder_fn()
    torch.save({"pending_specs": specs}, cache_path)
    return specs


def train_hf_vit_specs(
    vis: dict[str, Any],
    device: torch.device,
    size: str = "mini",
    trunk_steps: int = 1800,
    spec_steps: int = 110,
) -> list[PendingSpec]:
    bp_name = "hf_vit_small" if size == "small" else "hf_vit"
    t0 = time.time()
    vx_tr, vy_tr, vx_te, vy_te, vnames = vis["x_tr"], vis["y_tr"], vis["x_te"], vis["y_te"], vis["names"]
    name_to_id = {n: i for i, n in enumerate(vnames)}

    log(f"\n=== [HF Anchor: {bp_name}] Pretraining 120-class {size.upper()} ViT trunk ({trunk_steps} steps) ===")
    torch.manual_seed(42 if size == "mini" else 442)
    trunk = instantiate_hf_model(build_anchor_hf_config("vit", num_outputs=120, size=size)).to(device)
    lr_t = 1.4e-3 if size == "small" else 2.2e-3
    opt = torch.optim.AdamW(trunk.parameters(), lr=lr_t, weight_decay=2e-2)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=trunk_steps, eta_min=1.5e-4)
    trunk.train()
    for _ in range(trunk_steps):
        idx = torch.randint(0, vx_tr.shape[0], (256,), device=device)
        xb = tv3.augment_rgb(vx_tr[idx].float())
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", enabled=(device.type == "cuda"), dtype=torch.bfloat16):
            loss = F.cross_entropy(trunk(pixel_values=xb).logits, vy_tr[idx])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trunk.parameters(), 1.0)
        opt.step()
        sch.step()
    trunk.eval()
    with torch.no_grad(), torch.autocast("cuda", enabled=(device.type == "cuda"), dtype=torch.bfloat16):
        te_acc = float((trunk(pixel_values=vx_te[:2000].float()).logits.argmax(-1) == vy_te[:2000]).float().mean().item() * 100.0)
    log(f"  [{bp_name} Trunk Ready] 120-way probe acc={te_acc:.1f}% in {time.time() - t0:.1f}s")
    trunk_sd = {k: v.detach().cpu().clone() for k, v in trunk.state_dict().items()}

    # Precompute frozen prefix features once across balanced training & test pools!
    split_layer = 6 if size == "small" else 3  # Fine-tune layers[6..7] on 8L small; layers[3] on 4L mini
    sub_idxs = [(vy_tr == cid).nonzero(as_tuple=False).squeeze(1)[:320] for cid in range(120)]
    bal_idx = torch.cat(sub_idxs, dim=0)
    vx_bal, vy_bal = vx_tr[bal_idx], vy_tr[bal_idx]

    def cache_vit_prefix(imgs: torch.Tensor) -> torch.Tensor:
        chunks = []
        with torch.no_grad(), torch.autocast("cuda", enabled=(device.type == "cuda"), dtype=torch.bfloat16):
            for s in range(0, imgs.shape[0], 1024):
                hs = trunk.vit(pixel_values=imgs[s : s + 1024].float(), output_hidden_states=True).hidden_states[split_layer]
                chunks.append(hs.to(torch.bfloat16))
        return torch.cat(chunks, dim=0)

    mid_tr = cache_vit_prefix(vx_bal)
    mid_te = cache_vit_prefix(vx_te)
    del trunk, opt, sch

    priority_concepts = [
        "airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck",
        "rocket", "tiger", "sunflower", "oak tree", "whale", "skyscraper", "pine tree", "rose",
        "dolphin", "elephant", "sneaker", "dress", "t-shirt", "trouser", "bag", "ankle boot", "coat",
    ]
    counts = (
        {2: 10, 3: 3, 4: 3, 5: 3, 6: 2, 8: 2, 10: 1}
        if size == "small"
        else {2: 20, 3: 6, 4: 6, 5: 5, 6: 4, 8: 4, 10: 3}
    )
    tasks = _sample_diverse_label_subsets(
        vnames,
        forbidden_pairs=HELDOUT_VISION_UNORDERED_PAIRS,
        forbidden_tuples=HELDOUT_VISION_SETS,
        counts_by_k=counts,
        seed=501 if size == "mini" else 551,
        priority_pool=priority_concepts,
    )

    n_layers_tot = 8 if size == "small" else 4
    specs: list[PendingSpec] = []
    for t_i, lbls in enumerate(tasks):
        k = len(lbls)
        cls_ids = [name_to_id[nm] for nm in lbls]
        torch.manual_seed(9000 + t_i)
        cfg = build_anchor_hf_config("vit", num_outputs=k, labels=lbls, size=size)
        m = instantiate_hf_model(cfg).to(device)
        msd = m.state_dict()
        for pk, pv in trunk_sd.items():
            if not pk.startswith("classifier."):
                msd[pk] = pv.to(device).clone()
        msd["classifier.weight"] = trunk_sd["classifier.weight"][cls_ids].to(device).clone()
        msd["classifier.bias"] = trunk_sd["classifier.bias"][cls_ids].to(device).clone()
        m.load_state_dict(msd, strict=True)

        tail_blocks = [m.vit.layers[li] for li in range(split_layer, n_layers_tot)]
        body_p = [p for blk in tail_blocks for p in blk.parameters()] + list(m.vit.layernorm.parameters())
        head_p = list(m.classifier.parameters())
        opt_s = torch.optim.AdamW(
            [{"params": head_p, "lr": 2.4e-3}, {"params": body_p, "lr": 3.0e-4}],
            weight_decay=1e-2,
        )

        xs, ys, xel, yel = [], [], [], []
        for oi, cid in enumerate(cls_ids):
            mtr = vy_bal == cid
            xs.append(mid_tr[mtr])
            ys.append(torch.full((int(mtr.sum().item()),), oi, dtype=torch.long, device=device))
            mte = vy_te == cid
            xel.append(mid_te[mte])
            yel.append(torch.full((int(mte.sum().item()),), oi, dtype=torch.long, device=device))
        x_sub, y_sub = torch.cat(xs, dim=0), torch.cat(ys, dim=0)
        x_ev, y_ev = torch.cat(xel, dim=0), torch.cat(yel, dim=0)

        def forward_tail(h_in: torch.Tensor) -> torch.Tensor:
            h = h_in
            for blk in tail_blocks:
                ho = blk(h)
                h = ho[0] if isinstance(ho, tuple) else ho
            return m.classifier(m.vit.layernorm(h)[:, 0, :])

        m.train()
        for _ in range(spec_steps):
            bidx = torch.randint(0, x_sub.shape[0], (128,), device=device)
            opt_s.zero_grad(set_to_none=True)
            with torch.autocast("cuda", enabled=(device.type == "cuda"), dtype=torch.bfloat16):
                loss = F.cross_entropy(forward_tail(x_sub[bidx].float()), y_sub[bidx])
            loss.backward()
            opt_s.step()

        m.eval()
        with torch.no_grad(), torch.autocast("cuda", enabled=(device.type == "cuda"), dtype=torch.bfloat16):
            acc = float((forward_tail(x_ev.float()).argmax(-1) == y_ev).float().mean().item() * 100.0)
        specs.append(
            PendingSpec(
                task_id=f"{bp_name}_k{k}_{t_i:02d}",
                slot="vision",
                blueprint=bp_name,
                num_outputs=k,
                labels=lbls,
                prompts=prompts_for_hf_classifier("vit", "vision", lbls, size=size),
                state_dict={sk: sv.detach().cpu() for sk, sv in m.state_dict().items()},
                oracle_metric=round(acc, 2),
            )
        )

    del mid_tr, mid_te
    mean_acc = sum(s.oracle_metric for s in specs) / len(specs)
    log(f"  [{bp_name} Done] Built {len(specs)} gauge-locked specialists (K=2..10) | mean oracle={mean_acc:.1f}% | {time.time() - t0:.1f}s")
    return specs


def train_hf_convnextv2_specs(
    vis: dict[str, Any],
    device: torch.device,
    trunk_steps: int = 1300,
    spec_steps: int = 100,
) -> list[PendingSpec]:
    bp_name = "hf_convnextv2"
    t0 = time.time()
    vx_tr, vy_tr, vx_te, vy_te, vnames = vis["x_tr"], vis["y_tr"], vis["x_te"], vis["y_te"], vis["names"]
    name_to_id = {n: i for i, n in enumerate(vnames)}

    log(f"\n=== [HF Anchor: {bp_name}] Pretraining 120-class ConvNeXtV2 trunk ({trunk_steps} steps) ===")
    torch.manual_seed(142)
    trunk = instantiate_hf_model(build_anchor_hf_config("convnextv2", num_outputs=120)).to(device)
    opt = torch.optim.AdamW(trunk.parameters(), lr=2.4e-3, weight_decay=2e-2)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=trunk_steps, eta_min=2e-4)
    trunk.train()
    for _ in range(trunk_steps):
        idx = torch.randint(0, vx_tr.shape[0], (256,), device=device)
        xb = tv3.augment_rgb(vx_tr[idx].float())
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", enabled=(device.type == "cuda"), dtype=torch.bfloat16):
            loss = F.cross_entropy(trunk(pixel_values=xb).logits, vy_tr[idx])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trunk.parameters(), 1.0)
        opt.step()
        sch.step()
    trunk.eval()
    with torch.no_grad(), torch.autocast("cuda", enabled=(device.type == "cuda"), dtype=torch.bfloat16):
        te_acc = float((trunk(pixel_values=vx_te[:2048].float()).logits.argmax(-1) == vy_te[:2048]).float().mean().item() * 100.0)
    log(f"  [{bp_name} Trunk Ready] 120-way probe acc={te_acc:.1f}% in {time.time() - t0:.1f}s")
    trunk_sd = {k: v.detach().cpu().clone() for k, v in trunk.state_dict().items()}

    sub_idxs = [(vy_tr == cid).nonzero(as_tuple=False).squeeze(1)[:320] for cid in range(120)]
    bal_idx = torch.cat(sub_idxs, dim=0)
    vx_bal, vy_bal = vx_tr[bal_idx], vy_tr[bal_idx]

    def cache_cnx_prefix(imgs: torch.Tensor) -> torch.Tensor:
        chunks = []
        with torch.no_grad():
            for s in range(0, imgs.shape[0], 1024):
                h = trunk.convnextv2.embeddings(imgs[s : s + 1024].float())
                h = trunk.convnextv2.encoder.stages[0](h)
                h = trunk.convnextv2.encoder.stages[1](h)
                for dl in trunk.convnextv2.encoder.stages[2].downsampling_layer:
                    h = dl(h)
                h = trunk.convnextv2.encoder.stages[2].layers[0](h)
                h = trunk.convnextv2.encoder.stages[2].layers[1](h)
                chunks.append(h.to(torch.float32))
        return torch.cat(chunks, dim=0)

    mid_tr = cache_cnx_prefix(vx_bal)
    mid_te = cache_cnx_prefix(vx_te)
    del trunk, opt, sch

    priority_concepts = [
        "airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck",
        "rocket", "tiger", "sunflower", "oak tree", "whale", "skyscraper", "pine tree", "rose",
        "dolphin", "elephant", "sneaker", "dress", "t-shirt", "trouser", "bag", "ankle boot", "coat",
    ]
    tasks = _sample_diverse_label_subsets(
        vnames,
        forbidden_pairs=HELDOUT_VISION_UNORDERED_PAIRS,
        forbidden_tuples=HELDOUT_VISION_SETS,
        counts_by_k={2: 18, 3: 6, 4: 6, 5: 4, 6: 4, 8: 3, 10: 3},
        seed=601,
        priority_pool=priority_concepts,
    )

    specs: list[PendingSpec] = []
    for t_i, lbls in enumerate(tasks):
        k = len(lbls)
        cls_ids = [name_to_id[nm] for nm in lbls]
        torch.manual_seed(9200 + t_i)
        cfg = build_anchor_hf_config("convnextv2", num_outputs=k, labels=lbls)
        m = instantiate_hf_model(cfg).to(device)
        msd = m.state_dict()
        for pk, pv in trunk_sd.items():
            if not pk.startswith("classifier."):
                msd[pk] = pv.to(device).clone()
        msd["classifier.weight"] = trunk_sd["classifier.weight"][cls_ids].to(device).clone()
        msd["classifier.bias"] = trunk_sd["classifier.bias"][cls_ids].to(device).clone()
        m.load_state_dict(msd, strict=True)

        l2 = m.convnextv2.encoder.stages[2].layers[2]
        l3 = m.convnextv2.encoder.stages[2].layers[3]
        body_p = list(l2.parameters()) + list(l3.parameters()) + list(m.convnextv2.layernorm.parameters())
        head_p = list(m.classifier.parameters())
        opt_s = torch.optim.AdamW(
            [{"params": head_p, "lr": 2.4e-3}, {"params": body_p, "lr": 3.5e-4}],
            weight_decay=1e-2,
        )

        xs, ys, xel, yel = [], [], [], []
        for oi, cid in enumerate(cls_ids):
            mtr = vy_bal == cid
            xs.append(mid_tr[mtr])
            ys.append(torch.full((int(mtr.sum().item()),), oi, dtype=torch.long, device=device))
            mte = vy_te == cid
            xel.append(mid_te[mte])
            yel.append(torch.full((int(mte.sum().item()),), oi, dtype=torch.long, device=device))
        x_sub, y_sub = torch.cat(xs, dim=0), torch.cat(ys, dim=0)
        x_ev, y_ev = torch.cat(xel, dim=0), torch.cat(yel, dim=0)

        # Fixed batch size 128 in fp32 avoids Composable Kernel bf16 template search overhead completely!
        m.train()
        for _ in range(spec_steps):
            bidx = torch.randint(0, x_sub.shape[0], (128,), device=device)
            opt_s.zero_grad(set_to_none=True)
            ht = l3(l2(x_sub[bidx]))
            lg = m.classifier(m.convnextv2.layernorm(ht.mean(dim=[-2, -1])))
            loss = F.cross_entropy(lg, y_sub[bidx])
            loss.backward()
            opt_s.step()

        m.eval()
        with torch.no_grad():
            ht_ev = l3(l2(x_ev))
            acc = float((m.classifier(m.convnextv2.layernorm(ht_ev.mean(dim=[-2, -1]))).argmax(-1) == y_ev).float().mean().item() * 100.0)
        specs.append(
            PendingSpec(
                task_id=f"{bp_name}_k{k}_{t_i:02d}",
                slot="vision",
                blueprint=bp_name,
                num_outputs=k,
                labels=lbls,
                prompts=prompts_for_hf_classifier("convnextv2", "vision", lbls),
                state_dict={sk: sv.detach().cpu() for sk, sv in m.state_dict().items()},
                oracle_metric=round(acc, 2),
            )
        )

    del mid_tr, mid_te
    mean_acc = sum(s.oracle_metric for s in specs) / len(specs)
    log(f"  [{bp_name} Done] Built {len(specs)} gauge-locked specialists (K=2..10) | mean oracle={mean_acc:.1f}% | {time.time() - t0:.1f}s")
    return specs


def train_hf_bert_specs(
    txt_data: dict[str, Any],
    device: torch.device,
    trunk_steps: int = 1600,
    spec_steps: int = 100,
) -> list[PendingSpec]:
    bp_name = "hf_bert"
    t0 = time.time()
    tr_ids, tr_mask, tr_y = txt_data["tr_ids"], txt_data["tr_mask"], txt_data["tr_y"]
    te_ids, te_mask, te_y = txt_data["te_ids"], txt_data["te_mask"], txt_data["te_y"]
    names = txt_data["names"]
    name_to_id = {n: i for i, n in enumerate(names)}

    log(f"\n=== [HF Anchor: {bp_name}] Pretraining 10-class BPE BERT trunk ({trunk_steps} steps) ===")
    torch.manual_seed(242)
    b_cfg = build_anchor_hf_config("bert", num_outputs=10, labels=names)
    trunk = instantiate_hf_model(b_cfg).to(device)
    base_lr_b = 8.5e-4
    opt = torch.optim.AdamW(trunk.parameters(), lr=base_lr_b, weight_decay=1e-2)
    trunk.train()
    for st_b in range(1, trunk_steps + 1):
        if st_b <= 120:
            lr_cur = base_lr_b * (st_b / 120.0)
        else:
            prog = (st_b - 120) / max(trunk_steps - 120, 1)
            lr_cur = 6e-5 + 0.5 * (base_lr_b - 6e-5) * (1.0 + math.cos(math.pi * prog))
        for pg in opt.param_groups:
            pg["lr"] = lr_cur
        idx = torch.randint(0, tr_ids.shape[0], (256,), device=device)
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", enabled=(device.type == "cuda"), dtype=torch.bfloat16):
            loss = F.cross_entropy(
                trunk(input_ids=tr_ids[idx].long(), attention_mask=tr_mask[idx].long()).logits,
                tr_y[idx],
            )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trunk.parameters(), 1.0)
        opt.step()
    trunk.eval()
    with torch.no_grad(), torch.autocast("cuda", enabled=(device.type == "cuda"), dtype=torch.bfloat16):
        ev_perm = torch.randperm(te_ids.shape[0], device=device)[:2048]
        te_acc = float(
            (trunk(input_ids=te_ids[ev_perm].long(), attention_mask=te_mask[ev_perm].long()).logits.argmax(-1) == te_y[ev_perm])
            .float()
            .mean()
            .item()
            * 100.0
        )
    log(f"  [{bp_name} Trunk Ready] 10-way AG+Emotion acc={te_acc:.1f}% in {time.time() - t0:.1f}s")
    trunk_sd = {k: v.detach().cpu().clone() for k, v in trunk.state_dict().items()}

    def cache_bert_prefix(ids_t: torch.Tensor, msk_t: torch.Tensor) -> torch.Tensor:
        chunks = []
        with torch.no_grad(), torch.autocast("cuda", enabled=(device.type == "cuda"), dtype=torch.bfloat16):
            for s in range(0, ids_t.shape[0], 1024):
                hs = trunk.bert(
                    input_ids=ids_t[s : s + 1024].long(),
                    attention_mask=msk_t[s : s + 1024].long(),
                    output_hidden_states=True,
                ).hidden_states[3]
                chunks.append(hs.to(torch.bfloat16))
        return torch.cat(chunks, dim=0)

    mid_tr = cache_bert_prefix(tr_ids, tr_mask)
    mid_te = cache_bert_prefix(te_ids, te_mask)
    del trunk, opt

    forb_pairs = {frozenset(t) for t in HELDOUT_TEXT_TASKS if len(t) == 2}
    tasks = _sample_diverse_label_subsets(
        names,
        forbidden_pairs=forb_pairs,
        forbidden_tuples=HELDOUT_TEXT_SETS | {frozenset(t) for t in HELDOUT_TEXT_TASKS if len(t) == 4},
        counts_by_k={2: 16, 3: 6, 4: 7, 5: 4, 6: 4, 8: 3, 10: 2},
        seed=701,
    )

    specs: list[PendingSpec] = []
    for t_i, lbls in enumerate(tasks):
        k = len(lbls)
        cls_ids = [name_to_id[nm] for nm in lbls]
        torch.manual_seed(9400 + t_i)
        cfg = build_anchor_hf_config("bert", num_outputs=k, labels=lbls)
        m = instantiate_hf_model(cfg).to(device)
        msd = m.state_dict()
        for pk, pv in trunk_sd.items():
            if not pk.startswith("classifier."):
                msd[pk] = pv.to(device).clone()
        msd["classifier.weight"] = trunk_sd["classifier.weight"][cls_ids].to(device).clone()
        msd["classifier.bias"] = trunk_sd["classifier.bias"][cls_ids].to(device).clone()
        m.load_state_dict(msd, strict=True)

        body_p = list(m.bert.encoder.layer[3].parameters()) + list(m.bert.pooler.parameters())
        head_p = list(m.classifier.parameters())
        opt_s = torch.optim.AdamW(
            [{"params": head_p, "lr": 2.2e-3}, {"params": body_p, "lr": 3.0e-4}],
            weight_decay=1e-2,
        )

        h_l, m_l, y_l, eh_l, em_l, ey_l = [], [], [], [], [], []
        for oi, cid in enumerate(cls_ids):
            mtr = (tr_y == cid).nonzero(as_tuple=False).squeeze(1)[:900]
            h_l.append(mid_tr[mtr])
            m_l.append(tr_mask[mtr])
            y_l.append(torch.full((int(mtr.numel()),), oi, dtype=torch.long, device=device))
            mte = (te_y == cid).nonzero(as_tuple=False).squeeze(1)[:250]
            eh_l.append(mid_te[mte])
            em_l.append(te_mask[mte])
            ey_l.append(torch.full((int(mte.numel()),), oi, dtype=torch.long, device=device))

        sub_h, sub_m, sub_y = torch.cat(h_l), torch.cat(m_l), torch.cat(y_l)
        ev_h, ev_m, ev_y = torch.cat(eh_l), torch.cat(em_l), torch.cat(ey_l)

        def forward_bert_tail(h_in: torch.Tensor, m_in: torch.Tensor) -> torch.Tensor:
            ext_m = (1.0 - m_in[:, None, None, :].to(h_in.dtype)) * -10000.0
            ho = m.bert.encoder.layer[3](h_in, attention_mask=ext_m)
            hl = ho[0] if isinstance(ho, tuple) else ho
            return m.classifier(m.bert.pooler(hl))

        m.train()
        for _ in range(spec_steps):
            bidx = torch.randint(0, sub_h.shape[0], (128,), device=device)
            opt_s.zero_grad(set_to_none=True)
            with torch.autocast("cuda", enabled=(device.type == "cuda"), dtype=torch.bfloat16):
                loss = F.cross_entropy(forward_bert_tail(sub_h[bidx].float(), sub_m[bidx]), sub_y[bidx])
            loss.backward()
            opt_s.step()

        m.eval()
        with torch.no_grad(), torch.autocast("cuda", enabled=(device.type == "cuda"), dtype=torch.bfloat16):
            acc = float((forward_bert_tail(ev_h.float(), ev_m).argmax(-1) == ev_y).float().mean().item() * 100.0)
        specs.append(
            PendingSpec(
                task_id=f"{bp_name}_k{k}_{t_i:02d}",
                slot="text",
                blueprint=bp_name,
                num_outputs=k,
                labels=lbls,
                prompts=prompts_for_hf_classifier("bert", "text", lbls),
                state_dict={sk: sv.detach().cpu() for sk, sv in m.state_dict().items()},
                oracle_metric=round(acc, 2),
            )
        )

    del mid_tr, mid_te
    mean_acc = sum(s.oracle_metric for s in specs) / len(specs)
    log(f"  [{bp_name} Done] Built {len(specs)} gauge-locked specialists (K=2..10) | mean oracle={mean_acc:.1f}% | {time.time() - t0:.1f}s")
    return specs


def train_hf_whisper_specs(
    aud_data: dict[str, Any],
    device: torch.device,
    trunk_steps: int = 1600,
    spec_steps: int = 100,
) -> list[PendingSpec]:
    bp_name = "hf_whisper"
    t0 = time.time()
    ax_tr, ay_tr, ax_te, ay_te, anames = aud_data["x_tr"], aud_data["y_tr"], aud_data["x_te"], aud_data["y_te"], aud_data["names"]
    name_to_id = {n: i for i, n in enumerate(anames)}

    log(f"\n=== [HF Anchor: {bp_name}] Pretraining 60-class FSDD+ESC50 Whisper trunk ({trunk_steps} steps) ===")
    torch.manual_seed(342)
    trunk = instantiate_hf_model(build_anchor_hf_config("whisper", num_outputs=60)).to(device)
    opt = torch.optim.AdamW(trunk.parameters(), lr=1.5e-3, weight_decay=2e-2)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=trunk_steps, eta_min=1.5e-4)
    trunk.train()
    for _ in range(trunk_steps):
        idx = torch.randint(0, ax_tr.shape[0], (192,), device=device)
        xb = ax_tr[idx] + 0.08 * torch.randn_like(ax_tr[idx])
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", enabled=(device.type == "cuda"), dtype=torch.bfloat16):
            loss = F.cross_entropy(trunk(input_features=xb).logits, ay_tr[idx])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trunk.parameters(), 1.0)
        opt.step()
        sch.step()
    trunk.eval()
    with torch.no_grad(), torch.autocast("cuda", enabled=(device.type == "cuda"), dtype=torch.bfloat16):
        te_acc = float((trunk(input_features=ax_te).logits.argmax(-1) == ay_te).float().mean().item() * 100.0)
    log(f"  [{bp_name} Trunk Ready] 60-way Speech+ESC50 acc={te_acc:.1f}% in {time.time() - t0:.1f}s")
    trunk_sd = {k: v.detach().cpu().clone() for k, v in trunk.state_dict().items()}

    with torch.no_grad(), torch.autocast("cuda", enabled=(device.type == "cuda"), dtype=torch.bfloat16):
        mid_tr = trunk.encoder(ax_tr, output_hidden_states=True).hidden_states[3].to(torch.bfloat16)
        mid_te = trunk.encoder(ax_te, output_hidden_states=True).hidden_states[3].to(torch.bfloat16)
    del trunk, opt, sch

    priority_aud = [
        "spoken digit zero", "spoken digit one", "spoken digit two", "spoken digit three", "spoken digit four",
        "spoken digit five", "spoken digit six", "spoken digit seven", "spoken digit eight", "spoken digit nine",
        "dog", "rain", "helicopter", "clock tick", "rooster", "sea waves", "chainsaw", "siren", "cat", "thunderstorm",
        "chirping birds", "church bells", "fireworks", "frog", "train",
    ]
    priority_aud = [nm for nm in priority_aud if nm in name_to_id]
    forb_pairs = {frozenset(t) for t in HELDOUT_AUDIO_TASKS if len(t) == 2}
    forb_sets = {frozenset(t) for t in HELDOUT_AUDIO_TASKS if len(t) > 2}

    tasks = _sample_diverse_label_subsets(
        anames,
        forbidden_pairs=forb_pairs,
        forbidden_tuples=HELDOUT_AUDIO_SETS | forb_sets,
        counts_by_k={2: 16, 3: 6, 4: 6, 5: 4, 6: 4, 8: 3, 10: 3},
        seed=801,
        priority_pool=priority_aud,
    )

    specs: list[PendingSpec] = []
    for t_i, lbls in enumerate(tasks):
        k = len(lbls)
        cls_ids = [name_to_id[nm] for nm in lbls]
        torch.manual_seed(9700 + t_i)
        cfg = build_anchor_hf_config("whisper", num_outputs=k, labels=lbls)
        m = instantiate_hf_model(cfg).to(device)
        msd = m.state_dict()
        for pk, pv in trunk_sd.items():
            if not pk.startswith("classifier."):
                msd[pk] = pv.to(device).clone()
        msd["classifier.weight"] = trunk_sd["classifier.weight"][cls_ids].to(device).clone()
        msd["classifier.bias"] = trunk_sd["classifier.bias"][cls_ids].to(device).clone()
        m.load_state_dict(msd, strict=True)

        body_p = list(m.encoder.layers[3].parameters()) + list(m.encoder.layer_norm.parameters()) + list(m.projector.parameters())
        head_p = list(m.classifier.parameters())
        opt_s = torch.optim.AdamW(
            [{"params": head_p, "lr": 2.4e-3}, {"params": body_p, "lr": 3.5e-4}],
            weight_decay=1e-2,
        )

        xs, ys, xel, yel = [], [], [], []
        for oi, cid in enumerate(cls_ids):
            mtr = ay_tr == cid
            xs.append(mid_tr[mtr])
            ys.append(torch.full((int(mtr.sum().item()),), oi, dtype=torch.long, device=device))
            mte = ay_te == cid
            xel.append(mid_te[mte])
            yel.append(torch.full((int(mte.sum().item()),), oi, dtype=torch.long, device=device))
        x_sub, y_sub = torch.cat(xs, dim=0), torch.cat(ys, dim=0)
        x_ev, y_ev = torch.cat(xel, dim=0), torch.cat(yel, dim=0)

        def forward_whisper_tail(h_in: torch.Tensor) -> torch.Tensor:
            wo = m.encoder.layers[3](h_in, attention_mask=None)
            wl = wo[0] if isinstance(wo, tuple) else wo
            return m.classifier(m.projector(m.encoder.layer_norm(wl)).mean(dim=1))

        m.train()
        for _ in range(spec_steps):
            bidx = torch.randint(0, x_sub.shape[0], (128,), device=device)
            opt_s.zero_grad(set_to_none=True)
            with torch.autocast("cuda", enabled=(device.type == "cuda"), dtype=torch.bfloat16):
                noisy = x_sub[bidx].float() + 0.03 * torch.randn_like(x_sub[bidx].float())
                loss = F.cross_entropy(forward_whisper_tail(noisy), y_sub[bidx])
            loss.backward()
            opt_s.step()

        m.eval()
        with torch.no_grad(), torch.autocast("cuda", enabled=(device.type == "cuda"), dtype=torch.bfloat16):
            acc = float((forward_whisper_tail(x_ev.float()).argmax(-1) == y_ev).float().mean().item() * 100.0)
        specs.append(
            PendingSpec(
                task_id=f"{bp_name}_k{k}_{t_i:02d}",
                slot="audio",
                blueprint=bp_name,
                num_outputs=k,
                labels=lbls,
                prompts=prompts_for_hf_classifier("whisper", "audio", lbls),
                state_dict={sk: sv.detach().cpu() for sk, sv in m.state_dict().items()},
                oracle_metric=round(acc, 2),
            )
        )

    del mid_tr, mid_te
    mean_acc = sum(s.oracle_metric for s in specs) / len(specs)
    log(f"  [{bp_name} Done] Built {len(specs)} gauge-locked specialists (K=2..10) | mean oracle={mean_acc:.1f}% | {time.time() - t0:.1f}s")
    return specs


def build_hf_llama_from_chat11m(pending_chat11m_path: Path) -> list[PendingSpec]:
    blob = torch.load(pending_chat11m_path, map_location="cpu", weights_only=False)
    chat_specs: list[PendingSpec] = blob["pending_specs"]
    out: list[PendingSpec] = []
    for sp in chat_specs:
        hf_sd = convert_minillama11m_sd_to_hf_llama(sp.state_dict, num_heads=8)
        hf_prompts = [
            p.replace("Mini-Llama", "Hugging Face Llama").replace("11M ", "Hugging Face Llama 11M ")
            for p in sp.prompts
        ] + list(sp.prompts[:1])
        out.append(
            PendingSpec(
                task_id=sp.task_id.replace("chat_lm_11m", "hf_llama"),
                slot="tiny_lm",
                blueprint="hf_llama",
                num_outputs=2048,
                labels=["bpe_2048_chat_vocab"],
                prompts=hf_prompts,
                state_dict=hf_sd,
                oracle_metric=sp.oracle_metric,
            )
        )
    log(f"\n=== [HF Anchor: hf_llama] Converted {len(out)} bit-identical 11.01M LlamaForCausalLM specialists ===")
    return out


def train_hf_llama_small_38m_specs(
    corpus: dict[str, Any],
    bridge: ThetaBridge,
    device: torch.device,
    base_steps: int = 1600,
    coadapt_steps: int = 420,
    spec_steps: int = 150,
) -> list[PendingSpec]:
    """Train 20 gauge-locked 38.55M-parameter (`150,567`-token, 6L d=768) `hf_llama_small` conversational LLMs!"""
    bp_name = "hf_llama_small"
    t0 = time.time()
    log(f"\n=== [HF Sliding-Window Anchor: {bp_name}] Pretraining 38.55M (6L d=768, 150,567-tok) Llama-Small trunk ===")
    pair_tr = corpus["pair_train_texts"]
    pair_te = corpus["pair_test_texts"]
    train_pairs = [
        (dk, vk)
        for dk in tv4_chat.CHAT_DOMAINS
        for vk in tv4_chat.CHAT_VOICES
        if (dk, vk) not in tv4_chat.HELDOUT_CHAT_SET
    ]

    lme_turns: list[str] = corpus["lme_turns"]
    inzoo_texts = [t for kp in train_pairs for t in pair_tr[kp]]
    lme_stream = tv4_chat.tokenize_corpus_streams(lme_turns).to(device)
    inzoo_stream = tv4_chat.tokenize_corpus_streams(inzoo_texts).to(device)
    seq_w = 176
    batch_sz = 80
    offs = torch.arange(seq_w + 1, device=device)

    torch.manual_seed(777)
    cfg = build_anchor_hf_config("llama", size="small")
    base_lm = instantiate_hf_model(cfg).to(device)
    opt_b = torch.optim.AdamW(base_lm.parameters(), lr=1.35e-3, weight_decay=2e-2, betas=(0.9, 0.95))
    sch_b = torch.optim.lr_scheduler.CosineAnnealingLR(opt_b, T_max=base_steps, eta_min=1.5e-4)

    base_lm.train()
    for st in range(1, base_steps + 1):
        n_b = int(round(batch_sz * 0.40))
        n_a = batch_sz - n_b
        sa = torch.randint(0, max(1, lme_stream.numel() - seq_w - 2), (n_a,), device=device)
        sb = torch.randint(0, max(1, inzoo_stream.numel() - seq_w - 2), (n_b,), device=device)
        batch = torch.cat([lme_stream[sa.unsqueeze(1) + offs], inzoo_stream[sb.unsqueeze(1) + offs]], dim=0)
        opt_b.zero_grad(set_to_none=True)
        with torch.autocast("cuda", enabled=(device.type == "cuda"), dtype=torch.bfloat16):
            lg = base_lm(input_ids=batch[:, :-1]).logits
            loss = F.cross_entropy(lg.reshape(-1, 2048), batch[:, 1:].reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(base_lm.parameters(), 1.0)
        opt_b.step()
        sch_b.step()
        if st == 1 or st % 400 == 0 or st == base_steps:
            log(f"  [{bp_name} base {st:4d}/{base_steps}] loss={loss.item():.4f} | elapsed={time.time() - t0:.1f}s")

    del lme_stream, inzoo_stream
    torch.cuda.empty_cache()

    # Project once onto Theta-3B multi-window manifold, lock embed_tokens + layers[0..3] + lm_head, co-adapt layers[4..5] + norm
    z_proj, prep_proj = bridge.encode_single_window({k: v.detach().cpu() for k, v in base_lm.state_dict().items()})
    proj_sd = bridge.decode_single_window(z_proj, prep_proj)
    base_lm.load_state_dict({k: v.to(device) for k, v in proj_sd.items()}, strict=True)

    clean_everyday = [t for vk in tv4_chat.CHAT_VOICES for t in pair_tr[("everyday_craft", vk)][:12]]
    sft_all = [t for kp in train_pairs for t in pair_tr[kp]] * 3 + clean_everyday
    x_sft, y_sft = tv4_chat.make_assistant_sft_tensors(sft_all, max_len=224, device=device)

    base_lm.requires_grad_(True)
    base_lm.model.embed_tokens.requires_grad_(False)
    for li in range(3):
        base_lm.model.layers[li].requires_grad_(False)
    coadapt_p = [p for p in base_lm.parameters() if p.requires_grad]
    opt_c = torch.optim.AdamW(coadapt_p, lr=8.0e-4, weight_decay=2e-2, betas=(0.9, 0.95))
    sch_c = torch.optim.lr_scheduler.CosineAnnealingLR(opt_c, T_max=coadapt_steps, eta_min=1.2e-4)
    lock_step = int(coadapt_steps * 0.65)
    base_lm.train()
    for st_c in range(1, coadapt_steps + 1):
        ib = torch.randint(0, x_sft.shape[0], (48,), device=device)
        opt_c.zero_grad(set_to_none=True)
        with torch.autocast("cuda", enabled=(device.type == "cuda"), dtype=torch.bfloat16):
            lg = base_lm(input_ids=x_sft[ib]).logits
            loss = F.cross_entropy(lg.reshape(-1, 2048), y_sft[ib].reshape(-1), ignore_index=-100)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(coadapt_p, 1.0)
        opt_c.step()
        sch_c.step()
        if st_c == lock_step:
            z_u, p_u = bridge.encode_single_window({k: v.detach().cpu() for k, v in base_lm.state_dict().items()})
            sd_u = bridge.decode_single_window(z_u, p_u)
            with torch.no_grad():
                for k, pt in base_lm.state_dict().items():
                    if not k.startswith(("model.embed_tokens.", "model.layers.0.", "model.layers.1.", "model.layers.2.")):
                        pt.copy_(sd_u[k].to(pt.device, pt.dtype))
            base_lm.model.layers[3].requires_grad_(False)
            base_lm.lm_head.requires_grad_(False)

    base_lm.eval()
    ref_trunk_sd = {k: v.detach().cpu().clone() for k, v in base_lm.state_dict().items()}
    del base_lm, x_sft, y_sft
    torch.cuda.empty_cache()
    log(f"  [{bp_name} Gauge-Locked 38.55M Trunk Ready] Specializing 20 conversational models (layers[4..5] + norm)...")

    spec_jobs: list[tuple[str, list[str], list[str], list[str]]] = []
    for d_k, v_k in train_pairs:
        d_info = tv4_chat.CHAT_DOMAINS[d_k]
        v_info = tv4_chat.CHAT_VOICES[v_k]
        p_list = [
            f"38M Small-tier Hugging Face Llama conversational text LLM discussing {d_info['desc']} in a {v_info['desc']}",
            f"6-layer d=768 sliding-window Llama-Small chat LLM for {d_info['short']} with a {v_info['desc']}",
            f"Small-tier 38.5M conversational text LLM specialized in {d_info['short']} ({v_k.replace('_', ' ')} style)",
        ]
        same_v = pair_tr.get(("everyday_craft", v_k), clean_everyday)[:12]
        spec_jobs.append((f"{bp_name}_{d_k}_{v_k}", p_list, pair_tr[(d_k, v_k)] * 4 + same_v, pair_te[(d_k, v_k)]))

    for v_k in tv4_chat.CHAT_VOICES:
        v_info = tv4_chat.CHAT_VOICES[v_k]
        p_list = [
            f"38M Small-tier general conversational Hugging Face Llama assistant speaking in a {v_info['desc']}",
            f"6-layer d=768 sliding-window Llama-Small multi-turn chat LLM with a {v_info['desc']}",
        ]
        v_tr = [t for (dk, vk) in train_pairs if vk == v_k for t in pair_tr[(dk, vk)]]
        v_te = [t for (dk, vk) in train_pairs if vk == v_k for t in pair_te[(dk, vk)][:3]]
        spec_jobs.append((f"{bp_name}_general_{v_k}", p_list, v_tr, v_te))

    out_specs: list[PendingSpec] = []
    for idx_s, (tid, plist, tr_txts, te_txts) in enumerate(spec_jobs):
        torch.manual_seed(15100 + idx_s)
        sp_lm = instantiate_hf_model(cfg).to(device)
        sp_lm.load_state_dict({k: v.to(device) for k, v in ref_trunk_sd.items()}, strict=True)
        sp_lm.requires_grad_(False)
        sp_lm.model.layers[4].requires_grad_(True)
        sp_lm.model.layers[5].requires_grad_(True)
        sp_lm.model.norm.requires_grad_(True)
        l4_p = list(sp_lm.model.layers[4].parameters())
        l5_p = list(sp_lm.model.layers[5].parameters()) + list(sp_lm.model.norm.parameters())

        x_sp, y_sp = tv4_chat.make_assistant_sft_tensors(tr_txts, max_len=224, device=device)
        opt_s = torch.optim.AdamW(
            [{"params": l4_p, "lr": 2.0e-4}, {"params": l5_p, "lr": 6.0e-4}],
            weight_decay=2e-2,
            betas=(0.9, 0.95),
        )
        sch_s = torch.optim.lr_scheduler.CosineAnnealingLR(opt_s, T_max=spec_steps, eta_min=6e-5)
        sp_lm.train()
        for _ in range(spec_steps):
            ib = torch.randint(0, x_sp.shape[0], (min(48, x_sp.shape[0]),), device=device)
            opt_s.zero_grad(set_to_none=True)
            with torch.autocast("cuda", enabled=(device.type == "cuda"), dtype=torch.bfloat16):
                lg = sp_lm(input_ids=x_sp[ib]).logits
                loss = F.cross_entropy(lg.reshape(-1, 2048), y_sp[ib].reshape(-1), ignore_index=-100)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(l4_p + l5_p, 1.0)
            opt_s.step()
            sch_s.step()

        sp_lm.eval()
        with torch.no_grad(), torch.autocast("cuda", enabled=(device.type == "cuda"), dtype=torch.bfloat16):
            x_ev, y_ev = tv4_chat.make_assistant_sft_tensors(te_txts, max_len=224, device=device)
            lg_ev = sp_lm(input_ids=x_ev).logits.float()
            nll = float(F.cross_entropy(lg_ev.reshape(-1, 2048), y_ev.reshape(-1), ignore_index=-100).item())
        out_specs.append(
            PendingSpec(
                task_id=tid,
                slot="tiny_lm",
                blueprint=bp_name,
                num_outputs=2048,
                labels=["bpe_2048_chat_vocab"],
                prompts=plist,
                state_dict={sk: sv.detach().cpu() for sk, sv in sp_lm.state_dict().items()},
                oracle_metric=round(nll, 4),
            )
        )
        del sp_lm, x_sp, y_sp

    mean_nll = sum(s.oracle_metric for s in out_specs) / len(out_specs)
    log(f"  [{bp_name} Done] Built {len(out_specs)} x 38.55M specialists | mean heldout-turn NLL={mean_nll:.4f} | {time.time() - t0:.1f}s")
    return out_specs


# =============================================================================
# Phase 2: Exact Deduped Multi-Window & Batch Stretched Theta-3B Encoding
# =============================================================================


@torch.inference_mode()
def encode_multiwindow_family_deduped(
    bridge: ThetaBridge,
    specs: list[PendingSpec],
) -> list[EncodedZooItem]:
    """Losslessly encode >32K-token gauge-locked specialists by caching bit-identical 2,048-token trunk windows!"""
    if not specs:
        return []
    t0 = time.time()
    wsize = bridge.NATIVE_WINDOW_TOKENS
    ref_z, ref_prep = bridge.encode_single_window(specs[0].state_dict, pad_to_window=False)

    def make_spans(seq_len: int) -> list[tuple[int, int]]:
        spans: list[tuple[int, int]] = []
        for start in range(0, seq_len, wsize):
            end = min(start + wsize, seq_len)
            if spans and (end - start) < (wsize // 2):
                spans[-1] = (spans[-1][0], end)
            else:
                spans.append((start, end))
        return spans

    ref_spans = make_spans(int(ref_prep.tokens.shape[0]))
    ref_span_map = {sp: ref_z[sp[0] : sp[1]] for sp in ref_spans}

    preps = [ref_prep] + [
        bridge.prepare_single_window(sp.state_dict, pad_to_window=False)
        for sp in specs[1:]
    ]

    # Collect only changed 2,048-token spans & variable tail spans across specs[1:]
    full_jobs: list[tuple[int, int, int]] = []  # (spec_idx, s, e) with e - s == 2048
    tail_jobs: list[tuple[int, int, int]] = []  # (spec_idx, s, e) with e - s != 2048
    reused_count = 0
    fresh_count = 0

    spec_span_lists: list[list[tuple[int, int]]] = [ref_spans]
    for si in range(1, len(specs)):
        pr = preps[si]
        sp_list = make_spans(int(pr.tokens.shape[0]))
        spec_span_lists.append(sp_list)
        for s, e in sp_list:
            can_reuse = (
                (s, e) in ref_span_map
                and e <= ref_prep.tokens.shape[0]
                and torch.equal(pr.tokens[s:e], ref_prep.tokens[s:e])
                and torch.equal(pr.pos[s:e], ref_prep.pos[s:e])
            )
            if can_reuse:
                reused_count += 1
            else:
                fresh_count += 1
                if (e - s) == wsize:
                    full_jobs.append((si, s, e))
                else:
                    tail_jobs.append((si, s, e))

    fresh_results: dict[tuple[int, int, int], torch.Tensor] = {}
    use_amp = bridge.device.type == "cuda"
    with torch.autocast(bridge.device.type, enabled=use_amp, dtype=torch.bfloat16):
        if full_jobs:
            zs_f = bridge.pipeline.model.encode(
                [preps[si].tokens[s:e] for si, s, e in full_jobs],
                [preps[si].pos[s:e] for si, s, e in full_jobs],
                signals=[{k: v[s:e] for k, v in preps[si].signals.items()} for si, s, e in full_jobs],
                batch_size=32,
            )
            for job_key, z_val in zip(full_jobs, zs_f, strict=True):
                fresh_results[job_key] = z_val.float().cpu()
        for si, s, e in tail_jobs:
            t_len = e - s
            qk_a = 0.5 if t_len > wsize else 0.0
            with _stretched_window_qk_scale(bridge.pipeline.model, seq_len=t_len, alpha=qk_a):
                zt = bridge.pipeline.model.encode(
                    [preps[si].tokens[s:e]],
                    [preps[si].pos[s:e]],
                    signals=[{k: v[s:e] for k, v in preps[si].signals.items()}],
                    batch_size=1,
                )[0]
            fresh_results[(si, s, e)] = zt.float().cpu()

    items: list[EncodedZooItem] = []
    for si, sp in enumerate(specs):
        pr = preps[si]
        if si == 0:
            z_cat = ref_z
        else:
            chunks = []
            for s, e in spec_span_lists[si]:
                if (si, s, e) in fresh_results:
                    chunks.append(fresh_results[(si, s, e)])
                else:
                    chunks.append(ref_span_map[(s, e)])
            z_cat = torch.cat(chunks, dim=0)

        items.append(
            EncodedZooItem(
                task_id=sp.task_id,
                slot=sp.slot,
                blueprint=sp.blueprint,
                num_outputs=sp.num_outputs,
                labels=sp.labels,
                prompts=sp.prompts,
                latents=z_cat,
                pos=pr.pos,
                lape=pr.signals["lape"].to(torch.float16),
                reference_state_dict=pr.reference_state_dict,
                oracle_metric=sp.oracle_metric,
            )
        )

    log(
        f"  [Encoded {specs[0].blueprint:16s}] {len(items)} models ({ref_prep.n_valid_tokens:,} tok) "
        f"| reused_windows={reused_count}, fresh_windows={fresh_count} | {time.time() - t0:.1f}s"
    )
    return items


def encode_all_v5_hf_zoos(
    bridge: ThetaBridge,
    all_pending: list[PendingSpec],
    zoo_path: Path,
    rebuild: bool = False,
) -> list[EncodedZooItem]:
    if zoo_path.is_file() and not rebuild:
        items = torch.load(zoo_path, map_location="cpu", weights_only=False)["hf_items"]
        log(f"[Phase 2 Cache] Loaded {len(items)} encoded v0.5 HF specialists from {zoo_path}")
        return items

    t0 = time.time()
    single_win = [sp for sp in all_pending if sp.blueprint not in ("hf_llama", "hf_vit_small", "hf_llama_small")]
    log(f"\n=== [Phase 2A: Theta-3B Encoding] Batch-encoding {len(single_win)} stretched single-window HF models ===")
    encoded: list[EncodedZooItem] = tv4_mini.batch_encode_stretched(bridge, single_win)

    for multi_bp in ("hf_llama", "hf_vit_small", "hf_llama_small"):
        sub_specs = [sp for sp in all_pending if sp.blueprint == multi_bp]
        encoded.extend(encode_multiwindow_family_deduped(bridge, sub_specs))

    torch.save({"hf_items": encoded}, zoo_path)
    log(f"[Phase 2 Saved] {len(encoded)} encoded HF models in {time.time() - t0:.1f}s -> {zoo_path}")
    return encoded


# =============================================================================
# Phase 3: Unified 26-Family Prior Bank (Subspace + Sliding-Block Bases)
# =============================================================================


def build_prior_bank_v5_unified(
    items: list[EncodedZooItem],
    micro_max_rank: int = 48,
    mini_max_rank: int = 42,
    sliding_max_rank: int = 32,
) -> dict[str, Any]:
    by_bp: dict[str, list[EncodedZooItem]] = defaultdict(list)
    for it in items:
        by_bp[it.blueprint].append(it)

    bank: dict[str, Any] = {}
    for bp_id, bp_name in enumerate(sorted(by_bp.keys())):
        bp_items = by_bp[bp_name]
        # Sample up to 4,096 tokens per item for global stats to keep RAM bounded on 150K-tok models
        stat_sample = torch.cat([it.latents[: min(4096, it.latents.shape[0])].float() for it in bp_items], dim=0)
        bp_gmean = stat_sample.mean(dim=0)
        bp_gstd = stat_sample.std(dim=0).clamp(min=0.20)

        ref_sd = bp_items[0].reference_state_dict
        b_mask0, _ = split_body_and_head_masks(bp_items[0].pos, ref_sd)
        n_body = int(b_mask0.sum().item())
        is_large = n_body > 2048

        f_keys = [
            k for k, v in ref_sd.items() if torch.is_tensor(v) and v.is_floating_point() and v.numel() > 0
        ]
        layer_specs: dict[str, Any] = {}
        for layer_idx, key_name in enumerate(f_keys):
            is_hw = key_name == "classifier.weight"
            is_hb = key_name == "classifier.bias"
            if is_large and not (is_hw or is_hb):
                continue
            slices = [it.latents[it.pos[:, 0].long() == layer_idx].float() for it in bp_items]
            if is_hw or any(s.shape != slices[0].shape for s in slices):
                all_rows = torch.cat(slices, dim=0)
                layer_specs[key_name] = {
                    "mean": all_rows.mean(dim=0, keepdim=True),
                    "std": all_rows.std(dim=0, keepdim=True).clamp(min=0.25),
                    "per_row_tiled": True,
                }
            else:
                stacked = torch.stack(slices, dim=0)
                layer_specs[key_name] = {
                    "mean": stacked.mean(dim=0),
                    "std": stacked.std(dim=0).clamp(min=0.18),
                    "per_row_tiled": False,
                }

        entry: dict[str, Any] = {
            "global_mean": bp_gmean,
            "global_std": bp_gstd,
            "layers": layer_specs,
        }

        if bp_name in SLIDING_BLOCK_FAMILIES:
            lpfx = SLIDING_BLOCK_FAMILIES[bp_name]
            nb0, blks0, _ = partition_sliding_block_masks(bp_items[0].pos, ref_sd, lpfx)
            t_nb = int(nb0.sum().item())
            l_anc = len(blks0)
            t_blk = int(blks0[0].sum().item())

            nb_mats = []
            per_depth_lists: list[list[torch.Tensor]] = [[] for _ in range(l_anc)]
            for it in bp_items:
                nb_i, blks_i, _ = partition_sliding_block_masks(it.pos, it.reference_state_dict, lpfx)
                nb_mats.append(it.latents[nb_i].float().reshape(-1))
                for li in range(l_anc):
                    per_depth_lists[li].append(it.latents[blks_i[li]].float())

            nb_stack = torch.stack(nb_mats, dim=0)
            nb_mean_flat = nb_stack.mean(dim=0)
            nb_cent = nb_stack - nb_mean_flat.unsqueeze(0)
            _, nb_s, nb_vh = torch.linalg.svd(nb_cent, full_matrices=False)
            r_nb = max(1, min(int((nb_s > 1e-3).sum().item()), sliding_max_rank, nb_vh.shape[0]))
            nb_basis = nb_vh[:r_nb].contiguous()
            nb_proj = nb_cent @ nb_basis.T
            nb_scales = nb_proj.std(dim=0, correction=0).clamp(min=1e-3)

            depth_means = torch.stack([torch.stack(per_depth_lists[li], dim=0).mean(dim=0) for li in range(l_anc)], dim=0)
            blk_res_list = []
            for li in range(l_anc):
                mu_li = depth_means[li]
                for blk_lat in per_depth_lists[li]:
                    diff = (blk_lat - mu_li).reshape(-1)
                    if float(diff.norm().item()) > 1e-3:
                        blk_res_list.append(diff)
            if len(blk_res_list) >= 2:
                blk_mat = torch.stack(blk_res_list, dim=0)
                _, blk_s, blk_vh = torch.linalg.svd(blk_mat, full_matrices=False)
                r_blk = max(1, min(int((blk_s > 1e-3).sum().item()), sliding_max_rank, blk_vh.shape[0]))
                blk_basis = blk_vh[:r_blk].contiguous()
                blk_proj = blk_mat @ blk_basis.T
                blk_scales = blk_proj.std(dim=0, correction=0).clamp(min=1e-3)
            else:
                r_blk = 1
                blk_basis = torch.zeros((1, t_blk * 128), dtype=torch.float32)
                blk_scales = torch.ones(1, dtype=torch.float32)

            mw_pad = torch.ones(sliding_max_rank, dtype=torch.float32)
            entry["sliding_blocks"] = {
                "bp_id": bp_id,
                "r_nb": r_nb,
                "r_blk": r_blk,
                "anchor_num_layers": l_anc,
                "layer_prefix": lpfx,
                "nb_mean": nb_mean_flat.reshape(t_nb, 128),
                "nb_basis_vh": nb_basis,
                "nb_scales": nb_scales,
                "depth_means": depth_means,
                "blk_basis_vh": blk_basis,
                "blk_scales": blk_scales,
                "mode_weights": mw_pad,
            }
            log(
                f"  [SlidingBlock Basis {bp_name:15s}] L={l_anc}, T_nb={t_nb:,} (r_nb={r_nb}), "
                f"T_blk={t_blk:,} (r_blk={r_blk})"
            )
        else:
            body_mats = []
            for it in bp_items:
                bm_i, _ = split_body_and_head_masks(it.pos, it.reference_state_dict)
                if int(bm_i.sum().item()) == n_body:
                    body_mats.append(it.latents[bm_i].float().reshape(-1))
            if len(body_mats) >= 2 and n_body > 0:
                z_mat = torch.stack(body_mats, dim=0)
                mean_flat = z_mat.mean(dim=0)
                centered = z_mat - mean_flat.unsqueeze(0)
                _, s_vals, vh = torch.linalg.svd(centered, full_matrices=False)
                n_pos = int((s_vals > 1e-3).sum().item())
                cap_r = mini_max_rank if is_large else micro_max_rank
                r_eff = max(1, min(n_pos, cap_r, vh.shape[0]))
                basis_vh = vh[:r_eff].contiguous()
                proj = centered @ basis_vh.T
                scales = proj.std(dim=0, correction=0).clamp(min=1e-3)
                mw = (scales / scales.mean().clamp(min=1e-6)).clamp(0.35, 3.0)
                mw_pad = torch.zeros(micro_max_rank, dtype=torch.float32)
                mw_pad[:r_eff] = mw
                entry["subspace"] = {
                    "bp_id": bp_id,
                    "r_eff": r_eff,
                    "mean_body": mean_flat.reshape(n_body, 128),
                    "basis_vh": basis_vh.to(torch.bfloat16),
                    "scales": scales,
                    "mode_weights": mw_pad,
                }

        bank[bp_name] = entry
    return bank


def write_v5_checkpoint_readme(ckpt_dir: Path, meta: dict[str, Any]) -> None:
    card = f"""---
license: mit
library_name: safetensors
base_model:
  - weightspacelabs/theta-3B
tags:
  - weight-space-learning
  - hypernetworks
  - flow-matching
  - zero-shot
  - network-of-theseus
  - model-vending-machine
---

# `mvm-theta3b` — Model Vending Machine (`mvm`) Latent Generator

Unified **`v0.5.0`** Tri-Manifold `LapeFlowTransformer` (`SubspaceModeFlowNet` + `SlidingBlockFlowNet` + Arbitrary-$K$ Head DiT) checkpoint for [**Model Vending Machine (`mvm`)**](https://github.com/ninachaubal/model-vending-machine), built on top of [`weightspacelabs/theta-3B`](https://huggingface.co/weightspacelabs/theta-3B).

- **Total Stocked Families / Encoded Models:** `{len(meta.get("blueprint_counts", {}))}` families (`19` custom blueprints + `7` native Hugging Face `AutoConfig` anchors across `mini` and `small` tiers) spanning **`{meta.get("zoo_size")}` encoded specialist networks**.
- **Blueprint-Free Native Hugging Face `AutoConfig` + Zero-Data Network-of-Theseus CKA Morphing (`--hf-auto`):** Dispenses standard `transformers` directories loadable directly via `AutoModel*.from_pretrained(..., trust_remote_code=False)` at arbitrary `--params`, `--layers`, and `--hidden-size` budgets ($K=0$ real task data).
- **Sliding-Window `small`-Tier (`25M – 60M+` Parameters, `100K – 200K+` Theta Tokens):** Synthesizes multi-window `ViT-Small` (`25.3M–37.9M+`) and `Llama-Small` (`38.5M–50.3M+`) networks across arbitrary layer depths directly in `Theta-3B` latent space via `SlidingBlockFlowNet`.
"""
    (ckpt_dir / "README.md").write_text(card, encoding="utf-8")


# =============================================================================
# Strict trust_remote_code=False AutoModel Evaluation Helpers
# =============================================================================


@torch.no_grad()
def eval_hf_vision_dir(model_dir: Path, labels: list[str], vis: dict[str, Any], device: torch.device) -> float:
    cfg = AutoConfig.from_pretrained(model_dir, trust_remote_code=False)
    model = AutoModelForImageClassification.from_pretrained(model_dir, config=cfg, trust_remote_code=False).to(device).eval()
    name_to_id = {n: i for i, n in enumerate(vis["names"])}
    xs, ys = [], []
    for oi, lbl in enumerate(labels):
        cid = name_to_id[lbl]
        m = vis["y_te"] == cid
        xs.append(vis["x_te"][m])
        ys.append(torch.full((int(m.sum().item()),), oi, dtype=torch.long, device=device))
    x_ev, y_ev = torch.cat(xs, dim=0), torch.cat(ys, dim=0)
    preds = []
    for s in range(0, x_ev.shape[0], 512):
        preds.append(model(pixel_values=x_ev[s : s + 512].float()).logits.argmax(dim=-1))
    acc = float((torch.cat(preds) == y_ev).float().mean().item() * 100.0)
    del model
    return round(acc, 2)


@torch.no_grad()
def eval_hf_bert_dir(model_dir: Path, labels: list[str], txt_data: dict[str, Any], device: torch.device) -> float:
    cfg = AutoConfig.from_pretrained(model_dir, trust_remote_code=False)
    tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=False)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir, config=cfg, trust_remote_code=False).to(device).eval()
    name_to_id = {n: i for i, n in enumerate(txt_data["names"])}
    raw_texts, ys = [], []
    te_y_cpu = txt_data["te_y"].cpu().tolist()
    for oi, lbl in enumerate(labels):
        cid = name_to_id[lbl]
        matched = [txt_data["te_texts"][idx] for idx, yv in enumerate(te_y_cpu) if yv == cid][:350]
        raw_texts.extend(matched)
        ys.extend([oi] * len(matched))
    y_ev = torch.tensor(ys, dtype=torch.long, device=device)
    preds = []
    for s in range(0, len(raw_texts), 256):
        enc = tok(raw_texts[s : s + 256], padding=True, truncation=True, max_length=56, return_tensors="pt")
        lg = model(input_ids=enc["input_ids"].to(device), attention_mask=enc["attention_mask"].to(device)).logits
        preds.append(lg.argmax(dim=-1))
    acc = float((torch.cat(preds) == y_ev).float().mean().item() * 100.0)
    del model
    return round(acc, 2)


@torch.no_grad()
def eval_hf_whisper_dir(model_dir: Path, labels: list[str], aud_data: dict[str, Any], device: torch.device) -> float:
    cfg = AutoConfig.from_pretrained(model_dir, trust_remote_code=False)
    model = AutoModelForAudioClassification.from_pretrained(model_dir, config=cfg, trust_remote_code=False).to(device).eval()
    name_to_id = {n: i for i, n in enumerate(aud_data["names"])}
    xs, ys = [], []
    for oi, lbl in enumerate(labels):
        cid = name_to_id[lbl]
        m = aud_data["y_te"] == cid
        xs.append(aud_data["x_te"][m])
        ys.append(torch.full((int(m.sum().item()),), oi, dtype=torch.long, device=device))
    x_ev, y_ev = torch.cat(xs, dim=0), torch.cat(ys, dim=0)
    acc = float((model(input_features=x_ev.float()).logits.argmax(dim=-1) == y_ev).float().mean().item() * 100.0)
    del model
    return round(acc, 2)


@torch.no_grad()
def eval_hf_llama_dir(model_dir: Path, te_dialogues: list[str], probe_q: str, device: torch.device) -> dict[str, Any]:
    cfg = AutoConfig.from_pretrained(model_dir, trust_remote_code=False)
    tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(model_dir, config=cfg, trust_remote_code=False).to(device).eval()

    x_te, y_te = tv4_chat.make_assistant_sft_tensors(te_dialogues, max_len=224, device=device)
    with torch.autocast("cuda", enabled=(device.type == "cuda"), dtype=torch.bfloat16):
        logits = model(input_ids=x_te).logits.float()
    loss_sum = float(F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y_te.reshape(-1), ignore_index=-100, reduction="sum").item())
    n_tok = int((y_te != -100).sum().item())
    nll = loss_sum / max(n_tok, 1)

    total_chars = 0
    for dlg in te_dialogues:
        for seg in dlg.split("Assistant:")[1:]:
            total_chars += len(seg.split("\nUser:")[0].replace("<|endofturn|>", ""))
    bpc = (loss_sum / math.log(2.0)) / max(total_chars, 1)

    p_str = f"User: {probe_q}\nAssistant:"
    enc = tok(p_str, return_tensors="pt")
    torch.manual_seed(42)
    gen_ids = model.generate(
        input_ids=enc["input_ids"].to(device),
        attention_mask=enc["attention_mask"].to(device),
        max_new_tokens=68,
        do_sample=True,
        temperature=0.30,
        top_k=12,
        repetition_penalty=1.15,
        pad_token_id=0,
        eos_token_id=0,
    )
    decoded = tok.decode(gen_ids[0].tolist(), skip_special_tokens=True)
    reply = decoded[len(p_str) :].split("\nUser:")[0].strip() if decoded.startswith(p_str) else decoded
    del model
    return {"nll": round(nll, 4), "bpc": round(bpc, 4), "sample_reply": reply}


# =============================================================================
# Main Training & Evaluation Orchestrator
# =============================================================================


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--flow-steps-train", type=int, default=11200)
    ap.add_argument("--micro-batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=8.5e-4)
    ap.add_argument("--rebuild-hf-pending", action="store_true")
    ap.add_argument("--rebuild-hf-zoo", action="store_true")
    ap.add_argument("--skip-flow-train", action="store_true")
    ap.add_argument(
        "--out-checkpoint",
        type=Path,
        default=ROOT / "checkpoints" / "mvm-theta3b-v0.5",
    )
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t_all0 = time.time()
    runs_dir = ROOT / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)

    log("[Datasets] Loading cached Vision-120, BPE Text-10 (AG+Emotion), Audio-60 (FSDD+ESC50), and Chat11M corpus...")
    vis = tv3.load_unified_vision_120(device)
    txt_data = load_bpe_text_10class(device)
    aud_data = load_unified_audio_60(device)
    corpus = torch.load(runs_dir / "chat_lm_11m_corpus.pt", map_location="cpu", weights_only=False)
    bridge = get_theta_bridge(device=str(device))

    # -------------------------------------------------------------------------
    # Phase 1: Train/Load 7 Native HF Families (5 mini + 2 small sliding-window)
    # -------------------------------------------------------------------------
    vit_specs = build_or_load_family_specs(
        runs_dir / "pending_v5_hf_vit.pt", args.rebuild_hf_pending,
        lambda: train_hf_vit_specs(vis, device, size="mini", trunk_steps=1800, spec_steps=110),
    )
    cnx_specs = build_or_load_family_specs(
        runs_dir / "pending_v5_hf_convnextv2.pt", args.rebuild_hf_pending,
        lambda: train_hf_convnextv2_specs(vis, device, trunk_steps=1300, spec_steps=100),
    )
    bert_specs = build_or_load_family_specs(
        runs_dir / "pending_v5_hf_bert.pt", args.rebuild_hf_pending,
        lambda: train_hf_bert_specs(txt_data, device, trunk_steps=1800, spec_steps=110),
    )
    whisp_specs = build_or_load_family_specs(
        runs_dir / "pending_v5_hf_whisper.pt", args.rebuild_hf_pending,
        lambda: train_hf_whisper_specs(aud_data, device, trunk_steps=1600, spec_steps=100),
    )
    llama_specs = build_or_load_family_specs(
        runs_dir / "pending_v5_hf_llama.pt", args.rebuild_hf_pending,
        lambda: build_hf_llama_from_chat11m(runs_dir / "pending_v4_chat11m.pt"),
    )
    vit_small_specs = build_or_load_family_specs(
        runs_dir / "pending_v5_hf_vit_small.pt", args.rebuild_hf_pending,
        lambda: train_hf_vit_specs(vis, device, size="small", trunk_steps=1500, spec_steps=110),
    )
    llama_small_specs = build_or_load_family_specs(
        runs_dir / "pending_v5_hf_llama_small.pt", args.rebuild_hf_pending,
        lambda: train_hf_llama_small_38m_specs(corpus, bridge, device),
    )

    all_pending = (
        vit_specs + cnx_specs + bert_specs + whisp_specs + llama_specs + vit_small_specs + llama_small_specs
    )

    # -------------------------------------------------------------------------
    # Phase 2: Batch & Deduped Multi-Window Theta-3B Encoding (240 HF models)
    # -------------------------------------------------------------------------
    hf_items = encode_all_v5_hf_zoos(
        bridge,
        all_pending,
        runs_dir / "zoo_v5_hf_anchors_and_small.pt",
        rebuild=(args.rebuild_hf_zoo or args.rebuild_hf_pending),
    )
    del all_pending
    gc.collect()

    # -------------------------------------------------------------------------
    # Phase 3: Unified 26-Family / 1,072-Model Tri-Manifold Flow Training
    # -------------------------------------------------------------------------
    if not args.skip_flow_train:
        prompt_enc = PromptEncoder(device=str(device))
        micro_items = torch.load(runs_dir / "zoo_v3_10slot.pt", map_location="cpu", weights_only=False)["zoo_items"]
        mini_items = torch.load(runs_dir / "zoo_v4_mini_addon.pt", map_location="cpu", weights_only=False)["mini_items"]
        ig_blob = torch.load(runs_dir / "zoo_v4_26b_31b_loras.pt", map_location="cpu", weights_only=False)
        ink_gem_items = ig_blob.get("large_lora_items") or next(iter(ig_blob.values()))
        qwen4_items = torch.load(runs_dir / "zoo_v4_qwen4_loras.pt", map_location="cpu", weights_only=False)["qwen4_items"]
        chat11m_items = torch.load(runs_dir / "zoo_v4_chat11m.pt", map_location="cpu", weights_only=False)["chat11m_items"]

        zoo_items: list[EncodedZooItem] = (
            list(micro_items)
            + list(mini_items)
            + list(ink_gem_items)
            + list(qwen4_items)
            + list(chat11m_items)
            + list(hf_items)
        )

        slot_counts: dict[str, int] = defaultdict(int)
        bp_counts: dict[str, int] = defaultdict(int)
        for it in zoo_items:
            slot_counts[it.slot] += 1
            bp_counts[it.blueprint] += 1
        log(f"\n=== [Phase 3: Unified 26-Family v0.5 Zoo] Total models={len(zoo_items)} across {len(bp_counts)} families ===")
        for bp_k, cnt in sorted(bp_counts.items()):
            log(f"  {bp_k:23s}: {cnt:3d} models")

        ref_zoo_embs: dict[str, list[float]] = {}
        for bp_k in sorted(bp_counts.keys()):
            vecs = [it.latents.float().mean(dim=0) for it in zoo_items if it.blueprint == bp_k]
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
            sliding_block_rank=32,
            sliding_block_layers=4,
        )
        generator = LapeFlowTransformer(cfg).to(device)
        sampled_lat = torch.cat([it.latents[: min(512, it.latents.shape[0])].float() for it in zoo_items], dim=0)
        generator.set_latent_stats(sampled_lat.mean(dim=0), sampled_lat.std(dim=0).clamp(min=0.05))
        t_pb0 = time.time()
        generator.prior_bank = build_prior_bank_v5_unified(
            zoo_items,
            micro_max_rank=cfg.subspace_rank,
            mini_max_rank=42,
            sliding_max_rank=cfg.sliding_block_rank,
        )
        log(f"  Built 26-family SVD + SlidingBlock prior bank in {time.time() - t_pb0:.2f}s")

        item_pconds: list[list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]] = []
        sub_indices: list[int] = []
        item_sub_targets: dict[int, tuple[torch.Tensor, int, torch.Tensor, torch.Tensor]] = {}
        sb_indices: list[int] = []
        item_sb_targets: dict[int, tuple[torch.Tensor, int, torch.Tensor, torch.Tensor, int]] = {}
        item_head_slices: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        head_buckets: dict[int, list[int]] = defaultdict(list)

        r_max = cfg.subspace_rank
        sb_rmax = cfg.sliding_block_rank
        max_sb_win = 1 + 8  # max(1 + 8 ViT-Small, 1 + 6 Llama-Small) = 9 windows

        for idx_it, it in enumerate(zoo_items):
            pcond = prompt_enc.encode_with_tokens(it.prompts, max_tokens=cfg.max_prompt_tokens)
            lbl_vecs = prompt_enc.encode([f"{it.slot} class: {lbl}" for lbl in it.labels])
            b_mask, h_mask = split_body_and_head_masks(it.pos, it.reference_state_dict)
            has_head = bool(h_mask.any())

            plist = []
            for k_p in range(len(it.prompts)):
                if has_head:
                    t_sem_full = build_token_semantic_conditioning(
                        pos=it.pos,
                        reference_state_dict=it.reference_state_dict,
                        pooled_prompt=pcond.pooled[k_p],
                        label_vecs=lbl_vecs,
                    )
                    t_sem_h = t_sem_full[h_mask]
                else:
                    t_sem_h = pcond.pooled[k_p].unsqueeze(0)
                plist.append((pcond.pooled[k_p], pcond.tokens[k_p], pcond.mask[k_p], t_sem_h))
            item_pconds.append(plist)

            bp_entry = generator.prior_bank[it.blueprint]
            if "sliding_blocks" in bp_entry:
                sb_spec = bp_entry["sliding_blocks"]
                bp_id = int(sb_spec["bp_id"])
                r_nb = int(sb_spec["r_nb"])
                r_blk = int(sb_spec["r_blk"])
                lpfx = str(sb_spec["layer_prefix"])
                nb_m, blk_ms, _ = partition_sliding_block_masks(it.pos, it.reference_state_dict, lpfx)
                l_anc = len(blk_ms)

                c_seq = torch.zeros((max_sb_win, sb_rmax), dtype=torch.float32)
                m_seq = torch.zeros((max_sb_win, sb_rmax), dtype=torch.bool)
                w_val = torch.zeros(max_sb_win, dtype=torch.bool)

                nb_flat = it.latents[nb_m].float().reshape(-1)
                nb_mean = sb_spec["nb_mean"].float().reshape(-1)
                nb_vh = sb_spec["nb_basis_vh"].float()[:r_nb]
                nb_sc = sb_spec["nb_scales"].float()[:r_nb]
                c_seq[0, :r_nb] = ((nb_flat - nb_mean) @ nb_vh.T) / nb_sc
                m_seq[0, :r_nb] = True
                w_val[0] = True

                d_means = sb_spec["depth_means"].float()
                blk_vh = sb_spec["blk_basis_vh"].float()[:r_blk]
                blk_sc = sb_spec["blk_scales"].float()[:r_blk]
                for li in range(l_anc):
                    b_flat = it.latents[blk_ms[li]].float().reshape(-1)
                    mu_flat = d_means[li].reshape(-1)
                    c_seq[1 + li, :r_blk] = ((b_flat - mu_flat) @ blk_vh.T) / blk_sc
                    m_seq[1 + li, :r_blk] = True
                    w_val[1 + li] = True

                item_sb_targets[idx_it] = (c_seq, bp_id, w_val, m_seq, l_anc)
                sb_indices.append(idx_it)
            else:
                sub_spec = bp_entry["subspace"]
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
                item_sub_targets[idx_it] = (c_pad, bp_id, m_pad, sub_spec["mode_weights"].float())
                sub_indices.append(idx_it)

            if has_head:
                tm, ts = resolve_blueprint_token_prior(
                    generator.prior_bank,
                    it.blueprint,
                    it.pos,
                    it.reference_state_dict,
                    generator.z_mean.cpu(),
                    generator.z_std.cpu(),
                )
                z_h = it.latents[h_mask].float()
                pos_h = it.pos[h_mask].clone()
                pos_h[:, 1] = pos_h[:, 1].clamp(max=9)
                lape_h = it.lape[h_mask].float()
                item_head_slices[idx_it] = (z_h, pos_h, lape_h, tm[h_mask], ts[h_mask])
                head_buckets[int(z_h.shape[0])].append(idx_it)

        high_cap_bps = {
            "lora_inkling2_mini", "lora_gemma4_31b", "lora_qwen4_35b_a3b",
            "chat_lm_11m", "hf_llama", "hf_vit", "hf_convnextv2", "hf_bert", "hf_whisper",
        }
        pure_sub_bps = {
            "diffusion_unet_32", "diffusion_unet_64", "tiny_chargpt_2l", "chargpt_4l", "embed_miniclip",
            "lora_qwen3_1p7b", "lora_qwen3_1p7b_full",
        }
        sub_weights = torch.tensor(
            [
                (1.55 if zoo_items[i].blueprint in high_cap_bps else (1.30 if zoo_items[i].blueprint in pure_sub_bps else 1.0))
                / (bp_counts[zoo_items[i].blueprint] ** 0.90)
                for i in sub_indices
            ],
            dtype=torch.float32,
        )
        sub_weights = sub_weights / sub_weights.sum()

        sb_weights = torch.tensor(
            [1.0 / (bp_counts[zoo_items[i].blueprint] ** 0.90) for i in sb_indices],
            dtype=torch.float32,
        )
        sb_weights = sb_weights / sb_weights.sum()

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
        sb_batch_sz = max(16, args.micro_batch // 2)

        for step in range(1, args.flow_steps_train + 1):
            opt.zero_grad(set_to_none=True)

            # 1. SubspaceModeFlowNet batch (micro + mini)
            sub_loc = torch.multinomial(sub_weights, args.micro_batch, replacement=True).tolist()
            sub_chosen = [sub_indices[j] for j in sub_loc]
            c_b = torch.stack([item_sub_targets[i][0] for i in sub_chosen]).to(device)
            bp_b = torch.tensor([item_sub_targets[i][1] for i in sub_chosen], dtype=torch.long, device=device)
            mm_b = torch.stack([item_sub_targets[i][2] for i in sub_chosen]).to(device)
            mw_b = torch.stack([item_sub_targets[i][3] for i in sub_chosen]).to(device)
            spp_l, spt_l, spm_l = [], [], []
            for i in sub_chosen:
                pp, pt, pm, _ = random.choice(item_pconds[i])
                spp_l.append(pp); spt_l.append(pt); spm_l.append(pm)

            # 2. SlidingBlockFlowNet batch (small-tier 25M-38.5M+ sliding-window families)
            sb_loc = torch.multinomial(sb_weights, sb_batch_sz, replacement=True).tolist()
            sb_chosen = [sb_indices[j] for j in sb_loc]
            csb_b = torch.stack([item_sb_targets[i][0] for i in sb_chosen]).to(device)
            bpsb_b = torch.tensor([item_sb_targets[i][1] for i in sb_chosen], dtype=torch.long, device=device)
            wvsb_b = torch.stack([item_sb_targets[i][2] for i in sb_chosen]).to(device)
            mmsb_b = torch.stack([item_sb_targets[i][3] for i in sb_chosen]).to(device)
            nbsb_b = torch.tensor([item_sb_targets[i][4] for i in sb_chosen], dtype=torch.long, device=device)
            sbpp_l, sbpt_l, sbpm_l = [], [], []
            for i in sb_chosen:
                pp, pt, pm, _ = random.choice(item_pconds[i])
                sbpp_l.append(pp); sbpt_l.append(pt); sbpm_l.append(pm)

            # 3. Arbitrary-K Per-Row Semantic Head DiT batch (K=2..10 across micro + mini + small)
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
                hpp_l.append(pp); hpt_l.append(pt); hpm_l.append(pm); hsem_l.append(tsem_h)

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
                loss_sb = generator.compute_sliding_block_flow_loss(
                    c_seq_target=csb_b,
                    bp_ids=bpsb_b,
                    window_valid_mask=wvsb_b,
                    mode_mask=mmsb_b,
                    num_blocks_vec=nbsb_b,
                    prompt_emb=torch.stack(sbpp_l).to(device),
                    prompt_tokens=torch.stack(sbpt_l).to(device),
                    prompt_mask=torch.stack(sbpm_l).to(device),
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
                loss = loss_sub + loss_sb + loss_head
            loss.backward()
            torch.nn.utils.clip_grad_norm_(generator.parameters(), 1.0)
            opt.step()
            sched.step()
            with torch.no_grad():
                for p_ema, p_cur in zip(ema_gen.parameters(), generator.parameters()):
                    p_ema.mul_(ema_decay).add_(p_cur, alpha=1.0 - ema_decay)

            loss_hist.append(float(loss.item()))
            if step % 1000 == 0 or step == 1 or step == args.flow_steps_train:
                rec = sum(loss_hist[-80:]) / len(loss_hist[-80:])
                log(
                    f"  [Tri-Flow 26-Family v0.5 step {step:5d}/{args.flow_steps_train}] "
                    f"loss={rec:.4f} (sub={loss_sub.item():.3f}, slide={loss_sb.item():.3f}, head={loss_head.item():.3f}) "
                    f"| elapsed={time.time() - t_tr0:.1f}s"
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
        ckpt_meta = {
            "version": "0.5.0",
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
            "hf_autoconfig_anchors": {
                "vit": "hf_vit",
                "convnextv2": "hf_convnextv2",
                "bert": "hf_bert",
                "whisper": "hf_whisper",
                "llama": "hf_llama",
                "vit_small": "hf_vit_small",
                "llama_small": "hf_llama_small",
            },
            "mini_slot_blueprints": {
                "vision": "vision_vit_6l",
                "diffusion": "diffusion_unet_64",
                "tiny_lm": "chargpt_4l",
                "chat_lm_11m": "chat_lm_11m",
                "lora": "lora_qwen3_1p7b_full",
                "lora_inkling2_mini": "lora_inkling2_mini",
                "lora_gemma4_31b": "lora_gemma4_31b",
                "lora_qwen4_35b_a3b": "lora_qwen4_35b_a3b",
            },
            "small_slot_blueprints": {
                "vision": "hf_vit_small",
                "tiny_lm": "hf_llama_small",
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
        }
        ema_gen.save_checkpoint(args.out_checkpoint, metadata=ckpt_meta)
        write_v5_checkpoint_readme(args.out_checkpoint, ckpt_meta)
        del generator, ema_gen, prompt_enc, micro_items, mini_items, ink_gem_items, qwen4_items, chat11m_items, zoo_items
        del item_pconds, item_sub_targets, item_sb_targets, item_head_slices
        gc.collect()
        torch.cuda.empty_cache()

    del hf_items
    gc.collect()

    shards = sorted(p for p in args.out_checkpoint.iterdir() if p.is_file())
    ckpt_mib = sum(p.stat().st_size for p in shards) / (1024**2)
    log(f"\n[Checkpoint Ready] {args.out_checkpoint} ({ckpt_mib:.2f} MiB across {len(shards)} files)")

    # =========================================================================
    # Phase 4A: Zero-Shot ($K=0$) Native HF AutoConfig Anchor Benchmark
    # =========================================================================
    log("\n=== [Phase 4A: Native HF AutoModel Zero-Shot Benchmark (trust_remote_code=False, K=0)] ===")
    eval_dir = runs_dir / "evaluation_v5_path_b"
    eval_dir.mkdir(parents=True, exist_ok=True)
    anchor_results: dict[str, list[dict[str, Any]]] = defaultdict(list)

    vision_eval_tasks = [list(p) for p in HELDOUT_VISION_BINARY] + HELDOUT_VISION_MULTI
    for fam in ("vit", "convnextv2"):
        for ti, lbls in enumerate(vision_eval_tasks):
            k = len(lbls)
            prompt_s = prompts_for_hf_classifier(fam, "vision", lbls)[0]
            out_d = eval_dir / f"anchor_{fam}_k{k}_{ti:02d}"
            res = vend_model(
                prompt=prompt_s, out_dir=out_d, hf_auto=True, arch=fam,
                labels=lbls, checkpoint_path=args.out_checkpoint, verify=True,
            )
            acc = eval_hf_vision_dir(out_d, lbls, vis, device)
            ver = res["summary"]["verification"]
            row = {
                "task": f"{k}-way: {', '.join(lbls)}", "num_outputs": k,
                "chance_pct": round(100.0 / k, 2), "zero_shot_acc_pct": acc,
                "n_params": res["summary"]["n_params"], "n_theta_tokens": res["summary"]["n_theta_tokens"],
                "on_theta_manifold": ver["on_theta_manifold"], "roundtrip_r2": ver["roundtrip_global_r2"],
            }
            anchor_results[f"hf_{fam}"].append(row)
            log(f"  [hf_{fam:10s} K={k}] acc={acc:6.2f}% (chance {100.0/k:5.1f}%) | R2={ver['roundtrip_global_r2']:.4f} | {row['task'][:55]}")

    for ti, lbls in enumerate(HELDOUT_TEXT_TASKS):
        k = len(lbls)
        prompt_s = prompts_for_hf_classifier("bert", "text", lbls)[0]
        out_d = eval_dir / f"anchor_bert_k{k}_{ti:02d}"
        res = vend_model(
            prompt=prompt_s, out_dir=out_d, hf_auto=True, arch="bert",
            labels=lbls, checkpoint_path=args.out_checkpoint, verify=True,
        )
        acc = eval_hf_bert_dir(out_d, lbls, txt_data, device)
        ver = res["summary"]["verification"]
        row = {
            "task": f"{k}-way: {', '.join(lbls)}", "num_outputs": k,
            "chance_pct": round(100.0 / k, 2), "zero_shot_acc_pct": acc,
            "n_params": res["summary"]["n_params"], "n_theta_tokens": res["summary"]["n_theta_tokens"],
            "on_theta_manifold": ver["on_theta_manifold"], "roundtrip_r2": ver["roundtrip_global_r2"],
        }
        anchor_results["hf_bert"].append(row)
        log(f"  [hf_bert       K={k}] acc={acc:6.2f}% (chance {100.0/k:5.1f}%) | R2={ver['roundtrip_global_r2']:.4f} | {row['task'][:55]}")

    for ti, lbls in enumerate(HELDOUT_AUDIO_TASKS):
        k = len(lbls)
        prompt_s = prompts_for_hf_classifier("whisper", "audio", lbls)[0]
        out_d = eval_dir / f"anchor_whisper_k{k}_{ti:02d}"
        res = vend_model(
            prompt=prompt_s, out_dir=out_d, hf_auto=True, arch="whisper",
            labels=lbls, checkpoint_path=args.out_checkpoint, verify=True,
        )
        acc = eval_hf_whisper_dir(out_d, lbls, aud_data, device)
        ver = res["summary"]["verification"]
        row = {
            "task": f"{k}-way: {', '.join(lbls)}", "num_outputs": k,
            "chance_pct": round(100.0 / k, 2), "zero_shot_acc_pct": acc,
            "n_params": res["summary"]["n_params"], "n_theta_tokens": res["summary"]["n_theta_tokens"],
            "on_theta_manifold": ver["on_theta_manifold"], "roundtrip_r2": ver["roundtrip_global_r2"],
        }
        anchor_results["hf_whisper"].append(row)
        log(f"  [hf_whisper    K={k}] acc={acc:6.2f}% (chance {100.0/k:5.1f}%) | R2={ver['roundtrip_global_r2']:.4f} | {row['task'][:55]}")

    pair_te = corpus["pair_test_texts"]
    for d_k, v_k in tv4_chat.HELDOUT_CHAT_PAIRS:
        d_desc = tv4_chat.CHAT_DOMAINS[d_k]["desc"]
        v_desc = tv4_chat.CHAT_VOICES[v_k]["desc"]
        prompt_s = f"Hugging Face Llama 11M conversational text LLM discussing {d_desc} in a {v_desc}"
        out_d = eval_dir / f"anchor_llama_{d_k}_{v_k}"
        res = vend_model(
            prompt=prompt_s, out_dir=out_d, hf_auto=True, arch="llama",
            checkpoint_path=args.out_checkpoint, cfg_scale=1.7, verify=True,
        )
        probe_q = tv4_chat.CHAT_DOMAINS[d_k]["questions_t1"][-1]
        ev = eval_hf_llama_dir(out_d, pair_te[(d_k, v_k)], probe_q, device)
        ver = res["summary"]["verification"]
        row = {
            "pair": f"{d_k}+{v_k}", "nll": ev["nll"], "bpc": ev["bpc"],
            "uniform_nll": round(math.log(2048), 4),
            "n_params": res["summary"]["n_params"], "n_theta_tokens": res["summary"]["n_theta_tokens"],
            "on_theta_manifold": ver["on_theta_manifold"], "roundtrip_r2": ver["roundtrip_global_r2"],
            "sample_reply": ev["sample_reply"],
        }
        anchor_results["hf_llama"].append(row)
        log(f"  [hf_llama {d_k + '+' + v_k:28s}] NLL={ev['nll']:.4f} | BPC={ev['bpc']:.3f} | R2={ver['roundtrip_global_r2']:.4f}")

    # =========================================================================
    # Phase 4B: Unseen Topologies via Zero-Data Network-of-Theseus CKA Morphing
    # =========================================================================
    log("\n=== [Phase 4B: Unseen Architecture Topologies via Zero-Data Network-of-Theseus CKA Morphing (K=0)] ===")
    theseus_jobs: list[dict[str, Any]] = [
        {
            "slug": "vit_compressed_610k_3l",
            "desc": "Compressed 3L d=128 ViT (~610K, 0.34x)",
            "arch": "vit", "morph_from": None, "params": "600K", "layers": 3,
            "labels": ["rocket", "tiger", "sunflower", "whale", "skyscraper"],
            "prompt": "5-class Hugging Face ViT vision classifier: rocket, tiger, sunflower, whale, skyscraper",
            "eval_kind": "vision",
        },
        {
            "slug": "vit_expanded_4p2m_6l",
            "desc": "Expanded 6L d=240 ViT (~4.2M, 2.3x)",
            "arch": "vit", "morph_from": None, "params": "4.2M", "layers": 6,
            "labels": ["sneaker", "dress"],
            "prompt": "Binary Hugging Face ViT vision classifier: distinguish sneaker from dress",
            "eval_kind": "vision",
        },
        {
            "slug": "vit_to_convnextv2_cross_op_1p1m",
            "desc": "Cross-Operator Self-Attention ViT -> Pure-Conv ConvNeXtV2 (~1.10M)",
            "arch": "convnextv2", "morph_from": "vit", "params": "1.1M", "layers": None,
            "labels": ["rocket", "tiger"],
            "prompt": "Binary Hugging Face ViT vision classifier: distinguish rocket from tiger",
            "eval_kind": "vision",
        },
        {
            "slug": "bert_compressed_1p6m_2l",
            "desc": "Compressed 2L d=192 BERT (~1.6M, 0.43x)",
            "arch": "bert", "morph_from": None, "params": "1.6M", "layers": 2,
            "labels": ["world news", "sports", "joy", "anger"],
            "prompt": "4-class Hugging Face BERT text NLP classifier: world news, sports, joy, anger",
            "eval_kind": "bert",
        },
        {
            "slug": "bert_expanded_6p7m_6l",
            "desc": "Expanded 6L d=320 BERT (~6.7M, 1.77x)",
            "arch": "bert", "morph_from": None, "params": "6.7M", "layers": 6,
            "labels": ["sports", "science and technology"],
            "prompt": "Binary Hugging Face BERT text NLP classifier: distinguish sports from science and technology",
            "eval_kind": "bert",
        },
        {
            "slug": "whisper_compressed_1p25m_2l",
            "desc": "Compressed 2L d=192 Whisper (~1.25M, 0.36x)",
            "arch": "whisper", "morph_from": None, "params": "1.25M", "layers": 2,
            "labels": ["dog", "rain", "helicopter", "clock tick"],
            "prompt": "4-class Hugging Face Whisper 16kHz audio classifier: dog, rain, helicopter, clock tick",
            "eval_kind": "whisper",
        },
        {
            "slug": "llama_compressed_6p3m_3l",
            "desc": "Compressed 3L d=384 Llama Causal LLM (~6.3M, 0.57x)",
            "arch": "llama", "morph_from": None, "params": "6.3M", "layers": 3, "labels": None,
            "prompt": (
                f"Hugging Face Llama 11M conversational text LLM discussing "
                f"{tv4_chat.CHAT_DOMAINS['weight_space_ai']['desc']} in a "
                f"{tv4_chat.CHAT_VOICES['reflective']['desc']}"
            ),
            "eval_kind": "llama", "chat_pair": ("weight_space_ai", "reflective"),
        },
        {
            "slug": "llama_expanded_15p7m_6l",
            "desc": "Expanded 6L d=512 Llama Causal LLM (~15.7M, 1.43x)",
            "arch": "llama", "morph_from": None, "params": "15.7M", "layers": 6, "labels": None,
            "prompt": (
                f"Hugging Face Llama 11M conversational text LLM discussing "
                f"{tv4_chat.CHAT_DOMAINS['ocean_ecology']['desc']} in a "
                f"{tv4_chat.CHAT_VOICES['island_warm']['desc']}"
            ),
            "eval_kind": "llama", "chat_pair": ("ocean_ecology", "island_warm"),
        },
    ]

    theseus_results: list[dict[str, Any]] = []
    for job in theseus_jobs:
        out_d = eval_dir / f"theseus_{job['slug']}"
        res = vend_model(
            prompt=job["prompt"], out_dir=out_d, hf_auto=True, size="mini",
            arch=job["arch"], morph_from=job["morph_from"], params=job["params"],
            layers=job["layers"], labels=job["labels"],
            checkpoint_path=args.out_checkpoint,
            cfg_scale=1.7 if job["arch"] == "llama" else 2.0, verify=True,
        )
        summ = res["summary"]
        ver = summ["verification"]
        m_rep = res["config"]["theseus_morph"]

        if job["eval_kind"] == "vision":
            mv = eval_hf_vision_dir(out_d, job["labels"], vis, device)
            m_str = f"acc={mv:.2f}% (chance {100.0/len(job['labels']):.1f}%)"
            ev_p: dict[str, Any] = {"acc_pct": mv, "chance_pct": round(100.0 / len(job["labels"]), 2)}
        elif job["eval_kind"] == "bert":
            mv = eval_hf_bert_dir(out_d, job["labels"], txt_data, device)
            m_str = f"acc={mv:.2f}% (chance {100.0/len(job['labels']):.1f}%)"
            ev_p = {"acc_pct": mv, "chance_pct": round(100.0 / len(job["labels"]), 2)}
        elif job["eval_kind"] == "whisper":
            mv = eval_hf_whisper_dir(out_d, job["labels"], aud_data, device)
            m_str = f"acc={mv:.2f}% (chance {100.0/len(job['labels']):.1f}%)"
            ev_p = {"acc_pct": mv, "chance_pct": round(100.0 / len(job["labels"]), 2)}
        else:
            dk, vk = job["chat_pair"]
            ev_p = eval_hf_llama_dir(out_d, pair_te[(dk, vk)], tv4_chat.CHAT_DOMAINS[dk]["questions_t1"][-1], device)
            m_str = f"NLL={ev_p['nll']:.4f} | BPC={ev_p['bpc']:.3f}"

        theseus_results.append(
            {
                "slug": job["slug"],
                "description": job["desc"],
                "guide_family": m_rep["guide_family"],
                "target_family": m_rep["target_family"],
                "cross_operator_morph": m_rep["cross_operator_morph"],
                "guide_topology": m_rep["guide_topology"],
                "target_topology": m_rep["target_topology"],
                "guide_params": m_rep["guide_params"],
                "target_params": m_rep["target_params"],
                "param_ratio": m_rep["param_ratio"],
                "n_theta_tokens": summ["n_theta_tokens"],
                "mean_cka_before": m_rep["mean_cka_before"],
                "mean_cka_after": m_rep["mean_cka_after"],
                "top1_probe_agreement_after": m_rep["top1_agreement_after"],
                "morph_seconds": m_rep["morph_seconds"],
                "on_theta_manifold": ver["on_theta_manifold"],
                "roundtrip_r2": ver["roundtrip_global_r2"],
                "heldout_zero_shot_eval": ev_p,
            }
        )
        log(
            f"  [Theseus {job['slug']:31s}] {m_rep['guide_params']:,} -> {m_rep['target_params']:,} "
            f"({m_rep['param_ratio']:.2f}x) | CKA={m_rep['mean_cka_after']:.3f} | {m_str} | "
            f"R2={ver['roundtrip_global_r2']:.4f} (on_manifold={ver['on_theta_manifold']})"
        )

    # =========================================================================
    # Phase 4C: Sliding-Window `small`-Tier (25.28M - 50.35M Params, K=0!)
    # =========================================================================
    log("\n=== [Phase 4C: Sliding-Window `small`-Tier Benchmark (25.28M - 50.35M Params, 99K - 197K Theta Tokens, K=0)] ===")
    sliding_small_results: list[dict[str, Any]] = []

    # 1. hf_vit_small (8L d=512, 25.28M) + Direct Latent Depth-Slid 10L (31.58M) & 12L (37.88M)
    small_vit_cases = [
        ("vit_small_8l_25p3m_binary", 8, ["rocket", "tiger"]),
        ("vit_small_8l_25p3m_k5", 8, ["rocket", "tiger", "sunflower", "whale", "skyscraper"]),
        ("vit_small_8l_25p3m_k8", 8, ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "ship"]),
        ("vit_small_slid_10l_31p6m_k5", 10, ["rocket", "tiger", "sunflower", "whale", "skyscraper"]),
        ("vit_small_slid_12l_37p9m_binary", 12, ["sneaker", "dress"]),
    ]
    for slug, n_lay, lbls in small_vit_cases:
        out_d = eval_dir / f"small_{slug}"
        p_txt = prompts_for_hf_classifier("vit", "vision", lbls, size="small")[0]
        res = vend_model(
            prompt=p_txt, out_dir=out_d, hf_auto=True, size="small", arch="vit",
            layers=n_lay, labels=lbls, checkpoint_path=args.out_checkpoint, verify=True,
        )
        acc = eval_hf_vision_dir(out_d, lbls, vis, device)
        summ = res["summary"]
        ver = summ["verification"]
        row = {
            "slug": slug,
            "hf_family": "vit",
            "layers": n_lay,
            "n_params": summ["n_params"],
            "n_theta_tokens": summ["n_theta_tokens"],
            "generator_mode": summ["generator_mode"],
            "num_outputs": len(lbls),
            "chance_pct": round(100.0 / len(lbls), 2),
            "zero_shot_acc_pct": acc,
            "on_theta_manifold": ver["on_theta_manifold"],
            "roundtrip_r2": ver["roundtrip_global_r2"],
        }
        sliding_small_results.append(row)
        log(
            f"  [Small {slug:32s}] params={summ['n_params']:10,d} ({summ['n_theta_tokens']:7,d} tok) "
            f"| acc={acc:6.2f}% (chance {100.0/len(lbls):5.1f}%) | R2={ver['roundtrip_global_r2']:.4f}"
        )

    # 2. hf_llama_small (6L d=768, 38.55M) across all 4 held-out pairs + Direct Latent Depth-Slid 8L (50.35M!)
    for d_k, v_k in tv4_chat.HELDOUT_CHAT_PAIRS:
        d_desc = tv4_chat.CHAT_DOMAINS[d_k]["desc"]
        v_desc = tv4_chat.CHAT_VOICES[v_k]["desc"]
        p_txt = f"38M Small-tier Hugging Face Llama conversational text LLM discussing {d_desc} in a {v_desc}"
        slug = f"llama_small_6l_38p5m_{d_k}_{v_k}"
        out_d = eval_dir / f"small_{slug}"
        res = vend_model(
            prompt=p_txt, out_dir=out_d, hf_auto=True, size="small", arch="llama",
            layers=6, checkpoint_path=args.out_checkpoint, cfg_scale=1.7, verify=True,
        )
        ev = eval_hf_llama_dir(out_d, pair_te[(d_k, v_k)], tv4_chat.CHAT_DOMAINS[d_k]["questions_t1"][-1], device)
        summ = res["summary"]
        ver = summ["verification"]
        sliding_small_results.append(
            {
                "slug": slug,
                "hf_family": "llama",
                "pair": f"{d_k}+{v_k}",
                "layers": 6,
                "n_params": summ["n_params"],
                "n_theta_tokens": summ["n_theta_tokens"],
                "generator_mode": summ["generator_mode"],
                "nll": ev["nll"],
                "bpc": ev["bpc"],
                "sample_reply": ev["sample_reply"],
                "on_theta_manifold": ver["on_theta_manifold"],
                "roundtrip_r2": ver["roundtrip_global_r2"],
            }
        )
        log(
            f"  [Small {slug:32s}] params={summ['n_params']:10,d} ({summ['n_theta_tokens']:7,d} tok) "
            f"| NLL={ev['nll']:.4f} | BPC={ev['bpc']:.3f} | R2={ver['roundtrip_global_r2']:.4f}"
        )

    # 3. Direct Latent Block Sliding to 8-Layer 50.35M-Parameter Llama-Small (196,659 Theta tokens = 96x windows!)
    for d_k, v_k in [("weight_space_ai", "reflective"), ("cosmos_astronomy", "poetic_wonder")]:
        d_desc = tv4_chat.CHAT_DOMAINS[d_k]["desc"]
        v_desc = tv4_chat.CHAT_VOICES[v_k]["desc"]
        p_txt = f"50M 8-layer Small-tier Hugging Face Llama conversational text LLM discussing {d_desc} in a {v_desc}"
        slug = f"llama_small_slid_8l_50p3m_{d_k}_{v_k}"
        out_d = eval_dir / f"small_{slug}"
        res = vend_model(
            prompt=p_txt, out_dir=out_d, hf_auto=True, size="small", arch="llama",
            layers=8, checkpoint_path=args.out_checkpoint, cfg_scale=1.7, verify=True,
        )
        ev = eval_hf_llama_dir(out_d, pair_te[(d_k, v_k)], tv4_chat.CHAT_DOMAINS[d_k]["questions_t1"][-1], device)
        summ = res["summary"]
        ver = summ["verification"]
        sliding_small_results.append(
            {
                "slug": slug,
                "hf_family": "llama",
                "pair": f"{d_k}+{v_k}",
                "layers": 8,
                "n_params": summ["n_params"],
                "n_theta_tokens": summ["n_theta_tokens"],
                "generator_mode": summ["generator_mode"],
                "nll": ev["nll"],
                "bpc": ev["bpc"],
                "sample_reply": ev["sample_reply"],
                "on_theta_manifold": ver["on_theta_manifold"],
                "roundtrip_r2": ver["roundtrip_global_r2"],
            }
        )
        log(
            f"  [Small 50M! {slug:27s}] params={summ['n_params']:10,d} ({summ['n_theta_tokens']:7,d} tok) "
            f"| NLL={ev['nll']:.4f} | BPC={ev['bpc']:.3f} | R2={ver['roundtrip_global_r2']:.4f}"
        )
        log(f"    Sample 50.35M reply: {ev['sample_reply'][:135]}")

    # Write unified benchmark report
    ckpt_cfg = json.loads((args.out_checkpoint / "config.json").read_text(encoding="utf-8"))
    meta_out = ckpt_cfg.get("metadata", {})
    anchor_means = {
        fam_k: (
            round(sum(r["nll"] for r in rows) / len(rows), 4)
            if fam_k == "hf_llama"
            else round(sum(r["zero_shot_acc_pct"] for r in rows) / len(rows), 2)
        )
        for fam_k, rows in anchor_results.items()
    }
    small_vit_rows = [r for r in sliding_small_results if r["hf_family"] == "vit"]
    small_llama6_rows = [r for r in sliding_small_results if r["hf_family"] == "llama" and r["layers"] == 6]
    small_llama8_rows = [r for r in sliding_small_results if r["hf_family"] == "llama" and r["layers"] == 8]

    report = {
        "summary": {
            "version": "0.5.0",
            "checkpoint_mib": round(ckpt_mib, 2),
            "zoo_size": meta_out.get("zoo_size"),
            "stocked_family_count": len(meta_out.get("blueprint_counts", {})),
            "final_flow_loss": meta_out.get("final_flow_loss"),
            "trust_remote_code": False,
            "max_synthesized_params": max(r["n_params"] for r in sliding_small_results),
            "max_synthesized_theta_tokens": max(r["n_theta_tokens"] for r in sliding_small_results),
            "anchor_heldout_means": anchor_means,
            "theseus_unseen_topologies_tested": len(theseus_results),
            "theseus_mean_stage_cka": round(sum(r["mean_cka_after"] for r in theseus_results) / len(theseus_results), 4),
            "small_vit_25m_to_38m_mean_acc_pct": round(sum(r["zero_shot_acc_pct"] for r in small_vit_rows) / len(small_vit_rows), 2),
            "small_llama_38p5m_mean_nll": round(sum(r["nll"] for r in small_llama6_rows) / len(small_llama6_rows), 4),
            "small_llama_38p5m_mean_bpc": round(sum(r["bpc"] for r in small_llama6_rows) / len(small_llama6_rows), 4),
            "small_llama_slid_50p3m_mean_nll": round(sum(r["nll"] for r in small_llama8_rows) / len(small_llama8_rows), 4),
            "small_llama_slid_50p3m_mean_bpc": round(sum(r["bpc"] for r in small_llama8_rows) / len(small_llama8_rows), 4),
            "all_vended_models_on_theta_manifold": (
                all(r["on_theta_manifold"] for rows in anchor_results.values() for r in rows)
                and all(r["on_theta_manifold"] for r in theseus_results)
                and all(r["on_theta_manifold"] for r in sliding_small_results)
            ),
            "total_seconds": round(time.time() - t_all0, 2),
        },
        "anchor_zero_shot": dict(anchor_results),
        "theseus_unseen_topologies": theseus_results,
        "sliding_window_small_tier": sliding_small_results,
    }
    rep_path = ROOT / "benchmarks" / "zero_shot_report_v5_path_b.json"
    rep_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    log("\n=== [mvm v0.5 Unified Path B + Sliding-Window Summary] ===")
    log(json.dumps(report["summary"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
