#!/usr/bin/env python3
"""Empirical Theta-3B Zero-Shot Round-Trip Probe on the 4 Non-Classifier Families:
  1. embed_miniclip    (64-d Cross-Modal Image+Text Dual Encoder, 1,153 tokens)
  2. diffusion_unet_32 (32x32 RGB Rectified-Flow Image Generator, 1,750 tokens)
  3. tiny_chargpt_2l   (Causal ASCII Character-GPT Micro-LM, 1,956 tokens)
  4. lora_qwen3_1p7b   (Full 28-layer Qwen3-1.7B PEFT LoRA, 1,568 tokens: Raw vs SVD-Canonicalized!)
"""
from __future__ import annotations

import json
import math
import os
import random
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("MIOPEN_FIND_MODE", "FAST")
os.environ.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from mvm.blueprints import (
    TinyCharGPT,
    build_blueprint_model,
    featurize_texts_hashed256,
)
from mvm.lora_utils import (
    QwenLoRACartridge,
    attach_lora_to_causal_lm,
    canonicalize_lora_svd,
)
from mvm.theta_bridge import get_theta_bridge
from mvm.verifier import ThetaVerifier

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "runs" / "milestone_v3_probe"


def log(msg: str) -> None:
    print(msg, flush=True)


def probe_miniclip(bridge, verifier, device: torch.device) -> dict[str, Any]:
    log("\n=== [1/4] Probing embed_miniclip (Cross-Modal Image+Text Embedding Model) ===")
    c10 = torch.load(DATA_DIR / "cifar10_fast.pt", map_location="cpu", weights_only=True)
    mean = torch.tensor((0.4914, 0.4822, 0.4465), device=device).view(1, 3, 1, 1)
    std = torch.tensor((0.2470, 0.2435, 0.2616), device=device).view(1, 3, 1, 1)
    x_tr = (c10["x_train"][:16000].to(device=device, dtype=torch.float32).div_(255.0).permute(0, 3, 1, 2) - mean) / std
    y_tr = c10["y_train"][:16000].to(device=device, dtype=torch.long)
    x_te = (c10["x_test"][:2000].to(device=device, dtype=torch.float32).div_(255.0).permute(0, 3, 1, 2) - mean) / std
    y_te = c10["y_test"][:2000].to(device=device, dtype=torch.long)

    captions = [
        "a photo of a flying airplane aircraft in the sky",
        "a photo of a road automobile car vehicle",
        "a photo of a feathered wild bird",
        "a photo of a domestic cat pet feline",
        "a photo of a forest deer mammal with antlers",
        "a photo of a domestic dog puppy canine",
        "a photo of a green amphibian frog",
        "a photo of a galloping horse equine",
        "a photo of an ocean ship boat vessel",
        "a photo of a heavy cargo truck vehicle",
    ]
    cap_feats = featurize_texts_hashed256(captions).to(device)  # [10, 256, 48]

    torch.manual_seed(42)
    clip_m = build_blueprint_model("embed_miniclip", num_outputs=64).to(device)
    opt = torch.optim.AdamW(clip_m.parameters(), lr=3e-3, weight_decay=1e-2)
    clip_m.train()
    for _ in range(300):
        idx = torch.randint(0, x_tr.shape[0], (256,), device=device)
        yb = y_tr[idx]
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device.type, enabled=(device.type == "cuda"), dtype=torch.bfloat16):
            iz, tz = clip_m(x_tr[idx], cap_feats[yb])
            # Supervised multi-positive InfoNCE across batch + prototype alignment
            proto_z = clip_m.encode_text(cap_feats)  # [10, 64]
            logits = (iz @ proto_z.T) * 14.0
            loss = F.cross_entropy(logits, yb) + 0.5 * (1.0 - (iz * tz).sum(dim=-1)).mean()
        loss.backward()
        opt.step()
    clip_m.eval()

    @torch.no_grad()
    def eval_clip(m: nn.Module) -> dict[str, float]:
        m.eval()
        iz = m.encode_image(x_te)       # [2000, 64]
        pz = m.encode_text(cap_feats)   # [10, 64]
        i2t_acc = 100.0 * float(((iz @ pz.T).argmax(dim=-1) == y_te).float().mean().item())
        sim_ii = iz @ iz.T
        sim_ii.fill_diagonal_(-1e9)
        nn_idx = sim_ii.argmax(dim=-1)
        i2i_acc = 100.0 * float((y_te[nn_idx] == y_te).float().mean().item())
        return {"img2txt_recall1_pct": round(i2t_acc, 2), "img2img_1nn_pct": round(i2i_acc, 2)}

    orig_metrics = eval_clip(clip_m)
    z, prep = bridge.encode_single_window(clip_m, pad_to_window=False)
    sd_dec = bridge.decode_single_window(z, prep)
    clip_dec = build_blueprint_model("embed_miniclip", num_outputs=64).to(device).eval()
    clip_dec.load_state_dict(sd_dec, strict=True)
    dec_metrics = eval_clip(clip_dec)
    ver = verifier.verify(clip_m, pad_to_window=False)

    res = {
        "n_params": prep.n_total_params,
        "n_theta_tokens": prep.n_valid_tokens,
        "chance_pct": 10.0,
        "original": orig_metrics,
        "theta_decoded": dec_metrics,
        "roundtrip_r2": ver["roundtrip_global_r2"],
        "matrix_r2": ver["roundtrip_matrix_r2"],
    }
    log(json.dumps(res, indent=2))
    return res


def probe_diffusion(bridge, verifier, device: torch.device) -> dict[str, Any]:
    log("\n=== [2/4] Probing diffusion_unet_32 (32x32 Rectified-Flow Image Generator) ===")
    fmn = torch.load(DATA_DIR / "fashion_mnist_fast.pt", map_location="cpu", weights_only=False)
    # Train a quick 10-class referee classifier on Fashion-MNIST [0, 1] -> [-1, 1] RGB images
    x_all = fmn["x_train"][:25000].to(device=device, dtype=torch.float32).div_(127.5).sub_(1.0).permute(0, 3, 1, 2)
    y_all = fmn["y_train"][:25000].to(device=device, dtype=torch.long)

    referee = build_blueprint_model("vision_convnext_pico", num_outputs=10).to(device)
    ropt = torch.optim.AdamW(referee.parameters(), lr=3e-3, weight_decay=1e-2)
    referee.train()
    for _ in range(300):
        idx = torch.randint(0, x_all.shape[0], (256,), device=device)
        ropt.zero_grad(set_to_none=True)
        with torch.autocast(device.type, enabled=(device.type == "cuda"), dtype=torch.bfloat16):
            F.cross_entropy(referee(x_all[idx]), y_all[idx]).backward()
        ropt.step()
    referee.eval()

    # Train ImageFlowUNet32 on class 9 ("ankle boot")
    target_cls = 9
    x_target = x_all[y_all == target_cls]  # ~2500 images in [-1, 1]
    torch.manual_seed(42)
    unet = build_blueprint_model("diffusion_unet_32", num_outputs=3).to(device)
    uopt = torch.optim.AdamW(unet.parameters(), lr=2e-3, weight_decay=1e-4)
    unet.train()
    for _ in range(600):
        idx = torch.randint(0, x_target.shape[0], (128,), device=device)
        x_1 = x_target[idx]
        x_0 = torch.randn_like(x_1)
        t = torch.rand((x_1.shape[0],), device=device)
        tv = t.view(-1, 1, 1, 1)
        x_t = (1.0 - tv) * x_0 + tv * x_1
        uopt.zero_grad(set_to_none=True)
        with torch.autocast(device.type, enabled=(device.type == "cuda"), dtype=torch.bfloat16):
            x1_pred = unet.predict_x1(x_t, t)
            loss = ((1.0 + 2.0 * tv) * (x1_pred - x_1).pow(2)).mean()
        loss.backward()
        uopt.step()
    unet.eval()

    @torch.no_grad()
    def eval_gen(m: nn.Module) -> dict[str, float]:
        imgs_01 = m.sample(num_samples=64, steps=28, seed=77).to(device)  # [0, 1]
        imgs_m11 = imgs_01 * 2.0 - 1.0
        probs = referee(imgs_m11).softmax(dim=-1)
        hit_pct = 100.0 * float((probs.argmax(dim=-1) == target_cls).float().mean().item())
        conf = float(probs[:, target_cls].mean().item())
        # Nearest-real MSE in pixel space (checks samples look like real boots, not adversarial noise)
        dists = torch.cdist(imgs_m11.flatten(1), x_target[:500].flatten(1)).min(dim=-1).values / math.sqrt(3072)
        return {
            "target_class_hit_pct": round(hit_pct, 2),
            "target_class_mean_prob": round(conf, 4),
            "nearest_real_rmse": round(float(dists.mean().item()), 4),
        }

    rand_unet = build_blueprint_model("diffusion_unet_32", num_outputs=3).to(device).eval()
    rand_m = eval_gen(rand_unet)
    orig_m = eval_gen(unet)

    z, prep = bridge.encode_single_window(unet, pad_to_window=False)
    sd_dec = bridge.decode_single_window(z, prep)
    unet_dec = build_blueprint_model("diffusion_unet_32", num_outputs=3).to(device).eval()
    unet_dec.load_state_dict(sd_dec, strict=True)
    dec_m = eval_gen(unet_dec)
    ver = verifier.verify(unet, pad_to_window=False)

    res = {
        "n_params": prep.n_total_params,
        "n_theta_tokens": prep.n_valid_tokens,
        "random_unet": rand_m,
        "original_unet": orig_m,
        "theta_decoded_unet": dec_m,
        "roundtrip_r2": ver["roundtrip_global_r2"],
        "matrix_r2": ver["roundtrip_matrix_r2"],
    }
    log(json.dumps(res, indent=2))
    return res


def probe_tiny_chargpt(bridge, verifier, device: torch.device) -> dict[str, Any]:
    log("\n=== [3/4] Probing tiny_chargpt_2l (Causal ASCII Character-GPT Micro-LM) ===")
    rng = random.Random(42)
    roles = ["pilot", "scientist", "navigator", "engineer", "botanist", "captain"]
    islands = ["maui", "kauai", "oahu", "molokai", "lanai", "hawaii"]

    def make_corpus(n_lines: int) -> torch.Tensor:
        lines = [
            f'{{"role":"{rng.choice(roles)}","island":"{rng.choice(islands)}","lvl":{rng.randint(1, 9)}}}\n'
            for _ in range(n_lines)
        ]
        ids = TinyCharGPT.encode_str("".join(lines))
        t = torch.tensor(ids, dtype=torch.long)
        n_seq = (t.numel() - 1) // 64
        xs = t[: n_seq * 64].reshape(n_seq, 64)
        ys = t[1 : n_seq * 64 + 1].reshape(n_seq, 64)
        return torch.stack([xs, ys], dim=1)  # [N, 2, 64]

    tr_pairs = make_corpus(1800).to(device)
    te_pairs = make_corpus(300).to(device)

    torch.manual_seed(42)
    gpt = build_blueprint_model("tiny_chargpt_2l", num_outputs=96).to(device)
    opt = torch.optim.AdamW(gpt.parameters(), lr=4e-3, weight_decay=1e-2)
    gpt.train()
    for _ in range(500):
        idx = torch.randint(0, tr_pairs.shape[0], (128,), device=device)
        xb, yb = tr_pairs[idx, 0], tr_pairs[idx, 1]
        opt.zero_grad(set_to_none=True)
        logits = gpt(xb)
        loss = F.cross_entropy(logits.reshape(-1, 96), yb.reshape(-1))
        loss.backward()
        opt.step()
    gpt.eval()

    @torch.no_grad()
    def eval_gpt(m: nn.Module) -> dict[str, Any]:
        m.eval()
        logits = m(te_pairs[:, 0])
        nll = float(F.cross_entropy(logits.reshape(-1, 96), te_pairs[:, 1].reshape(-1)).item())
        bpc = nll / math.log(2.0)
        valid_json = 0
        samples = []
        for s_i in range(20):
            txt = m.generate_text(prefix="\n{", max_new_tokens=56, temperature=0.25, seed=100 + s_i)
            line = ("{" + txt.lstrip("\n{")).split("\n", 1)[0].strip()
            samples.append(line)
            try:
                obj = json.loads(line)
                if isinstance(obj, dict) and {"role", "island", "lvl"} <= obj.keys():
                    valid_json += 1
            except Exception:
                pass
        return {
            "heldout_bpc": round(bpc, 4),
            "valid_json_schema_pct": round(100.0 * valid_json / 20.0, 2),
            "sample_line": samples[0],
        }

    orig_g = eval_gpt(gpt)
    z, prep = bridge.encode_single_window(gpt, pad_to_window=False)
    sd_dec = bridge.decode_single_window(z, prep)
    gpt_dec = build_blueprint_model("tiny_chargpt_2l", num_outputs=96).to(device).eval()
    gpt_dec.load_state_dict(sd_dec, strict=True)
    dec_g = eval_gpt(gpt_dec)
    ver = verifier.verify(gpt, pad_to_window=False)

    res = {
        "n_params": prep.n_total_params,
        "n_theta_tokens": prep.n_valid_tokens,
        "uniform_bpc": round(math.log2(96), 4),
        "original_gpt": orig_g,
        "theta_decoded_gpt": dec_g,
        "roundtrip_r2": ver["roundtrip_global_r2"],
        "matrix_r2": ver["roundtrip_matrix_r2"],
    }
    log(json.dumps(res, indent=2))
    return res


def probe_qwen_lora(bridge, verifier, device: torch.device) -> dict[str, Any]:
    log("\n=== [4/4] Probing lora_qwen3_1p7b on Frozen Qwen/Qwen3-1.7B (Raw vs SVD-Canonicalized!) ===")
    model_id = "Qwen/Qwen3-1.7B"
    try:
        tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
        base_lm = AutoModelForCausalLM.from_pretrained(
            model_id, local_files_only=True, dtype=torch.bfloat16
        ).to(device).eval()
    except Exception:
        tok = AutoTokenizer.from_pretrained(model_id, local_files_only=False)
        base_lm = AutoModelForCausalLM.from_pretrained(
            model_id, local_files_only=False, dtype=torch.bfloat16
        ).to(device).eval()
    base_lm.requires_grad_(False)

    # Strict structured response task that base Qwen3-1.7B never emits unprompted:
    # Given "Topic: <X>\nReply:", emit `<aloha_json>{"topic": "<X>", "vibe": "shaka", "status": "ok"}</aloha_json>`
    topics_train = [
        "surfing", "volcanoes", "starlight", "coral reefs", "tradewinds", "rainbows",
        "pineapples", "outrigger canoes", "sea turtles", "bananas", "waterfall", "sunrise",
        "hibiscus", "ukulele", "dolphins", "coconut", "lighthouse", "observatory",
        "geothermal", "rainforest", "macadamia", "lava tubes", "albatross", "tidepools",
    ]
    topics_test = ["plumeria", "catamaran", "moonrise", "manta rays", "cloudforest", "cliffside"]

    def make_batch(topic_list: list[str]) -> list[tuple[torch.Tensor, torch.Tensor]]:
        pairs = []
        for tp in topic_list:
            prompt_s = f"Topic: {tp}\nReply:"
            target_s = f' <aloha_json>{{"topic": "{tp}", "vibe": "shaka", "status": "ok"}}</aloha_json>'
            p_ids = tok.encode(prompt_s, add_special_tokens=False)
            t_ids = tok.encode(target_s, add_special_tokens=False) + [tok.eos_token_id]
            full = torch.tensor(p_ids + t_ids, dtype=torch.long, device=device)
            labels = full.clone()
            labels[: len(p_ids)] = -100
            pairs.append((full.unsqueeze(0), labels.unsqueeze(0)))
        return pairs

    tr_data = make_batch(topics_train)
    te_data = make_batch(topics_test)

    @torch.no_grad()
    def eval_lm() -> dict[str, Any]:
        losses = []
        for inp, lbl in te_data:
            out = base_lm(input_ids=inp, labels=lbl)
            losses.append(float(out.loss.item()))
        mean_nll = sum(losses) / len(losses)
        exact_tag_hits = 0
        sample_out = ""
        for idx_t, tp in enumerate(topics_test):
            p_ids = tok(f"Topic: {tp}\nReply:", return_tensors="pt", add_special_tokens=False).input_ids.to(device)
            gen = base_lm.generate(
                p_ids,
                max_new_tokens=36,
                do_sample=False,
                pad_token_id=tok.eos_token_id,
            )
            txt = tok.decode(gen[0, p_ids.shape[1] :], skip_special_tokens=True).strip()
            if idx_t == 0:
                sample_out = txt
            if txt.startswith("<aloha_json>") and "</aloha_json>" in txt and f'"{tp}"' in txt:
                exact_tag_hits += 1
        return {
            "heldout_target_nll": round(mean_nll, 4),
            "strict_tag_json_hit_pct": round(100.0 * exact_tag_hits / len(topics_test), 2),
            "sample_reply": sample_out[:110],
        }

    base_metrics = eval_lm()

    # Train rank-2 LoRA across all 28 layers
    torch.manual_seed(42)
    cart = QwenLoRACartridge(model_id).to(device)
    handles = attach_lora_to_causal_lm(base_lm, cart)
    opt = torch.optim.AdamW(cart.parameters(), lr=2e-3, weight_decay=1e-3)
    for step in range(96):
        inp, lbl = tr_data[step % len(tr_data)]
        opt.zero_grad(set_to_none=True)
        loss = base_lm(input_ids=inp, labels=lbl).loss
        loss.backward()
        opt.step()

    oracle_lora_metrics = eval_lm()
    raw_sd = {k: v.detach().cpu() for k, v in cart.state_dict().items()}
    svd_sd = canonicalize_lora_svd(raw_sd)

    # Sanity check SVD canonicalization leaves live NLL identical
    cart.load_state_dict({k: v.to(device) for k, v in svd_sd.items()}, strict=True)
    svd_exact_metrics = eval_lm()

    # Round-trip 1: Raw LoRA through Theta-3B
    z_raw, prep_raw = bridge.encode_single_window(raw_sd, pad_to_window=False)
    dec_raw_sd = bridge.decode_single_window(z_raw, prep_raw)
    cart.load_state_dict({k: v.to(device) for k, v in dec_raw_sd.items()}, strict=True)
    theta_raw_metrics = eval_lm()
    ver_raw = verifier.verify(raw_sd, pad_to_window=False)

    # Round-trip 2: SVD-Canonicalized LoRA through Theta-3B
    z_svd, prep_svd = bridge.encode_single_window(svd_sd, pad_to_window=False)
    dec_svd_sd = bridge.decode_single_window(z_svd, prep_svd)
    cart.load_state_dict({k: v.to(device) for k, v in dec_svd_sd.items()}, strict=True)
    theta_svd_metrics = eval_lm()
    ver_svd = verifier.verify(svd_sd, pad_to_window=False)

    for h in handles:
        h.remove()

    res = {
        "base_model": model_id,
        "n_lora_params": prep_svd.n_total_params,
        "n_theta_tokens": prep_svd.n_valid_tokens,
        "unadapted_base_qwen": base_metrics,
        "trained_lora_oracle": oracle_lora_metrics,
        "svd_canonical_before_theta": svd_exact_metrics,
        "theta_decoded_raw_lora": {
            **theta_raw_metrics,
            "roundtrip_r2": ver_raw["roundtrip_global_r2"],
            "matrix_r2": ver_raw["roundtrip_matrix_r2"],
        },
        "theta_decoded_svd_lora": {
            **theta_svd_metrics,
            "roundtrip_r2": ver_svd["roundtrip_global_r2"],
            "matrix_r2": ver_svd["roundtrip_matrix_r2"],
        },
    }
    log(json.dumps(res, indent=2))
    return res


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()
    bridge = get_theta_bridge(device=str(device))
    verifier = ThetaVerifier(bridge)

    report = {
        "embed_miniclip": probe_miniclip(bridge, verifier, device),
        "diffusion_unet_32": probe_diffusion(bridge, verifier, device),
        "tiny_chargpt_2l": probe_tiny_chargpt(bridge, verifier, device),
        "lora_qwen3_1p7b": probe_qwen_lora(bridge, verifier, device),
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    out_p = OUT_DIR / "report.json"
    out_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    log(f"\nSaved non-classifier round-trip probe report to {out_p} in {report['elapsed_seconds']}s")


if __name__ == "__main__":
    main()
