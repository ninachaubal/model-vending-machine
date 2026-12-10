from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

from .blueprints import BlueprintSpec, build_blueprint_model, route_prompt
from .flow_generator import (
    LapeFlowTransformer,
    build_token_semantic_conditioning,
    resolve_blueprint_token_prior,
)
from .prompt_encoder import PromptEncoder
from .theta_bridge import get_theta_bridge, resolve_device
from .verifier import ThetaVerifier

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CHECKPOINT_NAME = "mvm-theta3b-v0.3"
DEFAULT_HF_CHECKPOINT_REPO = "ninachaubal/mvm-theta3b-v0.3"
DEFAULT_GENERATOR_PATH = PROJECT_ROOT / "checkpoints" / DEFAULT_CHECKPOINT_NAME
LEGACY_GENERATOR_PATH = PROJECT_ROOT / "runs" / "generator" / "best.pt"


def _is_checkpoint_dir(path: Path) -> bool:
    return path.is_dir() and (path / "config.json").is_file()


def _download_hf_checkpoint(spec: str) -> Path:
    from huggingface_hub import hf_hub_download, snapshot_download

    cleaned = spec.removeprefix("hf://").strip()
    explicit_file: str | None = None
    if ":" in cleaned:
        repo_id, explicit_file = cleaned.split(":", 1)
    else:
        parts = cleaned.split("/")
        if len(parts) >= 3 and parts[-1].endswith((".pt", ".pth", ".bin")):
            repo_id = "/".join(parts[:2])
            explicit_file = "/".join(parts[2:])
        else:
            repo_id = "/".join(parts[:2]) if len(parts) >= 2 else cleaned

    if explicit_file is not None:
        try:
            local = hf_hub_download(repo_id=repo_id, filename=explicit_file, local_files_only=True)
        except Exception:
            local = hf_hub_download(repo_id=repo_id, filename=explicit_file, local_files_only=False)
        return Path(local)

    allow = ["config.json", "*.safetensors", "checkpoints/**"]
    try:
        snap = Path(snapshot_download(repo_id=repo_id, allow_patterns=allow, local_files_only=True))
    except Exception:
        snap = Path(snapshot_download(repo_id=repo_id, allow_patterns=allow, local_files_only=False))
    if _is_checkpoint_dir(snap):
        return snap
    nested = snap / "checkpoints" / DEFAULT_CHECKPOINT_NAME
    if _is_checkpoint_dir(nested):
        return nested
    try:
        local = hf_hub_download(repo_id=repo_id, filename="best.pt", local_files_only=True)
    except Exception:
        local = hf_hub_download(repo_id=repo_id, filename="best.pt", local_files_only=False)
    return Path(local)


def resolve_checkpoint_path(
    checkpoint_path: str | Path | None,
    *,
    auto_download_hf: bool = True,
) -> Path | None:
    raw = checkpoint_path if checkpoint_path is not None else os.environ.get("MVM_CHECKPOINT")
    if raw is not None:
        raw_s = str(raw).strip()
        if raw_s.lower() == "none":
            return None
        cand = Path(raw_s)
        if cand.is_file() or _is_checkpoint_dir(cand):
            return cand
        if raw_s.startswith("hf://") or ("/" in raw_s and not cand.exists() and not raw_s.startswith((".", "/"))):
            return _download_hf_checkpoint(raw_s)
        raise FileNotFoundError(f"Generator checkpoint not found: {raw_s}")
    if _is_checkpoint_dir(DEFAULT_GENERATOR_PATH) or DEFAULT_GENERATOR_PATH.is_file():
        return DEFAULT_GENERATOR_PATH
    if LEGACY_GENERATOR_PATH.is_file():
        return LEGACY_GENERATOR_PATH
    if auto_download_hf:
        try:
            return _download_hf_checkpoint(DEFAULT_HF_CHECKPOINT_REPO)
        except Exception as exc:
            print(
                f"[mvm] Warning: could not download default checkpoint {DEFAULT_HF_CHECKPOINT_REPO} ({exc}).",
                file=sys.stderr,
            )
    return None


def vend_model(
    prompt: str,
    out_dir: Path,
    slot: str = "auto",
    blueprint_name: str | None = None,
    num_outputs: int | None = None,
    labels: list[str] | None = None,
    checkpoint_path: str | Path | None = None,
    theta_model: str = "weightspacelabs/theta-3B",
    steps: int = 32,
    cfg_scale: float = 2.0,
    seed: int = 42,
    device: str = "auto",
    verify: bool = True,
) -> dict[str, Any]:
    t_start = time.time()
    exec_device = resolve_device(device)
    bridge = get_theta_bridge(model_id=theta_model, device=str(exec_device))

    resolved_ckpt = resolve_checkpoint_path(checkpoint_path)
    generator: LapeFlowTransformer | None = None
    ckpt_meta: dict[str, Any] = {}
    if resolved_ckpt is not None:
        generator, ckpt_meta = LapeFlowTransformer.load_checkpoint(
            resolved_ckpt, device=exec_device
        )

    # Allow checkpoint metadata to define preferred default slot blueprints unless prompt explicitly specifies an architecture
    if blueprint_name is None and "slot_blueprints" in ckpt_meta:
        from .blueprints import _infer_blueprint_override_from_prompt

        tentative = route_prompt(prompt, slot=slot, num_outputs=num_outputs, labels=labels)
        if _infer_blueprint_override_from_prompt(prompt, tentative.slot) is None:
            preferred_bp = ckpt_meta["slot_blueprints"].get(tentative.slot)
            if preferred_bp:
                blueprint_name = preferred_bp

    spec: BlueprintSpec = route_prompt(
        prompt=prompt,
        slot=slot,
        blueprint_name=blueprint_name,
        num_outputs=num_outputs,
        labels=labels,
    )
    skeleton = spec.instantiate()
    prep = bridge.prepare_single_window(skeleton, pad_to_window=False)

    t_gen0 = time.time()
    if generator is not None:
        prompt_enc = PromptEncoder(
            model_id=ckpt_meta.get("prompt_encoder", PromptEncoder.DEFAULT_MODEL_ID),
            device=str(exec_device),
            use_hash_fallback=bool(ckpt_meta.get("use_hash_fallback", False)),
        )
        p_cond = prompt_enc.encode_with_tokens(
            [prompt], max_tokens=generator.config.max_prompt_tokens
        )
        label_queries = [f"{spec.slot} class: {lbl}" for lbl in spec.labels]
        label_vecs = prompt_enc.encode(label_queries) if label_queries else None
        tok_sem = build_token_semantic_conditioning(
            pos=prep.pos,
            reference_state_dict=prep.reference_state_dict,
            pooled_prompt=p_cond.pooled[0],
            label_vecs=label_vecs,
        )
        tok_mean, tok_std = resolve_blueprint_token_prior(
            prior_bank=generator.prior_bank,
            blueprint_name=spec.name,
            pos=prep.pos,
            reference_state_dict=prep.reference_state_dict,
            fallback_mean=generator.z_mean.cpu(),
            fallback_std=generator.z_std.cpu(),
        )
        latents = generator.sample(
            pos=prep.pos,
            lape=prep.signals["lape"].float(),
            prompt_emb=p_cond.pooled[0],
            prompt_tokens=p_cond.tokens[0],
            prompt_mask=p_cond.mask[0],
            token_sem=tok_sem,
            tok_mean=tok_mean,
            tok_std=tok_std,
            steps=steps,
            cfg_scale=cfg_scale,
            seed=seed,
            blueprint_name=spec.name,
            reference_state_dict=prep.reference_state_dict,
        )
        generator_mode = "lape_flow_matching"
    else:
        if str(checkpoint_path or "").lower() != "none":
            print(
                f"[mvm] Warning: no trained generator checkpoint available (checked {DEFAULT_GENERATOR_PATH} "
                f"and {DEFAULT_HF_CHECKPOINT_REPO}); falling back to untrained theta_prior_shell_baseline.",
                file=sys.stderr,
            )
        # Untrained prior-shell baseline: sample Gaussian tokens projected to Theta's prior shell sqrt(128)
        rng = torch.Generator(device="cpu").manual_seed(seed)
        raw_noise = torch.randn((prep.n_valid_tokens, 128), generator=rng)
        latents = (128**0.5) * F.normalize(raw_noise, dim=-1)
        generator_mode = "theta_prior_shell_baseline"

    decoded_sd = bridge.decode_single_window(latents, prep)
    t_gen_elapsed = time.time() - t_gen0

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    weights_path = out_dir / "model.safetensors"
    save_file(decoded_sd, weights_path)

    # Sanity-load into fresh module to guarantee strict loadability
    skeleton.load_state_dict(decoded_sd, strict=True)

    extra_artifacts: dict[str, Any] = {}
    if spec.slot == "lora":
        from .lora_utils import QwenLoRACartridge, write_peft_companion_files

        if isinstance(skeleton, QwenLoRACartridge):
            write_peft_companion_files(out_dir, skeleton)
            extra_artifacts["peft_adapter_config"] = str(out_dir / "adapter_config.json")
            extra_artifacts["peft_adapter_weights"] = str(out_dir / "adapter_model.safetensors")
    elif spec.slot == "diffusion" and hasattr(skeleton, "sample"):
        try:
            import numpy as np
            from PIL import Image

            imgs = skeleton.to(exec_device).sample(num_samples=16, steps=24, seed=seed)  # [16, 3, 32, 32]
            grid = imgs.reshape(4, 4, 3, 32, 32).permute(0, 3, 1, 4, 2).reshape(128, 128, 3)
            arr = (grid.numpy() * 255.0).clip(0, 255).astype(np.uint8)
            preview_path = out_dir / "samples_preview.png"
            Image.fromarray(arr).resize((256, 256), Image.NEAREST).save(preview_path)
            extra_artifacts["samples_preview_png"] = str(preview_path)
        except Exception:
            pass
    elif spec.slot == "tiny_lm" and hasattr(skeleton, "generate_text"):
        try:
            sample_txt = skeleton.to(exec_device).generate_text(
                prefix="\n", max_new_tokens=64, temperature=0.35, seed=seed
            )
            extra_artifacts["sample_generation"] = sample_txt
        except Exception:
            pass

    ref_zoo_embs = None
    if "reference_zoo_embeddings" in ckpt_meta:
        ref_zoo_embs = {
            k: torch.tensor(v, dtype=torch.float32)
            for k, v in ckpt_meta["reference_zoo_embeddings"].items()
        }

    verification_report: dict[str, Any] | None = None
    if verify:
        verifier = ThetaVerifier(bridge)
        verification_report = verifier.verify(
            decoded_sd,
            pad_to_window=False,
            reference_zoo_embeddings=ref_zoo_embs,
        )
        (out_dir / "verification.json").write_text(
            json.dumps(verification_report, indent=2) + "\n", encoding="utf-8"
        )

    # Render static 50k Theta latent-space visualization PNG with prominent beacon dot
    try:
        from .atlas_viz import render_theta_atlas_png

        pooled_vec = (
            verification_report.get("pooled_embedding")
            if verification_report is not None and "pooled_embedding" in verification_report
            else latents[: prep.n_valid_tokens].float().mean(dim=0)
        )
        atlas_png_path = render_theta_atlas_png(
            pooled_128=pooled_vec,
            out_path=out_dir / "theta_atlas.png",
            blueprint=spec.name,
            slot=spec.slot,
            prompt=prompt,
            n_params=prep.n_total_params,
            n_theta_tokens=prep.n_valid_tokens,
            verification=verification_report,
        )
        if atlas_png_path is not None:
            extra_artifacts["theta_atlas_png"] = str(atlas_png_path)
    except Exception:
        pass

    total_elapsed = time.time() - t_start
    config_payload = {
        "mvm_version": "0.3.0",
        "prompt": prompt,
        **spec.to_dict(),
        "n_params": prep.n_total_params,
        "n_theta_tokens": prep.n_valid_tokens,
        "extra_artifacts": extra_artifacts,
        "provenance": {
            "generator_mode": generator_mode,
            "generator_checkpoint": str(resolved_ckpt) if resolved_ckpt else None,
            "theta_model": theta_model,
            "flow_steps": steps if generator is not None else 0,
            "cfg_scale": cfg_scale if generator is not None else 0.0,
            "seed": seed,
            "generation_seconds": round(t_gen_elapsed, 3),
            "total_seconds": round(total_elapsed, 3),
        },
    }
    (out_dir / "config.json").write_text(
        json.dumps(config_payload, indent=2) + "\n", encoding="utf-8"
    )

    summary = {
        "out_dir": str(out_dir),
        "weights": str(weights_path),
        "slot": spec.slot,
        "blueprint": spec.name,
        "num_outputs": spec.num_outputs,
        "labels": spec.labels,
        "n_params": prep.n_total_params,
        "n_theta_tokens": prep.n_valid_tokens,
        "generator_mode": generator_mode,
        "total_seconds": round(total_elapsed, 3),
        **({"artifacts": extra_artifacts} if extra_artifacts else {}),
    }
    if verification_report is not None:
        atlas_info = verification_report.get("theta_50k_atlas") or {}
        summary["verification"] = {
            "on_theta_manifold": verification_report.get("on_theta_manifold"),
            "roundtrip_global_r2": verification_report.get("roundtrip_global_r2"),
            "roundtrip_weight_cosine": verification_report.get("roundtrip_weight_cosine"),
            "atlas_majority_domain": atlas_info.get("majority_domain"),
            "atlas_top1_domain": atlas_info.get("top1_domain"),
            "reference_zoo_nearest": (verification_report.get("reference_zoo") or {}).get(
                "nearest_group"
            ),
        }
    return {
        "summary": summary,
        "config": config_payload,
        "verification": verification_report,
    }


def load_vended_model(model_dir: str | Path) -> tuple[torch.nn.Module, dict[str, Any]]:
    directory = Path(model_dir)
    config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    model = build_blueprint_model(
        config["blueprint"],
        num_outputs=int(config["num_outputs"]),
        **config.get("arch_kwargs", {}),
    ).eval()
    sd = load_file(directory / "model.safetensors")
    model.load_state_dict(sd, strict=True)
    return model, config


def verify_model_directory(
    model_dir: str | Path,
    theta_model: str = "weightspacelabs/theta-3B",
    device: str = "auto",
) -> dict[str, Any]:
    directory = Path(model_dir)
    sd = load_file(directory / "model.safetensors")
    bridge = get_theta_bridge(model_id=theta_model, device=device)
    verifier = ThetaVerifier(bridge)
    report = verifier.verify(sd, pad_to_window=False)
    (directory / "verification.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    try:
        from .atlas_viz import render_theta_atlas_png

        cfg_path = directory / "config.json"
        cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.is_file() else {}
        if "pooled_embedding" in report:
            render_theta_atlas_png(
                pooled_128=report["pooled_embedding"],
                out_path=directory / "theta_atlas.png",
                blueprint=str(cfg.get("blueprint", "verified_model")),
                slot=str(cfg.get("slot", "verified")),
                prompt=str(cfg.get("prompt", "")),
                n_params=report.get("n_params"),
                n_theta_tokens=report.get("n_theta_tokens"),
                verification=report,
            )
    except Exception:
        pass
    return report
