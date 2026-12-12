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

from . import __version__
from .blueprints import (
    BlueprintSpec,
    MultiModalFusionCartridge,
    build_blueprint_model,
    route_prompt,
)
from .flow_generator import (
    LapeFlowTransformer,
    build_token_semantic_conditioning,
    resolve_blueprint_token_prior,
)
from .prompt_encoder import PromptEncoder
from .theta_bridge import get_theta_bridge, resolve_device
from .verifier import ThetaVerifier

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CHECKPOINT_NAME = "mvm-theta3b"
VERSIONED_CHECKPOINT_NAME = "mvm-theta3b-v0.4"
LEGACY_CHECKPOINT_NAME = "mvm-theta3b-v0.3"
DEFAULT_HF_CHECKPOINT_REPO = "ninachaubal/mvm-theta3b"
FALLBACK_HF_CHECKPOINT_REPO = "ninachaubal/mvm-theta3b-v0.3"
DEFAULT_GENERATOR_PATH = PROJECT_ROOT / "checkpoints" / DEFAULT_CHECKPOINT_NAME
VERSIONED_GENERATOR_PATH = PROJECT_ROOT / "checkpoints" / VERSIONED_CHECKPOINT_NAME
PREV_GENERATOR_PATH = PROJECT_ROOT / "checkpoints" / LEGACY_CHECKPOINT_NAME
LEGACY_GENERATOR_PATH = PROJECT_ROOT / "runs" / "generator" / "best.pt"


def parse_semver_tuple(ver_str: str | None) -> tuple[int, int, int] | None:
    if not ver_str:
        return None
    parts = str(ver_str).strip().lstrip("vV").split("-")[0].split(".")
    nums: list[int] = []
    for p in parts[:3]:
        if p.isdigit():
            nums.append(int(p))
        else:
            return None
    while len(nums) < 3:
        nums.append(0)
    return (nums[0], nums[1], nums[2])


def _read_ckpt_dir_version(path: Path) -> str | None:
    cfg_file = path / "config.json"
    if not cfg_file.is_file():
        return None
    try:
        meta = json.loads(cfg_file.read_text(encoding="utf-8")).get("metadata") or {}
        v = meta.get("version")
        return str(v) if v else None
    except Exception:
        return None


def _is_checkpoint_dir(path: Path) -> bool:
    return path.is_dir() and (path / "config.json").is_file()


def _download_hf_checkpoint(spec: str) -> Path:
    from huggingface_hub import hf_hub_download, snapshot_download

    cleaned = spec.removeprefix("hf://").strip()
    revision: str | None = None
    if "@" in cleaned:
        cleaned, revision = cleaned.rsplit("@", 1)
        revision = revision.strip() or None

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
            local = hf_hub_download(
                repo_id=repo_id, filename=explicit_file, revision=revision, local_files_only=True
            )
        except Exception:
            local = hf_hub_download(
                repo_id=repo_id, filename=explicit_file, revision=revision, local_files_only=False
            )
        return Path(local)

    allow = ["config.json", "*.safetensors", "checkpoints/**"]
    snap: Path | None = None
    try:
        snap = Path(
            snapshot_download(
                repo_id=repo_id, revision=revision, allow_patterns=allow, local_files_only=True
            )
        )
        # If unpinned and cached snapshot is older than installed mvm, auto-refresh once from HF Hub!
        if revision is None and _is_checkpoint_dir(snap):
            cached_v = parse_semver_tuple(_read_ckpt_dir_version(snap))
            code_v = parse_semver_tuple(__version__)
            if cached_v is not None and code_v is not None and cached_v < code_v:
                try:
                    snap = Path(
                        snapshot_download(
                            repo_id=repo_id, revision=None, allow_patterns=allow, local_files_only=False
                        )
                    )
                except Exception:
                    pass
    except Exception:
        snap = Path(
            snapshot_download(
                repo_id=repo_id, revision=revision, allow_patterns=allow, local_files_only=False
            )
        )
    if _is_checkpoint_dir(snap):
        return snap
    for sub_name in (DEFAULT_CHECKPOINT_NAME, VERSIONED_CHECKPOINT_NAME):
        nested = snap / "checkpoints" / sub_name
        if _is_checkpoint_dir(nested):
            return nested
    try:
        local = hf_hub_download(repo_id=repo_id, filename="best.pt", revision=revision, local_files_only=True)
    except Exception:
        local = hf_hub_download(repo_id=repo_id, filename="best.pt", revision=revision, local_files_only=False)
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
    if _is_checkpoint_dir(VERSIONED_GENERATOR_PATH) or VERSIONED_GENERATOR_PATH.is_file():
        return VERSIONED_GENERATOR_PATH
    if _is_checkpoint_dir(PREV_GENERATOR_PATH) or PREV_GENERATOR_PATH.is_file():
        return PREV_GENERATOR_PATH
    if LEGACY_GENERATOR_PATH.is_file():
        return LEGACY_GENERATOR_PATH
    if auto_download_hf:
        for repo_cand in (DEFAULT_HF_CHECKPOINT_REPO, FALLBACK_HF_CHECKPOINT_REPO):
            try:
                return _download_hf_checkpoint(repo_cand)
            except Exception:
                continue
        print(
            f"[mvm] Warning: could not download default checkpoint ({DEFAULT_HF_CHECKPOINT_REPO}).",
            file=sys.stderr,
        )
    return None


def _build_tower_subprompt(
    user_prompt: str,
    modality: str,
    blueprint_name: str,
    labels: list[str],
    num_outputs: int,
) -> str:
    """Build a crisp modality-specific prompt aligned with mvm-theta3b-v0.3's conditioning manifold."""
    if blueprint_name == "vision_vit_6l":
        vision_phrase = "6-layer ViT 64x64 vision classifier"
    elif blueprint_name == "vision_mini_vit":
        vision_phrase = "ViT vision transformer 32x32 vision classifier"
    else:
        vision_phrase = "32x32 vision classifier"
    domain_phrase = {
        "vision": vision_phrase,
        "audio": "16kHz audio classifier",
        "text": "text NLP classifier",
        "timeseries": "4-channel time-series telemetry classifier",
        "tabular": "24-feature structured tabular classifier",
    }.get(modality, f"{modality} classifier")

    generic_labels = all(lbl.startswith("output_") for lbl in labels)
    if not generic_labels and len(labels) == 2 and num_outputs == 2:
        return f"Binary {domain_phrase}: distinguish {labels[0]} from {labels[1]}"
    if not generic_labels and labels:
        return f"{num_outputs}-class {domain_phrase}: {', '.join(labels)}"
    return f"{num_outputs}-class {domain_phrase}. {user_prompt}"


def _synthesize_single_blueprint_sd(
    *,
    prompt: str,
    blueprint_name: str,
    slot: str,
    labels: list[str],
    skeleton: torch.nn.Module,
    bridge: Any,
    generator: LapeFlowTransformer | None,
    prompt_enc: PromptEncoder | None,
    steps: int,
    cfg_scale: float,
    seed: int,
) -> tuple[dict[str, torch.Tensor], torch.Tensor, Any, str]:
    prep = bridge.prepare_single_window(skeleton, pad_to_window=False)
    if generator is not None and prompt_enc is not None:
        p_cond = prompt_enc.encode_with_tokens(
            [prompt], max_tokens=generator.config.max_prompt_tokens
        )
        label_queries = [f"{slot} class: {lbl}" for lbl in labels]
        label_vecs = prompt_enc.encode(label_queries) if label_queries else None
        tok_sem = build_token_semantic_conditioning(
            pos=prep.pos,
            reference_state_dict=prep.reference_state_dict,
            pooled_prompt=p_cond.pooled[0],
            label_vecs=label_vecs,
        )
        tok_mean, tok_std = resolve_blueprint_token_prior(
            prior_bank=generator.prior_bank,
            blueprint_name=blueprint_name,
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
            blueprint_name=blueprint_name,
            reference_state_dict=prep.reference_state_dict,
        )
        generator_mode = "lape_flow_matching"
    else:
        rng = torch.Generator(device="cpu").manual_seed(seed)
        raw_noise = torch.randn((prep.n_valid_tokens, 128), generator=rng)
        latents = (128**0.5) * F.normalize(raw_noise, dim=-1)
        generator_mode = "theta_prior_shell_baseline"

    decoded_sd = bridge.decode_single_window(latents, prep)
    return decoded_sd, latents, prep, generator_mode


def vend_model(
    prompt: str,
    out_dir: Path,
    slot: str = "auto",
    size: str = "auto",
    blueprint_name: str | None = None,
    num_outputs: int | None = None,
    labels: list[str] | None = None,
    modalities: list[str] | None = None,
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
        ckpt_ver_str = ckpt_meta.get("version")
        ckpt_ver_tup = parse_semver_tuple(ckpt_ver_str)
        code_ver_tup = parse_semver_tuple(__version__)
        if ckpt_ver_tup is not None and code_ver_tup is not None and ckpt_ver_tup > code_ver_tup:
            print(
                f"[mvm] Note: loaded checkpoint (v{ckpt_ver_str}) is newer than installed mvm (v{__version__}); "
                "run 'git pull' to get the latest blueprints.",
                file=sys.stderr,
            )

    spec: BlueprintSpec = route_prompt(
        prompt=prompt,
        slot=slot,
        blueprint_name=blueprint_name,
        num_outputs=num_outputs,
        labels=labels,
        modalities=modalities,
        preferred_slot_blueprints=ckpt_meta.get("slot_blueprints"),
        size=size,
    )
    if (
        generator is not None
        and spec.name != "multimodal_fusion"
        and generator.prior_bank
        and spec.name not in generator.prior_bank
    ):
        ckpt_ver_str = ckpt_meta.get("version", "legacy")
        print(
            f"[mvm] Warning: blueprint '{spec.name}' is not stocked in loaded checkpoint (v{ckpt_ver_str}); "
            f"pass '--checkpoint {DEFAULT_HF_CHECKPOINT_REPO}' to pull the latest checkpoint.",
            file=sys.stderr,
        )
    skeleton = spec.instantiate()

    prompt_enc: PromptEncoder | None = None
    if generator is not None:
        prompt_enc = PromptEncoder(
            model_id=ckpt_meta.get("prompt_encoder", PromptEncoder.DEFAULT_MODEL_ID),
            device=str(exec_device),
            use_hash_fallback=bool(ckpt_meta.get("use_hash_fallback", False)),
        )
    elif str(checkpoint_path or "").lower() != "none":
        print(
            f"[mvm] Warning: no trained generator checkpoint available (checked {DEFAULT_GENERATOR_PATH} "
            f"and {DEFAULT_HF_CHECKPOINT_REPO}); falling back to untrained theta_prior_shell_baseline.",
            file=sys.stderr,
        )

    t_gen0 = time.time()
    extra_artifacts: dict[str, Any] = {}
    if isinstance(skeleton, MultiModalFusionCartridge):
        decoded_sd: dict[str, torch.Tensor] = {}
        n_total_params = int(skeleton.fusion_logits.numel())
        n_valid_tokens = 0
        pooled_accum = torch.zeros(128, dtype=torch.float32)
        tower_provenance: dict[str, Any] = {}
        generator_mode = "theta_prior_shell_baseline"

        for idx, (mod, bp_mod) in enumerate(skeleton.tower_blueprints.items()):
            sub_prompt = _build_tower_subprompt(
                prompt, mod, bp_mod, spec.labels, spec.num_outputs
            )
            t_sd, t_lat, t_prep, generator_mode = _synthesize_single_blueprint_sd(
                prompt=sub_prompt,
                blueprint_name=bp_mod,
                slot=mod,
                labels=spec.labels,
                skeleton=skeleton.towers[mod],
                bridge=bridge,
                generator=generator,
                prompt_enc=prompt_enc,
                steps=steps,
                cfg_scale=cfg_scale,
                seed=seed + idx * 101,
            )
            for k_sub, v_sub in t_sd.items():
                decoded_sd[f"towers.{mod}.{k_sub}"] = v_sub
            n_total_params += int(t_prep.n_total_params)
            n_valid_tokens += int(t_prep.n_valid_tokens)
            pooled_accum += t_lat[: t_prep.n_valid_tokens].float().sum(dim=0)
            tower_provenance[mod] = {
                "blueprint": bp_mod,
                "sub_prompt": sub_prompt,
                "n_params": int(t_prep.n_total_params),
                "n_theta_tokens": int(t_prep.n_valid_tokens),
            }

        decoded_sd["fusion_logits"] = skeleton.fusion_logits.detach().cpu().clone()
        fallback_pooled = pooled_accum / max(n_valid_tokens, 1)
        extra_artifacts["fusion_towers"] = tower_provenance
    else:
        decoded_sd, latents, prep, generator_mode = _synthesize_single_blueprint_sd(
            prompt=prompt,
            blueprint_name=spec.name,
            slot=spec.slot,
            labels=spec.labels,
            skeleton=skeleton,
            bridge=bridge,
            generator=generator,
            prompt_enc=prompt_enc,
            steps=steps,
            cfg_scale=cfg_scale,
            seed=seed,
        )
        n_total_params = int(prep.n_total_params)
        n_valid_tokens = int(prep.n_valid_tokens)
        fallback_pooled = latents[: prep.n_valid_tokens].float().mean(dim=0)
    t_gen_elapsed = time.time() - t_gen0

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    weights_path = out_dir / "model.safetensors"
    save_file(decoded_sd, weights_path)

    # Sanity-load into fresh module to guarantee strict loadability
    skeleton.load_state_dict(decoded_sd, strict=True)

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

            imgs = skeleton.to(exec_device).sample(num_samples=16, steps=24, seed=seed)  # [16, 3, H, W]
            h_img, w_img = int(imgs.shape[-2]), int(imgs.shape[-1])
            grid = imgs.reshape(4, 4, 3, h_img, w_img).permute(0, 3, 1, 4, 2).reshape(4 * h_img, 4 * w_img, 3)
            arr = (grid.numpy() * 255.0).clip(0, 255).astype(np.uint8)
            preview_path = out_dir / "samples_preview.png"
            target_px = max(256, 4 * w_img)
            Image.fromarray(arr).resize((target_px, target_px), Image.NEAREST).save(preview_path)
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
            else fallback_pooled
        )
        atlas_png_path = render_theta_atlas_png(
            pooled_128=pooled_vec,
            out_path=out_dir / "theta_atlas.png",
            blueprint=spec.name,
            slot=spec.slot,
            prompt=prompt,
            n_params=n_total_params,
            n_theta_tokens=n_valid_tokens,
            verification=verification_report,
        )
        if atlas_png_path is not None:
            extra_artifacts["theta_atlas_png"] = str(atlas_png_path)
    except Exception:
        pass

    total_elapsed = time.time() - t_start
    config_payload = {
        "mvm_version": "0.4.0",
        "prompt": prompt,
        **spec.to_dict(),
        "n_params": n_total_params,
        "n_theta_tokens": n_valid_tokens,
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
        "n_params": n_total_params,
        "n_theta_tokens": n_valid_tokens,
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
