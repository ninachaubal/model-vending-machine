from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

from . import __version__
from .autoconfig_planner import (
    HF_FAMILY_SLOT,
    build_bundled_hf_tokenizer,
    describe_config_topology,
    instantiate_hf_model,
    load_hf_auto_dir,
    parse_param_budget,
    plan_autoconfig,
    prompt_requests_hf_auto,
    save_hf_companion_artifacts,
)
from .blueprints import (
    BlueprintSpec,
    MultiModalFusionCartridge,
    _infer_slot_from_prompt,
    build_blueprint_model,
    route_prompt,
)
from .flow_generator import (
    LapeFlowTransformer,
    build_token_semantic_conditioning,
    resolve_blueprint_token_prior,
)
from .prompt_encoder import PromptEncoder
from .theseus import TheseusMorphReport, theseus_morph
from .theta_bridge import get_theta_bridge, resolve_device
from .verifier import ThetaVerifier

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CHECKPOINT_NAME = "mvm-theta3b"
VERSIONED_CHECKPOINT_NAME = "mvm-theta3b-v0.5"
LEGACY_CHECKPOINT_NAME = "mvm-theta3b-v0.4"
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
    hf_auto: bool = False,
    arch: str | None = None,
    params: str | int | float | None = None,
    layers: int | None = None,
    hidden_size: int | None = None,
    morph_from: str | None = None,
    morph_steps: int = 32,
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

    hf_supported_slots = set(HF_FAMILY_SLOT.values())
    inferred_slot = _infer_slot_from_prompt(prompt) if slot == "auto" else slot
    if modalities and len(modalities) >= 2 and slot == "auto" and blueprint_name is None:
        inferred_slot = "fusion"
    parsed_params = parse_param_budget(params) if params is not None else None

    explicit_hf_flags = bool(
        hf_auto
        or arch is not None
        or layers is not None
        or hidden_size is not None
        or morph_from is not None
    )
    use_hf_auto = bool(
        blueprint_name is None
        and (
            explicit_hf_flags
            or (
                inferred_slot in hf_supported_slots
                and (
                    size == "small"
                    or parsed_params is not None
                    or prompt_requests_hf_auto(prompt)
                )
            )
        )
    )
    if use_hf_auto:
        return _vend_hf_autoconfig_model(
            prompt=prompt,
            out_dir=Path(out_dir),
            slot=slot,
            size=size,
            arch=arch or "auto",
            morph_from=morph_from,
            num_outputs=num_outputs,
            labels=labels,
            params=params,
            layers=layers,
            hidden_size=hidden_size,
            morph_steps=morph_steps,
            bridge=bridge,
            generator=generator,
            prompt_enc=prompt_enc,
            ckpt_meta=ckpt_meta,
            resolved_ckpt=resolved_ckpt,
            theta_model=theta_model,
            steps=steps,
            cfg_scale=cfg_scale,
            seed=seed,
            exec_device=exec_device,
            verify=verify,
            t_start=t_start,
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
        target_params=parsed_params,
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
        "mvm_version": __version__,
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


def _vend_hf_autoconfig_model(
    *,
    prompt: str,
    out_dir: Path,
    slot: str,
    size: str = "auto",
    arch: str,
    morph_from: str | None,
    num_outputs: int | None,
    labels: list[str] | None,
    params: str | int | float | None,
    layers: int | None,
    hidden_size: int | None,
    morph_steps: int,
    bridge: Any,
    generator: LapeFlowTransformer | None,
    prompt_enc: PromptEncoder | None,
    ckpt_meta: dict[str, Any],
    resolved_ckpt: Path | None,
    theta_model: str,
    steps: int,
    cfg_scale: float,
    seed: int,
    exec_device: torch.device,
    verify: bool,
    t_start: float,
) -> dict[str, Any]:
    plan = plan_autoconfig(
        prompt=prompt,
        slot=slot,
        size=size,
        arch=arch,
        morph_from=morph_from,
        num_outputs=num_outputs,
        labels=labels,
        params=params,
        layers=layers,
        hidden_size=hidden_size,
    )
    if (
        generator is not None
        and generator.prior_bank
        and plan.anchor_blueprint not in generator.prior_bank
    ):
        ckpt_ver_str = ckpt_meta.get("version", "legacy")
        print(
            f"[mvm] Warning: HF anchor '{plan.anchor_blueprint}' is not stocked in loaded checkpoint (v{ckpt_ver_str}); "
            "falling back to token-level LAPE DiT synthesis.",
            file=sys.stderr,
        )

    guide_model = instantiate_hf_model(plan.guide_config).eval()
    t_gen0 = time.time()
    guide_sd, latents, prep, generator_mode = _synthesize_single_blueprint_sd(
        prompt=prompt,
        blueprint_name=plan.anchor_blueprint,
        slot=plan.slot,
        labels=plan.labels,
        skeleton=guide_model,
        bridge=bridge,
        generator=generator,
        prompt_enc=prompt_enc,
        steps=steps,
        cfg_scale=cfg_scale,
        seed=seed,
    )
    # Calibrate residual output variance when sliding-window block synthesis changes layer count L != L_anchor
    if (
        plan.sliding_window_blocks
        and not plan.needs_morph
        and plan.anchor_num_layers is not None
        and hasattr(plan.target_config, "num_hidden_layers")
    ):
        l_target = int(plan.target_config.num_hidden_layers)
        l_anchor = int(plan.anchor_num_layers)
        if l_target != l_anchor and l_target > 0:
            res_scale = min(1.20, math.sqrt(l_anchor / float(l_target)))
            for k_sd in list(guide_sd.keys()):
                if k_sd.endswith(
                    (
                        "self_attn.o_proj.weight",
                        "mlp.down_proj.weight",
                        "attention.o_proj.weight",
                        "attention.o_proj.bias",
                        "mlp.fc2.weight",
                        "mlp.fc2.bias",
                        "attention.output.dense.weight",
                        "attention.output.dense.bias",
                        "output.dense.weight",
                        "output.dense.bias",
                    )
                ):
                    guide_sd[k_sd] = (guide_sd[k_sd].float() * res_scale).to(guide_sd[k_sd].dtype)
            generator_mode = f"{generator_mode}+sliding_blocks_{l_target}L"
    elif plan.sliding_window_blocks:
        generator_mode = f"{generator_mode}+sliding_blocks"

    guide_model.load_state_dict(guide_sd, strict=True)

    morph_report: TheseusMorphReport | None = None
    if plan.needs_morph:
        target_model = instantiate_hf_model(plan.target_config).eval()
        target_model, morph_report = theseus_morph(
            guide_model,
            target_model,
            family=plan.family,
            guide_family=plan.guide_family,
            steps_per_stage=morph_steps,
            polish_steps=max(0, int(round(morph_steps * 1.5))),
            seed=seed,
            device=exec_device,
        )
        decoded_sd = {
            k: v.detach().cpu().contiguous() for k, v in target_model.state_dict().items()
        }
        generator_mode = f"{generator_mode}+theseus_cka"
        n_total_params = sum(
            int(v.numel()) for v in decoded_sd.values() if torch.is_tensor(v) and v.is_floating_point()
        )
        raw_toks, _, _ = bridge.pipeline.tokenizer.tokenize(decoded_sd)
        n_valid_tokens = int(raw_toks.shape[0])
    else:
        target_model = guide_model
        decoded_sd = {k: v.detach().cpu().contiguous() for k, v in guide_sd.items()}
        n_total_params = int(prep.n_total_params)
        n_valid_tokens = int(prep.n_valid_tokens)

    fallback_pooled = latents[: prep.n_valid_tokens].float().mean(dim=0)
    t_gen_elapsed = time.time() - t_gen0

    out_dir.mkdir(parents=True, exist_ok=True)
    plan.target_config.save_pretrained(out_dir)
    weights_path = out_dir / "model.safetensors"
    save_file(decoded_sd, weights_path)

    extra_artifacts: dict[str, Any] = {}
    extra_artifacts.update(save_hf_companion_artifacts(out_dir, plan.family))

    # Strict native Hugging Face verification: reload via AutoConfig/AutoModel with trust_remote_code=False
    reloaded_hf, _ = load_hf_auto_dir(out_dir)
    if plan.family == "llama":
        try:
            tok = build_bundled_hf_tokenizer("llama")
            p_txt = "User: Hello! How can you help me today?\nAssistant:"
            enc = tok(p_txt, return_tensors="pt")
            in_ids = enc["input_ids"].to(exec_device)
            in_mask = enc["attention_mask"].to(exec_device)
            torch.manual_seed(seed)
            with torch.inference_mode():
                gen_ids = reloaded_hf.to(exec_device).generate(
                    input_ids=in_ids,
                    attention_mask=in_mask,
                    max_new_tokens=56,
                    do_sample=True,
                    temperature=0.32,
                    top_k=12,
                    repetition_penalty=1.15,
                    pad_token_id=0,
                    eos_token_id=0,
                )
            sample_str = tok.decode(gen_ids[0].tolist(), skip_special_tokens=True)
            extra_artifacts["sample_generation"] = sample_str.split("\nUser:")[0].strip()
        except Exception:
            pass
    del reloaded_hf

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
        if morph_report is not None:
            verification_report["theseus_morph"] = morph_report.to_dict()
        (out_dir / "verification.json").write_text(
            json.dumps(verification_report, indent=2) + "\n", encoding="utf-8"
        )

    bp_label = (
        f"{plan.anchor_blueprint}_theseus"
        if plan.needs_morph
        else plan.anchor_blueprint
    )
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
            blueprint=bp_label,
            slot=plan.slot,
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
    topology_dict = describe_config_topology(plan.target_config)
    metadata_payload: dict[str, Any] = {
        "mvm_version": __version__,
        "prompt": prompt,
        "blueprint": bp_label,
        **plan.to_metadata_dict(),
        "topology": topology_dict,
        "n_params": n_total_params,
        "n_theta_tokens": n_valid_tokens,
        "theseus_morph": morph_report.to_dict() if morph_report is not None else None,
        "extra_artifacts": extra_artifacts,
        "provenance": {
            "generator_mode": generator_mode,
            "generator_checkpoint": str(resolved_ckpt) if resolved_ckpt else None,
            "theta_model": theta_model,
            "flow_steps": steps if generator is not None else 0,
            "cfg_scale": cfg_scale if generator is not None else 0.0,
            "morph_steps": morph_steps if plan.needs_morph else 0,
            "seed": seed,
            "generation_seconds": round(t_gen_elapsed, 3),
            "total_seconds": round(total_elapsed, 3),
        },
    }
    meta_path = out_dir / "mvm_metadata.json"
    meta_path.write_text(json.dumps(metadata_payload, indent=2) + "\n", encoding="utf-8")
    extra_artifacts["mvm_metadata_json"] = str(meta_path)

    summary: dict[str, Any] = {
        "out_dir": str(out_dir),
        "weights": str(weights_path),
        "hf_native": True,
        "trust_remote_code": False,
        "hf_family": plan.family,
        "auto_class": plan.auto_class_name,
        "slot": plan.slot,
        "blueprint": bp_label,
        "topology": topology_dict,
        "num_outputs": plan.num_outputs,
        "labels": plan.labels,
        "n_params": n_total_params,
        "n_theta_tokens": n_valid_tokens,
        "generator_mode": generator_mode,
        "total_seconds": round(total_elapsed, 3),
        **({"artifacts": extra_artifacts} if extra_artifacts else {}),
    }
    if morph_report is not None:
        summary["theseus_morph"] = {
            "guide_family": morph_report.guide_family,
            "target_family": morph_report.target_family,
            "guide_params": morph_report.guide_params,
            "target_params": morph_report.target_params,
            "param_ratio": morph_report.param_ratio,
            "mean_cka_after": morph_report.mean_cka_after,
            "top1_agreement_after": morph_report.top1_agreement_after,
            "morph_seconds": morph_report.morph_seconds,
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
        "config": metadata_payload,
        "verification": verification_report,
    }


def load_vended_model(model_dir: str | Path) -> tuple[torch.nn.Module, dict[str, Any]]:
    directory = Path(model_dir)
    config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    if (directory / "mvm_metadata.json").is_file() or (
        "model_type" in config and "blueprint" not in config
    ):
        return load_hf_auto_dir(directory)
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
    prev_ver_path = directory / "verification.json"
    prev_morph = None
    if prev_ver_path.is_file():
        try:
            prev_morph = json.loads(prev_ver_path.read_text(encoding="utf-8")).get("theseus_morph")
        except Exception:
            prev_morph = None
    report = verifier.verify(sd, pad_to_window=False)
    if prev_morph is not None:
        report["theseus_morph"] = prev_morph
    (directory / "verification.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    try:
        from .atlas_viz import render_theta_atlas_png

        meta_path = directory / "mvm_metadata.json"
        cfg_path = directory / "config.json"
        if meta_path.is_file():
            cfg = json.loads(meta_path.read_text(encoding="utf-8"))
        elif cfg_path.is_file():
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        else:
            cfg = {}
        if "pooled_embedding" in report:
            render_theta_atlas_png(
                pooled_128=report["pooled_embedding"],
                out_path=directory / "theta_atlas.png",
                blueprint=str(cfg.get("blueprint") or cfg.get("model_type") or "verified_model"),
                slot=str(cfg.get("slot", "verified")),
                prompt=str(cfg.get("prompt", "")),
                n_params=report.get("n_params"),
                n_theta_tokens=report.get("n_theta_tokens"),
                verification=report,
            )
    except Exception:
        pass
    return report
