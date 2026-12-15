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
from .autoconfig_planner import (
    ANCHOR_BLUEPRINT_TO_HF_FAMILY,
    HF_CAUSAL_LM_FAMILIES,
    describe_config_topology,
    instantiate_hf_model,
    load_family_tokenizer,
    load_hf_auto_dir,
    plan_autoconfig,
    save_hf_companion_artifacts,
)
from .autolora import (
    compile_autolora,
    distill_spec_tangent_deltas,
    resolve_autolora_base_model,
)
from .blueprints import (
    BlueprintSpec,
    _infer_slot_from_prompt,
)
from .flow_generator import (
    LapeFlowTransformer,
    build_token_semantic_conditioning,
    resolve_blueprint_token_prior,
)
from .prompt_encoder import PromptEncoder
from .tangent_manifold import (
    THETA_TARGET_RMS,
    build_tangent_skeleton_state_dict,
    get_family_tangent_rank,
    merge_tangent_into_standalone_sd,
    unscale_tangent_sd_from_theta,
)
from .theseus import TheseusMorphReport, theseus_morph
from .theta_bridge import get_theta_bridge, resolve_device
from .verifier import ThetaVerifier

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CHECKPOINT_NAME = "mvm-theta3b"
VERSIONED_CHECKPOINT_NAME = "mvm-theta3b-v0.6"
PREV_CHECKPOINT_NAME = "mvm-theta3b-v0.5"
DEFAULT_HF_CHECKPOINT_REPO = "ninachaubal/mvm-theta3b"
FALLBACK_HF_CHECKPOINT_REPO = "ninachaubal/mvm-theta3b-v0.3"
DEFAULT_GENERATOR_PATH = PROJECT_ROOT / "checkpoints" / DEFAULT_CHECKPOINT_NAME
VERSIONED_GENERATOR_PATH = PROJECT_ROOT / "checkpoints" / VERSIONED_CHECKPOINT_NAME
PREV_GENERATOR_PATH = PROJECT_ROOT / "checkpoints" / PREV_CHECKPOINT_NAME
LEGACY_GENERATOR_PATH = PROJECT_ROOT / "runs" / "generator" / "best.pt"

_CKPT_HF_ORIGIN: dict[Path, tuple[str, str | None]] = {}

_LEGACY_LORA_BLUEPRINT_REPOS: dict[str, str] = {
    "lora_qwen3_1p7b": "Qwen/Qwen3-1.7B",
    "lora_qwen3_1p7b_full": "Qwen/Qwen3-1.7B",
    "lora_qwen3_8b": "Qwen/Qwen3-8B",
    "lora_qwen3_8b_full": "Qwen/Qwen3-8B",
    "lora_gemma4_31b": "google/gemma-4-31B-it",
    "lora_inkling2_mini": "thinkingmachines/Inkling-2-Mini",
    "lora_qwen4_35b_a3b": "Qwen/Qwen4-35B-A3B",
}


def _format_checkpoint_provenance(resolved_ckpt: Path | None) -> str | None:
    if resolved_ckpt is None:
        return None
    hf_origin = _CKPT_HF_ORIGIN.get(resolved_ckpt.resolve())
    if hf_origin is not None:
        repo_id, rev = hf_origin
        return f"{repo_id}@{rev}" if rev else repo_id
    return f"{DEFAULT_HF_CHECKPOINT_REPO} ({resolved_ckpt.name})"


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
        if explicit_file.lower().endswith((".pt", ".pth", ".bin", ".pkl", ".pickle")):
            raise ValueError(
                f"Refusing to download pickle checkpoint {explicit_file!r} from Hugging Face Hub; "
                "use a safetensors checkpoint directory containing config.json."
            )
        try:
            local = hf_hub_download(
                repo_id=repo_id, filename=explicit_file, revision=revision, local_files_only=True
            )
        except Exception:
            local = hf_hub_download(
                repo_id=repo_id, filename=explicit_file, revision=revision, local_files_only=False
            )
        return Path(local)

    # Fetch lightweight flow weights + config manifest; per-family bases/<bp>.safetensors load on demand!
    allow = ["config.json", "flow-*.safetensors", "prior_bank-*.safetensors"]
    snap: Path | None = None
    try:
        snap = Path(
            snapshot_download(
                repo_id=repo_id, revision=revision, allow_patterns=allow, local_files_only=True
            )
        )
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
        _CKPT_HF_ORIGIN[snap.resolve()] = (repo_id, revision)
        return snap
    for sub_name in (DEFAULT_CHECKPOINT_NAME, VERSIONED_CHECKPOINT_NAME, PREV_CHECKPOINT_NAME):
        nested = snap / "checkpoints" / sub_name
        if _is_checkpoint_dir(nested):
            _CKPT_HF_ORIGIN[nested.resolve()] = (repo_id, revision)
            return nested
    raise FileNotFoundError(
        f"No safetensors checkpoint directory (config.json) found in Hugging Face repo {repo_id!r}."
    )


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
    if _is_checkpoint_dir(VERSIONED_GENERATOR_PATH) or VERSIONED_GENERATOR_PATH.is_file():
        return VERSIONED_GENERATOR_PATH
    if _is_checkpoint_dir(DEFAULT_GENERATOR_PATH) or DEFAULT_GENERATOR_PATH.is_file():
        return DEFAULT_GENERATOR_PATH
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


def _synthesize_state_dict_in_theta(
    *,
    prompt: str,
    blueprint_name: str,
    slot: str,
    labels: list[str],
    skeleton_or_sd: torch.nn.Module | dict[str, torch.Tensor],
    bridge: Any,
    generator: LapeFlowTransformer | None,
    prompt_enc: PromptEncoder | None,
    steps: int,
    cfg_scale: float,
    seed: int,
    force_native_windows: bool = False,
) -> tuple[dict[str, torch.Tensor], torch.Tensor, Any, str]:
    prep = bridge.prepare_single_window(skeleton_or_sd, pad_to_window=False)
    if generator is not None and prompt_enc is not None:
        generator.ensure_blueprint_loaded(blueprint_name)
        p_cond = prompt_enc.encode_with_tokens(
            [prompt], max_tokens=generator.config.max_prompt_tokens
        )
        label_vecs = (
            prompt_enc.encode_labels(labels, slot=slot)
            if (labels and slot in ("vision", "text", "audio"))
            else None
        )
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

    decoded_sd = bridge.decode_single_window(
        latents, prep, force_native_windows=force_native_windows
    )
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
    lora: bool = False,
    base_model: str | None = None,
    lora_rank: int | None = None,
    morph_from: str | None = None,
    morph_steps: int = 24,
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
    resolved_ckpt = resolve_checkpoint_path(checkpoint_path)

    if blueprint_name is not None:
        bp_clean = blueprint_name.strip()
        if bp_clean in ANCHOR_BLUEPRINT_TO_HF_FAMILY:
            if arch is None or arch == "auto":
                arch = ANCHOR_BLUEPRINT_TO_HF_FAMILY[bp_clean]
        elif bp_clean.startswith("lora_"):
            if bp_clean not in _LEGACY_LORA_BLUEPRINT_REPOS and base_model is None:
                raise ValueError(
                    f"Unknown LoRA blueprint {bp_clean!r}. Pass '--lora --base-model <hf-repo-id>' instead."
                )
        else:
            valid_bps = sorted(ANCHOR_BLUEPRINT_TO_HF_FAMILY.keys())
            raise ValueError(
                f"Unknown --blueprint {bp_clean!r}. Supported v0.6 anchor blueprints: {', '.join(valid_bps)} "
                "(or use '--arch {llama,gemma,qwen,olmo,vit,modernbert,whisper}' / '--lora --base-model <repo>')."
            )

    is_lora_request = bool(
        lora
        or base_model is not None
        or lora_rank is not None
        or slot == "lora"
        or (blueprint_name is not None and blueprint_name.startswith("lora_"))
        or (
            slot == "auto"
            and arch is None
            and _infer_slot_from_prompt(prompt) == "lora"
        )
    )

    if is_lora_request:
        ckpt_meta_lora: dict[str, Any] = {}
        if resolved_ckpt is not None and (resolved_ckpt / "config.json").is_file():
            try:
                raw_lora_cfg = json.loads(
                    (resolved_ckpt / "config.json").read_text(encoding="utf-8")
                )
                ckpt_meta_lora = dict(raw_lora_cfg.get("metadata") or {})
            except Exception:
                ckpt_meta_lora = {}
        return _vend_autolora(
            prompt=prompt,
            out_dir=Path(out_dir),
            blueprint_name=blueprint_name,
            base_model=base_model,
            lora_rank=lora_rank,
            bridge=None,
            generator=None,
            prompt_enc=None,
            ckpt_meta=ckpt_meta_lora,
            resolved_ckpt=resolved_ckpt,
            theta_model=theta_model,
            steps=steps,
            cfg_scale=cfg_scale,
            seed=seed,
            exec_device=exec_device,
            verify=verify,
            t_start=t_start,
        )

    bridge = get_theta_bridge(model_id=theta_model, device=str(exec_device))

    generator: LapeFlowTransformer | None = None
    ckpt_meta: dict[str, Any] = {}
    if resolved_ckpt is not None:
        generator, ckpt_meta = LapeFlowTransformer.load_checkpoint(
            resolved_ckpt, device=exec_device
        )
        hf_origin = _CKPT_HF_ORIGIN.get(resolved_ckpt.resolve())
        if hf_origin is not None:
            generator.attach_hf_source(hf_origin[0], hf_origin[1])

        ckpt_ver_str = ckpt_meta.get("version")
        ckpt_ver_tup = parse_semver_tuple(ckpt_ver_str)
        code_ver_tup = parse_semver_tuple(__version__)
        if ckpt_ver_tup is not None and code_ver_tup is not None and ckpt_ver_tup > code_ver_tup:
            print(
                f"[mvm] Note: loaded checkpoint (v{ckpt_ver_str}) is newer than installed mvm (v{__version__}); "
                "run 'git pull' to get the latest architectures.",
                file=sys.stderr,
            )

    prompt_enc: PromptEncoder | None = None
    if generator is not None:
        prompt_enc = PromptEncoder(
            model_id=ckpt_meta.get("prompt_encoder", PromptEncoder.DEFAULT_MODEL_ID),
            device=str(exec_device),
            use_hash_fallback=bool(ckpt_meta.get("use_hash_fallback", False)),
            embed_dim=generator.config.prompt_dim,
        )
    elif str(checkpoint_path or "").lower() != "none":
        print(
            f"[mvm] Warning: no trained generator checkpoint available (checked {DEFAULT_GENERATOR_PATH} "
            f"and {DEFAULT_HF_CHECKPOINT_REPO}); falling back to untrained theta_prior_shell_baseline.",
            file=sys.stderr,
        )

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


def _vend_autolora(
    *,
    prompt: str,
    out_dir: Path,
    blueprint_name: str | None,
    base_model: str | None,
    lora_rank: int | None,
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
    del generator, prompt_enc
    extra_artifacts: dict[str, Any] = {}
    t_gen0 = time.time()

    if base_model is None and blueprint_name in _LEGACY_LORA_BLUEPRINT_REPOS:
        base_model = _LEGACY_LORA_BLUEPRINT_REPOS[blueprint_name]
    target_repo = resolve_autolora_base_model(prompt, base_model=base_model)
    eff_rank = int(lora_rank) if lora_rank is not None else 4
    decoded_sd, adapter_cfg, lora_rep = compile_autolora(
        prompt=prompt,
        base_model_id=target_repo,
        out_dir=out_dir,
        rank=eff_rank,
        compile_steps=steps,
        seed=seed,
        device=exec_device,
    )
    weights_path = out_dir / "model.safetensors"
    extra_artifacts["peft_adapter_config"] = str(out_dir / "adapter_config.json")
    extra_artifacts["peft_adapter_weights"] = str(out_dir / "adapter_model.safetensors")
    n_total_params = lora_rep.n_lora_params
    n_valid_tokens = ThetaVerifier._estimate_total_theta_tokens(decoded_sd)
    fallback_pooled = torch.zeros(128, dtype=torch.float32)
    generator_mode = "autolora_zero_data_spec_compile"
    autolora_info = lora_rep.to_dict()
    bp_label = f"autolora_{target_repo.split('/')[-1].lower()}_r{eff_rank}"
    spec = BlueprintSpec(
        name=bp_label,
        slot="lora",
        num_outputs=1,
        labels=["peft_lora_adapter"],
        input_spec={
            "type": "peft_lora_adapter",
            "tier": "universal_hf_autolora",
            "base_model": target_repo,
            "rank": eff_rank,
            "lora_alpha": adapter_cfg["lora_alpha"],
            "target_modules": adapter_cfg["target_modules"],
        },
    )

    t_gen_elapsed = time.time() - t_gen0

    ref_zoo_embs = None
    if "reference_zoo_embeddings" in ckpt_meta:
        ref_zoo_embs = {
            k: torch.tensor(v, dtype=torch.float32)
            for k, v in ckpt_meta["reference_zoo_embeddings"].items()
        }

    verification_report: dict[str, Any] | None = None
    if verify:
        if bridge is None:
            bridge = get_theta_bridge(model_id=theta_model, device=str(exec_device))
        verifier = ThetaVerifier(bridge)
        verification_report = verifier.verify(
            decoded_sd,
            pad_to_window=False,
            reference_zoo_embeddings=ref_zoo_embs,
        )
        verification_report["autolora"] = autolora_info
        (out_dir / "verification.json").write_text(
            json.dumps(verification_report, indent=2) + "\n", encoding="utf-8"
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
            slot="lora",
            prompt=prompt,
            n_params=n_total_params,
            n_theta_tokens=n_valid_tokens,
            verification=verification_report,
        )
        if atlas_png_path is not None:
            extra_artifacts["theta_atlas_png"] = "theta_atlas.png"
    except Exception:
        pass

    total_elapsed = time.time() - t_start
    config_payload = {
        "mvm_version": __version__,
        "prompt": prompt,
        **spec.to_dict(),
        "autolora": autolora_info,
        "n_params": n_total_params,
        "n_theta_tokens": n_valid_tokens,
        "extra_artifacts": extra_artifacts,
        "provenance": {
            "generator_mode": generator_mode,
            "generator_checkpoint": _format_checkpoint_provenance(resolved_ckpt),
            "theta_model": theta_model,
            "flow_steps": steps,
            "cfg_scale": cfg_scale,
            "seed": seed,
            "generation_seconds": round(t_gen_elapsed, 3),
            "total_seconds": round(total_elapsed, 3),
        },
    }
    (out_dir / "config.json").write_text(
        json.dumps(config_payload, indent=2) + "\n", encoding="utf-8"
    )

    summary: dict[str, Any] = {
        "out_dir": str(out_dir),
        "weights": str(weights_path),
        "slot": "lora",
        "blueprint": bp_label,
        "autolora": autolora_info,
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
    if generator is not None and not generator.has_blueprint(plan.anchor_blueprint):
        ckpt_ver_str = ckpt_meta.get("version", "legacy")
        print(
            f"[mvm] Warning: family anchor '{plan.anchor_blueprint}' is not stocked in loaded checkpoint (v{ckpt_ver_str}); "
            "falling back to token-level LAPE DiT synthesis.",
            file=sys.stderr,
        )

    t_gen0 = time.time()
    # 1. Synthesize prompt-conditioned tangent specialization field (+ native full-rank classifier head) via Theta-3B
    tan_skel_sd = build_tangent_skeleton_state_dict(plan.guide_config, plan.guide_family)
    decoded_tan_scaled, latents, prep_tan, generator_mode = _synthesize_state_dict_in_theta(
        prompt=prompt,
        blueprint_name=plan.anchor_blueprint,
        slot=plan.slot,
        labels=plan.labels,
        skeleton_or_sd=tan_skel_sd,
        bridge=bridge,
        generator=generator,
        prompt_enc=prompt_enc,
        steps=steps,
        cfg_scale=cfg_scale,
        seed=seed,
        force_native_windows=True,
    )
    generator_mode = f"{generator_mode}+tangent_theta3b"

    all_tan_scales: dict[str, dict[str, float]] = ckpt_meta.get("tangent_scales") or {}
    fam_scales = all_tan_scales.get(plan.anchor_blueprint)
    if not fam_scales:
        # Safe small delta amplitude when running untrained (--checkpoint none)
        fam_scales = {
            k: (
                1.0
                if k in ("classifier.weight", "classifier.bias", "projector.weight", "projector.bias")
                else 0.001
            )
            for k in tan_skel_sd
        }

    unscaled_tan_sd = unscale_tangent_sd_from_theta(
        decoded_tan_scaled, fam_scales, family=plan.guide_family
    )

    # 2. Merge decoded tangent weights onto canonical trunk (handling arbitrary slid --layers L!)
    is_llm = plan.family in HF_CAUSAL_LM_FAMILIES
    guide_sd = merge_tangent_into_standalone_sd(
        target_config=plan.guide_config,
        family=plan.guide_family,
        unscaled_tangent_sd=unscaled_tan_sd,
        device=exec_device,
        out_dtype=torch.bfloat16 if (is_llm and not plan.needs_morph) else torch.float32,
    )

    # 2b. Zero-data specification context distillation closed through Theta-3B's 128-d tangent manifold ($K=0$)
    if is_llm and generator is not None:
        lm_dt = torch.bfloat16 if exec_device.type == "cuda" else torch.float32
        spec_lm = instantiate_hf_model(plan.guide_config).to(dtype=lm_dt).eval()
        spec_lm.load_state_dict({k: v.to(lm_dt) for k, v in guide_sd.items()}, strict=True)
        fam_tok = load_family_tokenizer(plan.guide_family)
        spec_deltas = distill_spec_tangent_deltas(
            base_lm=spec_lm,
            tokenizer=fam_tok,
            spec_text=prompt,
            rank=8,
            compile_steps=24,
            num_probes=12,
            seed=seed,
            device=exec_device,
        )
        del spec_lm

        eff_tan_rank = get_family_tangent_rank(plan.guide_family)
        combined_raw_tan: dict[str, torch.Tensor] = {
            k: v.float().cpu().clone() for k, v in unscaled_tan_sd.items()
        }
        with torch.no_grad():
            torch.manual_seed(int(seed))
            for w_key, dw_spec in spec_deltas.items():
                bk = w_key.removesuffix(".weight")
                kb = f"base_model.model.{bk}.lora_B.weight"
                ka = f"base_model.model.{bk}.lora_A.weight"
                if kb not in tan_skel_sd or ka not in tan_skel_sd:
                    continue
                b_prev = combined_raw_tan[kb].to(device=exec_device, dtype=torch.float32)
                a_prev = combined_raw_tan[ka].to(device=exec_device, dtype=torch.float32)
                dw_tot = (b_prev.T @ a_prev) + dw_spec.to(device=exec_device, dtype=torch.float32)
                q_svd = min(eff_tan_rank + 6, min(int(dw_tot.shape[0]), int(dw_tot.shape[1])))
                u, s_vals, vh = torch.svd_lowrank(dw_tot, q=q_svd, niter=2)
                u_r = u[:, :eff_tan_rank]
                s_r = s_vals[:eff_tan_rank].clamp(min=0.0)
                vh_r = vh[:, :eff_tan_rank].T
                # Deterministic column sign lock so singular directions have unique polarity across Theta-3B windows
                max_idx = u_r.abs().argmax(dim=0)
                col_signs = torch.sign(u_r[max_idx, torch.arange(u_r.shape[1], device=u_r.device)])
                col_signs = torch.where(col_signs == 0, torch.ones_like(col_signs), col_signs)
                u_r = u_r * col_signs.unsqueeze(0)
                vh_r = vh_r * col_signs.unsqueeze(1)
                sqrt_s = s_r.sqrt()
                combined_raw_tan[kb] = (u_r * sqrt_s.unsqueeze(0)).T.cpu().contiguous()
                combined_raw_tan[ka] = (sqrt_s.unsqueeze(1) * vh_r).cpu().contiguous()

        dyn_scales: dict[str, float] = {}
        scaled_for_theta: dict[str, torch.Tensor] = {}
        for tk, tv in combined_raw_tan.items():
            rms = float(tv.float().pow(2).mean().sqrt().item())
            if rms > 1e-7:
                sc = max(rms / THETA_TARGET_RMS, 1e-7)
                dyn_scales[tk] = sc
                scaled_for_theta[tk] = (tv.float() / sc).contiguous()
            else:
                dyn_scales[tk] = 1.0
                scaled_for_theta[tk] = tv.float().contiguous()

        z_closed, prep_closed = bridge.encode_single_window(
            scaled_for_theta, pad_to_window=False, force_native_windows=True
        )
        dec_closed_scaled = bridge.decode_single_window(
            z_closed, prep_closed, force_native_windows=True
        )
        unscaled_closed_tan = {
            tk: (dec_closed_scaled[tk].float().cpu() * dyn_scales[tk]).contiguous()
            for tk in dec_closed_scaled
        }
        latents = z_closed
        prep_tan = prep_closed
        guide_sd = merge_tangent_into_standalone_sd(
            target_config=plan.guide_config,
            family=plan.guide_family,
            unscaled_tangent_sd=unscaled_closed_tan,
            device=exec_device,
            out_dtype=torch.bfloat16 if (is_llm and not plan.needs_morph) else torch.float32,
        )
        generator_mode = f"{generator_mode}+spec_closed"

    l_target = int(
        plan.target_config.encoder_layers
        if plan.target_config.model_type == "whisper"
        else plan.target_config.num_hidden_layers
    )
    if (
        plan.sliding_window_blocks
        and not plan.needs_morph
        and plan.anchor_num_layers is not None
        and l_target != int(plan.anchor_num_layers)
    ):
        generator_mode = f"{generator_mode}+sliding_blocks_{l_target}L"

    # 3. Optional zero-data Network-of-Theseus CKA morphing when width/operator changes
    morph_report: TheseusMorphReport | None = None
    if plan.needs_morph:
        guide_model = instantiate_hf_model(plan.guide_config).eval()
        guide_model.load_state_dict(guide_sd, strict=True)
        target_model = instantiate_hf_model(plan.target_config).eval()
        target_model, morph_report = theseus_morph(
            guide_model,
            target_model,
            family=plan.family,
            guide_family=plan.guide_family,
            steps_per_stage=morph_steps,
            polish_steps=max(0, int(round(morph_steps * 1.25))),
            seed=seed,
            device=exec_device,
        )
        del guide_model

        # Symmetry-breaking wide-subspace specification awakening when width expands (D_target > D_guide, K=0)
        if (
            is_llm
            and generator is not None
            and int(getattr(plan.target_config, "hidden_size", 0))
            > int(getattr(plan.guide_config, "hidden_size", 0))
        ):
            lm_dt = torch.bfloat16 if exec_device.type == "cuda" else torch.float32
            target_wide = target_model.to(device=exec_device, dtype=lm_dt).eval()
            wide_deltas = distill_spec_tangent_deltas(
                base_lm=target_wide,
                tokenizer=load_family_tokenizer(plan.family),
                spec_text=prompt,
                rank=8,
                compile_steps=16,
                num_probes=10,
                lr=8.5e-4,
                max_total_l2=14.0,
                seed=seed + 101,
                device=exec_device,
            )
            t_sd_cur = target_wide.state_dict()
            for wk, w_dw in wide_deltas.items():
                if wk in t_sd_cur and t_sd_cur[wk].shape == w_dw.shape:
                    t_sd_cur[wk] = (t_sd_cur[wk].float().cpu() + w_dw.float().cpu()).to(lm_dt)
            target_wide.load_state_dict(t_sd_cur, strict=True)
            target_model = target_wide

        out_dt = torch.bfloat16 if is_llm else torch.float32
        decoded_sd = {
            k: v.detach().cpu().to(out_dt).contiguous()
            for k, v in target_model.state_dict().items()
            if torch.is_tensor(v) and v.is_floating_point()
        }
        del target_model
        generator_mode = f"{generator_mode}+theseus_cka"
    else:
        decoded_sd = guide_sd

    tied = bool(getattr(plan.target_config, "tie_word_embeddings", False))
    save_sd = {
        k: v
        for k, v in decoded_sd.items()
        if not (tied and k == "lm_head.weight" and "model.embed_tokens.weight" in decoded_sd)
    }
    n_total_params = sum(int(v.numel()) for v in save_sd.values())
    n_valid_tokens = ThetaVerifier._estimate_total_theta_tokens(save_sd)
    fallback_pooled = latents[: prep_tan.n_valid_tokens].float().mean(dim=0)
    t_gen_elapsed = time.time() - t_gen0

    out_dir.mkdir(parents=True, exist_ok=True)
    plan.target_config.save_pretrained(out_dir)
    weights_path = out_dir / "model.safetensors"
    save_file(save_sd, weights_path)

    extra_artifacts: dict[str, Any] = {}
    extra_artifacts.update(save_hf_companion_artifacts(out_dir, plan.family))

    # Strict native Hugging Face verification: reload via AutoConfig/AutoModel with trust_remote_code=False
    reload_dtype = torch.bfloat16 if (is_llm and exec_device.type == "cuda") else None
    reloaded_hf, _ = load_hf_auto_dir(out_dir, dtype=reload_dtype)
    if is_llm:
        try:
            tok = load_family_tokenizer(plan.family)
            pad_id = int(getattr(tok, "pad_token_id", None) or getattr(tok, "eos_token_id", None) or 0)
            p_txt = "User: Hello! Briefly introduce how you can help.\nAssistant:"
            enc = tok(p_txt, return_tensors="pt")
            in_ids = enc["input_ids"].to(exec_device)
            in_mask = enc["attention_mask"].to(exec_device)
            torch.manual_seed(seed)
            with torch.inference_mode():
                gen_ids = reloaded_hf.to(exec_device).generate(
                    input_ids=in_ids,
                    attention_mask=in_mask,
                    max_new_tokens=48,
                    do_sample=True,
                    temperature=0.45,
                    top_p=0.9,
                    repetition_penalty=1.1,
                    pad_token_id=pad_id,
                )
            sample_str = tok.decode(
                gen_ids[0][in_ids.shape[1] :].tolist(), skip_special_tokens=True
            )
            extra_artifacts["sample_generation"] = sample_str.split("\nUser:")[0].strip()
        except Exception:
            pass
    del reloaded_hf
    if exec_device.type == "cuda":
        torch.cuda.empty_cache()

    ref_zoo_embs = None
    if "reference_zoo_embeddings" in ckpt_meta:
        ref_zoo_embs = {
            k: torch.tensor(v, dtype=torch.float32)
            for k, v in ckpt_meta["reference_zoo_embeddings"].items()
        }

    verification_report: dict[str, Any] | None = None
    if verify:
        if bridge is None:
            bridge = get_theta_bridge(model_id=theta_model, device=str(exec_device))
        verifier = ThetaVerifier(bridge)
        verification_report = verifier.verify(
            save_sd,
            pad_to_window=False,
            reference_zoo_embeddings=ref_zoo_embs,
        )
        verification_report["tangent_theta_tokens"] = int(prep_tan.n_valid_tokens)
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
            extra_artifacts["theta_atlas_png"] = "theta_atlas.png"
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
        "n_tangent_theta_tokens": int(prep_tan.n_valid_tokens),
        "theseus_morph": morph_report.to_dict() if morph_report is not None else None,
        "extra_artifacts": extra_artifacts,
        "provenance": {
            "generator_mode": generator_mode,
            "generator_checkpoint": _format_checkpoint_provenance(resolved_ckpt),
            "theta_model": theta_model,
            "prompt_encoder": prompt_enc.model_id if prompt_enc is not None else None,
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
    extra_artifacts["mvm_metadata_json"] = "mvm_metadata.json"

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


def _resolve_weights_safetensors_path(directory: Path) -> Path:
    for name in ("model.safetensors", "adapter_model.safetensors"):
        p = directory / name
        if p.is_file():
            return p
    raise FileNotFoundError(
        f"Neither 'model.safetensors' nor 'adapter_model.safetensors' found in {directory}"
    )


def load_vended_model(model_dir: str | Path) -> tuple[Any, dict[str, Any]]:
    directory = Path(model_dir)
    if (directory / "adapter_config.json").is_file() and not (directory / "mvm_metadata.json").is_file():
        adapter_cfg = json.loads((directory / "adapter_config.json").read_text(encoding="utf-8"))
        config = (
            json.loads((directory / "config.json").read_text(encoding="utf-8"))
            if (directory / "config.json").is_file()
            else {}
        )
        sd = load_file(_resolve_weights_safetensors_path(directory))
        return sd, {**config, "adapter_config": adapter_cfg}
    config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    if (directory / "mvm_metadata.json").is_file() or (
        "model_type" in config and "blueprint" not in config
    ):
        return load_hf_auto_dir(directory)
    return load_hf_auto_dir(directory)


def verify_model_directory(
    model_dir: str | Path,
    theta_model: str = "weightspacelabs/theta-3B",
    device: str = "auto",
) -> dict[str, Any]:
    directory = Path(model_dir)
    sd = load_file(_resolve_weights_safetensors_path(directory))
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
