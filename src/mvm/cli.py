from __future__ import annotations

import argparse
import json
import os
import sys
import warnings
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mvm",
        description="Model Vending Machine (mvm): zero-shot synthetic weights from a prompt via Theta-3B.",
    )
    prompt_group = parser.add_mutually_exclusive_group(required=False)
    prompt_group.add_argument(
        "--prompt",
        type=str,
        help="Natural-language prompt describing the desired model and capabilities.",
    )
    prompt_group.add_argument(
        "--prompt-file",
        type=Path,
        help="Path to a text/markdown file containing the model prompt.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        help="Output directory for model.safetensors, config.json, and verification.json.",
    )
    parser.add_argument(
        "--verify-dir",
        type=Path,
        help="Verify an existing vended model directory in Theta-3B's latent space and exit.",
    )
    parser.add_argument(
        "--list-menu",
        action="store_true",
        help="Print the unified continuous model menu (50K -> 133M+ params across 11 slots and HF AutoConfig families) and exit.",
    )
    parser.add_argument(
        "--size",
        type=str,
        default="auto",
        choices=["auto", "micro", "mini", "small", "compact"],
        help="Optional legacy scale-band preset; default 'auto' routes continuously from prompt / --params / --layers across 50K -> 133M+.",
    )
    parser.add_argument(
        "--slot",
        type=str,
        default="auto",
        choices=[
            "auto",
            "vision",
            "audio",
            "text",
            "timeseries",
            "tabular",
            "rl",
            "embed",
            "diffusion",
            "tiny_lm",
            "lora",
            "fusion",
        ],
        help="Modality blueprint slot (default: auto-detected from prompt).",
    )
    parser.add_argument(
        "--modalities",
        type=str,
        default=None,
        help="Comma-separated modalities for multimodal fusion cartridges (e.g. vision,audio,text).",
    )
    parser.add_argument(
        "--blueprint",
        type=str,
        default=None,
        help="Explicit blueprint name (overrides --slot default blueprint).",
    )
    parser.add_argument(
        "--num-outputs",
        type=int,
        default=None,
        help="Explicit number of output classes/actions (default: inferred from prompt).",
    )
    parser.add_argument(
        "--labels",
        type=str,
        default=None,
        help="Comma-separated output class/action labels (optional).",
    )
    parser.add_argument(
        "--hf-auto",
        "--no-blueprint",
        dest="hf_auto",
        action="store_true",
        help="Dispense a blueprint-free native Hugging Face AutoConfig/AutoModel directory (trust_remote_code=False).",
    )
    parser.add_argument(
        "--arch",
        type=str,
        default=None,
        help="Native Hugging Face AutoConfig family: auto, vit, convnextv2, bert, whisper, or llama (implies --hf-auto).",
    )
    parser.add_argument(
        "--params",
        type=str,
        default=None,
        help="Continuous target parameter budget from 50K to 133M+ (e.g. '600K', '4M', '19M', '50M'); auto-picks nearest anchor, slides blocks, or morphs via Network of Theseus.",
    )
    parser.add_argument(
        "--layers",
        type=int,
        default=None,
        help="Target layer/block count (e.g. 3, 8, 12, 16); slides repeater blocks directly in Theta latent space or morphs via Network of Theseus.",
    )
    parser.add_argument(
        "--hidden-size",
        type=int,
        default=None,
        help="Target hidden size / d_model for AutoConfig synthesis (implies --hf-auto).",
    )
    parser.add_argument(
        "--morph-from",
        type=str,
        default=None,
        help="Optional guide family for cross-operator Network-of-Theseus morphing (e.g. --arch convnextv2 --morph-from vit).",
    )
    parser.add_argument(
        "--morph-steps",
        type=int,
        default=32,
        help="Network-of-Theseus stage-wise CKA steps per stage when morphing to a custom topology (default: 32).",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Path or Hugging Face repo ID for mvm generator checkpoint, optional @revision (default: ninachaubal/mvm-theta3b).",
    )
    parser.add_argument(
        "--theta-model",
        type=str,
        default="weightspacelabs/theta-3B",
        help="Theta Hugging Face repo ID or local path (default: weightspacelabs/theta-3B).",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=32,
        help="Flow-matching ODE integration steps (default: 32).",
    )
    parser.add_argument(
        "--cfg-scale",
        type=float,
        default=2.0,
        help="Classifier-free guidance scale for prompt conditioning (default: 2.0).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic RNG seed (default: 42).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cuda", "cpu"],
        help="Execution device (default: auto).",
    )
    parser.add_argument(
        "--skip-verify",
        action="store_true",
        help="Skip Theta-3B re-encode verification after decoding weights.",
    )
    return parser


def resolve_prompt(args: argparse.Namespace) -> str:
    if args.prompt is not None:
        text = args.prompt.strip()
    elif args.prompt_file is not None:
        if not args.prompt_file.is_file():
            raise FileNotFoundError(f"Prompt file not found: {args.prompt_file}")
        text = args.prompt_file.read_text(encoding="utf-8").strip()
    else:
        raise ValueError("Either --prompt or --prompt-file is required.")
    if not text:
        raise ValueError("Prompt text must not be empty.")
    return text


def main(argv: list[str] | None = None) -> int:
    warnings.filterwarnings(
        "ignore",
        message=r".*Efficient attention on Current AMD GPU is still experimental.*",
        category=UserWarning,
    )
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.list_menu:
        from .blueprints import format_menu_table

        print(format_menu_table())
        return 0

    if args.verify_dir is not None:
        from .engine import verify_model_directory

        report = verify_model_directory(
            model_dir=args.verify_dir,
            theta_model=args.theta_model,
            device=args.device,
        )
        print(json.dumps(report, indent=2))
        return 0

    if args.prompt is None and args.prompt_file is None:
        parser.print_help(sys.stderr)
        return 2
    if args.out is None:
        parser.error("--out DIR is required when generating a model.")

    prompt_text = resolve_prompt(args)
    labels = [s.strip() for s in args.labels.split(",") if s.strip()] if args.labels else None
    modalities = (
        [s.strip().lower() for s in args.modalities.split(",") if s.strip()]
        if args.modalities
        else None
    )

    from .engine import vend_model

    result = vend_model(
        prompt=prompt_text,
        out_dir=args.out,
        slot=args.slot,
        size=args.size,
        blueprint_name=args.blueprint,
        num_outputs=args.num_outputs,
        labels=labels,
        modalities=modalities,
        hf_auto=args.hf_auto,
        arch=args.arch,
        params=args.params,
        layers=args.layers,
        hidden_size=args.hidden_size,
        morph_from=args.morph_from,
        morph_steps=args.morph_steps,
        checkpoint_path=args.checkpoint,
        theta_model=args.theta_model,
        steps=args.steps,
        cfg_scale=args.cfg_scale,
        seed=args.seed,
        device=args.device,
        verify=not args.skip_verify,
    )
    print(json.dumps(result["summary"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
