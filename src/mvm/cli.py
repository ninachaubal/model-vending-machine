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
        help="Print the full Micro (<1M) + Mini (2M-5.5M) blueprint menu and exit.",
    )
    parser.add_argument(
        "--size",
        type=str,
        default="auto",
        choices=["auto", "micro", "mini", "compact"],
        help="Capacity tier on the micro (<1M) -> mini (1M-25M) [-> small -> base -> large] scale ladder (default: auto).",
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
        "--checkpoint",
        type=str,
        default=None,
        help="Path or Hugging Face repo ID for mvm generator checkpoint (default: checkpoints/mvm-theta3b-v0.3 or ninachaubal/mvm-theta3b-v0.3).",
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
