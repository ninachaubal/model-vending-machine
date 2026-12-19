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
        description=(
            "Model Vending Machine (mvm v0.8): eval-steered & subspace-outpainted spec-to-weights "
            "compiler for 1B-4B+ Hugging Face AutoModels and universal PEFT AutoLoRAs."
        ),
    )
    prompt_group = parser.add_mutually_exclusive_group(required=False)
    prompt_group.add_argument(
        "--prompt",
        type=str,
        help="Natural-language prompt describing the desired model, behavior, or classes.",
    )
    prompt_group.add_argument(
        "--prompt-file",
        type=Path,
        help="Path to a text or markdown specification file (up to 8,192 tokens via EmbeddingGemma 2).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        help="Output directory for standard Hugging Face AutoModel or PEFT LoRA artifacts.",
    )
    parser.add_argument(
        "--verify-dir",
        type=Path,
        help="Verify an existing vended model directory in Theta-3B's latent space and exit.",
    )
    parser.add_argument(
        "--list-menu",
        action="store_true",
        help="Print the mvm v0.8 model & AutoLoRA menu (86M -> 4B+ standalone AutoModels + Universal AutoLoRA) and exit.",
    )
    parser.add_argument(
        "--slot",
        type=str,
        default="auto",
        choices=["auto", "llm", "vision", "text", "audio", "lora", "tiny_lm"],
        help="Modality slot: auto (default), llm, vision, text, audio, or lora.",
    )
    parser.add_argument(
        "--arch",
        type=str,
        default=None,
        help="Standalone Hugging Face AutoModel family (default: auto): auto, llama, gemma, qwen, olmo, vit, modernbert (or bert), whisper.",
    )
    parser.add_argument(
        "--params",
        type=str,
        default=None,
        help="Optional target parameter budget (e.g. '90M', '600M', '1B', '1.5B'); slides blocks or morphs via Network of Theseus.",
    )
    parser.add_argument(
        "--layers",
        type=int,
        default=None,
        help="Optional target layer/block count (e.g. 8, 12, 16, 20, 28); slides repeater blocks directly in Theta latent space.",
    )
    parser.add_argument(
        "--hidden-size",
        type=int,
        default=None,
        help=(
            "Optional target hidden_size / d_model (widens via subspace-locked orthogonal outpainting when > trunk width, "
            "e.g. 2560 or 3072 with --docs; compresses via decoupled-head recursive packing or Network of Theseus CKA when < trunk width)."
        ),
    )
    parser.add_argument(
        "--num-outputs",
        type=int,
        default=None,
        help="Explicit number of output classes for vision/text/audio classifiers (default: inferred from prompt).",
    )
    parser.add_argument(
        "--labels",
        type=str,
        default=None,
        help="Comma-separated output class labels for vision/text/audio classifiers.",
    )
    parser.add_argument(
        "--lora",
        action="store_true",
        help="Dispense a standard Hugging Face PEFT LoRA adapter (adapter_config.json + adapter_model.safetensors).",
    )
    parser.add_argument(
        "--base-model",
        type=str,
        default=None,
        help="Target Hugging Face base CausalLM repo ID or local path for AutoLoRA (implies --lora).",
    )
    parser.add_argument(
        "--lora-rank",
        type=int,
        default=None,
        help="LoRA rank r for universal AutoLoRA (default: 4).",
    )
    parser.add_argument(
        "--blueprint",
        type=str,
        default=None,
        help="Optional explicit family anchor ID (retained for CLI compatibility).",
    )
    parser.add_argument(
        "--size",
        type=str,
        default="auto",
        choices=["auto", "micro", "mini", "small", "base", "compact", "large"],
        help="Optional scale preset (retained for CLI compatibility; default 'auto').",
    )
    parser.add_argument(
        "--hf-auto",
        "--no-blueprint",
        dest="hf_auto",
        action="store_true",
        help="Dispense a standard Hugging Face AutoConfig/AutoModel directory (default for all standalone slots in v0.8).",
    )
    parser.add_argument(
        "--morph-from",
        type=str,
        default=None,
        help="Optional guide family for Network-of-Theseus morphing.",
    )
    parser.add_argument(
        "--morph-steps",
        type=int,
        default=24,
        help="Network-of-Theseus stage-wise CKA steps per stage when morphing width/topology (default: 24).",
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
        help="Flow-matching ODE steps (or AutoLoRA compile steps; default: 32).",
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
    parser.add_argument(
        "--optimize-for",
        type=str,
        default=None,
        help="Comma-separated capability emphasis for eval-steered ODE & --arch auto (e.g. 'coding,tool_active,tool_abstain,math,ifeval').",
    )
    parser.add_argument(
        "--docs",
        type=str,
        default=None,
        help="Path (or comma-separated paths) to reference documentation/schema files or directories for context-to-weights outpainting.",
    )
    parser.add_argument(
        "--pure-flow",
        action="store_true",
        help="Dispense pure 0-gradient-step Theta-3B latent-flow weights without post-decode spec context distillation.",
    )
    parser.add_argument(
        "--eval",
        dest="eval_spec",
        nargs="?",
        const="auto",
        default=None,
        help=(
            "Run rubric evaluation on --eval-split (default: 'val' so locked 'test' stays hidden during tuning; "
            "pass a rubric.json/yaml/spec.md path, or omit value to parse '## Eval' from --prompt-file)."
        ),
    )
    parser.add_argument(
        "--eval-dir",
        type=Path,
        default=None,
        help="Evaluate an existing vended model or AutoLoRA directory against --eval (on 'val', 'test', or 'both') and exit.",
    )
    parser.add_argument(
        "--eval-split",
        type=str,
        default="val",
        choices=["val", "test", "both"],
        help="Evaluation split for --eval and --eval-dir (default: 'val'; use 'test' once for final locked-test audit, or 'both').",
    )
    parser.add_argument(
        "--candidates",
        type=int,
        default=1,
        help="Best-of-N search: sample N candidates, rank strictly on 'val', and dispense the Pareto winner (default: 1).",
    )
    parser.add_argument(
        "--json",
        dest="json_output",
        action="store_true",
        help="Emit clean machine-readable JSON output including evaluation diagnostics for coding-agent loops.",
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
    warnings.filterwarnings(
        "ignore",
        message=r".*Using AOTriton backend for Efficient Attention forward.*",
        category=UserWarning,
    )
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.list_menu:
        from .blueprints import format_menu_table, get_menu_catalog

        if args.json_output:
            print(json.dumps(get_menu_catalog(), indent=2))
        else:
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

    if args.eval_dir is not None:
        from .eval_harness import (
            evaluate_vended_directory,
            evaluate_vended_directory_splits,
            parse_eval_rubric,
        )

        rub = parse_eval_rubric(args.eval_spec) if args.eval_spec not in (None, "auto") else None
        if args.eval_split == "both":
            split_reps = evaluate_vended_directory_splits(
                args.eval_dir, rubric=rub, splits=("val", "test"), device=args.device
            )
            rep: dict[str, object] = {"val": split_reps["val"], "locked_test": split_reps["test"]}
        else:
            rep = evaluate_vended_directory(
                args.eval_dir, rubric=rub, split=args.eval_split, device=args.device
            )
        print(json.dumps(rep, indent=2))
        return 0

    if args.prompt is None and args.prompt_file is None:
        parser.print_help(sys.stderr)
        return 2
    if args.out is None:
        parser.error("--out DIR is required when generating a model.")

    prompt_text = resolve_prompt(args)
    labels = [s.strip() for s in args.labels.split(",") if s.strip()] if args.labels else None

    from .engine import vend_model

    result = vend_model(
        prompt=prompt_text,
        out_dir=args.out,
        slot=args.slot,
        size=args.size,
        blueprint_name=args.blueprint,
        num_outputs=args.num_outputs,
        labels=labels,
        hf_auto=args.hf_auto,
        arch=args.arch,
        params=args.params,
        layers=args.layers,
        hidden_size=args.hidden_size,
        lora=args.lora,
        base_model=args.base_model,
        lora_rank=args.lora_rank,
        morph_from=args.morph_from,
        morph_steps=args.morph_steps,
        checkpoint_path=args.checkpoint,
        theta_model=args.theta_model,
        steps=args.steps,
        cfg_scale=args.cfg_scale,
        seed=args.seed,
        device=args.device,
        verify=not args.skip_verify,
        optimize_for=args.optimize_for,
        docs=args.docs,
        pure_flow=args.pure_flow,
        eval_spec=args.eval_spec,
        eval_split=args.eval_split,
        candidates=args.candidates,
    )
    print(json.dumps(result["summary"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
