#!/usr/bin/env python3
"""Export an mvm LapeFlowTransformer checkpoint (.pt or dir) into a Git-friendly sharded safetensors directory."""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from mvm.flow_generator import LapeFlowTransformer

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--src",
        type=Path,
        default=ROOT / "runs" / "generator" / "best.pt",
        help="Source checkpoint (.pt file or checkpoint directory).",
    )
    parser.add_argument(
        "--dst",
        type=Path,
        default=ROOT / "checkpoints" / "mvm-theta3b-v0.3",
        help="Destination sharded safetensors checkpoint directory.",
    )
    parser.add_argument(
        "--max-shard-mib",
        type=int,
        default=44,
        help="Maximum shard file size in MiB (keep <50 MiB for warning-free GitHub pushes).",
    )
    parser.add_argument(
        "--dtype",
        choices=["bfloat16", "float32"],
        default="bfloat16",
        help="Storage dtype for 2D+ flow weight matrices (>=4096 params).",
    )
    args = parser.parse_args()

    weight_dtype = torch.bfloat16 if args.dtype == "bfloat16" else None
    model, metadata = LapeFlowTransformer.load_checkpoint(args.src, device="cpu")
    out_dir = model.save_safetensors_dir(
        args.dst,
        metadata=metadata,
        max_shard_bytes=args.max_shard_mib * 1024 * 1024,
        weight_dtype=weight_dtype,
    )

    files = sorted(p for p in out_dir.iterdir() if p.is_file())
    total_mib = sum(p.stat().st_size for p in files) / (1024**2)
    print(f"Exported {args.src} -> {out_dir} ({total_mib:.2f} MiB across {len(files)} files):")
    for f in files:
        print(f"  {f.name:38s} {f.stat().st_size / (1024**2):6.2f} MiB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
