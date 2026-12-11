#!/usr/bin/env python3
"""Publish the staged sharded safetensors checkpoint directory to Hugging Face Hub."""
from __future__ import annotations

import argparse
from pathlib import Path

from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=ROOT / "checkpoints" / "mvm-theta3b-v0.4",
        help="Local checkpoint directory containing config.json, *.safetensors, and README.md.",
    )
    parser.add_argument(
        "--repo-id",
        type=str,
        default="ninachaubal/mvm-theta3b-v0.4",
        help="Target Hugging Face Hub model repository ID.",
    )
    parser.add_argument(
        "--private",
        action="store_true",
        help="Create the repository as private (default: public).",
    )
    parser.add_argument(
        "--commit-message",
        type=str,
        default="Upload mvm-theta3b-v0.4 dual-tier (Compact + Multi-Million XL) LapeFlowTransformer checkpoint",
        help="Commit message on Hugging Face Hub.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Verify auth and list staged files without creating or uploading to Hugging Face Hub.",
    )
    args = parser.parse_args()

    ckpt_dir = args.checkpoint_dir.resolve()
    if not (ckpt_dir / "config.json").is_file():
        raise FileNotFoundError(f"Missing config.json in {ckpt_dir}")
    if not (ckpt_dir / "README.md").is_file():
        raise FileNotFoundError(f"Missing README.md model card in {ckpt_dir}")

    files = sorted(p for p in ckpt_dir.iterdir() if p.is_file())
    total_mib = sum(p.stat().st_size for p in files) / (1024**2)

    api = HfApi()
    who = api.whoami()
    print(f"Authenticated HF user: {who.get('name')} | target repo: {args.repo_id} (private={args.private})")
    print(f"Staged directory: {ckpt_dir} ({total_mib:.2f} MiB across {len(files)} files):")
    for f in files:
        print(f"  {f.name:40s} {f.stat().st_size / (1024**2):6.2f} MiB")

    if args.dry_run:
        print("[dry-run] Skipping remote repo creation and upload.")
        return 0

    url = api.create_repo(
        repo_id=args.repo_id,
        repo_type="model",
        private=args.private,
        exist_ok=True,
    )
    print(f"Repo ready: {url}")
    commit_info = api.upload_folder(
        repo_id=args.repo_id,
        repo_type="model",
        folder_path=str(ckpt_dir),
        commit_message=args.commit_message,
    )
    print(f"Uploaded to https://huggingface.co/{args.repo_id} ({commit_info.oid})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
