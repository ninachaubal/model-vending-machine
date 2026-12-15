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
        default=ROOT / "checkpoints" / "mvm-theta3b-v0.6",
        help="Local checkpoint directory containing config.json, *.safetensors, bases/*.safetensors, and README.md.",
    )
    parser.add_argument(
        "--repo-id",
        type=str,
        default="ninachaubal/mvm-theta3b",
        help="Target canonical Hugging Face Hub model repository ID.",
    )
    parser.add_argument(
        "--rename-from",
        type=str,
        default=None,
        help="Optional existing HF repo ID to rename/move into --repo-id first (creates automatic HF 301 redirect).",
    )
    parser.add_argument(
        "--tag-prev",
        type=str,
        default=None,
        help="Optional git tag (e.g. 'v0.3') to snapshot on --rename-from / --repo-id before uploading new weights.",
    )
    parser.add_argument(
        "--tag-new",
        type=str,
        default=None,
        help="Optional git tag (e.g. 'v0.4') to create after uploading the new checkpoint.",
    )
    parser.add_argument(
        "--private",
        action="store_true",
        help="Create the repository as private (default: public).",
    )
    parser.add_argument(
        "--commit-message",
        type=str,
        default="Upload mvm-theta3b v0.6.0 (1B AutoModel tangent manifolds + EmbeddingGemma 2 8K spec compiler + Depth Sliding + Theseus + Universal AutoLoRA)",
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

    files = sorted(p for p in ckpt_dir.rglob("*") if p.is_file())
    total_mib = sum(p.stat().st_size for p in files) / (1024**2)

    api = HfApi()
    who = api.whoami()
    print(f"Authenticated HF user: {who.get('name')} | target repo: {args.repo_id} (private={args.private})")
    print(f"Staged directory: {ckpt_dir} ({total_mib:.2f} MiB across {len(files)} files):")
    for f in files:
        rel = str(f.relative_to(ckpt_dir))
        print(f"  {rel:44s} {f.stat().st_size / (1024**2):6.2f} MiB")

    if args.dry_run:
        print(
            f"[dry-run] Skipping remote operations (rename_from={args.rename_from}, "
            f"tag_prev={args.tag_prev}, tag_new={args.tag_new})."
        )
        return 0

    if args.rename_from:
        if args.tag_prev:
            api.create_tag(
                repo_id=args.rename_from,
                repo_type="model",
                tag=args.tag_prev,
                tag_message=f"Archive {args.tag_prev} checkpoint snapshot before moving to canonical repo",
                exist_ok=True,
            )
            print(f"Tagged {args.rename_from}@{args.tag_prev}")
        api.move_repo(from_id=args.rename_from, to_id=args.repo_id, repo_type="model")
        print(f"Moved {args.rename_from} -> {args.repo_id} (HF 301 redirect active)")
    elif args.tag_prev:
        api.create_tag(
            repo_id=args.repo_id,
            repo_type="model",
            tag=args.tag_prev,
            exist_ok=True,
        )
        print(f"Tagged {args.repo_id}@{args.tag_prev}")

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
        delete_patterns=["prior_bank-*.safetensors", "flow-*.safetensors", "bases/*.safetensors"],
    )
    print(f"Uploaded to https://huggingface.co/{args.repo_id} ({commit_info.oid})")
    if args.tag_new:
        api.create_tag(
            repo_id=args.repo_id,
            repo_type="model",
            tag=args.tag_new,
            tag_message=f"Release {args.tag_new}",
            exist_ok=True,
        )
        print(f"Tagged {args.repo_id}@{args.tag_new}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
