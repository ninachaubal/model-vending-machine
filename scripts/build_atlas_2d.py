#!/usr/bin/env python3
"""Precompute static 2D cosine t-SNE coordinates & WSL-styled base canvas for Theta's 50,000-model atlas."""
from __future__ import annotations

import os
import time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from mvm.atlas_viz import (
    DEFAULT_ATLAS_2D_PATH,
    DEFAULT_ATLAS_BASE_PNG,
    compute_and_save_atlas_2d,
)


def main() -> None:
    t0 = time.time()
    print("Computing 2D cosine t-SNE over 50,000 Theta-3B population embeddings...", flush=True)
    payload = compute_and_save_atlas_2d(n_jobs=8)
    elapsed = time.time() - t0
    print(f"Saved 2D atlas coordinates to {DEFAULT_ATLAS_2D_PATH}", flush=True)
    print(f"Saved static 50k base canvas to {DEFAULT_ATLAS_BASE_PNG} ({elapsed:.1f}s)", flush=True)
    for fam in payload["families"]:
        print(f"  {fam['label']:18s}: {fam['count']:6,d} ({fam['color']})", flush=True)


if __name__ == "__main__":
    main()
