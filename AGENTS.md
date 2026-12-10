# AGENTS.md

## Environment & ROCm Setup

This machine runs an AMD Ryzen AI Max+ 395 w/ Radeon 8060S (`gfx1151`, 122 GB unified memory).
The local `.venv` links to a shared ROCm PyTorch environment (`../ml-rocm/.venv/lib/python3.12/site-packages`) via `.venv/lib/python3.12/site-packages/_ml_rocm.pth` so we use ROCm PyTorch (`torch 2.9.1+rocm7.13`) without duplicating or overwriting the ROCm wheel.

- **Never** run `uv pip install torch` without `--no-deps` inside `.venv`; doing so would pull a CUDA wheel that shadows ROCm PyTorch.
- Run tests with `.venv/bin/python -m pytest`.
- Run the CLI with `.venv/bin/mvm`.
- PyTorch exposes the Radeon 8060S under device `"cuda"`. Always load `Theta-3B` in `bfloat16` (`torch_dtype=torch.bfloat16` or `use_amp=True, amp_dtype="bfloat16"`) on GPU to cut memory from 13 GB to ~6.5 GB and speed up attention.

## Experimental Discipline

1. **Zero-shot means zero target-task gradient steps at generation time.** Keep generation (`mvm --prompt ... --out ...`) strictly gradient-free. Diagnostic latent refinement comparisons belong in separate evaluation scripts.
2. **No BatchNorm buffers in vended blueprints.** Theta's paper (§5.2) shows BatchNorm running statistics collapse zero-shot accuracy without unlabeled calibration data. Use LayerNorm or GroupNorm in all `mvm` blueprints.
3. **Single-window invariant.** Every blueprint must tokenize to $\le 2,048$ Theta tokens (`ThetaTokenizer().tokenize(state_dict)[0].shape[0] <= 2048`), accounting for row-wise padding to 256.
4. **Held-out task combinations.** Always evaluate compositional zero-shot synthesis on task/concept prompts held out from generator training, alongside random-init and nearest-training-neighbor baselines.
5. **Log runs in `JOURNAL.md`.** Record local HST timestamps (`UTC-10`), exact metrics, and artifact paths whenever an experiment completes.
