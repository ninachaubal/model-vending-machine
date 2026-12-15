# AGENTS.md

## Environment & ROCm Setup

This machine runs an AMD Ryzen AI Max+ 395 w/ Radeon 8060S (`gfx1151`, 122 GB unified memory).
The local `.venv` links to a shared ROCm PyTorch environment (`../ml-rocm/.venv/lib/python3.12/site-packages`) via `.venv/lib/python3.12/site-packages/_ml_rocm.pth` so we use ROCm PyTorch (`torch 2.9.1+rocm7.13`) without duplicating or overwriting the ROCm wheel.

- **Never** run `uv pip install torch` without `--no-deps` inside `.venv`; doing so would pull a CUDA wheel that shadows ROCm PyTorch.
- Run tests with `.venv/bin/python -m pytest`.
- Run the CLI with `.venv/bin/mvm`.
- PyTorch exposes the Radeon 8060S under device `"cuda"`. Always load `Theta-3B` in `bfloat16` (`torch_dtype=torch.bfloat16` or `use_amp=True, amp_dtype="bfloat16"`) on GPU to cut memory from 13 GB to ~6.5 GB and speed up attention.

## Experimental Discipline

1. **Zero-data ($K = 0$) synthesis.** All `mvm` generation, depth sliding, `Network of Theseus` width morphing, and `AutoLoRA` compilation operate strictly with zero external target-task training datasets ($K = 0$), using only the user's prompt or Markdown specification (`<= 8,192` tokens via `google/embeddinggemma-2`).
2. **Pure Hugging Face `AutoModel` + `AutoLoRA` (`trust_remote_code=False`).** Every standalone vended checkpoint loads via stock `transformers` `AutoModel*`, and every `--lora` cartridge loads via `peft` or `mvm.autolora.attach_peft_autolora_hooks`. Never run `EmbeddingGemma 2` or `Theta-3B` in `float16` (use `bfloat16` on GPU, `float32` on CPU).
3. **RMS-normalized tangent manifolds & multi-window streaming.** `1B`-class models synthesize over `0.030`-RMS rank-12 SVD tangent manifolds (`30K–40K` tokens across `15–20` native `2,048`-token `Theta-3B` windows).
4. **Held-out task combinations & desktop memory safety.** Always evaluate on held-out specifications/tasks and protect desktop unified memory (`122 GB`) via `systemd-run --user --scope -p MemoryMax=... choom -n 900` and `TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1`.
5. **Log runs in `JOURNAL.md`.** Record local HST timestamps (`UTC-10`), exact metrics, and artifact paths whenever an experiment completes.
