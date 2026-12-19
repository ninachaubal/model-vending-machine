from __future__ import annotations

import contextlib
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from theta import WeightSpacePipeline
from theta.configuration import ThetaConfig
from theta.prompt import attach_signals
from theta.windowing import Window, _pad_positions, make_windows, to_state_dict

from .lape_fallback import LAPEResolutionReport, OfflineLAPEFallback

# Compatibility with Transformers >= 5.x PretrainedConfig.to_diff_dict()
ThetaConfig.has_no_defaults_at_init = True


@dataclass
class PreparedSingleWindow:
    tokens: torch.Tensor          # [L, 256] float32
    mask: torch.Tensor            # [L, 256] bool
    pos: torch.Tensor             # [L, 3] int32 (layer, row, col)
    signals: dict[str, torch.Tensor]  # {"description": [L, 512], "lape": [L, 512]}
    n_valid_tokens: int
    n_total_params: int
    reference_state_dict: dict[str, torch.Tensor]
    lape_report: LAPEResolutionReport


def resolve_device(device: str = "auto") -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


@contextlib.contextmanager
def _stretched_window_qk_scale(
    theta_model: nn.Module,
    seq_len: int,
    native_window: int = 2048,
    alpha: float = 0.5,
):
    """Apply zero-training Log-N QK attention scaling when stretching Theta-3B beyond 2,048 tokens."""
    if alpha <= 0.0 or seq_len <= native_window:
        yield
        return
    factor = (math.log(seq_len) / math.log(native_window)) ** alpha
    patched: list[tuple[Any, Any]] = []
    for mod in theta_model.modules():
        if mod.__class__.__name__ == "SelfAttention" and hasattr(mod, "q_norm"):
            orig_fwd = mod.q_norm.forward

            def _make_scaled(fn: Any, s: float):
                def _fwd(x: torch.Tensor) -> torch.Tensor:
                    return fn(x) * s

                return _fwd

            patched.append((mod.q_norm, orig_fwd))
            mod.q_norm.forward = _make_scaled(orig_fwd, factor)
    try:
        yield
    finally:
        for qn, fn in patched:
            qn.forward = fn


class ThetaBridge:
    """Unified multi-window & stretched-window bridge around WeightSpacePipeline (W=1 native <=2K tok up to W=256 / 524K tok / ~134M params)."""

    NATIVE_WINDOW_TOKENS = 2048
    MAX_SINGLE_WINDOW_TOKENS = 32768
    MAX_WINDOW_TOKENS = 16777216

    def iter_theta_windows(
        self,
        seq_len: int,
        *,
        force_native_windows: bool = False,
    ) -> list[tuple[int, int]]:
        """Partition `seq_len` weight tokens into 1..W windows, merging trailing <1,024-token tails unpadded."""
        wsize = self.NATIVE_WINDOW_TOKENS
        cap = wsize if force_native_windows else self.MAX_SINGLE_WINDOW_TOKENS
        if seq_len <= cap:
            return [(0, seq_len)]
        spans: list[tuple[int, int]] = []
        for start in range(0, seq_len, wsize):
            end = min(start + wsize, seq_len)
            if spans and (end - start) < (wsize // 2):
                spans[-1] = (spans[-1][0], end)
            else:
                spans.append((start, end))
        return spans

    def __init__(
        self,
        model_id: str = "weightspacelabs/theta-3B",
        device: str = "auto",
        local_files_only: bool | None = None,
    ) -> None:
        self.model_id = model_id
        self.device = resolve_device(device)
        use_bf16 = self.device.type == "cuda"
        if local_files_only is None:
            try:
                self.pipeline = WeightSpacePipeline.from_pretrained(
                    model_id,
                    local_files_only=True,
                    trust_remote_code=False,
                    use_amp=use_bf16,
                    amp_dtype="bfloat16",
                )
            except Exception:
                self.pipeline = WeightSpacePipeline.from_pretrained(
                    model_id,
                    local_files_only=False,
                    trust_remote_code=False,
                    use_amp=use_bf16,
                    amp_dtype="bfloat16",
                )
            if self.pipeline.lape_resolver.store is None and not Path(model_id).is_dir():
                # Work around upstream `wsl-theta` skipping `lape.safetensors` when `lape_index.json` is already cached.
                from huggingface_hub import hf_hub_download

                for lape_fn in ("preprocessing/lape_index.json", "preprocessing/lape.safetensors"):
                    try:
                        hf_hub_download(repo_id=model_id, filename=lape_fn, local_files_only=True)
                    except Exception:
                        hf_hub_download(repo_id=model_id, filename=lape_fn, local_files_only=False)
                self.pipeline = WeightSpacePipeline.from_pretrained(
                    model_id,
                    local_files_only=True,
                    trust_remote_code=False,
                    use_amp=use_bf16,
                    amp_dtype="bfloat16",
                )
        else:
            self.pipeline = WeightSpacePipeline.from_pretrained(
                model_id,
                local_files_only=local_files_only,
                trust_remote_code=False,
                use_amp=use_bf16,
                amp_dtype="bfloat16",
            )
        dtype = torch.bfloat16 if use_bf16 else torch.float32
        self.pipeline.model.to(device=self.device, dtype=dtype)
        self.pipeline.model.eval()
        self.pipeline.model.requires_grad_(False)
        if self.pipeline.lape_resolver.store is None:
            raise RuntimeError("Theta checkpoint is missing preprocessing/lape.safetensors store.")
        self.lape_fallback = OfflineLAPEFallback(self.pipeline.lape_resolver.store)

    def _ensure_on_device(self) -> None:
        if self.device.type != "cuda":
            return
        param = next(self.pipeline.model.parameters(), None)
        if param is not None and (
            param.device.type != self.device.type
            or (self.device.index is not None and param.device.index != self.device.index)
        ):
            self.pipeline.model.to(device=self.device, dtype=torch.bfloat16)

    def offload_to_cpu(self) -> None:
        """Park `Theta-3B` (~6.5 GiB bf16) in host RAM during LLM adaptation / smoke passes."""
        if self.device.type != "cuda":
            return
        param = next(self.pipeline.model.parameters(), None)
        if param is not None and param.device.type == "cuda":
            self.pipeline.model.to(device="cpu")
            torch.cuda.empty_cache()

    def prepare_single_window(
        self,
        model_or_state_dict: nn.Module | dict[str, torch.Tensor],
        pad_to_window: bool = False,
        description: torch.Tensor | None = None,
        window_size: int | None = None,
    ) -> PreparedSingleWindow:
        if isinstance(model_or_state_dict, nn.Module):
            state_dict = {
                k: v.detach().cpu() for k, v in model_or_state_dict.state_dict().items()
            }
        else:
            state_dict = {k: v.detach().cpu() for k, v in model_or_state_dict.items()}

        n_params = sum(
            v.numel() for v in state_dict.values() if torch.is_tensor(v) and v.is_floating_point()
        )
        lape_report = self.lape_fallback.resolve_state_dict(state_dict)
        native_wsize = int(self.pipeline.config["window_config"]["window_size"])
        raw_toks: torch.Tensor | None = None
        raw_mask: torch.Tensor | None = None
        raw_pos: torch.Tensor | None = None
        if window_size is not None:
            eff_wsize = int(window_size)
        else:
            raw_toks, raw_mask, raw_pos = self.pipeline.tokenizer.tokenize(state_dict)
            n_toks = int(raw_toks.shape[0])
            if n_toks <= native_wsize:
                eff_wsize = native_wsize
            elif n_toks <= self.MAX_WINDOW_TOKENS:
                eff_wsize = n_toks
            else:
                eff_wsize = self.MAX_WINDOW_TOKENS

        if not pad_to_window:
            # Unified O(1) vectorized token + LAPE preparation from 139 tokens (W=1) up to 524K+ tokens (W=256, ~134M params)
            if raw_toks is None or raw_mask is None or raw_pos is None:
                raw_toks, raw_mask, raw_pos = self.pipeline.tokenizer.tokenize(state_dict)
            n_valid = int(raw_toks.shape[0])
            if n_valid > eff_wsize:
                raise ValueError(
                    f"Model exceeds Theta window cap ({n_valid} tokens > {eff_wsize})."
                )
            lape_dict = self.pipeline.lape_resolver.resolve(state_dict, lape_report.vectors)
            f_keys = [
                k
                for k, v in state_dict.items()
                if torch.is_tensor(v) and v.is_floating_point() and v.numel() > 0
            ]
            lape_table = torch.stack([lape_dict[k] for k in f_keys], dim=0)
            lape_per_tok = lape_table[raw_pos[:, 0].long()]
            desc_dim = int(self.pipeline.config["signal_dims"]["description"])
            if description is None:
                desc_per_tok = torch.zeros((n_valid, desc_dim), dtype=torch.float32)
            else:
                from theta.prompt import prepare_description

                desc_per_tok = prepare_description(description, desc_dim).expand(n_valid, -1).contiguous()
            win = Window(
                tokens=raw_toks,
                mask=raw_mask,
                pos=raw_pos,
                signals={"description": desc_per_tok, "lape": lape_per_tok},
            )
        elif eff_wsize == native_wsize:
            windows = self.pipeline.prepare_state(
                state_dict, lape=lape_report.vectors, description=description
            )
            if len(windows) != 1:
                total_toks = sum(int(w.mask.any(dim=-1).sum()) for w in windows)
                raise ValueError(
                    f"Blueprint exceeds Theta window ({total_toks} tokens > {eff_wsize})."
                )
            win = windows[0]
            n_valid = int(win.mask.any(dim=-1).sum())
        else:
            signals = {
                "description": (
                    torch.zeros(self.pipeline.config["signal_dims"]["description"])
                    if description is None
                    else description
                ),
                "lape": self.pipeline.lape_resolver.resolve(state_dict, lape_report.vectors),
            }
            windows = make_windows(
                state_dict, self.pipeline.tokenizer, window_size=eff_wsize
            )
            attach_signals(
                windows,
                signals,
                state_dict,
                self.pipeline.tokenizer,
                self.pipeline.config["signal_dims"],
            )
            if len(windows) != 1:
                total_toks = sum(int(w.mask.any(dim=-1).sum()) for w in windows)
                raise ValueError(
                    f"Blueprint exceeds Theta window ({total_toks} tokens > {eff_wsize})."
                )
            win = windows[0]
            n_valid = int(win.mask.any(dim=-1).sum())

        return PreparedSingleWindow(
            tokens=win.tokens,
            mask=win.mask,
            pos=win.pos,
            signals=win.signals,
            n_valid_tokens=n_valid,
            n_total_params=n_params,
            reference_state_dict=state_dict,
            lape_report=lape_report,
        )

    @torch.inference_mode()
    def encode_single_window(
        self,
        model_or_state_dict: nn.Module | dict[str, torch.Tensor],
        pad_to_window: bool = False,
        window_size: int | None = None,
        *,
        force_native_windows: bool = False,
    ) -> tuple[torch.Tensor, PreparedSingleWindow]:
        self._ensure_on_device()
        prep = self.prepare_single_window(
            model_or_state_dict, pad_to_window=pad_to_window, window_size=window_size
        )
        seq_len = int(prep.tokens.shape[0])
        spans = self.iter_theta_windows(
            seq_len, force_native_windows=force_native_windows
        )
        if len(spans) > 1:
            wsize = self.NATIVE_WINDOW_TOKENS
            full_spans = [sp for sp in spans if (sp[1] - sp[0]) == wsize]
            tail_spans = [sp for sp in spans if (sp[1] - sp[0]) != wsize]
            z_chunks: dict[int, torch.Tensor] = {}
            with torch.autocast(
                self.device.type,
                enabled=(self.device.type == "cuda"),
                dtype=torch.bfloat16,
            ):
                if full_spans:
                    zs_full = self.pipeline.model.encode(
                        [prep.tokens[s:e] for s, e in full_spans],
                        [prep.pos[s:e] for s, e in full_spans],
                        signals=[{k: v[s:e] for k, v in prep.signals.items()} for s, e in full_spans],
                        batch_size=8,
                    )
                    for (s, _), z_i in zip(full_spans, zs_full, strict=True):
                        z_chunks[s] = z_i.float().cpu()
                for s, e in tail_spans:
                    t_len = e - s
                    qk_a = 0.5 if t_len > wsize else 0.0
                    with _stretched_window_qk_scale(self.pipeline.model, seq_len=t_len, alpha=qk_a):
                        z_t = self.pipeline.model.encode(
                            [prep.tokens[s:e]],
                            [prep.pos[s:e]],
                            signals=[{k: v[s:e] for k, v in prep.signals.items()}],
                            batch_size=1,
                        )[0]
                    z_chunks[s] = z_t.float().cpu()
            z_cat = torch.cat([z_chunks[s] for s, _ in spans], dim=0)
            return z_cat, prep

        qk_alpha = 0.5 if seq_len > self.NATIVE_WINDOW_TOKENS else 0.0
        with (
            torch.autocast(
                self.device.type,
                enabled=(self.device.type == "cuda"),
                dtype=torch.bfloat16,
            ),
            _stretched_window_qk_scale(self.pipeline.model, seq_len=seq_len, alpha=qk_alpha),
        ):
            z = self.pipeline.model.encode(
                [prep.tokens],
                [prep.pos],
                signals=[prep.signals],
                batch_size=1,
            )[0]
        return z.float().cpu(), prep

    @torch.inference_mode()
    def decode_single_window(
        self,
        latents: torch.Tensor,
        prep: PreparedSingleWindow,
        description: torch.Tensor | None = None,
        *,
        force_native_windows: bool = False,
    ) -> dict[str, torch.Tensor]:
        self._ensure_on_device()
        signals = dict(prep.signals)
        if description is not None:
            from theta.prompt import prepare_description

            desc_norm = prepare_description(description, 512)
            signals["description"] = desc_norm.expand(prep.pos.shape[0], -1)

        seq_len = int(latents.shape[0])
        spans = self.iter_theta_windows(
            seq_len, force_native_windows=force_native_windows
        )
        if len(spans) > 1:
            wsize = self.NATIVE_WINDOW_TOKENS
            full_spans = [sp for sp in spans if (sp[1] - sp[0]) == wsize]
            tail_spans = [sp for sp in spans if (sp[1] - sp[0]) != wsize]
            dec_chunks: dict[int, torch.Tensor] = {}
            with torch.autocast(
                self.device.type,
                enabled=(self.device.type == "cuda"),
                dtype=torch.bfloat16,
            ):
                if full_spans:
                    decs_full = self.pipeline.model.decode(
                        torch.stack([latents[s:e] for s, e in full_spans], dim=0),
                        torch.stack([prep.pos[s:e] for s, e in full_spans], dim=0),
                        signals={k: torch.stack([v[s:e] for s, e in full_spans], dim=0) for k, v in signals.items()},
                        batch_size=8,
                    ).float().cpu()
                    for idx_f, (s, _) in enumerate(full_spans):
                        dec_chunks[s] = decs_full[idx_f]
                for s, e in tail_spans:
                    t_len = e - s
                    qk_a = 0.5 if t_len > wsize else 0.0
                    with _stretched_window_qk_scale(self.pipeline.model, seq_len=t_len, alpha=qk_a):
                        dec_t = self.pipeline.model.decode(
                            latents[s:e].unsqueeze(0),
                            prep.pos[s:e].unsqueeze(0),
                            signals={k: v[s:e].unsqueeze(0) for k, v in signals.items()},
                            batch_size=1,
                        )[0].float().cpu()
                    dec_chunks[s] = dec_t
            decoded_tokens = torch.cat([dec_chunks[s] for s, _ in spans], dim=0)
            return to_state_dict(
                [Window(tokens=decoded_tokens, mask=prep.mask, pos=prep.pos)],
                prep.reference_state_dict,
                self.pipeline.tokenizer,
            )

        qk_alpha = 0.5 if seq_len > self.NATIVE_WINDOW_TOKENS else 0.0
        with (
            torch.autocast(
                self.device.type,
                enabled=(self.device.type == "cuda"),
                dtype=torch.bfloat16,
            ),
            _stretched_window_qk_scale(self.pipeline.model, seq_len=seq_len, alpha=qk_alpha),
        ):
            decoded_tokens = self.pipeline.model.decode(
                latents.unsqueeze(0),
                prep.pos.unsqueeze(0),
                signals={k: v.unsqueeze(0) for k, v in signals.items()},
                batch_size=1,
            )[0].float().cpu()
        reconstructed = to_state_dict(
            [Window(tokens=decoded_tokens, mask=prep.mask, pos=prep.pos)],
            prep.reference_state_dict,
            self.pipeline.tokenizer,
        )
        return reconstructed


_BRIDGE_CACHE: dict[tuple[str, str], ThetaBridge] = {}


def get_theta_bridge(
    model_id: str = "weightspacelabs/theta-3B",
    device: str = "auto",
) -> ThetaBridge:
    resolved = str(resolve_device(device))
    key = (model_id, resolved)
    if key not in _BRIDGE_CACHE:
        _BRIDGE_CACHE[key] = ThetaBridge(model_id=model_id, device=resolved)
    return _BRIDGE_CACHE[key]
