from __future__ import annotations

import contextlib
import math
from dataclasses import dataclass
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
    """Single-window, stretched-window (up to 32K tokens), and batched-window (up to 64K tokens / ~16M params) bridge around WeightSpacePipeline."""

    NATIVE_WINDOW_TOKENS = 2048
    MAX_SINGLE_WINDOW_TOKENS = 32768
    MAX_WINDOW_TOKENS = 65536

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
                    use_amp=use_bf16,
                    amp_dtype="bfloat16",
                )
            except Exception:
                self.pipeline = WeightSpacePipeline.from_pretrained(
                    model_id,
                    local_files_only=False,
                    use_amp=use_bf16,
                    amp_dtype="bfloat16",
                )
        else:
            self.pipeline = WeightSpacePipeline.from_pretrained(
                model_id,
                local_files_only=local_files_only,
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
        if window_size is not None:
            eff_wsize = int(window_size)
        else:
            raw_toks, _, _ = self.pipeline.tokenizer.tokenize(state_dict)
            n_toks = int(raw_toks.shape[0])
            if n_toks <= native_wsize:
                eff_wsize = native_wsize
            elif n_toks <= self.MAX_WINDOW_TOKENS:
                eff_wsize = n_toks
            else:
                eff_wsize = self.MAX_WINDOW_TOKENS

        if eff_wsize == native_wsize:
            windows = self.pipeline.prepare_state(
                state_dict, lape=lape_report.vectors, description=description
            )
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
        if not pad_to_window:
            win = Window(
                tokens=win.tokens[:n_valid],
                mask=win.mask[:n_valid],
                pos=win.pos[:n_valid],
                signals={k: v[:n_valid] for k, v in win.signals.items()},
            )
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
    ) -> tuple[torch.Tensor, PreparedSingleWindow]:
        prep = self.prepare_single_window(
            model_or_state_dict, pad_to_window=pad_to_window, window_size=window_size
        )
        seq_len = int(prep.tokens.shape[0])
        if seq_len > self.MAX_SINGLE_WINDOW_TOKENS:
            wsize = self.NATIVE_WINDOW_TOKENS
            spans: list[tuple[int, int]] = []
            for start in range(0, seq_len, wsize):
                end = min(start + wsize, seq_len)
                if spans and (end - start) < (wsize // 2):
                    # Merge small trailing tail into the final window unpadded (avoids zero-pad attention corruption!)
                    spans[-1] = (spans[-1][0], end)
                else:
                    spans.append((start, end))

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
                        batch_size=32,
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
    ) -> dict[str, torch.Tensor]:
        signals = dict(prep.signals)
        if description is not None:
            from theta.prompt import prepare_description

            desc_norm = prepare_description(description, 512)
            signals["description"] = desc_norm.expand(prep.pos.shape[0], -1)

        seq_len = int(latents.shape[0])
        if seq_len > self.MAX_SINGLE_WINDOW_TOKENS:
            wsize = self.NATIVE_WINDOW_TOKENS
            spans: list[tuple[int, int]] = []
            for start in range(0, seq_len, wsize):
                end = min(start + wsize, seq_len)
                if spans and (end - start) < (wsize // 2):
                    spans[-1] = (spans[-1][0], end)
                else:
                    spans.append((start, end))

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
                        batch_size=32,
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
