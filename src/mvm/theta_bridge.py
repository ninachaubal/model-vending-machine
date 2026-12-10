from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
from theta import WeightSpacePipeline
from theta.configuration import ThetaConfig
from theta.prompt import attach_signals
from theta.windowing import Window, make_windows, to_state_dict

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


class ThetaBridge:
    """Single-window and atlas-compatible bridge around WeightSpacePipeline."""

    MAX_WINDOW_TOKENS = 2048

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

        eff_wsize = int(window_size or self.MAX_WINDOW_TOKENS)
        n_params = sum(
            v.numel() for v in state_dict.values() if torch.is_tensor(v) and v.is_floating_point()
        )
        lape_report = self.lape_fallback.resolve_state_dict(state_dict)
        if eff_wsize == int(self.pipeline.config["window_config"]["window_size"]):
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
        with torch.autocast(
            self.device.type,
            enabled=(self.device.type == "cuda"),
            dtype=torch.bfloat16,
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

        decoded_tokens = self.pipeline.model.decode(
            latents.unsqueeze(0),
            prep.pos.unsqueeze(0),
            signals={k: v.unsqueeze(0) for k, v in signals.items()},
            batch_size=1,
        )[0].cpu()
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
