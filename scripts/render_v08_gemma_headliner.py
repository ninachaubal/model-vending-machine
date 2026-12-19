#!/usr/bin/env python3
"""Render clean, chart-first 16:9 (1600x900) figure for `mvm v0.8.0`:
Embiggened-Gemma (1.0B -> 3.8B Joint Width & Depth Outpainting Ladder on 100% Standard Public Benchmarks).
"""
from __future__ import annotations

import json
import math
import shutil
from pathlib import Path
from typing import Callable

from PIL import Image, ImageDraw, ImageFont

GEMMA_DIR = Path("/home/nina/workspace/embiggened-gemma")
RESULTS_PATH = GEMMA_DIR / "eval_results.json"
GEMMA_PNG = GEMMA_DIR / "benchmarks.png"
REPO_ASSET_PNG = Path("/home/nina/workspace/model-vending-machine/assets/mvm_v08_embiggened_gemma.png")
CKPT_PNG = Path("/home/nina/workspace/model-vending-machine/checkpoints/mvm-theta3b-v0.8/mvm_v08_embiggened_gemma.png")

SCALE = 2
C_PAPER = "#fcfbf7"
C_CARD = "#f3efe6"
C_LINE = "#d4ccb8"
C_INK = "#1c1b19"
C_INK2 = "#45423c"
C_MUTED = "#6e685d"

C_STOCK = "#787166"  # warm stone (Stock 1.0B)
C_G1 = "#c65a31"     # terracotta (1.0B Synth)
C_G2 = "#3b6ea8"     # cobalt slate (1.89B 32L x 1536)
C_G3 = "#438e4c"     # emerald sage (3.02B 38L x 1856)
C_G4 = "#683f94"     # royal plum (3.80B 38L x 2048)


def s(v: float) -> int:
    return int(round(v * SCALE))


def half_up_int(v: float) -> int:
    return int(v + 0.5)


def load_font(px: float, bold: bool = False, mono: bool = False):
    sz = s(px)
    if mono:
        cands = [
            "/usr/share/fonts/TTF/JetBrainsMono-Bold.ttf" if bold else "/usr/share/fonts/TTF/JetBrainsMono-Regular.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
            "/usr/share/fonts/TTF/DejaVuSansMono-Bold.ttf" if bold else "/usr/share/fonts/TTF/DejaVuSansMono.ttf",
        ]
    else:
        cands = [
            "/usr/share/fonts/inter/Inter-SemiBold.ttf" if bold else "/usr/share/fonts/inter/Inter-Regular.ttf",
            "/usr/share/fonts/TTF/Inter-SemiBold.ttf" if bold else "/usr/share/fonts/TTF/Inter-Regular.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/TTF/DejaVuSans.ttf",
        ]
    for p in cands:
        if Path(p).is_file():
            try:
                return ImageFont.truetype(p, size=sz)
            except Exception:
                pass
    return ImageFont.load_default()


def render_gemma_chart(bench: dict) -> Path:
    W, H = 1600 * SCALE, 900 * SCALE
    img = Image.new("RGB", (W, H), C_PAPER)
    draw = ImageDraw.Draw(img)

    f_tag = load_font(12.0, bold=True, mono=True)
    f_h1 = load_font(27.0, bold=True)
    f_sub = load_font(14.0, bold=False)
    f_leg = load_font(12.6, bold=True, mono=True)
    f_ax = load_font(14.0, bold=True)
    f_val = load_font(11.6, bold=True, mono=True)
    f_tick = load_font(12.0, mono=True)
    f_foot = load_font(11.6, bold=False)

    draw.text((s(40), s(26)), "Embiggened-Gemma: 1B → 4B Width & Depth Outpainting", fill=C_INK, font=f_h1)
    draw.text(
        (s(40), s(63)),
        "Gemma-3-1B grown simultaneously wider and deeper from one Markdown spec · zero external training data",
        fill=C_MUTED,
        font=f_sub,
    )

    badge_txt = "mvm v0.8"
    bw_px = draw.textlength(badge_txt, font=f_tag) / SCALE + 24
    draw.rounded_rectangle(
        (s(1560 - bw_px), s(28), s(1560), s(54)),
        radius=s(6),
        fill="#e8e1d1",
        outline=C_LINE,
        width=s(1.2),
    )
    draw.text((s(1560 - bw_px + 12), s(34)), badge_txt, fill=C_INK2, font=f_tag)

    models = bench["models"]

    def _rung_legend(mid: str, prefix: str) -> str:
        m = models[mid]
        nl = int(m["num_hidden_layers"])
        dh = int(m["hidden_size"])
        return f"{prefix} ({nl}L · d={dh})"

    series = [
        (_rung_legend("gemma-trunk", "Stock 1B"), C_STOCK),
        ("1B Synth", C_G1),
        (_rung_legend("v08-gemma-2B", "~2B"), C_G2),
        (_rung_legend("v08-gemma-3B", "~3B"), C_G3),
        (_rung_legend("v08-gemma-4B", "~4B"), C_G4),
    ]
    lx, ly = 40, 102
    for label, col in series:
        draw.rounded_rectangle((s(lx), s(ly + 2), s(lx + 15), s(ly + 17)), radius=s(3.5), fill=col)
        draw.text((s(lx + 22), s(ly)), label, fill=C_INK2, font=f_leg)
        lx += int(draw.textlength(label, font=f_leg) / SCALE) + 40

    px0, px1 = 40, 1560
    py0, py1 = 140, 848
    draw.rounded_rectangle((s(px0), s(py0), s(px1), s(py1)), radius=s(14), fill=C_CARD, outline=C_LINE, width=s(1.6))
    metric_defs: list[tuple[str, Callable[[dict], float]]] = [
        ("MC Avg", lambda m: float(m["mc_avg_acc_norm"])),
        ("BBH", lambda m: float(m["bbh_test"]["bbh_avg_acc_pct"])),
        ("GSM8K", lambda m: float(m["gsm8k_4shot"]["exact_match_pct"])),
        ("MBPP", lambda m: float(m["mbpp_3shot"]["pass_at_1_pct"])),
        ("HumanEval", lambda m: float(m.get("humaneval", m["humaneval_test"])["pass_at_1_pct"])),
        ("BFCL", lambda m: float(m["bfcl_v3"]["overall_acc_pct"])),
        ("IFEval", lambda m: float(m["ifeval"]["inst_strict_acc_pct"])),
    ]
    m_specs = [
        ("gemma-trunk", C_STOCK),
        ("v08-gemma-1B", C_G1),
        ("v08-gemma-2B", C_G2),
        ("v08-gemma-3B", C_G3),
        ("v08-gemma-4B", C_G4),
    ]

    all_vals = [float(fn(models[mid])) for _, fn in metric_defs for mid, _ in m_specs]
    peak_val = max(all_vals) if all_vals else 60.0
    if peak_val <= 61.0:
        ticks = (0, 15, 30, 45, 60)
        y_max = 66.0
    elif peak_val <= 76.0:
        ticks = (0, 20, 40, 60, 80)
        y_max = 84.0
    else:
        ticks = (0, 25, 50, 75, 100)
        y_max = 105.0

    gx0, gx1 = px0 + 62, px1 - 28
    gy0, gy1 = py0 + 44, py1 - 52
    gh = gy1 - gy0

    for pct in ticks:
        yy = gy1 - (pct / y_max) * gh
        draw.line(
            [(s(gx0), s(yy)), (s(gx1), s(yy))],
            fill="#ded7c6" if pct > 0 else C_INK2,
            width=s(1.1 if pct > 0 else 1.6),
        )
        tw = draw.textlength(f"{pct}%", font=f_tick) / SCALE
        draw.text((s(gx0 - tw - 10), s(yy - 7)), f"{pct}%", fill=C_MUTED, font=f_tick)

    gw = (gx1 - gx0) / float(len(metric_defs))
    n_bars = len(m_specs)
    cluster_pad = 38.0
    bar_w = (gw - cluster_pad) / float(n_bars)

    for m_i, (m_lbl, fn) in enumerate(metric_defs):
        cx0 = gx0 + m_i * gw + cluster_pad / 2.0
        placed_boxes: list[tuple[float, float, float, float]] = []
        for s_i, (mid, col) in enumerate(m_specs):
            val = float(fn(models[mid]))
            bh = max(2.8 if val == 0 else 2.2, (val / y_max) * gh)
            bx0 = cx0 + s_i * bar_w
            bx1 = bx0 + bar_w - 3.6
            by0 = gy1 - bh
            draw.rounded_rectangle((s(bx0), s(by0), s(bx1), s(gy1)), radius=s(3.5), fill=col)

            vtxt = f"{half_up_int(val)}"
            vw = draw.textlength(vtxt, font=f_val) / SCALE
            tx = (bx0 + bx1) / 2.0 - vw / 2.0
            ty = by0 - 16.5
            for ox0, oy0, ox1, oy1 in placed_boxes:
                if not (tx + vw + 1.0 < ox0 or tx - 1.0 > ox1):
                    if abs(ty - oy0) < 13.0:
                        ty = oy0 - 13.2
            placed_boxes.append((tx, ty, tx + vw, ty + 12.0))
            draw.text((s(tx), s(ty)), vtxt, fill=col, font=f_val)

        lw = draw.textlength(m_lbl, font=f_ax) / SCALE
        draw.text((s(cx0 + (n_bars * bar_w) / 2.0 - lw / 2.0), s(gy1 + 16)), m_lbl, fill=C_INK, font=f_ax)

    foot = (
        "Gemma-3-1B-IT trunk · bfloat16 · MC Avg (n=5,010) · BBH (n=200) · GSM8K (n=200) · "
        "MBPP (n=150) · HumanEval (n=164) · BFCL v3 (n=200) · google/IFEval (n=225)"
    )
    draw.text((s(40), s(866)), foot, fill=C_MUTED, font=f_foot)

    out = img.resize((1600, 900), Image.Resampling.LANCZOS)
    REPO_ASSET_PNG.parent.mkdir(parents=True, exist_ok=True)
    out.save(REPO_ASSET_PNG, format="PNG", optimize=True)
    GEMMA_PNG.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(REPO_ASSET_PNG, GEMMA_PNG)
    if CKPT_PNG.parent.is_dir():
        shutil.copy2(REPO_ASSET_PNG, CKPT_PNG)
    return REPO_ASSET_PNG


def main() -> int:
    bench = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    out_p = render_gemma_chart(bench)
    print(f"Rendered clean Embiggened-Gemma chart -> {out_p} and {GEMMA_PNG}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
