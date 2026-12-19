#!/usr/bin/env python3
"""Render clean, chart-first 16:9 (1600x900) benchmark figure for `mvm v0.8.0`:
Compares `Slama` (Llama-3.2) and `solmo` (OLMo-2 Base) across:
  Stock 1B · 1B Synth · 1B @ 2x Depth (32L) · ~2B Outpaint · ~4B Outpaint
on 100% standard public benchmarks (`MC Avg`, `BBH`, `GSM8K`, `MBPP`, `HumanEval`, `BFCL`, `IFEval`).
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Callable

from PIL import Image, ImageDraw, ImageFont

SLAMA_SOLMO_DIR = Path("/home/nina/workspace/slama-solmo")
RESULTS_PATH = SLAMA_SOLMO_DIR / "eval_results_v08.json"
SLAMA_SOLMO_PNG = SLAMA_SOLMO_DIR / "benchmarks_v08.png"
REPO_ASSET_PNG = Path("/home/nina/workspace/model-vending-machine/assets/mvm_v08_release.png")
CKPT_PNG = Path("/home/nina/workspace/model-vending-machine/checkpoints/mvm-theta3b-v0.8/mvm_v08_release.png")

SCALE = 2
C_PAPER = "#fcfbf7"
C_CARD = "#f3efe6"
C_LINE = "#d4ccb8"
C_INK = "#1c1b19"
C_INK2 = "#45423c"
C_MUTED = "#6e685d"

C_STOCK = "#787166"  # warm stone (Stock 1B)
C_SYNTH = "#c65a31"  # terracotta (1B Synth)
C_DEPTH = "#3b6ea8"  # cobalt slate (1B @ 2x Depth 32L)
C_WIDE2 = "#438e4c"  # emerald sage (~2B Outpaint)
C_WIDE4 = "#683f94"  # royal plum (~4B Outpaint)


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


def render_v08_chart(bench: dict) -> Path:
    W, H = 1600 * SCALE, 900 * SCALE
    img = Image.new("RGB", (W, H), C_PAPER)
    draw = ImageDraw.Draw(img)

    f_tag = load_font(12.0, bold=True, mono=True)
    f_h1 = load_font(27.0, bold=True)
    f_sub = load_font(14.0, bold=False)
    f_leg = load_font(12.8, bold=True, mono=True)
    f_pan = load_font(17.5, bold=True)
    f_pan_note = load_font(11.6, bold=False)
    f_ax = load_font(12.2, bold=True)
    f_val = load_font(10.0, bold=True, mono=True)
    f_tick = load_font(11.6, mono=True)
    f_foot = load_font(11.6, bold=False)

    draw.text((s(40), s(26)), "Scaling Synthesized 1B LLMs to 2× Depth & 4B Width", fill=C_INK, font=f_h1)
    draw.text(
        (s(40), s(63)),
        "One Markdown spec · zero external training data · no teacher distillation",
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

    series = [
        ("Stock 1B", C_STOCK),
        ("1B Synth", C_SYNTH),
        ("1B @ 2× Depth (32L)", C_DEPTH),
        ("~2B Outpaint", C_WIDE2),
        ("~4B Outpaint", C_WIDE4),
    ]
    lx, ly = 40, 102
    for label, col in series:
        draw.rounded_rectangle((s(lx), s(ly + 2), s(lx + 15), s(ly + 17)), radius=s(3.5), fill=col)
        draw.text((s(lx + 22), s(ly)), label, fill=C_INK2, font=f_leg)
        lx += int(draw.textlength(label, font=f_leg) / SCALE) + 46

    models = bench["models"]
    ol_ins = models.get("olmo-instruct", models["olmo-trunk"])
    ol_ins_bfcl = float(ol_ins["bfcl_v3"]["overall_acc_pct"])

    metric_defs: list[tuple[str, Callable[[dict], float]]] = [
        ("MC Avg", lambda m: float(m["mc_avg_acc_norm"])),
        ("BBH", lambda m: float(m["bbh_test"]["bbh_avg_acc_pct"])),
        ("GSM8K", lambda m: float(m["gsm8k_4shot"]["exact_match_pct"])),
        ("MBPP", lambda m: float(m["mbpp_3shot"]["pass_at_1_pct"])),
        ("HumanEval", lambda m: float(m.get("humaneval", m["humaneval_test"])["pass_at_1_pct"])),
        ("BFCL", lambda m: float(m["bfcl_v3"]["overall_acc_pct"])),
        ("IFEval", lambda m: float(m["ifeval"]["inst_strict_acc_pct"])),
    ]

    panels = [
        (
            "Slama (Llama-3.2 · 1.2B → 3.9B)",
            "*outline = native tool header",
            [
                ("llama-trunk", C_STOCK),
                ("v08-slama-1B", C_SYNTH),
                ("v08-slama-32L", C_DEPTH),
                ("v08-slama-2B", C_WIDE2),
                ("v08-slama-4B", C_WIDE4),
            ],
            40,
            786,
            True,
        ),
        (
            "solmo (OLMo-2 Base · 1.5B → 4.0B)",
            f"OLMo-2-1B-Instruct BFCL ({half_up_int(ol_ins_bfcl)}%)",
            [
                ("olmo-trunk", C_STOCK),
                ("v08-solmo-1B", C_SYNTH),
                ("v08-solmo-32L", C_DEPTH),
                ("v08-solmo-2B", C_WIDE2),
                ("v08-solmo-4B", C_WIDE4),
            ],
            814,
            1560,
            False,
        ),
    ]

    all_vals = [
        float(fn(models[mid]))
        for _, _, m_specs, _, _, _ in panels
        for mid, _ in m_specs
        for _, fn in metric_defs
    ]
    for mid in ("llama-trunk", "v08-slama-1B"):
        all_vals.append(float(models[mid]["bfcl_v3"].get("native_template_overall_acc_pct") or 0.0))
    all_vals.append(ol_ins_bfcl)
    peak_val = max(all_vals) if all_vals else 80.0
    if peak_val <= 64.5:
        ticks = (0, 15, 30, 45, 60)
        y_max = 68.5
    elif peak_val <= 76.0:
        ticks = (0, 20, 40, 60, 80)
        y_max = 85.0
    else:
        ticks = (0, 25, 50, 75, 100)
        y_max = 105.0

    for p_title, p_note, m_specs, px0, px1, is_llama in panels:
        py0, py1 = 140, 848
        draw.rounded_rectangle((s(px0), s(py0), s(px1), s(py1)), radius=s(14), fill=C_CARD, outline=C_LINE, width=s(1.6))
        draw.text((s(px0 + 22), s(py0 + 18)), p_title, fill=C_INK, font=f_pan)
        nw = draw.textlength(p_note, font=f_pan_note) / SCALE
        nx = px1 - 22 - nw
        draw.text((s(nx), s(py0 + 22)), p_note, fill=C_MUTED, font=f_pan_note)
        if not is_llama:
            ly_dash = py0 + 29
            for dx in (nx - 22, nx - 13):
                draw.line([(s(dx), s(ly_dash)), (s(dx + 6), s(ly_dash))], fill="#3f3c37", width=s(1.5))

        gx0, gx1 = px0 + 52, px1 - 16
        gy0, gy1 = py0 + 68, py1 - 48
        gh = gy1 - gy0

        for pct in ticks:
            yy = gy1 - (pct / y_max) * gh
            draw.line(
                [(s(gx0), s(yy)), (s(gx1), s(yy))],
                fill="#ded7c6" if pct > 0 else C_INK2,
                width=s(1.1 if pct > 0 else 1.6),
            )
            tw = draw.textlength(f"{pct}%", font=f_tick) / SCALE
            draw.text((s(gx0 - tw - 8), s(yy - 7)), f"{pct}%", fill=C_MUTED, font=f_tick)

        gw = (gx1 - gx0) / float(len(metric_defs))
        n_bars = len(m_specs)
        cluster_pad = 13.0
        bar_w = (gw - cluster_pad) / float(n_bars)

        for m_i, (m_lbl, fn) in enumerate(metric_defs):
            cx0 = gx0 + m_i * gw + cluster_pad / 2.0
            vals = [float(fn(models[mid])) for mid, _ in m_specs]
            placed_boxes: list[tuple[float, float, float, float]] = []

            if (not is_llama) and m_lbl == "BFCL" and "olmo-instruct" in models:
                iyy = gy1 - (ol_ins_bfcl / y_max) * gh
                x_end = cx0 + n_bars * bar_w
                seg = 5.0
                cur_x = cx0 - 3.0
                while cur_x < x_end + 2.0:
                    draw.line(
                        [(s(cur_x), s(iyy)), (s(min(cur_x + seg, x_end + 2.0)), s(iyy))],
                        fill="#3f3c37",
                        width=s(1.5),
                    )
                    cur_x += seg * 1.8

            for s_i, (mid, col) in enumerate(m_specs):
                m_obj = models[mid]
                val = vals[s_i]
                bh = max(2.6 if val == 0 else 2.0, (val / y_max) * gh)
                bx0 = cx0 + s_i * bar_w
                bx1 = bx0 + bar_w - 2.0
                by0 = gy1 - bh
                draw.rounded_rectangle((s(bx0), s(by0), s(bx1), s(gy1)), radius=s(2.6), fill=col)

                nat_val = None
                if is_llama and m_lbl == "BFCL":
                    nat_val = float(m_obj["bfcl_v3"].get("native_template_overall_acc_pct") or 0.0)
                    if nat_val > val + 0.5:
                        fill_tint = "#e6e0d2" if s_i == 0 else ("#e4dcf0" if s_i == 4 else "#dcead9")
                        iby0 = gy1 - (nat_val / y_max) * gh
                        draw.rounded_rectangle(
                            (s(bx0), s(iby0), s(bx1), s(by0)),
                            radius=s(2.6),
                            fill=fill_tint,
                            outline=col,
                            width=s(1.5),
                        )

                top_y = by0
                if is_llama and m_lbl == "BFCL" and nat_val and nat_val > val + 0.5:
                    top_y = gy1 - (nat_val / y_max) * gh
                    vtxt = f"{half_up_int(nat_val)}*"
                else:
                    vtxt = f"{half_up_int(val)}"

                vw = draw.textlength(vtxt, font=f_val) / SCALE
                tx = (bx0 + bx1) / 2.0 - vw / 2.0
                ty = top_y - 14.5
                for ox0, oy0, ox1, oy1 in placed_boxes:
                    if not (tx + vw + 0.8 < ox0 or tx - 0.8 > ox1):
                        if abs(ty - oy0) < 11.5:
                            ty = oy0 - 11.8
                placed_boxes.append((tx, ty, tx + vw, ty + 11.0))
                draw.text((s(tx), s(ty)), vtxt, fill=col, font=f_val)

            lw = draw.textlength(m_lbl, font=f_ax) / SCALE
            draw.text((s(cx0 + (n_bars * bar_w) / 2.0 - lw / 2.0), s(gy1 + 15)), m_lbl, fill=C_INK, font=f_ax)

    foot = (
        "bfloat16 · MC Avg (n=5,010) · BBH (n=200) · GSM8K (n=200) · MBPP (n=150) · "
        "HumanEval (n=164) · BFCL v3 (n=200) · google/IFEval (n=225)"
    )
    draw.text((s(40), s(866)), foot, fill=C_MUTED, font=f_foot)

    out = img.resize((1600, 900), Image.Resampling.LANCZOS)
    REPO_ASSET_PNG.parent.mkdir(parents=True, exist_ok=True)
    out.save(REPO_ASSET_PNG, format="PNG", optimize=True)
    SLAMA_SOLMO_PNG.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(REPO_ASSET_PNG, SLAMA_SOLMO_PNG)
    if CKPT_PNG.parent.is_dir():
        shutil.copy2(REPO_ASSET_PNG, CKPT_PNG)
    return REPO_ASSET_PNG


def main() -> int:
    bench = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    out_p = render_v08_chart(bench)
    print(f"Rendered clean mvm v0.8 benchmark chart -> {out_p} and {SLAMA_SOLMO_PNG}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
