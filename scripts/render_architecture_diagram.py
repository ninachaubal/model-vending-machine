#!/usr/bin/env python3
"""Render a crisp editorial architecture diagram for Model Vending Machine (mvm) -> assets/mvm_architecture.png."""
from __future__ import annotations

import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
OUT_PATH = ROOT / "assets" / "mvm_architecture.png"
ATLAS_BASE_PATH = ROOT / "assets" / "theta_3B_atlas_base.png"

# Render at 2x supersampling then downsample with LANCZOS for razor-sharp anti-aliased lines & curves
SCALE = 2
W = 1600 * SCALE
H = 780 * SCALE

# Weight Space Labs / mvm editorial palette
C_PAPER = "#fcfbf7"
C_CARD = "#f3efe6"
C_SUBCARD = "#faf8f2"
C_PANEL = "#e9e3d7"
C_TERM = "#201f1d"
C_TERM_TEXT = "#f4f0e6"
C_TERM_ACC = "#8ec07c"
C_LINE = "#d4ccb8"
C_LINE_STRONG = "#aba28e"
C_INK = "#1c1b19"
C_INK2 = "#45423c"
C_MUTED = "#6e685d"

C_BLUE = "#3d6fa8"
C_BLUE_BG = "#eaf0f7"
C_SAGE = "#5d8f4e"
C_SAGE_BG = "#edf3ea"
C_TERRA = "#c25a32"
C_TERRA_BG = "#f8ede8"
C_TEAL = "#2a8a87"
C_TEAL_BG = "#e8f3f2"
C_PURPLE = "#8d5fa8"
C_BEACON = "#e03426"


def s(val: float) -> int:
    return int(round(val * SCALE))


def load_font(px: int, bold: bool = False, mono: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    size = s(px)
    if mono:
        cands = [
            "/usr/share/fonts/TTF/JetBrainsMono-Bold.ttf" if bold else "/usr/share/fonts/TTF/JetBrainsMono-Regular.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
            "/usr/share/fonts/TTF/DejaVuSansMono-Bold.ttf" if bold else "/usr/share/fonts/TTF/DejaVuSansMono.ttf",
            "/usr/share/fonts/liberation-mono/LiberationMono-Bold.ttf" if bold else "/usr/share/fonts/liberation-mono/LiberationMono-Regular.ttf",
        ]
    else:
        cands = [
            "/usr/share/fonts/inter/Inter-SemiBold.ttf" if bold else "/usr/share/fonts/inter/Inter-Regular.ttf",
            "/usr/share/fonts/TTF/Inter-SemiBold.ttf" if bold else "/usr/share/fonts/TTF/Inter-Regular.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/TTF/DejaVuSans.ttf",
            "/usr/share/fonts/liberation-sans/LiberationSans-Bold.ttf" if bold else "/usr/share/fonts/liberation-sans/LiberationSans-Regular.ttf",
        ]
    for p in cands:
        if Path(p).is_file():
            try:
                return ImageFont.truetype(p, size=size)
            except Exception:
                continue
    return ImageFont.load_default()


def draw_arrow(
    draw: ImageDraw.ImageDraw,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    color: str = C_INK2,
    width_px: float = 2.4,
    head_len: float = 10.0,
    head_half_w: float = 5.5,
) -> None:
    p0 = (s(x0), s(y0))
    p1 = (s(x1), s(y1))
    ang = math.atan2(p1[1] - p0[1], p1[0] - p0[0])
    hl = s(head_len)
    hw = s(head_half_w)
    shaft_end = (int(p1[0] - hl * 0.7 * math.cos(ang)), int(p1[1] - hl * 0.7 * math.sin(ang)))
    draw.line([p0, shaft_end], fill=color, width=max(1, s(width_px)))
    left = (
        int(p1[0] - hl * math.cos(ang) + hw * math.sin(ang)),
        int(p1[1] - hl * math.sin(ang) - hw * math.cos(ang)),
    )
    right = (
        int(p1[0] - hl * math.cos(ang) - hw * math.sin(ang)),
        int(p1[1] - hl * math.sin(ang) + hw * math.cos(ang)),
    )
    draw.polygon([p1, left, right], fill=color)


def draw_stage_card(
    draw: ImageDraw.ImageDraw,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    step_num: str,
    title: str,
    accent: str,
    fill: str = C_CARD,
    border: str = C_LINE,
) -> None:
    draw.rounded_rectangle((s(x0), s(y0), s(x1), s(y1)), radius=s(14), fill=fill, outline=border, width=s(1.8))
    # Header strip
    hh = 44
    draw.rounded_rectangle((s(x0), s(y0), s(x1), s(y0 + hh)), radius=s(14), fill=C_PANEL, outline=border, width=s(1.8))
    draw.rectangle((s(x0 + 1.8), s(y0 + hh - 14), s(x1 - 1.8), s(y0 + hh)), fill=C_PANEL)
    draw.line([(s(x0), s(y0 + hh)), (s(x1), s(y0 + hh))], fill=border, width=s(1.5))

    # Step pill
    f_step = load_font(12, bold=True, mono=True)
    f_title = load_font(15, bold=True, mono=False)
    pill_w = 36
    draw.rounded_rectangle(
        (s(x0 + 14), s(y0 + 11), s(x0 + 14 + pill_w), s(y0 + 33)),
        radius=s(6),
        fill=accent,
    )
    tw = draw.textlength(step_num, font=f_step)
    draw.text((s(x0 + 14 + pill_w / 2) - tw / 2, s(y0 + 15)), step_num, fill="#fcfbf7", font=f_step)
    draw.text((s(x0 + 60), s(y0 + 13)), title, fill=C_INK, font=f_title)


def draw_subbox(
    draw: ImageDraw.ImageDraw,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    title: str,
    lines: list[str],
    accent: str,
    bg: str = C_SUBCARD,
    tag: str | None = None,
) -> None:
    draw.rounded_rectangle((s(x0), s(y0), s(x1), s(y1)), radius=s(10), fill=bg, outline=accent, width=s(1.6))
    # Left accent bar
    draw.rounded_rectangle((s(x0), s(y0), s(x0 + 6), s(y1)), radius=s(3), fill=accent)

    f_t = load_font(14, bold=True)
    f_b = load_font(12, bold=False)
    f_tag = load_font(10, bold=True, mono=True)

    draw.text((s(x0 + 16), s(y0 + 11)), title, fill=C_INK, font=f_t)
    if tag:
        tw = draw.textlength(tag, font=f_tag)
        pw = tw / SCALE + 14
        px0 = x1 - pw - 10
        draw.rounded_rectangle((s(px0), s(y0 + 10), s(x1 - 10), s(y0 + 27)), radius=s(5), fill="#fcfbf7", outline=accent, width=s(1.2))
        draw.text((s(px0 + 7), s(y0 + 13)), tag, fill=accent, font=f_tag)

    yk = y0 + 34
    for ln in lines:
        draw.text((s(x0 + 16), s(yk)), ln, fill=C_INK2, font=f_b)
        yk += 18


def main() -> None:
    img = Image.new("RGB", (W, H), C_PAPER)
    draw = ImageDraw.Draw(img)

    # -------------------------------------------------------------------------
    # Top Title Header
    # -------------------------------------------------------------------------
    f_h1 = load_font(25, bold=True)
    f_sub = load_font(14, bold=False)
    f_badge = load_font(11, bold=True, mono=True)

    draw.text((s(38), s(24)), "Model Vending Machine (mvm)", fill=C_INK, font=f_h1)
    draw.text(
        (s(38), s(58)),
        "Zero-shot synthetic neural network generation & latent verification on top of Weight Space Labs' Theta-3B",
        fill=C_MUTED,
        font=f_sub,
    )

    badge_txt = "K = 0 GRADIENT STEPS  ·  MICRO (<1M) & MINI (1.1M–11.0M) TIERS  ·  11M LLM & 26B–35B LORAS"
    bw = draw.textlength(badge_txt, font=f_badge) / SCALE + 28
    bx0 = 1562 - bw
    draw.rounded_rectangle((s(bx0), s(30), s(1562), s(58)), radius=s(7), fill=C_PANEL, outline=C_LINE, width=s(1.5))
    draw.text((s(bx0 + 14), s(38)), badge_txt, fill=C_INK2, font=f_badge)

    draw.line([(s(38), s(88)), (s(1562), s(88))], fill=C_LINE, width=s(1.5))

    # Card vertical bounds
    cy0, cy1 = 108, 706

    # =========================================================================
    # STAGE 01: PROMPT & BLUEPRINT ROUTER (x: 38 -> 372)
    # =========================================================================
    c1_x0, c1_x1 = 38, 372
    draw_stage_card(draw, c1_x0, cy0, c1_x1, cy1, "01", "Prompt & Blueprint Router", C_INK)

    # Terminal box
    tx0, ty0, tx1, ty1 = c1_x0 + 16, cy0 + 60, c1_x1 - 16, cy0 + 150
    draw.rounded_rectangle((s(tx0), s(ty0), s(tx1), s(ty1)), radius=s(9), fill=C_TERM)
    f_term_cmd = load_font(11.5, bold=True, mono=True)
    f_term = load_font(11, bold=False, mono=True)
    draw.text((s(tx0 + 13), s(ty0 + 12)), "$ mvm --prompt \\", fill=C_TERM_ACC, font=f_term_cmd)
    draw.text((s(tx0 + 13), s(ty0 + 32)), '  "Gemma-4-31B LoRA cartridge', fill=C_TERM_TEXT, font=f_term)
    draw.text((s(tx0 + 13), s(ty0 + 50)), '   for strict JSON cards" \\', fill=C_TERM_TEXT, font=f_term)
    draw.text((s(tx0 + 13), s(ty0 + 68)), "  --out ./m1", fill=C_TERM_ACC, font=f_term_cmd)

    # BGE Prompt Encoder subbox
    draw_subbox(
        draw,
        c1_x0 + 16,
        cy0 + 168,
        c1_x1 - 16,
        cy0 + 266,
        "Semantic Prompt Encoder",
        [
            "BAAI/bge-small-en-v1.5 (384-d)",
            "• Ordered word tokens [T, 384]",
            "• Per-row class label vectors",
        ],
        accent=C_PURPLE,
        bg="#f4eff8",
        tag="BGE",
    )

    # Blueprint & LAPE Skeleton subbox
    draw_subbox(
        draw,
        c1_x0 + 16,
        cy0 + 282,
        c1_x1 - 16,
        cy0 + 388,
        "Stateless Blueprint",
        [
            "Routes prompt + --size → tier:",
            "• micro (≤2K) & mini (4.3K–43K tok)",
            "• LAPE [L, 512] + 3D pos (l, r, c)",
        ],
        accent=C_INK2,
        bg=C_SUBCARD,
        tag="LAPE ≤43K",
    )

    # 10 Model Slots pill grid
    gx0, gy0, gx1, gy1 = c1_x0 + 16, cy0 + 404, c1_x1 - 16, cy1 - 16
    draw.rounded_rectangle((s(gx0), s(gy0), s(gx1), s(gy1)), radius=s(9), fill=C_SUBCARD, outline=C_LINE, width=s(1.4))
    f_sh = load_font(11.5, bold=True, mono=True)
    draw.text((s(gx0 + 12), s(gy0 + 10)), "11 SLOTS · 19 BLUEPRINTS (832 MODELS)", fill=C_MUTED, font=f_sh)

    slots_grid = [
        ("vision (CNX/ViT6)", C_BLUE),
        ("embed (MiniCLIP)", C_TEAL),
        ("audio (16kHz)", C_PURPLE),
        ("diffusion (32/64)", C_TERRA),
        ("text (raw NLP)", C_SAGE),
        ("tiny_lm (2L..11M)", C_SAGE),
        ("timeseries (4-ch)", C_BLUE),
        ("lora (26.4B–35B)", "#b54f7a"),
        ("tabular & rl", "#a8822a"),
        ("fusion (2..5-mod)", C_BEACON),
    ]
    f_chip = load_font(11, bold=True, mono=True)
    col_w = (gx1 - gx0 - 30) / 2
    for idx, (label, col) in enumerate(slots_grid):
        r_i = idx // 2
        c_i = idx % 2
        cx = gx0 + 11 + c_i * (col_w + 8)
        cy = gy0 + 33 + r_i * 28
        draw.rounded_rectangle((s(cx), s(cy), s(cx + col_w), s(cy + 23)), radius=s(5), fill=C_CARD, outline=C_LINE, width=s(1.1))
        draw.ellipse((s(cx + 7), s(cy + 7.5), s(cx + 15), s(cy + 15.5)), fill=col)
        draw.text((s(cx + 20), s(cy + 4.5)), label, fill=C_INK, font=f_chip)

    # =========================================================================
    # STAGE 02: DUAL-MANIFOLD FLOW GENERATOR (x: 416 -> 846)
    # =========================================================================
    c2_x0, c2_x1 = 416, 846
    draw_stage_card(
        draw,
        c2_x0,
        cy0,
        c2_x1,
        cy1,
        "02",
        "Dual-Manifold Flow Generator",
        C_BLUE,
        fill="#f0f3f7",
        border="#b8c7d9",
    )

    f_sub2 = load_font(11.5, bold=True, mono=True)
    draw.text((s(c2_x0 + 18), s(cy0 + 56)), "ONE UNIFIED CHECKPOINT (ninachaubal/mvm-theta3b-v0.4)", fill=C_BLUE, font=f_sub2)
    f_desc2 = load_font(12, bold=False)
    draw.text(
        (s(c2_x0 + 18), s(cy0 + 75)),
        "32-step Midpoint Rectified-Flow ODE + CFG in Theta latent space",
        fill=C_INK2,
        font=f_desc2,
    )

    # Path A: Orthonormal Eigen-Subspace Body Flow
    draw_subbox(
        draw,
        c2_x0 + 18,
        cy0 + 104,
        c2_x1 - 18,
        cy0 + 266,
        "Path A · Eigen-Subspace Flow",
        [
            "SubspaceModeFlowNet over SVD eigen-weights (R ≤ 48)",
            "• Learned (blueprint, mode) queries cross-attend to BGE",
            "• Eliminates unordered hidden-neuron spectral collapse",
            "• Synthesizes full 11M Chat LLM, Diffusion, CharGPT,",
            "  MiniCLIP, RL, Qwen4-35B / Gemma-4-31B / Inkling-2 LoRAs",
        ],
        accent=C_BLUE,
        bg="#fcfdff",
        tag="BODY / FULL",
    )

    # Path B: Arbitrary-K Per-Row Semantic Head DiT
    draw_subbox(
        draw,
        c2_x0 + 18,
        cy0 + 282,
        c2_x1 - 18,
        cy0 + 436,
        "Path B · Arbitrary-K Head DiT",
        [
            "6-layer AdaLN-Zero Token DiT on classifier.{weight,bias}",
            "• Row r receives BGE(label_r) + 3D (layer, row, col) pos",
            "• Supports unseen K-way arities (e.g. K=5) & exact",
            "  class-order polarity without retraining",
        ],
        accent=C_SAGE,
        bg="#fbfdf9",
        tag="HEAD (K-WAY)",
    )

    # Merge box -> Synthesized Single-Window Theta Latents z
    mx0, my0, mx1, my1 = c2_x0 + 18, cy0 + 474, c2_x1 - 18, cy1 - 18
    draw.rounded_rectangle((s(mx0), s(my0), s(mx1), s(my1)), radius=s(10), fill="#ffffff", outline=C_BLUE, width=s(2.0))
    # Left bus line connecting Path A (y=185) around Path B into Merge box, plus vertical arrow from Path B
    bus_x = c2_x0 + 8
    draw.line(
        [(s(c2_x0 + 18), s(cy0 + 185)), (s(bus_x), s(cy0 + 185)), (s(bus_x), s(my0 + 48))],
        fill=C_BLUE,
        width=s(2.2),
    )
    draw_arrow(draw, bus_x, my0 + 48, mx0 - 1, my0 + 48, color=C_BLUE, width_px=2.2, head_len=7.5, head_half_w=4.5)
    draw_arrow(draw, (mx0 + mx1) / 2, cy0 + 436, (mx0 + mx1) / 2, my0 - 2, color=C_SAGE, width_px=2.2)

    f_mt = load_font(14.5, bold=True)
    f_mm = load_font(12, bold=True, mono=True)
    f_ms = load_font(12, bold=False)
    draw.text((s(mx0 + 16), s(my0 + 14)), "Synthesized Theta Latents  z = [z_body ∥ z_head]", fill=C_INK, font=f_mt)
    draw.text((s(mx0 + 16), s(my0 + 40)), "Shape: [L ≤ 43,026, 128]  ·  Norm ≈ √128 (11.3)", fill=C_BLUE, font=f_mm)
    draw.text((s(mx0 + 16), s(my0 + 64)), "O(1) subspace flow (< 0.1s) + stretched Log-N QK window", fill=C_MUTED, font=f_ms)

    # =========================================================================
    # STAGE 03: FROZEN THETA-3B AUTOENCODER (x: 890 -> 1210)
    # =========================================================================
    c3_x0, c3_x1 = 890, 1210
    draw_stage_card(draw, c3_x0, cy0, c3_x1, cy1, "03", "Frozen Theta-3B Engine", C_TERRA)

    f_sub3 = load_font(11.5, bold=True, mono=True)
    draw.text((s(c3_x0 + 16), s(cy0 + 56)), "weightspacelabs/theta-3B (50k MODELS)", fill=C_TERRA, font=f_sub3)

    # Top: Theta-3B Decoder
    draw_subbox(
        draw,
        c3_x0 + 16,
        cy0 + 84,
        c3_x1 - 16,
        cy0 + 258,
        "Theta-3B Weight Decoder",
        [
            "Conditioned on LAPE + (row, col) pos:",
            "• Native ≤2K, stretched 4.3K–22K &",
            "  batched 43K windows (11.01M Chat LLM)",
            "• Packed width ≤ 2 fits Qwen4-35B-A3B,",
            "  Gemma-4-31B & 48-pass Inkling-2 LoRAs",
            "• Unpacks exact PyTorch state_dict ŵ",
        ],
        accent=C_TERRA,
        bg=C_TERRA_BG,
        tag="DECODE",
    )

    # Loop arrow between Decoder (ŵ) and Encoder Verifier (re-encode z')
    mid_x3 = (c3_x0 + c3_x1) / 2
    draw_arrow(draw, mid_x3, cy0 + 260, mid_x3, cy0 + 308, color=C_TEAL, width_px=2.4)
    f_loop = load_font(11, bold=True, mono=True)
    lbl_rt = "re-encode ŵ → z' (round-trip check)"
    lw = draw.textlength(lbl_rt, font=f_loop) / SCALE
    draw.rounded_rectangle((s(mid_x3 - lw / 2 - 8), s(cy0 + 271), s(mid_x3 + lw / 2 + 8), s(cy0 + 293)), radius=s(5), fill=C_PAPER, outline=C_TEAL, width=s(1.2))
    draw.text((s(mid_x3 - lw / 2), s(cy0 + 275)), lbl_rt, fill=C_TEAL, font=f_loop)

    # Bottom: Theta-3B Latent Verifier
    draw_subbox(
        draw,
        c3_x0 + 16,
        cy0 + 312,
        c3_x1 - 16,
        cy1 - 18,
        "Theta-3B Latent Verifier",
        [
            "Label-free weight-space audit:",
            "• 2D matrix round-trip R² ≥ 0.65",
            "  (micro & mini R²: 0.905 – 0.991)",
            "• Latent shell norm ≥ 7.5 (≈ √128)",
            "• Pooled 128-d model fingerprint:",
            "  – 50,000-model HF atlas k-NN",
            "  – Within-zoo blueprint lineage cos",
            "  – 2D cosine t-SNE projection",
        ],
        accent=C_TEAL,
        bg=C_TEAL_BG,
        tag="VERIFY",
    )

    # =========================================================================
    # STAGE 04: VENDED OUTPUT DIRECTORY (x: 1254 -> 1562)
    # =========================================================================
    c4_x0, c4_x1 = 1254, 1562
    draw_stage_card(draw, c4_x0, cy0, c4_x1, cy1, "04", "Vended Output (./m1)", C_SAGE)

    # Artifact file rows
    files = [
        ("model.safetensors", "Runnable float32 weights", C_TERRA),
        ("config.json", "Blueprint, I/O spec & provenance", C_INK2),
        ("verification.json", "Manifold R² & 50k neighbor report", C_TEAL),
        ("adapter_config.json", "PEFT LoRA / samples_preview.png", "#b54f7a"),
    ]
    fy = cy0 + 58
    f_fn = load_font(12.5, bold=True, mono=True)
    f_fd = load_font(11.5, bold=False)
    for fname, fdesc, fcol in files:
        draw.rounded_rectangle((s(c4_x0 + 16), s(fy), s(c4_x1 - 16), s(fy + 52)), radius=s(8), fill=C_SUBCARD, outline=C_LINE, width=s(1.3))
        draw.rounded_rectangle((s(c4_x0 + 16), s(fy), s(c4_x0 + 22), s(fy + 52)), radius=s(3), fill=fcol)
        draw.text((s(c4_x0 + 30), s(fy + 8)), fname, fill=C_INK, font=f_fn)
        draw.text((s(c4_x0 + 30), s(fy + 28)), fdesc, fill=C_MUTED, font=f_fd)
        fy += 60

    # Embedded Mini 50,000-Model Theta Atlas Card!
    ax0, ay0, ax1, ay1 = c4_x0 + 16, fy + 6, c4_x1 - 16, cy1 - 16
    draw.rounded_rectangle((s(ax0), s(ay0), s(ax1), s(ay1)), radius=s(10), fill="#f3efe6", outline=C_LINE_STRONG, width=s(1.6))
    draw.text((s(ax0 + 12), s(ay0 + 9)), "theta_atlas.png", fill=C_INK, font=f_fn)
    f_am = load_font(11, bold=False)
    draw.text((s(ax0 + 12), s(ay0 + 27)), "50k HF map + vended model beacon", fill=C_MUTED, font=f_am)

    thumb_box_w = (ax1 - ax0) - 24
    thumb_box_h = (ay1 - ay0) - 54
    thumb_side = min(thumb_box_w, thumb_box_h)
    tx_c = (ax0 + ax1) / 2
    ty_c = ay0 + 48 + thumb_box_h / 2
    t_x0 = int(s(tx_c - thumb_side / 2))
    t_y0 = int(s(ty_c - thumb_side / 2))
    t_px = int(s(thumb_side))

    if ATLAS_BASE_PATH.is_file():
        base_atlas = Image.open(ATLAS_BASE_PATH).convert("RGB")
        # Crop the square 50k scatter plot region (excluding header/footer) from 1200x1340 base canvas
        cropped = base_atlas.crop((68, 120, 1132, 1184)).resize((t_px, t_px), Image.LANCZOS)
        img.paste(cropped, (t_x0, t_y0))
    else:
        draw.ellipse((t_x0 + s(10), t_y0 + s(10), t_x0 + t_px - s(10), t_y0 + t_px - s(10)), fill="#e9e3d7", outline=C_LINE)

    # Prominent bullseye beacon dot on the mini-atlas thumbnail
    bx = t_x0 + int(t_px * 0.31)
    by = t_y0 + int(t_px * 0.44)
    draw.ellipse((bx - s(14), by - s(14), bx + s(14), by + s(14)), fill="#f3b6b0")
    draw.ellipse((bx - s(8.5), by - s(8.5), bx + s(8.5), by + s(8.5)), fill=C_INK)
    draw.ellipse((bx - s(6.5), by - s(6.5), bx + s(6.5), by + s(6.5)), fill=C_PAPER)
    draw.ellipse((bx - s(4.5), by - s(4.5), bx + s(4.5), by + s(4.5)), fill=C_BEACON)

    # =========================================================================
    # Inter-Stage Pipeline Arrows
    # =========================================================================
    # Stage 01 -> Stage 02 (Prompt embeddings + LAPE skeleton)
    draw_arrow(draw, c1_x1 + 4, cy0 + 217, c2_x0 - 4, cy0 + 217, color=C_PURPLE, width_px=2.6)
    draw_arrow(draw, c1_x1 + 4, cy0 + 340, c2_x0 - 4, cy0 + 340, color=C_INK2, width_px=2.6)

    # Stage 02 -> Stage 03 (Synthesized latents z -> Theta-3B Decoder)
    # Orthogonal elbow connector from Stage 02 merge box (y=cy0+528) up into Stage 03 Decoder (y=cy0+175)
    sx0 = c2_x1 + 4
    sy0 = my0 + 46
    mid_g23 = (c2_x1 + c3_x0) / 2
    ty_dec = cy0 + 175
    draw.line([(s(sx0), s(sy0)), (s(mid_g23), s(sy0)), (s(mid_g23), s(ty_dec))], fill=C_BLUE, width=s(2.6))
    draw_arrow(draw, mid_g23, ty_dec, c3_x0 - 4, ty_dec, color=C_BLUE, width_px=2.6)

    # Stage 03 -> Stage 04 (Decoded safetensors & verification report + atlas)
    draw_arrow(draw, c3_x1 + 4, cy0 + 175, c4_x0 - 4, cy0 + 175, color=C_TERRA, width_px=2.6)
    draw_arrow(draw, c3_x1 + 4, cy0 + 455, c4_x0 - 4, cy0 + 455, color=C_TEAL, width_px=2.6)

    # Bottom caption strip
    f_foot = load_font(12, bold=False, mono=True)
    foot_txt = (
        "89/89 held-out vended models on Theta-3B manifold (R² = 0.905–0.991)  ·  "
        "11.01M Chat LLM + Qwen4-35B / Gemma-4-31B / Inkling-2 LoRAs  ·  ViT-6L 89.1%  ·  Time-Series 98.6%"
    )
    draw.text((s(38), s(734)), foot_txt, fill=C_MUTED, font=f_foot)

    final_img = img.resize((W // SCALE, H // SCALE), Image.LANCZOS)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    final_img.save(OUT_PATH, optimize=True)
    print(f"Saved architecture diagram to {OUT_PATH} ({final_img.size[0]}x{final_img.size[1]})")


if __name__ == "__main__":
    main()
