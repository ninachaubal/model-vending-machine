from __future__ import annotations

from collections import Counter
import importlib.resources as pkg_resources
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

from .verifier import ThetaAtlas, get_theta_atlas

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PKG_ASSETS_DIR = Path(str(pkg_resources.files("mvm").joinpath("assets")))
USER_CACHE_DIR = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "mvm"
DEFAULT_ATLAS_2D_PATH = (
    PKG_ASSETS_DIR / "theta_3B_atlas_2d.npz"
    if (PKG_ASSETS_DIR / "theta_3B_atlas_2d.npz").is_file()
    else PROJECT_ROOT / "assets" / "theta_3B_atlas_2d.npz"
)
DEFAULT_ATLAS_BASE_PNG = (
    PKG_ASSETS_DIR / "theta_3B_atlas_base.png"
    if (PKG_ASSETS_DIR / "theta_3B_atlas_base.png").is_file()
    else PROJECT_ROOT / "assets" / "theta_3B_atlas_base.png"
)
LEGACY_ATLAS_2D_PT = PROJECT_ROOT / "data" / "theta_3B_atlas_2d.pt"

# Exact Weight Space Labs editorial palette & top-7 model_type families from theta.html
WSL_BG_HEX = "#f3efe6"
WSL_PANEL_HEX = "#e9e3d7"
WSL_LINE_HEX = "#d9d2c4"
WSL_INK_HEX = "#1c1b19"
WSL_INK2_HEX = "#45423c"
WSL_MUTED_HEX = "#6e685d"

TOP7_FAMILIES: list[tuple[str, str, str]] = [
    ("vit", "vit", "#3d6fa8"),
    ("llama", "llama", "#c25a32"),
    ("bert", "bert", "#5d8f4e"),
    ("qwen2", "qwen2", "#8d5fa8"),
    ("whisper", "whisper", "#a8822a"),
    ("vision-encoder-decoder", "vision enc.-dec.", "#2a8a87"),
    ("qwen3", "qwen3", "#b54f7a"),
]
OTHER_FAMILY = ("other", "other / none", "#9a9488")
BEACON_HEX = "#e03426"

# Canvas geometry (Retina-sharp 1200 x 1340)
CANVAS_W = 1200
CANVAS_H = 1340
HEADER_H = 112
PLOT_SIZE = 1096
PLOT_X0 = (CANVAS_W - PLOT_SIZE) // 2
PLOT_Y0 = HEADER_H
PLOT_PAD = 28
FOOTER_Y0 = HEADER_H + PLOT_SIZE + 8

_CACHED_ATLAS_2D: dict[str, Any] | None = None
_CACHED_BASE_IMAGE: Image.Image | None = None


def _hex_to_rgb(h: str) -> tuple[int, int, int]:
    h = h.lstrip("#")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def _load_font(size: int, bold: bool = False, mono: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates: list[str] = []
    if mono:
        candidates = [
            "/usr/share/fonts/TTF/JetBrainsMono-Medium.ttf" if bold else "/usr/share/fonts/TTF/JetBrainsMono-Regular.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
            "/usr/share/fonts/TTF/DejaVuSansMono-Bold.ttf" if bold else "/usr/share/fonts/TTF/DejaVuSansMono.ttf",
            "/usr/share/fonts/liberation-mono/LiberationMono-Bold.ttf" if bold else "/usr/share/fonts/liberation-mono/LiberationMono-Regular.ttf",
        ]
    else:
        candidates = [
            "/usr/share/fonts/inter/Inter-SemiBold.ttf" if bold else "/usr/share/fonts/inter/Inter-Regular.ttf",
            "/usr/share/fonts/TTF/Inter-SemiBold.ttf" if bold else "/usr/share/fonts/TTF/Inter-Regular.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/TTF/DejaVuSans.ttf",
            "/usr/share/fonts/liberation-sans/LiberationSans-Bold.ttf" if bold else "/usr/share/fonts/liberation-sans/LiberationSans-Regular.ttf",
        ]
    for path in candidates:
        if Path(path).is_file():
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                continue
    return ImageFont.load_default()


def save_atlas_2d_npz(payload: dict[str, Any], out_path: Path = DEFAULT_ATLAS_2D_PATH) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    coords_np = payload["coords_01"].detach().cpu().numpy().astype(np.float16)
    fam_np = payload["family_ids"].detach().cpu().numpy().astype(np.uint8)
    fams_json = np.array(json.dumps(payload["families"]))
    np.savez_compressed(out_path, coords_01=coords_np, family_ids=fam_np, families_json=fams_json)


def load_atlas_2d_file(path: Path) -> dict[str, Any]:
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as zf:
            coords = torch.from_numpy(zf["coords_01"].astype(np.float32))
            fams = torch.from_numpy(zf["family_ids"].astype(np.uint8))
            families = json.loads(str(zf["families_json"].item()))
        return {"coords_01": coords, "family_ids": fams, "families": families}
    return torch.load(path, map_location="cpu", weights_only=False)


def compute_and_save_atlas_2d(
    atlas: ThetaAtlas | None = None,
    out_pt: Path = DEFAULT_ATLAS_2D_PATH,
    out_base_png: Path = DEFAULT_ATLAS_BASE_PNG,
    perplexity: float = 30.0,
    max_iter: int = 1000,
    n_jobs: int = 8,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute 2D cosine t-SNE over Theta's 50,000-model Hugging Face collection and cache static base layer."""
    from sklearn.manifold import TSNE

    if atlas is None:
        atlas = get_theta_atlas("theta-3B")
    if atlas is None:
        raise RuntimeError("Could not load weightspacelabs/theta-embeddings population.parquet")

    x_norm = atlas.embeddings_norm.numpy().astype(np.float32, copy=True)
    tsne = TSNE(
        n_components=2,
        perplexity=perplexity,
        init="pca",
        learning_rate="auto",
        max_iter=max_iter,
        random_state=seed,
        n_jobs=n_jobs,
    )
    xy = tsne.fit_transform(x_norm).astype(np.float32)

    center = 0.5 * (np.percentile(xy, 99.8, axis=0) + np.percentile(xy, 0.2, axis=0))
    xy_c = xy - center
    half_span = float(np.max(np.abs(np.percentile(xy_c, [0.15, 99.85], axis=0)))) * 1.03
    xy_01 = np.clip(0.5 + xy_c / (2.0 * max(half_span, 1e-6)), 0.005, 0.995).astype(np.float32)

    top7_key_to_id = {raw_k: idx for idx, (raw_k, _, _) in enumerate(TOP7_FAMILIES)}
    other_id = len(TOP7_FAMILIES)
    fam_ids = np.array(
        [top7_key_to_id.get(mt, other_id) for mt in atlas.model_types],
        dtype=np.uint8,
    )
    counts = Counter(int(v) for v in fam_ids.tolist())

    payload = {
        "coords_01": torch.from_numpy(xy_01),
        "family_ids": torch.from_numpy(fam_ids),
        "families": [
            {
                "id": idx,
                "key": raw_k,
                "label": disp,
                "color": col,
                "count": int(counts.get(idx, 0)),
            }
            for idx, (raw_k, disp, col) in enumerate([*TOP7_FAMILIES, OTHER_FAMILY])
        ],
    }
    if out_pt.suffix == ".npz":
        save_atlas_2d_npz(payload, out_pt)
    else:
        out_pt.parent.mkdir(parents=True, exist_ok=True)
        torch.save(payload, out_pt)

    base_img = _render_base_atlas_image(payload)
    out_base_png.parent.mkdir(parents=True, exist_ok=True)
    base_img.save(out_base_png, optimize=True)
    return payload


def _coords_to_pixels(coords_01: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    inner = PLOT_SIZE - 2 * PLOT_PAD
    px = PLOT_X0 + PLOT_PAD + coords_01[:, 0] * inner
    py = PLOT_Y0 + PLOT_PAD + (1.0 - coords_01[:, 1]) * inner
    return px, py


def _render_base_atlas_image(atlas_2d: dict[str, Any]) -> Image.Image:
    """Render the static 50,000-dot WSL-styled background canvas + 2-row family legend."""
    bg_rgb = np.array(_hex_to_rgb(WSL_BG_HEX), dtype=np.float32)
    canvas = np.broadcast_to(bg_rgb, (CANVAS_H, CANVAS_W, 3)).copy()

    coords_01 = atlas_2d["coords_01"].numpy()
    fam_ids = atlas_2d["family_ids"].numpy()
    families = atlas_2d["families"]
    other_id = len(TOP7_FAMILIES)

    px_f, py_f = _coords_to_pixels(coords_01)
    px_i = np.round(px_f).astype(np.int32)
    py_i = np.round(py_f).astype(np.int32)

    # Draw 'other / none' first (alpha 0.35), then top-7 families largest-to-smallest (alpha 0.65), matching theta.html
    draw_order = [other_id] + list(range(other_id))
    offsets_core = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 0), (0, 1), (1, -1), (1, 0), (1, 1)]
    offsets_corners = {(-1, -1), (-1, 1), (1, -1), (1, 1)}

    for fid in draw_order:
        mask = fam_ids == fid
        if not np.any(mask):
            continue
        col = np.array(_hex_to_rgb(families[fid]["color"]), dtype=np.float32)
        base_alpha = 0.36 if fid == other_id else 0.66
        xs = px_i[mask]
        ys = py_i[mask]
        for dx, dy in offsets_core:
            a = base_alpha * (0.58 if (dx, dy) in offsets_corners else 1.0)
            xk = np.clip(xs + dx, 0, CANVAS_W - 1)
            yk = np.clip(ys + dy, 0, CANVAS_H - 1)
            # Vectorized alpha blend (np.at handles overlapping points cleanly)
            cur = canvas[yk, xk]
            canvas[yk, xk] = cur * (1.0 - a) + col * a

    img = Image.fromarray(np.clip(canvas, 0, 255).astype(np.uint8), mode="RGB")
    draw = ImageDraw.Draw(img)

    font_leg = _load_font(18, bold=False)
    font_cnt = _load_font(17, bold=False)
    font_syn = _load_font(18, bold=True)
    ink2 = _hex_to_rgb(WSL_INK2_HEX)
    muted = _hex_to_rgb(WSL_MUTED_HEX)

    # Row 1: first 6 families; Row 2: qwen3, other / none, and synthesized model beacon key
    row1 = families[:6]
    row2 = families[6:8]

    def draw_legend_row(items: list[dict[str, Any]], y_top: int, include_beacon: bool = False) -> None:
        x_cur = 34
        r_dot = 7
        for item in items:
            cy = y_top + 11
            c_rgb = _hex_to_rgb(item["color"])
            draw.ellipse((x_cur, cy - r_dot, x_cur + 2 * r_dot, cy + r_dot), fill=c_rgb)
            x_cur += 2 * r_dot + 8
            lbl = item["label"]
            draw.text((x_cur, y_top), lbl, fill=ink2, font=font_leg)
            x_cur += int(draw.textlength(lbl, font=font_leg)) + 7
            cnt_s = f"{item['count']:,}"
            draw.text((x_cur, y_top + 1), cnt_s, fill=muted, font=font_cnt)
            x_cur += int(draw.textlength(cnt_s, font=font_cnt)) + 26

        if include_beacon:
            cy = y_top + 11
            b_rgb = _hex_to_rgb(BEACON_HEX)
            ink_rgb = _hex_to_rgb(WSL_INK_HEX)
            draw.ellipse((x_cur, cy - 9, x_cur + 18, cy + 9), fill=ink_rgb)
            draw.ellipse((x_cur + 2, cy - 7, x_cur + 16, cy + 7), fill=(252, 251, 247))
            draw.ellipse((x_cur + 4, cy - 5, x_cur + 14, cy + 5), fill=b_rgb)
            x_cur += 26
            draw.text((x_cur, y_top), "synthesized model (mvm)", fill=ink_rgb, font=font_syn)

    draw_legend_row(row1, y_top=26, include_beacon=False)
    draw_legend_row(row2, y_top=62, include_beacon=True)
    return img


def get_cached_atlas_2d_and_base(auto_build: bool = True) -> tuple[dict[str, Any], Image.Image] | None:
    global _CACHED_ATLAS_2D, _CACHED_BASE_IMAGE
    if _CACHED_ATLAS_2D is not None and _CACHED_BASE_IMAGE is not None:
        return _CACHED_ATLAS_2D, _CACHED_BASE_IMAGE

    if DEFAULT_ATLAS_2D_PATH.is_file():
        _CACHED_ATLAS_2D = load_atlas_2d_file(DEFAULT_ATLAS_2D_PATH)
    elif LEGACY_ATLAS_2D_PT.is_file():
        _CACHED_ATLAS_2D = load_atlas_2d_file(LEGACY_ATLAS_2D_PT)
    elif auto_build:
        try:
            USER_CACHE_DIR.mkdir(parents=True, exist_ok=True)
            _CACHED_ATLAS_2D = compute_and_save_atlas_2d(
                out_path=USER_CACHE_DIR / "theta_3B_atlas_2d.npz",
                base_png_path=USER_CACHE_DIR / "theta_3B_atlas_base.png",
            )
        except Exception:
            return None
    else:
        return None

    if DEFAULT_ATLAS_BASE_PNG.is_file():
        _CACHED_BASE_IMAGE = Image.open(DEFAULT_ATLAS_BASE_PNG).convert("RGB")
    elif (USER_CACHE_DIR / "theta_3B_atlas_base.png").is_file():
        _CACHED_BASE_IMAGE = Image.open(USER_CACHE_DIR / "theta_3B_atlas_base.png").convert("RGB")
    else:
        _CACHED_BASE_IMAGE = _render_base_atlas_image(_CACHED_ATLAS_2D)
        try:
            USER_CACHE_DIR.mkdir(parents=True, exist_ok=True)
            _CACHED_BASE_IMAGE.save(USER_CACHE_DIR / "theta_3B_atlas_base.png", optimize=True)
        except OSError:
            pass
    return _CACHED_ATLAS_2D, _CACHED_BASE_IMAGE


def project_latent_to_atlas_2d(
    pooled_128: torch.Tensor,
    atlas: ThetaAtlas,
    coords_01: torch.Tensor,
    top_k: int = 25,
    temperature: float = 0.025,
) -> tuple[tuple[float, float], list[int], list[float]]:
    """Project a 128-d pooled Theta latent onto the 2D t-SNE map via mode-consistent cosine-kernel k-NN."""
    q = F.normalize(pooled_128.detach().float().cpu().view(1, -1), dim=-1)
    sims = (q @ atlas.embeddings_norm.T).squeeze(0)
    k = min(top_k, int(sims.numel()))
    vals, idxs = torch.topk(sims, k=k)

    nbr_xy = coords_01[idxs].float()  # [K, 2]
    raw_w = torch.softmax((vals - vals[0]) / max(temperature, 1e-4), dim=0)

    # Anchor around the top-3 highest-cosine medoid so rare cross-map t-SNE tear outliers don't pull into empty space
    anchor_xy = (nbr_xy[:3] * raw_w[:3].unsqueeze(1)).sum(dim=0) / raw_w[:3].sum().clamp(min=1e-8)
    dists_2d = (nbr_xy - anchor_xy.unsqueeze(0)).norm(dim=-1)
    inlier_mask = dists_2d <= 0.12
    if not bool(inlier_mask.any()):
        inlier_mask[0] = True

    w = raw_w * inlier_mask.float()
    w = w / w.sum().clamp(min=1e-8)
    proj_xy = (nbr_xy * w.unsqueeze(1)).sum(dim=0)
    return (
        (float(proj_xy[0].item()), float(proj_xy[1].item())),
        [int(i) for i in idxs[:8].tolist()],
        [float(v) for v in vals[:8].tolist()],
    )


def render_theta_atlas_png(
    pooled_128: torch.Tensor | list[float],
    out_path: Path,
    blueprint: str = "unknown",
    slot: str = "unknown",
    prompt: str = "",
    n_params: int | None = None,
    n_theta_tokens: int | None = None,
    verification: dict[str, Any] | None = None,
) -> Path | None:
    """Render static 50k Theta latent-space visualization PNG with a prominent beacon for the synthesized model."""
    loaded = get_cached_atlas_2d_and_base()
    atlas = get_theta_atlas("theta-3B")
    if loaded is None or atlas is None:
        return None

    atlas_2d, base_img = loaded
    vec = (
        torch.tensor(pooled_128, dtype=torch.float32)
        if not torch.is_tensor(pooled_128)
        else pooled_128.detach().float().cpu()
    )
    if vec.numel() != 128 or not bool(torch.isfinite(vec).all()):
        return None

    (x01, y01), nbr_idxs, nbr_sims = project_latent_to_atlas_2d(
        vec, atlas, atlas_2d["coords_01"]
    )
    px_arr, py_arr = _coords_to_pixels(np.array([[x01, y01]], dtype=np.float32))
    mx, my = float(px_arr[0]), float(py_arr[0])

    nbr_coords = atlas_2d["coords_01"][nbr_idxs[:5]].numpy()
    nx_arr, ny_arr = _coords_to_pixels(nbr_coords)

    # Compose overlay with RGBA alpha support for crisp rings and soft beacon glow
    img = base_img.copy().convert("RGBA")
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    odraw = ImageDraw.Draw(overlay)

    beacon_rgb = _hex_to_rgb(BEACON_HEX)
    ink_rgb = _hex_to_rgb(WSL_INK_HEX)

    # 1. Subtle dark micro-rings around the top-5 nearest 128-d Hugging Face neighbors
    for nx, ny in zip(nx_arr.tolist(), ny_arr.tolist()):
        odraw.ellipse(
            (nx - 6.5, ny - 6.5, nx + 6.5, ny + 6.5),
            outline=(*ink_rgb, 135),
            width=2,
        )

    # 1b. Precompute MultiModalFusionCartridge constituent tower coordinates & draw connector lines beneath main bullseye
    fusion_towers = (verification or {}).get("fusion_towers") or {}
    tower_points: list[tuple[str, float, float]] = []
    if isinstance(fusion_towers, dict) and len(fusion_towers) >= 2:
        for t_mod, t_rep in fusion_towers.items():
            t_emb = t_rep.get("pooled_embedding")
            if not t_emb or len(t_emb) != 128:
                continue
            (tx01, ty01), _, _ = project_latent_to_atlas_2d(
                torch.tensor(t_emb, dtype=torch.float32), atlas, atlas_2d["coords_01"]
            )
            tpx_a, tpy_a = _coords_to_pixels(np.array([[tx01, ty01]], dtype=np.float32))
            tx_p, ty_p = float(tpx_a[0]), float(tpy_a[0])
            tower_points.append((t_mod, tx_p, ty_p))
            odraw.line([(tx_p, ty_p), (mx, my)], fill=(*beacon_rgb, 150), width=2)

    # 2. Prominent concentric beacon halo + bullseye dot for the synthesized model
    for rad, alpha in ((34, 34), (24, 65)):
        odraw.ellipse(
            (mx - rad, my - rad, mx + rad, my + rad),
            fill=(*beacon_rgb, alpha),
        )
    odraw.ellipse((mx - 15, my - 15, mx + 15, my + 15), fill=(*ink_rgb, 245))
    odraw.ellipse((mx - 12, my - 12, mx + 12, my + 12), fill=(252, 251, 247, 255))
    odraw.ellipse((mx - 8.5, my - 8.5, mx + 8.5, my + 8.5), fill=(*beacon_rgb, 255))

    # 2b. Draw constituent tower dots & radially de-overlapped pills on top of halo
    if tower_points:
        t_font = _load_font(12, bold=True, mono=True)
        placed_boxes: list[tuple[float, float, float, float]] = [
            (mx - 22.0, my - 22.0, mx + 22.0, my + 22.0)
        ]
        for idx_t, (t_mod, tx_p, ty_p) in enumerate(tower_points):
            # Only draw separate mini-dot if distinct from main bullseye center (>16px away)
            dist_main = float(np.hypot(tx_p - mx, ty_p - my))
            if dist_main > 16.0:
                odraw.ellipse((tx_p - 8, ty_p - 8, tx_p + 8, ty_p + 8), fill=(*ink_rgb, 235))
                odraw.ellipse((tx_p - 5.5, ty_p - 5.5, tx_p + 5.5, ty_p + 5.5), fill=(252, 251, 247, 255))
                odraw.ellipse((tx_p - 3.5, ty_p - 3.5, tx_p + 3.5, ty_p + 3.5), fill=(*beacon_rgb, 235))

            lbl_m = f"+{t_mod}"
            lw = int(odraw.textlength(lbl_m, font=t_font)) + 12
            lh = 20
            # Push label radially outward from main bullseye, falling back to distinct angles when close
            ang = float(np.arctan2(ty_p - my, tx_p - mx)) if dist_main > 8.0 else (-0.45 + idx_t * 0.9)
            rad_off = 26.0 if dist_main <= 16.0 else 13.0
            cand_x = tx_p + np.cos(ang) * rad_off - (lw if np.cos(ang) < -0.25 else 0.0)
            cand_y = ty_p + np.sin(ang) * rad_off - lh / 2.0

            # Nudge vertically if overlapping any already-placed box or main bullseye
            for _ in range(8):
                cand_x = max(16.0, min(float(CANVAS_W - lw - 16), cand_x))
                cand_y = max(float(PLOT_Y0 + 8), min(float(FOOTER_Y0 - lh - 8), cand_y))
                clash = any(
                    not (cand_x + lw + 4 < bx0 or cand_x - 4 > bx1 or cand_y + lh + 4 < by0 or cand_y - 4 > by1)
                    for bx0, by0, bx1, by1 in placed_boxes
                )
                if not clash:
                    break
                cand_y += (24.0 if idx_t % 2 == 0 else -24.0)

            placed_boxes.append((cand_x, cand_y, cand_x + lw, cand_y + lh))
            odraw.rounded_rectangle(
                (cand_x, cand_y, cand_x + lw, cand_y + lh),
                radius=4,
                fill=(252, 251, 247, 238),
                outline=(*ink_rgb, 195),
                width=1,
            )
            odraw.text((cand_x + 6, cand_y + 3), lbl_m, fill=(*ink_rgb, 255), font=t_font)

    # 3. Auto-quadrant callout leader line + pill tag so it never clips off canvas edges
    tag_font = _load_font(15, bold=True, mono=True)
    tag_text = f"MVM · {blueprint} [{slot}]"
    tw = int(odraw.textlength(tag_text, font=tag_font))
    pill_w = tw + 22
    pill_h = 30

    dx = -44 if mx > CANVAS_W * 0.56 else 44
    dy = 42 if my < PLOT_Y0 + 160 else -42
    tx = mx + dx
    ty = my + dy
    pill_x0 = (tx - pill_w) if dx < 0 else tx
    pill_x0 = max(24.0, min(float(CANVAS_W - pill_w - 24), pill_x0))
    pill_y0 = ty - pill_h / 2.0
    pill_y0 = max(float(PLOT_Y0 + 8), min(float(FOOTER_Y0 - pill_h - 8), pill_y0))

    anchor_x = pill_x0 + pill_w if dx < 0 else pill_x0
    anchor_y = pill_y0 + pill_h / 2.0
    odraw.line([(mx, my), (anchor_x, anchor_y)], fill=(*ink_rgb, 215), width=2)
    odraw.rounded_rectangle(
        (pill_x0, pill_y0, pill_x0 + pill_w, pill_y0 + pill_h),
        radius=6,
        fill=(28, 27, 25, 236),
        outline=(*beacon_rgb, 255),
        width=2,
    )
    odraw.text((pill_x0 + 11, pill_y0 + 6), tag_text, fill=(252, 251, 247, 255), font=tag_font)

    # 4. Editorial footer strip summarizing verification & prompt at a glance
    panel_rgb = _hex_to_rgb(WSL_PANEL_HEX)
    line_rgb = _hex_to_rgb(WSL_LINE_HEX)
    odraw.rectangle((0, FOOTER_Y0, CANVAS_W, CANVAS_H), fill=(*panel_rgb, 255))
    odraw.line([(0, FOOTER_Y0), (CANVAS_W, FOOTER_Y0)], fill=(*line_rgb, 255), width=2)

    f_mono_b = _load_font(15, bold=True, mono=True)
    f_mono = _load_font(14, bold=False, mono=True)
    f_prompt = _load_font(15, bold=False, mono=False)

    ver = verification or {}
    atlas_info = ver.get("theta_50k_atlas") or {}
    maj_dom = atlas_info.get("majority_domain") or atlas.domains[nbr_idxs[0]]
    top_fam = atlas_info.get("top1_model_type") or atlas.model_types[nbr_idxs[0]]
    top_cos = atlas_info.get("top1_cosine") or round(nbr_sims[0], 4)

    parts_line1 = [f"{blueprint} ({slot})"]
    if n_params is not None and n_theta_tokens is not None:
        parts_line1.append(f"{n_params:,} params · {n_theta_tokens:,} Theta tokens")
    if "on_theta_manifold" in ver:
        status_s = "ON MANIFOLD" if ver["on_theta_manifold"] else "OFF MANIFOLD"
        r2_s = f"R²={ver.get('roundtrip_global_r2', 0.0):.3f}"
        parts_line1.append(f"{status_s} ({r2_s})")
    parts_line1.append(f"50k NN: {maj_dom}/{top_fam} (cos {top_cos:.3f})")

    max_footer_px = CANVAS_W - 64

    def fit_line(txt: str, fnt: Any, suffix: str = "...") -> str:
        if odraw.textlength(txt, font=fnt) <= max_footer_px:
            return txt
        cur_t = txt
        while len(cur_t) > 12 and odraw.textlength(cur_t + suffix, font=fnt) > max_footer_px:
            cur_t = cur_t[:-2]
        return cur_t.rstrip() + suffix

    line1 = fit_line("  |  ".join(parts_line1), f_mono_b)
    odraw.text((32, FOOTER_Y0 + 18), line1, fill=(*ink_rgb, 255), font=f_mono_b)

    zoo_info = ver.get("reference_zoo") or {}
    clean_prompt = " ".join(prompt.split())
    line2_prefix = (
        f"Zoo lineage: {zoo_info['nearest_blueprint_or_slot']} (cos {zoo_info['nearest_cosine']:.3f})  ·  "
        if "nearest_blueprint_or_slot" in zoo_info
        else ""
    )
    line2_font = f_prompt if not line2_prefix else f_mono
    if clean_prompt:
        raw_l2 = f'{line2_prefix}Prompt: "{clean_prompt}"'
        if odraw.textlength(raw_l2, font=line2_font) > max_footer_px:
            cp = clean_prompt
            while len(cp) > 8 and odraw.textlength(f'{line2_prefix}Prompt: "{cp}..."', font=line2_font) > max_footer_px:
                cp = cp[:-2]
            line2 = f'{line2_prefix}Prompt: "{cp.rstrip()}..."'
        else:
            line2 = raw_l2
    else:
        line2 = fit_line(line2_prefix.rstrip(" ·"), line2_font)
    if line2:
        odraw.text((32, FOOTER_Y0 + 48), line2, fill=(*_hex_to_rgb(WSL_INK2_HEX), 255), font=line2_font)

    out_img = Image.alpha_composite(img, overlay).convert("RGB")
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_img.save(out_path, optimize=True)
    return out_path
