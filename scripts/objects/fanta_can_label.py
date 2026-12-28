#!/usr/bin/env python3
"""Photo-unwrapped 360-deg wrap texture for Fanta 350 ml Orange sleek can (`Rigid/soda_can/00020`).

Unwraps the real Chinese 2023+ Fanta Orange hero logo (`芬达` deep-navy 3D badge, green citrus leaf, white ring,
green `橙味汽水` tag, and two overlapping orange wedges) directly from the reference product image in
`real2sim/objects/Rigid/soda_can/00020/reference/front.jpg`:
- Deskews the foreground left can (`-15.5 deg`) to strictly vertical walls.
- Measures the vertical studio highlight/shading curve on the pure orange body bands above and below the logo so
  only authentic non-body logo pixels (white `芬达` & ring, deep-navy badge, green leaf & `橙味汽水` tag, and the
  two orange wedges) are lifted onto a clean, specular-free satin tangerine-orange aluminum base.
- Unwraps with finite-distance cylindrical perspective projection centered at `FRONT_AZIMUTH_DEG = -52 deg`
  (`u = 0.855`, cleanly framed by both G1-D robot `-Y` cameras and `check_object.py`'s `-17 deg` preview camera).
- Adds a crisp lower-left front energy pill + `净含量:350毫升` matching the photo placement, plus a clean back
  Chinese nutrition table, ingredients block, and EAN-13 barcode centered 180 deg opposite (`+128 deg`, `u = 0.355`).

Usage:
    python3 scripts/objects/fanta_can_label.py OUT.png [--hero-crop HERO.png]
"""

from __future__ import annotations

import argparse
import math
import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from scipy import ndimage

REF_DIR = Path(__file__).resolve().parents[2] / "real2sim/objects/Rigid/soda_can/00020/reference"
TEX_SIZE = (2048, 1600)  # circumference 182.2 mm x painted height 143.5 mm (~11.2 px/mm)
FRONT_AZIMUTH_DEG = -52.0  # u = 0.855 (front hero visible from both -Y robot and -17 deg preview)
BACK_AZIMUTH_DEG = FRONT_AZIMUTH_DEG + 180.0  # u = 0.355

# Calibration of the deskewed foreground left can in `reference/front.jpg` (864 x 1024 -> rotated -15.5 deg)
DESKEW_DEG = -15.5
CROP_BOX = (320, 325, 610, 1025)  # 290 x 700 upright can crop
CAN_CX = 145.5
CAN_R_EFF = 138.0  # slight margin over 133.5 px silhouette so +/-73 deg unwraps with minimal limb stretch
CAM_DIST_OVER_R = 9.0
Y_PAINT_TOP = 24.0
Y_PAINT_BOT = 648.0

# Clean uniform Fanta tangerine-orange paint albedo (calibrated for bright RTX lighting; metallic sheen adds gold)
TARGET_ORANGE = np.array([244.0, 114.0, 0.0], dtype=np.float32)

FONT_DIRS = [
    os.environ.get("CJK_FONT_DIR"),
    "/usr/share/fonts/opentype/noto",
    "/usr/share/fonts/truetype/noto",
    "/System/Library/Fonts",
    "/System/Library/Fonts/Supplemental",
]
FONT_CANDIDATES = {
    "bold": [
        ("Hiragino Sans GB.ttc", 2),
        ("STHeiti Medium.ttc", 1),
        ("NotoSansCJK-Bold.ttc", 2),
        ("DejaVuSans-Bold.ttf", 0),
    ],
    "regular": [
        ("Hiragino Sans GB.ttc", 0),
        ("STHeiti Light.ttc", 0),
        ("STHeiti Medium.ttc", 1),
        ("NotoSansCJK-Regular.ttc", 2),
        ("DejaVuSans.ttf", 0),
    ],
}


def _load_font(role: str, px: int) -> ImageFont.FreeTypeFont | None:
    for d in filter(None, FONT_DIRS):
        for fname, idx in FONT_CANDIDATES[role]:
            p = Path(d) / fname
            if p.exists():
                return ImageFont.truetype(str(p), max(int(px), 8), index=idx)
    return None


def _has_cjk_font() -> bool:
    for d in filter(None, FONT_DIRS):
        for fname, _ in FONT_CANDIDATES["bold"]:
            if "DejaVu" not in fname and (Path(d) / fname).exists():
                return True
    return False


def _draw_text_centered(
    draw: ImageDraw.ImageDraw,
    text: str,
    f: ImageFont.FreeTypeFont,
    cx: float,
    cy: float,
    fill: tuple[int, ...],
    stroke_width: int = 0,
    stroke_fill: tuple[int, ...] | None = None,
) -> None:
    box = draw.textbbox((0, 0), text, font=f, stroke_width=stroke_width)
    w, h = box[2] - box[0], box[3] - box[1]
    draw.text(
        (cx - w / 2 - box[0], cy - h / 2 - box[1]),
        text,
        font=f,
        fill=fill,
        stroke_width=stroke_width,
        stroke_fill=stroke_fill,
    )


def _extract_upright_logo(ref_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Deskew `front.jpg` and compute the clean RGB crop + soft foreground alpha mask of the hero logo."""
    src = Image.open(ref_path).convert("RGB")
    rot = src.rotate(DESKEW_DEG, resample=Image.Resampling.BICUBIC, expand=True)
    crop = rot.crop(CROP_BOX)
    arr = np.asarray(crop, dtype=np.float32)
    h, w, _ = arr.shape

    # Measure smooth horizontal studio lighting curve from clean orange bands above & below the logo
    bg_top = np.median(arr[65:140, :, :], axis=0)
    bg_bot = np.median(arr[510:620, :, :], axis=0)
    bg_bot[:100] = bg_top[:100]  # lower-left holds the energy lozenge
    bg_top = ndimage.gaussian_filter1d(bg_top, sigma=2.5, axis=0)
    bg_bot = ndimage.gaussian_filter1d(bg_bot, sigma=2.5, axis=0)

    t_y = np.clip((np.arange(h, dtype=np.float32) - 102.0) / (565.0 - 102.0), 0.0, 1.0)[:, None, None]
    bg_2d = bg_top[None, :, :] * (1.0 - t_y) + bg_bot[None, :, :] * t_y
    diff = np.linalg.norm(arr - bg_2d, axis=2)

    yy, xx = np.mgrid[0:h, 0:w]
    # Strictly inside the painted cylinder walls (tighter on lower-right to exclude background shadow sliver)
    right_lim = np.where(yy > 440, 274, 276)
    in_can = (xx >= 13) & (xx <= right_lim) & (yy >= 158) & (yy <= 486)

    r_ch, g_ch, b_ch = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]

    # Core non-body logo elements: crisp white lettering/ring, deep-navy 3D badge, green leaf & tag
    is_white = (b_ch > 95) & (r_ch > 160) & (g_ch > 140)
    is_blue = (b_ch > 40) & (r_ch < 145) & ((b_ch - r_ch > -35) | (r_ch < 95))
    is_green = (g_ch > r_ch * 0.72) & (g_ch > 75) & (r_ch < 165) & (b_ch < 145)

    # Shaded orange can body (to exclude around the white ring so clean uniform orange fills inside the circle)
    is_orange_body = (r_ch > 120) & (g_ch > 42) & (r_ch > g_ch * 1.42) & (b_ch < 54)

    # Two overlapping orange wedges in lower-right (y=368..485, x=130..276)
    in_slice_box = (yy >= 368) & (yy <= 484) & (xx >= 130) & (xx <= right_lim)
    slice_rim = in_slice_box & ((b_ch > 36) | (g_ch > 166) | (diff > 28.0))
    slice_closed = ndimage.binary_closing(slice_rim, iterations=3)
    slice_filled = ndimage.binary_fill_holes(slice_closed)
    lbl_s, _ = ndimage.label(slice_filled)
    sz_s = np.bincount(lbl_s.ravel())
    sz_s[0] = 0
    slice_mask = np.isin(lbl_s, np.where(sz_s > 400)[0])

    # Thin white circle arc (including warm anti-aliased edge pixels)
    white_arc = in_can & (b_ch > 60) & (r_ch > 195) & (g_ch > 145) & (diff > 34.0)
    strong_non_orange = in_can & (diff > 40.0) & (~is_orange_body)

    fg_raw = in_can & (is_white | is_blue | is_green | slice_mask | white_arc | strong_non_orange)

    # Remove tiny condensation water droplets on the orange body
    lbl, _ = ndimage.label(ndimage.binary_dilation(fg_raw, iterations=1))
    sz = np.bincount(lbl.ravel())
    sz[0] = 0
    fg = np.isin(lbl, np.where(sz > 250)[0]) & fg_raw

    # Fill only small interior pinholes (< 140 px) inside letters/leaf/slices, keeping the clean orange body inside
    # the white circular arc
    inv_lbl, _ = ndimage.label(~fg)
    inv_sz = np.bincount(inv_lbl.ravel())
    fg = fg | np.isin(inv_lbl, np.where(inv_sz < 140)[0])

    # Smooth feathered alpha + gentle right-limb taper near x = 274..276 so the far-right slice ends cleanly
    alpha = ndimage.gaussian_filter(fg.astype(np.float32), sigma=0.85)
    alpha = np.clip((alpha - 0.14) / 0.70, 0.0, 1.0)
    limb_fade = np.clip((276.5 - xx.astype(np.float32)) / 3.0, 0.0, 1.0)
    alpha *= limb_fade

    # Light sharpening on the RGB crop so unwrapped white lettering & orange wedges stay crisp
    sharp = np.asarray(crop.filter(ImageFilter.UnsharpMask(radius=1.3, percent=65, threshold=4)), dtype=np.float32)
    return sharp, alpha


def _draw_front_lower_marks(img: Image.Image, w: int, h: int, has_cjk: bool) -> None:
    """Draw the crisp lower-left energy lozenge and `净含量:350毫升` matching `front.jpg`."""
    d = ImageDraw.Draw(img)
    u_mark = ((FRONT_AZIMUTH_DEG - 48.0) % 360.0) / 360.0  # ~-48 deg left of hero center -> lower-left front
    cx_m = int(u_mark * w)

    # White-and-blue vertical energy pill (matching the real Chinese Coca-Cola/Fanta front-of-pack GDA lozenge)
    pw, ph = int(0.038 * w), int(0.102 * h)
    py = int(0.775 * h)
    x0, y0, x1, y1 = cx_m - pw // 2, py - ph // 2, cx_m + pw // 2, py + ph // 2
    d.rounded_rectangle(
        [x0, y0, x1, y1], radius=pw // 2, fill=(255, 255, 255, 248), outline=(235, 105, 0, 255), width=3
    )
    # Lower blue band for NRV%
    d.rounded_rectangle(
        [x0 + 5, int(y0 + 0.66 * ph), x1 - 5, y1 - 5],
        radius=pw // 3,
        fill=(14, 42, 132, 255),
    )

    f_tiny = _load_font("bold", int(0.0125 * h))
    f_val = _load_font("bold", int(0.0175 * h))
    f_vol = _load_font("bold", int(0.025 * h))
    if f_tiny is not None and f_val is not None:
        if has_cjk:
            _draw_text_centered(d, "每份", f_tiny, cx_m, y0 - int(0.014 * h), (255, 255, 255, 235))
            _draw_text_centered(d, "能量", f_tiny, cx_m, y0 + int(0.17 * ph), (28, 38, 86, 255))
            _draw_text_centered(d, "658", f_val, cx_m, y0 + int(0.37 * ph), (14, 42, 132, 255))
            _draw_text_centered(d, "千焦", f_tiny, cx_m, y0 + int(0.54 * ph), (28, 38, 86, 255))
            _draw_text_centered(d, "8%", f_val, cx_m, y0 + int(0.82 * ph), (255, 255, 255, 255))
        else:
            _draw_text_centered(d, "658", f_val, cx_m, y0 + int(0.34 * ph), (14, 42, 132, 255))
            _draw_text_centered(d, "kJ", f_tiny, cx_m, y0 + int(0.52 * ph), (28, 38, 86, 255))
            _draw_text_centered(d, "8%", f_val, cx_m, y0 + int(0.82 * ph), (255, 255, 255, 255))

    if f_vol is not None:
        vol_txt = "净含量:350毫升" if has_cjk else "NET 350mL"
        _draw_text_centered(
            d,
            vol_txt,
            f_vol,
            cx_m + int(0.008 * w),
            int(0.874 * h),
            (255, 255, 255, 248),
            stroke_width=2,
            stroke_fill=(176, 62, 0, 230),
        )


def _draw_barcode(
    draw: ImageDraw.ImageDraw, x0: int, y0: int, w: int, h: int, digits: str, rng: np.random.Generator
) -> None:
    draw.rounded_rectangle([x0 - 12, y0 - 8, x0 + w + 12, y0 + h + 8], radius=8, fill=(255, 255, 255, 252))
    bits = [1, 0, 1] + list(rng.integers(0, 2, 42)) + [0, 1, 0, 1, 0] + list(rng.integers(0, 2, 42)) + [1, 0, 1]
    bw = w / len(bits)
    for i, b in enumerate(bits):
        if b:
            draw.rectangle([x0 + i * bw, y0, x0 + (i + 1) * bw - 0.3, y0 + h * 0.78], fill=(15, 15, 18))
    f = _load_font("regular", int(h * 0.18))
    if f is not None:
        _draw_text_centered(draw, digits, f, x0 + w / 2, y0 + h * 0.89, (18, 18, 22))


def _draw_back_panel(img: Image.Image, w: int, h: int, has_cjk: bool) -> None:
    """Draw the back Chinese nutrition facts, ingredients, and EAN-13 barcode at +128 deg (u = 0.355)."""
    d = ImageDraw.Draw(img)
    rng = np.random.default_rng(20261217)
    u_back = (BACK_AZIMUTH_DEG % 360.0) / 360.0
    cx_b = int(u_back * w)
    bw = int(0.320 * w)
    bx0, bx1 = cx_b - bw // 2, cx_b + bw // 2

    # Clean white-printed nutrition table directly on a subtle deep-orange translucent frame (authentic Chinese can)
    d.rounded_rectangle(
        [bx0, int(0.115 * h), bx1, int(0.905 * h)],
        radius=16,
        fill=(212, 78, 0, 160),
        outline=(255, 246, 232, 230),
        width=3,
    )

    f_hdr = _load_font("bold", int(0.025 * h))
    f_tbl = _load_font("regular", int(0.020 * h))
    f_tbl_b = _load_font("bold", int(0.020 * h))
    f_fine = _load_font("regular", int(0.0175 * h))
    white = (255, 255, 255, 252)
    line_col = (255, 236, 208, 225)

    tx0, tx1 = bx0 + 24, bx1 - 24
    if f_hdr is not None and f_tbl is not None and f_tbl_b is not None and f_fine is not None:
        title = "芬达 橙味汽水 · 营养成分表" if has_cjk else "FANTA ORANGE · NUTRITION FACTS"
        d.rounded_rectangle([bx0 + 18, int(0.135 * h), bx1 - 18, int(0.195 * h)], radius=10, fill=(14, 42, 132, 245))
        _draw_text_centered(d, title, f_hdr, cx_b, int(0.165 * h), white)

        rows = (
            [
                ("项目", "每100毫升", "NRV%"),
                ("能量", "188 千焦", "2%"),
                ("蛋白质", "0 克", "0%"),
                ("脂肪", "0 克", "0%"),
                ("碳水化合物", "11.1 克", "4%"),
                ("  — 糖", "11.1 克", "—"),
                ("钠", "13 毫克", "1%"),
            ]
            if has_cjk
            else [
                ("Nutrient", "Per 100 mL", "NRV%"),
                ("Energy", "188 kJ", "2%"),
                ("Protein", "0 g", "0%"),
                ("Fat", "0 g", "0%"),
                ("Carbohydrate", "11.1 g", "4%"),
                ("  - Sugars", "11.1 g", "-"),
                ("Sodium", "13 mg", "1%"),
            ]
        )
        ty0, rh = int(0.212 * h), int(0.039 * h)
        for i, (k, val, nrv) in enumerate(rows):
            y = ty0 + i * rh
            if i == 0:
                d.rectangle([tx0, y, tx1, y + rh], fill=(176, 62, 0, 210))
            d.line([(tx0, y), (tx1, y)], fill=line_col, width=2)
            fn = f_tbl_b if i == 0 else f_tbl
            d.text((tx0 + 12, y + 8), k, font=fn, fill=white)
            d.text((tx0 + int(0.45 * (tx1 - tx0)), y + 8), val, font=fn, fill=white)
            d.text((tx1 - 116, y + 8), nrv, font=fn, fill=white)
        y_end = ty0 + len(rows) * rh
        d.rectangle([tx0, ty0, tx1, y_end], outline=white, width=2)

        info_lines = (
            [
                "产品类型：果汁型碳酸饮料（汽水）",
                "配料：水、果葡糖浆、白砂糖、食品添加剂",
                "（二氧化碳、柠檬酸、苯甲酸钠、六偏磷酸钠、",
                "日落黄、诱惑红）、食用香精。",
                "保质期：12个月   执行标准：GB/T 10792",
                "贮存条件：禁止加热或0℃以下冷冻，",
                "避免阳光直晒。净含量：350毫升",
            ]
            if has_cjk
            else [
                "Orange Flavored Carbonated Beverage",
                "Ingredients: Carbonated Water, HFCS, Sugar,",
                "Citric Acid, Sodium Benzoate, Sunset Yellow,",
                "Natural & Artificial Orange Flavors.",
                "Shelf life: 12 months  |  Standard: GB/T 10792",
                "Store in a cool, dry place. Do not freeze.",
                "Net Content: 350 mL",
            ]
        )
        fy = y_end + int(0.020 * h)
        for line in info_lines:
            d.text((tx0 + 4, fy), line, font=f_fine, fill=white)
            fy += int(0.028 * h)

    bc_w = int(0.56 * bw)
    bc_h = int(0.115 * h)
    _draw_barcode(d, cx_b - bc_w // 2, int(0.755 * h), bc_w, bc_h, "6 928804 011241", rng)


def render_photo_label(ref_dir: Path = REF_DIR, size: tuple[int, int] = TEX_SIZE) -> Image.Image:
    """Unwrap the real Fanta Orange logo from `ref_dir/front.jpg` onto a 360-deg `size` wrap texture."""
    ref_path = ref_dir / "front.jpg"
    if not ref_path.exists():
        raise FileNotFoundError(f"Missing Fanta reference photo: {ref_path}")

    sharp_rgb, alpha = _extract_upright_logo(ref_path)
    tw, th = size

    # Row 0 = painted top (Y_PAINT_TOP), Row th-1 = painted bottom (Y_PAINT_BOT)
    u_grid = (np.arange(tw, dtype=np.float64) + 0.5) / tw
    v_grid = (np.arange(th, dtype=np.float64) + 0.5) / th

    u_front = (FRONT_AZIMUTH_DEG % 360.0) / 360.0
    du = ((u_grid - u_front + 0.5) % 1.0) - 0.5
    theta = du * (2.0 * math.pi)

    sin_t = np.sin(theta)
    cos_t = np.cos(theta)
    x_proj = CAN_CX + CAN_R_EFF * (sin_t * CAM_DIST_OVER_R / np.maximum(CAM_DIST_OVER_R - cos_t, 1.0))
    valid_u = (np.abs(theta) <= math.radians(73.5)) & (x_proj >= 13.0) & (x_proj <= 276.0)
    y_proj = Y_PAINT_TOP + v_grid * (Y_PAINT_BOT - Y_PAINT_TOP)

    yy_q, xx_q = np.meshgrid(y_proj, x_proj, indexing="ij")
    coords = np.array([yy_q, xx_q])
    sampled_rgb = np.stack(
        [ndimage.map_coordinates(sharp_rgb[:, :, c], coords, order=1, mode="nearest") for c in range(3)],
        axis=-1,
    )
    sampled_a = ndimage.map_coordinates(alpha, coords, order=1, mode="nearest")
    sampled_a[:, ~valid_u] = 0.0

    # Clean smooth satin tangerine-orange base (very subtle vertical depth gradient)
    bg = np.broadcast_to(TARGET_ORANGE, (th, tw, 3)).copy()
    v_prof = 1.0 - 0.045 * (2.0 * v_grid[:, None] - 1.0) ** 2
    bg = np.clip(bg * v_prof[:, :, None], 0.0, 255.0)

    out_rgb = sampled_rgb * sampled_a[:, :, None] + bg * (1.0 - sampled_a[:, :, None])
    img = Image.fromarray(np.clip(out_rgb, 0, 255).astype(np.uint8), mode="RGB").convert("RGBA")

    has_cjk = _has_cjk_font()
    _draw_front_lower_marks(img, tw, th, has_cjk)
    _draw_back_panel(img, tw, th, has_cjk)
    return img.convert("RGB")


def main() -> None:
    ap = argparse.ArgumentParser(description="Unwrap Fanta 350 ml sleek can 360-deg wrap texture from reference photo.")
    ap.add_argument("out", type=Path, help="Output PNG path")
    ap.add_argument("--ref-dir", type=Path, default=REF_DIR, help="Directory containing front.jpg")
    ap.add_argument("--hero-crop", type=Path, default=None, help="Optional centered hero preview crop path")
    args = ap.parse_args()

    img = render_photo_label(args.ref_dir, TEX_SIZE)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    img.save(args.out, format="PNG")
    print(f"wrote {args.out} ({img.size[0]}x{img.size[1]})")

    if args.hero_crop is not None:
        arr = np.asarray(img)
        u_front = (FRONT_AZIMUTH_DEG % 360.0) / 360.0
        rolled = np.roll(arr, int((0.5 - u_front) * img.width), axis=1)
        args.hero_crop.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(rolled[:, 420:1628]).save(args.hero_crop, format="PNG")
        print(f"wrote {args.hero_crop}")


if __name__ == "__main__":
    main()
