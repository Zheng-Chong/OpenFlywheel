#!/usr/bin/env python3
"""Photo-unwrapped 360-deg BOPP wrap label for Nongfu Spring 550 ml Green Purified Water
(`Rigid/plastic_bottle_nongfu_green/00000`, numpy + scipy + PIL only).

Unwraps the iconic upper hero panel (emerald-green mountain & lake reflection with flying birds + red calligraphy
`农夫山泉®`) directly from `real2sim/objects/Rigid/plastic_bottle_nongfu_green/00000/reference/front.jpg`:
- Normalizes out studio horizontal shading using the clean white band above the mountain so the artwork sits
  seamlessly on pure crisp white `(248, 250, 249)` with zero baked highlights.
- Places the emerald-green top border stripe and rich deep emerald-green lower band (`#00723A`, calibrated for bright
  RTX lighting) with razor-sharp white `PURIFIED DRINKING WATER`, `饮用纯净水`, and `净含量:550ml` at `-52 deg`
  (`u = 0.855`, framed by both G1-D robot `-Y` cameras and `check_object.py`'s `-17 deg` preview camera).
- Draws a clean matching green-and-white back info panel (product specs, `配料：水`, `GB 17323`, `GB 19298`,
  EAN-13 barcode `6 921168 509256`) 180 deg opposite at `+128 deg` (`u = 0.355`).

Usage:
    python3 scripts/objects/nongfu_green_label.py OUT.png [--hero-crop HERO.png]
"""

from __future__ import annotations

import argparse
import math
import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from scipy import ndimage

REF_DIR = Path(__file__).resolve().parents[2] / "real2sim/objects/Rigid/plastic_bottle_nongfu_green/00000/reference"
TEX_SIZE = (2048, 960)  # circumference 204.2 mm x label height 93.4 mm (~10.1 px/mm)
FRONT_AZIMUTH_DEG = -52.0  # u = 0.855
BACK_AZIMUTH_DEG = FRONT_AZIMUTH_DEG + 180.0  # u = 0.355

# Exact calibration on `reference/front.jpg` (800 x 800 upright studio shot)
CAN_CX = 399.5
CAN_R_PX = 96.0
CAM_DIST_OVER_R = 10.0
Y_LBL_TOP = 372.0
Y_WHITE_TOP = 379.0
Y_GREEN_TOP = 536.0
Y_LBL_BOT = 652.0

# Clean brand palette (calibrated for bright RTX sun so emerald green stays rich deep Nongfu forest green)
WHITE_BG = np.array([248.0, 250.0, 249.0], dtype=np.float32)
GREEN_BAND = (0, 84, 42)  # rich deep forest emerald green (sRGB)
GREEN_DARK = (0, 62, 30)

FONT_DIRS = [
    os.environ.get("CJK_FONT_DIR"),
    "/usr/share/fonts/opentype/noto",
    "/usr/share/fonts/truetype/noto",
    "/System/Library/Fonts",
    "/System/Library/Fonts/Supplemental",
]
FONT_CANDIDATES = {
    "light": [
        ("Hiragino Sans GB.ttc", 0),
        ("NotoSansCJK-Regular.ttc", 2),
        ("STHeiti Light.ttc", 0),
        ("DejaVuSans.ttf", 0),
    ],
    "regular": [
        ("Hiragino Sans GB.ttc", 0),
        ("STHeiti Light.ttc", 0),
        ("NotoSansCJK-Regular.ttc", 2),
        ("DejaVuSans.ttf", 0),
    ],
    "bold": [
        ("Hiragino Sans GB.ttc", 2),
        ("STHeiti Medium.ttc", 1),
        ("NotoSansCJK-Bold.ttc", 2),
        ("DejaVuSans-Bold.ttf", 0),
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
    spacing_px: float = 0.0,
) -> None:
    if spacing_px <= 0.0:
        box = draw.textbbox((0, 0), text, font=f)
        w, h = box[2] - box[0], box[3] - box[1]
        draw.text((cx - w / 2 - box[0], cy - h / 2 - box[1]), text, font=f, fill=fill)
        return
    widths = [draw.textlength(ch, font=f) for ch in text]
    total_w = sum(widths) + spacing_px * max(len(text) - 1, 0)
    box = draw.textbbox((0, 0), text, font=f)
    h = box[3] - box[1]
    x = cx - total_w / 2.0
    y = cy - h / 2.0 - box[1]
    for ch, cw in zip(text, widths):
        draw.text((x, y), ch, font=f, fill=fill)
        x += cw + spacing_px


def _extract_upper_hero(ref_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Normalize studio shading out of the upper white label band and return (rgb, alpha) on the 800x800 photo."""
    src = Image.open(ref_path).convert("RGB")
    sharp = src.filter(ImageFilter.UnsharpMask(radius=1.2, percent=70, threshold=3))
    arr = np.asarray(sharp, dtype=np.float32)
    h, w, _ = arr.shape

    # Measure studio white-paper illumination profile from clean white rows right above the mountain (y=381..389)
    # and clean white strip between mountain and red text (y=483..487)
    white_strip = np.median(arr[381:390, :, :], axis=0)  # (800, 3)
    white_strip = ndimage.gaussian_filter1d(white_strip, sigma=3.0, axis=0)
    # Normalize each column so pure white paper maps cleanly to WHITE_BG (248, 250, 249)
    gain = WHITE_BG[None, :] / np.maximum(white_strip, 120.0)
    gain = np.clip(gain, 0.85, 1.40)
    norm_rgb = np.clip(arr * gain[None, :, :], 0.0, 255.0)

    # Slight saturation/contrast lift on non-white pixels (mountain emerald & red calligraphy)
    gray = norm_rgb.mean(axis=2, keepdims=True)
    chroma = np.linalg.norm(norm_rgb - gray, axis=2)
    luma_drop = 248.0 - gray[:, :, 0]

    # Soft mask strictly inside the upper white hero band (y=383..533, x=322..478)
    yy, xx = np.mgrid[0:h, 0:w]
    in_hero = (yy >= 383) & (yy <= 533) & (xx >= 322) & (xx <= 478)
    # Keep pixels that have visible ink (mountain/lake/birds or red 农夫山泉)
    ink_strength = np.maximum((chroma - 10.0) / 28.0, (luma_drop - 14.0) / 38.0)
    alpha = np.clip(ink_strength, 0.0, 1.0) * in_hero.astype(np.float32)
    # Clean away tiny JPEG noise on white paper
    alpha = np.where(alpha < 0.08, 0.0, alpha)
    alpha = ndimage.gaussian_filter(alpha, sigma=0.55)

    # Boost ink richness slightly so red 农夫山泉 and emerald mountain stay vivid under bright RTX lighting
    boosted = np.clip(gray + (norm_rgb - gray) * 1.22, 0.0, 255.0)
    return boosted, alpha


def _draw_barcode(
    draw: ImageDraw.ImageDraw, x0: int, y0: int, w: int, h: int, digits: str, rng: np.random.Generator
) -> None:
    draw.rounded_rectangle([x0 - 10, y0 - 8, x0 + w + 10, y0 + h + 8], radius=6, fill=(255, 255, 255))
    bits = [1, 0, 1] + list(rng.integers(0, 2, 42)) + [0, 1, 0, 1, 0] + list(rng.integers(0, 2, 42)) + [1, 0, 1]
    bw = w / len(bits)
    for i, b in enumerate(bits):
        if b:
            draw.rectangle([x0 + i * bw, y0, x0 + (i + 1) * bw - 0.3, y0 + h * 0.78], fill=(16, 20, 18))
    f = _load_font("regular", int(h * 0.135))
    if f is not None:
        _draw_text_centered(draw, digits, f, x0 + w / 2, y0 + h * 0.89, (16, 20, 18))


def render_photo_label(ref_dir: Path = REF_DIR, size: tuple[int, int] = TEX_SIZE) -> Image.Image:
    """Render the 360-deg wrap label for Nongfu Spring 550 ml Green Purified Water."""
    ref_path = ref_dir / "front.jpg"
    if not ref_path.exists():
        raise FileNotFoundError(f"Missing green Nongfu Spring reference photo: {ref_path}")

    hero_rgb, hero_alpha = _extract_upper_hero(ref_path)
    tw, th = size

    # Vertical band boundaries matching `front.jpg` proportions (Y_LBL_TOP=372 .. Y_LBL_BOT=652, H=280 px)
    lbl_h = Y_LBL_BOT - Y_LBL_TOP
    y_top_stripe_end = int(round((Y_WHITE_TOP - Y_LBL_TOP) / lbl_h * th))  # ~24 px
    y_green_start = int(round((Y_GREEN_TOP - Y_LBL_TOP) / lbl_h * th))  # ~562 px

    # Base canvas: white upper band + emerald-green top trim + rich emerald-green lower band
    canvas = np.broadcast_to(WHITE_BG, (th, tw, 3)).copy()
    canvas[:y_top_stripe_end, :, :] = np.array(GREEN_BAND, dtype=np.float32)
    canvas[y_green_start:, :, :] = np.array(GREEN_BAND, dtype=np.float32)

    # Cylindrical perspective unwrap of the upper white hero panel centered at FRONT_AZIMUTH_DEG = -52 deg (u = 0.855)
    u_grid = (np.arange(tw, dtype=np.float64) + 0.5) / tw
    v_grid = (np.arange(th, dtype=np.float64) + 0.5) / th
    u_front = (FRONT_AZIMUTH_DEG % 360.0) / 360.0
    du = ((u_grid - u_front + 0.5) % 1.0) - 0.5
    theta = du * (2.0 * math.pi)

    sin_t = np.sin(theta)
    cos_t = np.cos(theta)
    x_proj = CAN_CX + CAN_R_PX * (sin_t * CAM_DIST_OVER_R / np.maximum(CAM_DIST_OVER_R - cos_t, 1.0))
    y_proj = Y_LBL_TOP + v_grid * lbl_h
    valid_u = (np.abs(theta) <= math.radians(56.0)) & (x_proj >= 322.0) & (x_proj <= 478.0)

    yy_q, xx_q = np.meshgrid(y_proj, x_proj, indexing="ij")
    coords = np.array([yy_q, xx_q])
    s_rgb = np.stack(
        [ndimage.map_coordinates(hero_rgb[:, :, c], coords, order=1, mode="nearest") for c in range(3)],
        axis=-1,
    )
    s_a = ndimage.map_coordinates(hero_alpha, coords, order=1, mode="nearest")
    s_a[:, ~valid_u] = 0.0
    s_a[:y_top_stripe_end, :] = 0.0
    s_a[y_green_start:, :] = 0.0

    comp = s_rgb * s_a[:, :, None] + canvas * (1.0 - s_a[:, :, None])
    img = Image.fromarray(np.clip(comp, 0, 255).astype(np.uint8), mode="RGB")
    d = ImageDraw.Draw(img)

    # Crisp subtle bottom highlight rule inside green band (gives real BOPP depth)
    d.rectangle([0, y_green_start, tw, y_green_start + 3], fill=(24, 148, 82))

    has_cjk = _has_cjk_font()
    cx_f = int(u_front * tw)
    green_h = th - y_green_start

    # --- Front lower emerald-green band text (matching front.jpg exact layout & clean typography) ---
    f_en = _load_font("bold", int(0.095 * green_h))
    f_zh = _load_font("light", int(0.255 * green_h))
    f_vol = _load_font("regular", int(0.110 * green_h))
    white_txt = (248, 252, 250)
    for shift in (0, -tw):
        cx = cx_f + shift
        if f_en is not None:
            _draw_text_centered(
                d, "PURIFIED DRINKING WATER", f_en, cx, y_green_start + int(0.150 * green_h), white_txt, spacing_px=1.2
            )
        if f_zh is not None:
            _draw_text_centered(
                d,
                "饮用纯净水" if has_cjk else "PURE WATER",
                f_zh,
                cx,
                y_green_start + int(0.455 * green_h),
                white_txt,
                spacing_px=5.0 if has_cjk else 3.0,
            )
        if f_vol is not None:
            _draw_text_centered(
                d,
                "净含量:550ml" if has_cjk else "NET 550mL",
                f_vol,
                cx,
                y_green_start + int(0.825 * green_h),
                white_txt,
                spacing_px=1.5,
            )

    # --- Back panel (+128 deg, u = 0.355): authentic Chinese Purified Drinking Water info & barcode ---
    u_back = (BACK_AZIMUTH_DEG % 360.0) / 360.0
    cx_b = int(u_back * tw)
    bw = int(0.34 * tw)
    bx0, bx1 = cx_b - bw // 2, cx_b + bw // 2

    f_bhdr = _load_font("bold", int(0.036 * th))
    f_btbl = _load_font("regular", int(0.029 * th))
    f_bfine = _load_font("regular", int(0.026 * th))
    ink = (26, 48, 36)

    if f_bhdr is not None and f_btbl is not None and f_bfine is not None:
        # Upper white section of back: product details + water source statement
        hdr = "农夫山泉 饮用纯净水" if has_cjk else "NONGFU SPRING PURIFIED WATER"
        _draw_text_centered(d, hdr, f_bhdr, cx_b, int(0.095 * th), GREEN_BAND)
        d.line([(bx0 + 24, int(0.135 * th)), (bx1 - 24, int(0.135 * th))], fill=GREEN_BAND, width=3)

        spec_lines = (
            [
                "产品名称：饮用纯净水",
                "配    料：水（源自千岛湖等天然水源，经多重过滤净化）",
                "执行标准：GB 17323、GB 19298",
                "保 质 期：24个月    生产日期：见瓶身或瓶盖",
                "贮存条件：常温保存，避免阳光直晒及冰冻",
                "出品商：农夫山泉股份有限公司",
                "服务热线：400-809-6666   产地：中国浙江",
            ]
            if has_cjk
            else [
                "Product: Purified Drinking Water",
                "Ingredients: Purified Water (multi-stage filtered)",
                "Standards: GB 17323, GB 19298",
                "Shelf life: 24 months  |  Best before: See cap",
                "Store at room temperature away from direct sunlight.",
                "Producer: Nongfu Spring Co., Ltd.",
                "Net Content: 550 mL",
            ]
        )
        y_ln = int(0.165 * th)
        for line in spec_lines:
            d.text((bx0 + 28, y_ln), line, font=f_btbl, fill=ink)
            y_ln += int(0.056 * th)

        # Lower emerald-green section of back: white barcode box + recycling/net content note
        rng = np.random.default_rng(2026121702)
        bc_w, bc_h = int(0.46 * bw), int(0.62 * green_h)
        _draw_barcode(d, bx0 + 36, y_green_start + int(0.18 * green_h), bc_w, bc_h, "6 921168 509256", rng)

        rx = bx1 - int(0.24 * bw)
        if has_cjk:
            _draw_text_centered(d, "饮用纯净水", f_bhdr, rx, y_green_start + int(0.30 * green_h), white_txt)
            _draw_text_centered(d, "净含量：550ml", f_btbl, rx, y_green_start + int(0.54 * green_h), white_txt)
            _draw_text_centered(
                d, "请爱护环境 · 可回收 PET", f_bfine, rx, y_green_start + int(0.76 * green_h), white_txt
            )
        else:
            _draw_text_centered(d, "PURE WATER", f_bhdr, rx, y_green_start + int(0.32 * green_h), white_txt)
            _draw_text_centered(d, "NET 550 mL", f_btbl, rx, y_green_start + int(0.56 * green_h), white_txt)
            _draw_text_centered(d, "RECYCLABLE PET", f_bfine, rx, y_green_start + int(0.78 * green_h), white_txt)

    return img


def main() -> None:
    ap = argparse.ArgumentParser(description="Unwrap Nongfu Spring 550 ml Green Purified Water 360-deg wrap label.")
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
        Image.fromarray(rolled[:, 520:1528]).save(args.hero_crop, format="PNG")
        print(f"wrote {args.hero_crop}")


if __name__ == "__main__":
    main()
