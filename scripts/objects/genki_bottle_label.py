#!/usr/bin/env python3
"""Photo-unwrapped 360-deg shrink-sleeve texture for Genki Forest 480 ml White Peach Sparkling Water
(`Rigid/plastic_bottle_genki/00000`, numpy + scipy + PIL only).

Unwraps the two real upright reference photos in `real2sim/objects/Rigid/plastic_bottle_genki/00000/reference/`:
- `front.jpg` (IMG_5297): front hero panel (red collar `新！爆爽升级`, brush `气`, `元气森林 气泡水 0糖 0脂 0卡`,
  sliced white peach + `爆汁白桃`), placed at `FRONT_AZIMUTH_DEG = -52 deg` (u = 0.855, cleanly framed by both
  G1-D robot `-Y` cameras and `check_object.py`'s `-17 deg` preview camera).
- `back.jpg` (IMG_5298): back panel (`元气森林气泡水`, `0糖 0脂 0卡`, panda `闷热 调饮 冰镇更爽`, `营养成分表`,
  `智慧选择`, ingredients, barcode `6 970399 920415`), placed 180 deg opposite at `+128 deg` (u = 0.355).

Because the 2025/2026 480 ml Genki Forest bottle has a curved hourglass silhouette (wide upper belly, pinched waist,
flared lower hip) wrapped in a full-body shrink sleeve (`z = 7..176 mm`), each view is sampled along its exact
measured silhouette centerline `(cx(t), rx(t))` and downward perspective arc `yc(t) + b(t) * cos(phi)`. Both views
are white-balanced and smoothly blended inside `|phi| <= 74 deg` (staying safely inside the bottle edge so zero
background leaks in); the narrow ~16 deg side flanks between front and back are smoothly interpolated horizontally.

Usage:
    python3 scripts/objects/genki_bottle_label.py OUT.png [--debug-dir DIR]
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

REF_DIR = Path(__file__).resolve().parents[2] / "real2sim/objects/Rigid/plastic_bottle_genki/00000/reference"
TEX_SIZE = (2048, 1760)  # circumference ~220 mm x sleeve height ~169 mm (~10.4 px/mm)
FRONT_AZIMUTH_DEG = -52.0  # u = 0.855 (front hero visible from both -Y robot and -17 deg preview)
BACK_AZIMUTH_DEG = FRONT_AZIMUTH_DEG + 174.0  # measured relative camera azimuth between IMG_5297 and IMG_5298
CAM_DIST_OVER_R = 7.5  # finite camera distance (~26 cm / 3.5 cm) for true perspective limb unwrapping

# Measured silhouette keypoints (t, y_center, x_left, x_right, b_arc_px) on the 1350 x 1800 upright reference photos.
# Spans cleanly from the exact top edge of the red collar (t = 1.0, z = 177 mm) to the bottom edge of the shrink
# sleeve above the standing feet (t = 0.0, z = 10 mm), staying inside the bottle silhouette to avoid background bleed.
VIEW_SPECS = {
    "front.jpg": dict(
        cam_deg=FRONT_AZIMUTH_DEG,
        phi_range=(-64.0, 72.0),  # clean full front hero (新！爆爽升级, 气, 爆汁白桃) with zero clipped side-edge text
        knots=(
            (1.00, 504.0, 566.0, 838.0, 22.0),  # sleeve top (red collar top edge)
            (0.92, 572.0, 508.0, 876.0, 25.0),  # red collar bottom / upper shoulder
            (0.84, 646.0, 488.0, 892.0, 28.0),  # upper belly rising
            (0.76, 722.0, 482.0, 896.0, 31.0),  # widest upper belly (top of 气)
            (0.65, 824.0, 490.0, 886.0, 34.0),  # mid upper belly (bottom of 气)
            (0.54, 930.0, 506.0, 862.0, 36.0),  # tapering to waist (元气森林)
            (0.43, 1036.0, 520.0, 834.0, 38.0),  # entering waist (0糖0脂0卡)
            (0.35, 1110.0, 523.0, 828.0, 40.0),  # narrowest waist (top of peach)
            (0.25, 1204.0, 498.0, 836.0, 42.0),  # expanding into hip (mid peach)
            (0.16, 1288.0, 488.0, 842.0, 44.0),  # widest lower hip (爆汁白桃)
            (0.08, 1364.0, 496.0, 828.0, 44.0),  # lower translucent peach band
            (0.00, 1434.0, 526.0, 796.0, 44.0),  # sleeve bottom above standing feet
        ),
    ),
    "back.jpg": dict(
        cam_deg=BACK_AZIMUTH_DEG,
        phi_range=(-50.0, 42.0),  # exact clean back panel (panda/nutrition/barcode) ending on pure white/pink margin
        knots=(
            (1.00, 534.0, 466.0, 756.0, 20.0),  # sleeve top (exact red collar top edge)
            (0.92, 600.0, 434.0, 788.0, 23.0),  # red collar bottom / upper shoulder
            (0.84, 672.0, 422.0, 798.0, 26.0),  # upper belly rising (元气森林气泡水)
            (0.76, 746.0, 421.0, 800.0, 29.0),  # widest upper belly (0糖0脂0卡 / panda)
            (0.65, 844.0, 429.0, 795.0, 32.0),  # mid belly (冰镇更爽)
            (0.54, 944.0, 446.0, 783.0, 34.0),  # nutrition table top
            (0.43, 1042.0, 463.0, 766.0, 36.0),  # 智慧选择
            (0.35, 1116.0, 467.0, 763.0, 38.0),  # narrowest waist (ingredients top)
            (0.25, 1204.0, 457.0, 773.0, 40.0),  # expanding hip (ingredients mid)
            (0.16, 1286.0, 453.0, 779.0, 41.0),  # widest lower hip (barcode)
            (0.08, 1358.0, 462.0, 768.0, 42.0),  # lower hip tapering
            (0.00, 1424.0, 496.0, 734.0, 42.0),  # sleeve bottom (red bottom trim)
        ),
    ),
}


def _eval_view_curves(spec: dict, t_grid: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Interpolate (yc, cx, rx, b_arc) smoothly along normalized sleeve height t in [0, 1]."""
    knots = np.asarray(spec["knots"][::-1], dtype=np.float64)  # ascending t: 0 -> 1
    kt = knots[:, 0]
    yc = np.interp(t_grid, kt, knots[:, 1])
    xl = np.interp(t_grid, kt, knots[:, 2])
    xr = np.interp(t_grid, kt, knots[:, 3])
    b_arc = np.interp(t_grid, kt, knots[:, 4])
    # Slightly tighten rx by 2.5% so sampling never touches desk/laptop silhouette pixels
    cx = 0.5 * (xl + xr)
    rx = 0.5 * (xr - xl) * 0.975
    return yc, cx, rx, b_arc


def _sample_view(img_rgb: np.ndarray, spec: dict, size: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    tw, th = size
    # Row 0 of PNG = sleeve top (t = 1), Row th-1 = sleeve bottom (t = 0)
    t_grid = 1.0 - (np.arange(th, dtype=np.float64) + 0.5) / th
    alpha = (np.arange(tw, dtype=np.float64) + 0.5) / tw * 2.0 * np.pi
    yc, cx, rx, b_arc = _eval_view_curves(spec, t_grid)

    phi = alpha[None, :] - math.radians(spec["cam_deg"])
    cos_p = np.cos(phi)
    sin_p = np.sin(phi)

    # Finite-distance perspective projection onto curved bottle silhouette:
    # Limb occurs at cos(phi_limb) = 1 / CAM_DIST_OVER_R (~82.3 deg); clamp strictly inside |phi| <= 79 deg!
    k_persp = math.sqrt(1.0 - (1.0 / CAM_DIST_OVER_R) ** 2)
    x_norm = np.clip(sin_p * k_persp / np.maximum(1.0 - cos_p / CAM_DIST_OVER_R, 0.2), -0.97, 0.97)
    X = cx[:, None] + rx[:, None] * x_norm
    Y = yc[:, None] + b_arc[:, None] * cos_p

    out = np.stack(
        [ndimage.map_coordinates(img_rgb[..., k], [Y, X], order=1, mode="nearest") for k in range(3)],
        axis=-1,
    )
    phi_wrap = (phi + math.pi) % (2.0 * math.pi) - math.pi
    lo_rad, hi_rad = math.radians(spec["phi_range"][0]), math.radians(spec["phi_range"][1])
    # Smooth cosine-tapered window strictly inside [lo_rad, hi_rad]
    margin = math.radians(8.0)
    w_lo = np.clip((phi_wrap - lo_rad) / margin, 0.0, 1.0)
    w_hi = np.clip((hi_rad - phi_wrap) / margin, 0.0, 1.0)
    w = (w_lo * w_hi) ** 1.6 * np.clip(cos_p, 0.0, 1.0)
    w = np.broadcast_to(w, (th, tw)).copy()
    return out, w


def _match_exposure(front_img: np.ndarray, front_w: np.ndarray, back_img: np.ndarray, back_w: np.ndarray) -> np.ndarray:
    """Match white sleeve brightness/tint of `back_img` to `front_img` using the upper white torso."""
    th = front_img.shape[0]
    band = slice(int(0.14 * th), int(0.45 * th))

    def white_ref(im: np.ndarray, wt: np.ndarray) -> np.ndarray:
        sub = im[band]
        sw = wt[band]
        # Bright neutral white sleeve pixels (high luminance, low chroma)
        lum = sub.mean(axis=-1)
        chroma = sub.max(axis=-1) - sub.min(axis=-1)
        mask = (sw > 0.35) & (lum > 0.65) & (chroma < 0.14)
        if mask.sum() < 100:
            return np.array([0.85, 0.85, 0.85])
        return np.percentile(sub[mask], 75, axis=0)

    ref_f = white_ref(front_img, front_w)
    ref_b = white_ref(back_img, back_w)
    gain = np.clip(ref_f / np.maximum(ref_b, 1e-3), 0.85, 1.25)
    return np.clip(back_img * gain[None, None, :], 0.0, 1.0)


def _brighten_sleeve(tex: np.ndarray) -> np.ndarray:
    """Remove photo ambient shading so white sleeve stays crisp neutral white and colors stay vibrant in RTX."""
    # Lift white sleeve gently toward clean neutral studio print level without clipping peach/red highlights
    lum = 0.299 * tex[..., 0] + 0.587 * tex[..., 1] + 0.114 * tex[..., 2]
    chroma = tex.max(axis=-1) - tex.min(axis=-1)
    # Estimate sleeve white level from upper half neutral pixels
    top_half = slice(int(0.12 * tex.shape[0]), int(0.55 * tex.shape[0]))
    wmask = (lum[top_half] > 0.62) & (chroma[top_half] < 0.14)
    if wmask.sum() > 200:
        w_rgb = np.percentile(tex[top_half][wmask], 82, axis=0)
        scale = np.clip(0.955 / np.maximum(w_rgb, 0.5), 1.0, 1.28)
        tex = np.clip(tex * scale[None, None, :], 0.0, 1.0)
    # Subtle S-curve contrast boost on mid/dark ink so black calligraphy `气` and nutrition print stay razor sharp
    tex = np.clip((tex - 0.03) / 0.97, 0.0, 1.0)
    return tex


def render_photo_label(
    out_path: Path | None = None, ref_dir: Path = REF_DIR, debug_dir: Path | None = None
) -> Image.Image:
    """Build the 360-deg unwrapped shrink-sleeve texture from `front.jpg` and `back.jpg`."""
    tw, th = TEX_SIZE
    samples: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for fname, spec in VIEW_SPECS.items():
        p = ref_dir / fname
        if not p.is_file():
            raise FileNotFoundError(f"Missing reference photo: {p}")
        im = Image.open(p).convert("RGB")
        if im.size != (1350, 1800):
            im = im.resize((1350, 1800), Image.Resampling.LANCZOS)
        arr = np.asarray(im, dtype=np.float64) / 255.0
        samples[fname] = _sample_view(arr, spec, TEX_SIZE)

        if debug_dir is not None:
            debug_dir.mkdir(parents=True, exist_ok=True)
            dbg = im.copy()
            d = ImageDraw.Draw(dbg)
            ts = np.linspace(0.0, 1.0, 48)
            yc, cx, rx, b_arc = _eval_view_curves(spec, ts)
            # Draw left/right silhouette bounds and several horizontal latitude arcs
            for i in range(len(ts) - 1):
                d.line([(cx[i] - rx[i], yc[i]), (cx[i + 1] - rx[i + 1], yc[i + 1])], fill=(0, 255, 80), width=3)
                d.line([(cx[i] + rx[i], yc[i]), (cx[i + 1] + rx[i + 1], yc[i + 1])], fill=(0, 255, 80), width=3)
                d.line([(cx[i], yc[i] + b_arc[i]), (cx[i + 1], yc[i + 1] + b_arc[i + 1])], fill=(255, 220, 0), width=2)
            for idx in (0, 8, 16, 24, 32, 40, 47):
                phis = np.linspace(-math.radians(74), math.radians(74), 25)
                pts = [(cx[idx] + rx[idx] * math.sin(a), yc[idx] + b_arc[idx] * math.cos(a)) for a in phis]
                d.line(pts, fill=(0, 210, 255), width=2)
            dbg.save(debug_dir / f"fit_{fname}", quality=90)

    f_img, f_w = samples["front.jpg"]
    b_img, b_w = samples["back.jpg"]
    b_img = _match_exposure(f_img, f_w, b_img, b_w)

    wsum = f_w + b_w
    tex = (f_img * f_w[..., None] + b_img * b_w[..., None]) / np.maximum(wsum, 1e-9)[..., None]

    # Smoothly interpolate across the two narrow (~16 deg) unseen side flanks (periodic wrap in u!)
    hole = wsum < 1e-3
    cols = np.arange(tw, dtype=np.float64)
    for r in range(th):
        ok = ~hole[r]
        if ok.any() and not ok.all():
            xs = np.r_[cols[ok] - tw, cols[ok], cols[ok] + tw]
            for c in range(3):
                tex[r, hole[r], c] = np.interp(cols[hole[r]], xs, np.tile(tex[r, ok, c], 3))

    # Gentle horizontal blur strictly inside/around the narrow interpolated side flanks so seams are invisible
    soft = np.stack([ndimage.gaussian_filter(tex[..., c], sigma=(3.0, 14.0), mode="wrap") for c in range(3)], axis=-1)
    hm = ndimage.gaussian_filter(hole.astype(np.float64), sigma=(2.0, 12.0), mode="wrap")[..., None]
    hm = np.clip(hm * 1.4, 0.0, 1.0)
    tex = tex * (1.0 - hm) + soft * hm

    tex = _brighten_sleeve(tex)
    img = Image.fromarray((np.clip(tex, 0.0, 1.0) * 255.0).astype(np.uint8), mode="RGB")
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        img.save(out_path)
    return img


def main() -> None:
    parser = argparse.ArgumentParser(description="Unwrap 360-deg Genki Forest sleeve texture from reference photos.")
    parser.add_argument("out", type=Path, help="Output PNG path")
    parser.add_argument("--ref-dir", type=Path, default=REF_DIR, help="Reference photo directory")
    parser.add_argument(
        "--debug-dir", type=Path, default=None, help="Optional directory to save silhouette fit overlays"
    )
    args = parser.parse_args()
    img = render_photo_label(args.out, ref_dir=args.ref_dir, debug_dir=args.debug_dir)
    print(f"[genki_bottle_label] wrote {args.out} ({img.size[0]}x{img.size[1]})")


if __name__ == "__main__":
    main()
