#!/usr/bin/env python3
"""Sealed full 550 ml Nongfu Spring Green Purified Water PET bottle (`Rigid/plastic_bottle_nongfu_green/00000`).

Dedicated 2024+ green-bottle mold fitted directly to `reference/front.jpg` (distinct from the red mineral-water bottle
mold in `plastic_bottle_shape.py`):
- Smooth bullet/ogive shoulder silhouette (`PchipInterpolator` fitted to `front.jpg`: total height 226.0 mm, flared
  lower skirt OD 66.0 mm, label cylinder OD 64.0 mm, sleek continuous ogive taper from z = 128 mm to neck Ø28.4 mm,
  prominent clear support flange Ø34.8 mm, short deep forest-emerald 64-rib screw cap Ø32.2 mm x 17.5 mm).
- Deeply sculpted 3D PET mold relief (`N_THETA = 160` + fine vertical rings so RTX catches crisp glass Fresnel edges):
  - Two staggered rows of 4 overlapping concentric Seigaiha mountain-wave arches (`千岛湖山水波纹`) on the lower
    shoulder (`z = 129..163 mm`, 3 concentric grooves per arch, depth 1.45 mm) above a crisp collar groove.
  - Two deep beveled horizontal structural channels below the label (`z = 18.6 mm` and `z = 26.2 mm`, depth 2.1 mm).
  - Prominent 10-lobe rounded scalloped petaloid base (`z = 0..17.5 mm`, radial V-notch depth 2.4 mm, flat lobe pads
    at `z = 0.0` for rock-solid PhysX settling).
- Single-outer-wall crystal-clear PET shell (`/root/visual/model`, `OmniGlass` `ior=1.575`, `thin_walled=True`,
  `doNotCastShadows`) + full crystal-clear internal water column (`/root/visual/water`, ~550 ml up to `z = 196 mm`
  with capillary meniscus) + two-layer cylindrical BOPP wrap label (`z = 34.5..126.0 mm`, matte-white inner backing
  + outer 2048 x 960 photo-unwrapped mountain/lake/birds & red `农夫山泉®` + deep emerald `饮用纯净水` band).
- 10 solid 24-sided convex collision hulls (50 vertices each <= 64 PhysX GPU limit), 0.550 kg filled mass
  (`mass_cap = 0.60`).

Usage:
    python3 scripts/objects/make_nongfu_green_bottle.py [RIGID_DIR]
    python3 scripts/objects/make_nongfu_green_bottle.py --preview-label /tmp/nongfu_green_label.png
    python3 scripts/objects/make_nongfu_green_bottle.py ovl/Rigid --label-png /tmp/nongfu_green_label.png
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import traceback
import uuid

import numpy as np
from PIL import Image
from scipy.interpolate import PchipInterpolator

CATEGORY = "plastic_bottle_nongfu_green"
INDEX = 0
RIGID_DIR = Path(__file__).resolve().parents[2] / "Assets/Object/Real2Sim/Rigid"
LABEL_TEX = "textures/label.png"
TEX_SIZE = (2048, 960)

MM = 0.001
N_THETA = 160  # high circumferential resolution for crisp sculpted mountain-wave arches & 10-lobe scalloped base

# Photo-fitted 2024+ green Nongfu Spring 550 ml bottle dimensions (from `reference/front.jpg`, H/D = 3.424)
TOTAL_H = 226.0 * MM
BODY_H = 223.5 * MM  # mouth lip inside cap
CAP_Z0 = 208.5 * MM
CAP_Z1 = TOTAL_H  # 17.5 mm cap height (matches front.jpg squat deep-green cap)
CAP_D = 32.2 * MM
CAP_R = CAP_D / 2.0
NECK_R = 14.2 * MM
RING_R = 17.4 * MM  # crisp clear support flange ring below cap
Z_RING0 = 206.0 * MM
Z_RING1 = 207.8 * MM
Z_NECK_TOP = 205.5 * MM
LABEL_Z0 = 34.5 * MM
LABEL_Z1 = 126.0 * MM
LABEL_D = 64.0 * MM
LABEL_R = LABEL_D / 2.0
MAX_SKIRT_D = 66.0 * MM  # flared lower skirt ribs slightly wider than label cylinder (matches front.jpg)
WATER_Z = 196.0 * MM  # filled into upper ogive shoulder (~550 ml)
DOME_H = 5.5 * MM
FOOT_R = 23.0 * MM
SEALED_MASS_KG = 0.550
STATIC_FRICTION = 0.35
DYNAMIC_FRICTION = 0.35

# Smooth outer silhouette knots (z_mm, diam_mm) fitted directly from `reference/front.jpg`
_SIL_KNOTS = np.array(
    [
        (0.0, 52.0),  # standing 10-lobe foot ring at z = 0
        (5.5, 62.8),  # curved scalloped base rising
        (13.0, 66.0),  # flared scalloped bulb max OD
        (22.0, 65.8),  # flared lower structural rib band
        (33.5, 64.8),  # transition into label skirt
        (42.0, 64.0),  # straight cylindrical label seat
        (124.5, 64.0),  # top of label cylinder
        (134.0, 63.9),  # lower Seigaiha mountain-wave band
        (148.0, 62.6),  # upper Seigaiha band starting bullet ogive curve
        (160.0, 60.2),  # continuous ogive shoulder
        (171.0, 55.8),  # mid ogive shoulder
        (181.0, 49.4),  # upper ogive shoulder
        (191.0, 40.8),  # narrowing cleanly to neck
        (199.0, 32.2),  # neck blend
        (203.0, 28.4),  # neck cylinder below support flange
        (205.5, 28.4),  # top of neck cylinder
    ],
    dtype=np.float64,
)
_SIL_FN = PchipInterpolator(_SIL_KNOTS[:, 0] * MM, _SIL_KNOTS[:, 1] * 0.5 * MM)

# Deep forest-emerald ribbed cap (calibrated for bright RTX sun -> rich #006E3A forest green, never neon mint)
CAP_RIBS = 64
CAP_RIB_DEPTH = 0.34 * MM
CAP_BAND_H = 4.2 * MM
CAP_LOOK = dict(rgb=(0.0016, 0.110, 0.030), rough=0.25, metal=0.0)
LABEL_BACK_LOOK = dict(rgb=(0.94, 0.96, 0.95), rough=0.68, metal=0.0)

HULL_SIDES = 24


def _unit_circle(n: int = N_THETA) -> np.ndarray:
    ang = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    return np.c_[np.cos(ang), np.sin(ang)]


SEC = _unit_circle(N_THETA)
ANG = np.linspace(0.0, 2.0 * np.pi, N_THETA, endpoint=False)


def base_radius(z: float) -> float:
    """Smooth photo-fitted outer radius envelope r(z) in metres."""
    z = float(np.clip(z, 0.0, TOTAL_H))
    if z <= Z_NECK_TOP:
        return float(_SIL_FN(z))
    if z < Z_RING0:
        return NECK_R
    if z <= Z_RING1:
        return RING_R
    if z >= CAP_Z0:
        return CAP_R
    return 14.9 * MM


def signed_volume(pts: np.ndarray, faces: list[list[int]]) -> float:
    v = 0.0
    for f in faces:
        p0 = pts[f[0]]
        for i in range(1, len(f) - 1):
            v += float(np.dot(p0, np.cross(pts[f[i]], pts[f[i + 1]])))
    return v / 6.0


def vertex_normals(pts: np.ndarray, faces: list[list[int]]) -> np.ndarray:
    nrm = np.zeros_like(pts, dtype=np.float64)
    for f in faces:
        p0, p1, p2 = pts[f[0]], pts[f[1]], pts[f[2]]
        fn = np.cross(p1 - p0, p2 - p0)
        for idx in f:
            nrm[idx] += fn
    lens = np.linalg.norm(nrm, axis=1, keepdims=True)
    return np.divide(nrm, np.maximum(lens, 1e-12))


def orient(pts: np.ndarray, faces: list[list[int]]) -> tuple[np.ndarray, list[list[int]]]:
    if signed_volume(pts, faces) < 0:
        return pts, [f[::-1] for f in faces]
    return pts, faces


def loft_rings(rings_xy: list[tuple[np.ndarray | float, float]]) -> tuple[np.ndarray, list[list[int]]]:
    """Loft closed rings [(r_vec_or_0, z), ...] where r_vec is scalar or (N_THETA,) array."""
    pts: list[tuple[float, float, float]] = []
    rings: list[list[int]] = []
    for r_spec, z in rings_xy:
        if np.ndim(r_spec) == 0 and float(r_spec) == 0.0:
            rings.append([len(pts)] * N_THETA)
            pts.append((0.0, 0.0, float(z)))
        else:
            r_arr = np.full(N_THETA, float(r_spec)) if np.ndim(r_spec) == 0 else np.asarray(r_spec, dtype=np.float64)
            start = len(pts)
            rings.append(list(range(start, start + N_THETA)))
            pts.extend((float(r * x), float(r * y), float(z)) for r, (x, y) in zip(r_arr, SEC))
    faces: list[list[int]] = []
    for a, b in zip(rings, rings[1:]):
        for j in range(N_THETA):
            k = (j + 1) % N_THETA
            quad = [a[j], a[k], b[k], b[j]]
            dedup = [v for idx, v in enumerate(quad) if v not in quad[:idx]]
            if len(dedup) >= 3:
                faces.append(dedup)
    return orient(np.asarray(pts, dtype=np.float64), faces)


def _seigaiha_relief(z: float, r_base: float) -> np.ndarray:
    """Sculpt the iconic 2024+ Nongfu Spring concentric mountain-wave arch grooves (`z = 129..164 mm`).

    Two staggered rows of 4 overlapping semicircular arch groups around 360 deg (aligned to the `-52 deg` hero view):
    - Foreground row (4 arches, centered at `z = 123 mm`): 3 concentric crisp grooves (R = 29, 22.5, 16 mm) occluding
      the back row inside R <= 31 mm.
    - Background row (4 arches, staggered by 45 deg, centered at `z = 134 mm`): 3 concentric crisp grooves
      (R = 28, 22, 16 mm) peeking cleanly above the valley between foreground arches.
    """
    dr = np.zeros(N_THETA, dtype=np.float64)
    if not (126.5 * MM <= z <= 165.0 * MM):
        return dr

    # Crisp horizontal collar groove directly above the label top stripe (z = 128.0 mm)
    dz_col = (z - 128.2 * MM) / (1.1 * MM)
    if abs(dz_col) < 1.0:
        dr -= 1.05 * MM * math.cos(0.5 * math.pi * dz_col) ** 2

    if z < 129.5 * MM:
        return dr

    # Align a background central arch peak cleanly to the front hero azimuth (-52 deg) just like `front.jpg`!
    phi0 = math.radians(-52.0)
    n_arches = 4
    period = 2.0 * math.pi / n_arches

    def arch_distance(phase_offset: float, z_center: float) -> np.ndarray:
        dphi = ((ANG - phi0 - phase_offset + 0.5 * period) % period) - 0.5 * period
        arc_s = r_base * dphi
        return np.hypot(arc_s, z - z_center)

    # Foreground overlapping arches (staggered by +/-45 deg from front hero so their valley centers at -52 deg)
    d_fg = arch_distance(0.5 * period, 123.5 * MM)
    fg_outer_r = 30.8 * MM
    in_fg = d_fg <= fg_outer_r

    # Background arches centered right at -52 deg (peeking cleanly above the foreground valley)
    d_bg = arch_distance(0.0, 134.5 * MM)

    groove_hw = 1.45 * MM  # crisp groove half-width
    depth = 1.40 * MM

    def concentric_grooves(dist: np.ndarray, radii_mm: tuple[float, ...]) -> np.ndarray:
        g = np.zeros_like(dist)
        for rm in radii_mm:
            u = np.abs(dist - rm * MM) / groove_hw
            hit = u < 1.0
            # Crisp concave groove with slight raised shoulder bevel for unmistakable RTX specular lines
            val = np.where(hit, -depth * np.cos(0.5 * np.pi * np.clip(u, 0.0, 1.0)) ** 1.6, 0.0)
            g = np.minimum(g, val)
        return g

    g_fg = concentric_grooves(d_fg, (29.2, 22.8, 16.4))
    g_bg = concentric_grooves(d_bg, (28.0, 21.8, 15.6))

    # Foreground arches cleanly occlude background arches inside `fg_outer_r` (true layered Seigaiha relief!)
    wave = np.where(in_fg, g_fg, g_bg)
    # Smoothly fade relief out at bottom collar (129.5..131.5 mm) and upper shoulder (161..164.5 mm)
    fade_lo = min(max((z - 129.5 * MM) / (2.0 * MM), 0.0), 1.0)
    fade_hi = min(max((164.5 * MM - z) / (3.0 * MM), 0.0), 1.0)
    return dr + wave * fade_lo * fade_hi


def visual_pet_radius(z: float) -> np.ndarray:
    """Azimuthal outer PET radius r(theta, z) with 10-lobe scalloped base, 2 deep lower grooves, and Seigaiha waves."""
    rb = base_radius(z)
    r = np.full(N_THETA, rb, dtype=np.float64)

    # 1. Prominent 10-lobe rounded scalloped floral/petaloid base (z = 1.5..17.5 mm; dead-flat standing ring at z = 0)
    if 1.0 * MM < z < 17.8 * MM:
        t = (z - 1.0 * MM) / (16.8 * MM)
        env = math.sin(math.pi * t) ** 0.85
        # Sharp V-notches between 10 plump rounded scallops (matches `lower_base.png` 5 visible front lobes!)
        notch = np.power(0.5 - 0.5 * np.cos(10.0 * ANG), 2.2)
        r -= 2.4 * MM * env * notch

    # 2. Two deep beveled horizontal structural channels below the label (z = 18.6 mm & z = 26.2 mm)
    for zg in (18.6 * MM, 26.2 * MM):
        dz = (z - zg) / (2.1 * MM)
        if abs(dz) < 1.0:
            r -= 2.1 * MM * math.cos(0.5 * math.pi * dz) ** 1.5

    # 3. Crisp recessed horizontal groove right below label bottom (z = 33.4 mm)
    dz_lb = (z - 33.4 * MM) / (1.0 * MM)
    if abs(dz_lb) < 1.0:
        r -= 1.0 * MM * math.cos(0.5 * math.pi * dz_lb) ** 2

    # 4. Subtle recessed label seat so BOPP wrap sits flush inside the skirt ribs
    if LABEL_Z0 - 0.8 * MM < z < LABEL_Z1 + 0.8 * MM:
        edge = min((z - (LABEL_Z0 - 0.8 * MM)) / (1.5 * MM), ((LABEL_Z1 + 0.8 * MM) - z) / (1.5 * MM), 1.0)
        r -= 0.25 * MM * max(edge, 0.0)

    # 5. Deeply sculpted overlapping Seigaiha mountain-wave shoulder arches (z = 127..165 mm)
    r += _seigaiha_relief(z, rb)

    return r


def _build_cap_mesh() -> tuple[np.ndarray, list[list[int]]]:
    """Build deep forest-emerald 64-ribbed screw cap + tamper-evident band (z = 208.5..226.0 mm, OD 32.2 mm)."""
    r_outer = CAP_R
    r_inner = NECK_R + 0.4 * MM
    r_band = r_outer - 0.15 * MM
    r_rib = r_outer - CAP_RIB_DEPTH * (0.5 - 0.5 * np.cos(CAP_RIBS * ANG))
    z_band_top = CAP_Z0 + CAP_BAND_H
    z_chamf0 = CAP_Z1 - 1.5 * MM

    profile = [
        (0.0, CAP_Z0 + 0.5 * MM),
        (r_inner, CAP_Z0 + 0.5 * MM),
        (r_inner, CAP_Z0),
        (r_band, CAP_Z0),
        (r_band, z_band_top - 0.6 * MM),
        (r_band - 0.60 * MM, z_band_top),  # crisp tamper-evident break groove
        (r_outer - 0.2 * MM, z_band_top + 0.6 * MM),
        (r_rib, z_band_top + 1.2 * MM),
        (r_rib, z_chamf0 - 0.4 * MM),
        (r_outer - 0.2 * MM, z_chamf0),
        (r_outer - 1.2 * MM, CAP_Z1),
        (0.0, CAP_Z1),
    ]
    return loft_rings(profile)


def _build_label_meshes() -> tuple[tuple[np.ndarray, list[list[int]]], np.ndarray, tuple[np.ndarray, list[list[int]]]]:
    """Build outer textured wrap label (`label`) and inner matte-white backing (`label_back`)."""
    zs = np.linspace(LABEL_Z0, LABEL_Z1, 18)
    r_out = LABEL_R + 0.10 * MM
    r_in = LABEL_R - 0.04 * MM
    thick = 0.08 * MM

    def cyl_shell(r_hi: float, r_lo: float) -> tuple[np.ndarray, list[list[int]], np.ndarray]:
        pts_list: list[tuple[float, float, float]] = []
        outer_rings: list[list[int]] = []
        inner_rings: list[list[int]] = []
        for z in zs:
            s0 = len(pts_list)
            outer_rings.append(list(range(s0, s0 + N_THETA)))
            pts_list.extend((float(r_hi * x), float(r_hi * y), float(z)) for x, y in SEC)
        for z in zs[::-1]:
            s0 = len(pts_list)
            inner_rings.append(list(range(s0, s0 + N_THETA)))
            pts_list.extend((float(r_lo * x), float(r_lo * y), float(z)) for x, y in SEC)

        all_rings = outer_rings + inner_rings + [outer_rings[0]]
        faces: list[list[int]] = []
        for a, b in zip(all_rings, all_rings[1:]):
            for j in range(N_THETA):
                k = (j + 1) % N_THETA
                faces.append([a[j], a[k], b[k], b[j]])

        pts = np.asarray(pts_list, dtype=np.float64)
        pts, faces = orient(pts, faces)

        uvs: list[tuple[float, float]] = []
        for f in faces:
            cols = np.array([idx % N_THETA for idx in f], dtype=float)
            if np.ptp(cols) > N_THETA / 2:
                cols[cols < N_THETA / 2] += N_THETA
            for c, idx in zip(cols, f):
                v = (pts[idx, 2] - LABEL_Z0) / (LABEL_Z1 - LABEL_Z0)
                uvs.append((float(c / N_THETA), float(np.clip(v, 0.0, 1.0))))
        return pts, faces, np.asarray(uvs, dtype=np.float32)

    lbl_pts, lbl_faces, lbl_uv = cyl_shell(r_out + thick, r_out)
    back_pts, back_faces, _ = cyl_shell(r_in + thick, r_in)
    return (lbl_pts, lbl_faces), lbl_uv, (back_pts, back_faces)


def build_geometry() -> dict:
    """Build watertight sculpted clear PET shell, water column, emerald cap, wrap label, and 10 solid hulls."""
    # 1. Single-outer-wall sculpted clear PET shell (fine z rings in base/ribs/Seigaiha arches for sharp RTX edges)
    pet_profile: list[tuple[np.ndarray | float, float]] = [(0.0, DOME_H)]
    for s in (0.35, 0.70, 1.0):
        pet_profile.append((s * FOOT_R, DOME_H * (1.0 - s * s) ** 2))
    # Standing foot pad at z = 0
    pet_profile.append((base_radius(0.0), 0.0))

    zs_pet = np.r_[
        np.linspace(1.0 * MM, 34.5 * MM, 44),  # 10-lobe scalloped base + 2 deep horizontal channels
        np.linspace(34.5 * MM, 126.0 * MM, 16)[1:],  # smooth label cylinder
        np.linspace(126.0 * MM, 166.0 * MM, 54)[1:],  # crisp Seigaiha concentric mountain-wave arches (~0.75 mm step!)
        np.linspace(166.0 * MM, Z_NECK_TOP, 22)[1:],  # smooth ogive bullet shoulder to neck
        [Z_RING0, Z_RING0 + 0.15 * MM, Z_RING1 - 0.15 * MM, Z_RING1, BODY_H],
    ]
    for z in zs_pet:
        pet_profile.append((visual_pet_radius(float(z)), float(z)))
    pet_profile.append((0.0, BODY_H))
    shell = loft_rings(pet_profile)

    # 2. Full internal water column following the sculpted base/grooves & ogive shoulder up to WATER_Z = 196 mm
    inset = 1.2 * MM
    z_bot_c = DOME_H + inset
    r_foot_w = max(6.0 * MM, FOOT_R - inset)
    water_prof: list[tuple[np.ndarray | float, float]] = [(0.0, z_bot_c)]
    for s in (0.35, 0.70, 1.0):
        water_prof.append((s * r_foot_w, DOME_H * (1.0 - s * s) ** 2 + inset))

    zs_w = np.r_[
        np.linspace(4.0 * MM, 34.5 * MM, 24),
        np.linspace(34.5 * MM, 126.0 * MM, 10)[1:],
        np.linspace(126.0 * MM, WATER_Z, 30)[1:],
    ]
    for z in zs_w:
        # Follow the sculpted lower channels/base inside so glass refraction matches real water-filled ribs!
        r_pet = visual_pet_radius(float(z)) if z < 35.0 * MM else np.full(N_THETA, base_radius(float(z)))
        water_prof.append((np.maximum(4.0 * MM, r_pet - inset), float(z)))
    r_top = max(4.0 * MM, base_radius(WATER_Z) - inset)
    water_prof.extend(
        [
            (r_top, WATER_Z + 1.5 * MM),
            (r_top * 0.90, WATER_Z + 0.4 * MM),
            (r_top * 0.70, WATER_Z),
            (r_top * 0.35, WATER_Z),
            (0.0, WATER_Z),
        ]
    )
    water = loft_rings(water_prof)
    water_ml = signed_volume(*water) * 1e6
    assert 505.0 < water_ml < 580.0, f"unexpected 550 ml water volume: {water_ml:.1f} ml"

    # 3. Deep forest-emerald ribbed cap + two-layer BOPP label
    cap = _build_cap_mesh()
    label, label_uv, label_back = _build_label_meshes()

    parts = {
        "model": shell,
        "water": water,
        "cap": cap,
        "label": label,
        "label_back": label_back,
    }
    for name, (pts, faces) in parts.items():
        vol = signed_volume(pts, faces)
        assert vol > 0.0, f"{name} has non-positive signed volume: {vol}"

    # 4. 10 solid 24-sided convex collision frustums (50 verts each <= 64 PhysX GPU limit)
    ang_h = np.linspace(0.0, 2.0 * np.pi, HULL_SIDES, endpoint=False)
    ring_u = np.c_[np.cos(ang_h), np.sin(ang_h)]

    def frustum(z0: float, r0: float, z1: float, r1: float) -> np.ndarray:
        p0 = np.c_[r0 * ring_u, np.full(HULL_SIDES, z0)]
        p1 = np.c_[r1 * ring_u, np.full(HULL_SIDES, z1)]
        return np.vstack([p0, p1, [[0.0, 0.0, z0], [0.0, 0.0, z1]]])

    hulls = [
        frustum(0.0, base_radius(0.0), 12.0 * MM, base_radius(12.0 * MM)),  # dead-flat standing foot -> flared base
        frustum(12.0 * MM, base_radius(12.0 * MM), 34.5 * MM, base_radius(34.5 * MM)),  # lower skirt
        frustum(34.5 * MM, LABEL_R, 134.0 * MM, base_radius(134.0 * MM)),  # label cylinder
    ]
    z_sh_levels = np.linspace(134.0 * MM, Z_NECK_TOP, 5)
    for za, zb in zip(z_sh_levels[:-1], z_sh_levels[1:]):
        hulls.append(frustum(float(za), base_radius(float(za)), float(zb), base_radius(float(zb))))
    hulls.extend(
        [
            frustum(Z_NECK_TOP, NECK_R, Z_RING0, NECK_R),
            frustum(Z_RING0, RING_R, Z_RING1, RING_R),
            frustum(CAP_Z0, CAP_R, CAP_Z1, CAP_R),
        ]
    )
    for i, h in enumerate(hulls):
        assert len(h) <= 64, f"hull {i} has {len(h)} vertices (> 64)"
    assert np.all((hulls[0][:, 2] == 0.0) | (hulls[0][:, 2] >= 0.0015))

    return dict(parts=parts, label_uv=label_uv, hulls=hulls, water_ml=water_ml)


def render_label_image(size: tuple[int, int] = TEX_SIZE) -> Image.Image:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import nongfu_green_label as ngl

    return ngl.render_photo_label(size=size)


def _add_clear_glass(st, path: str, tint: tuple[float, float, float], ior: float, opacity: float):
    import make_pitcher as mp
    from make_pitcher import Sdf, UsdShade

    mat = mp.add_material(
        st,
        path,
        "OmniGlass",
        {
            "glass_color": tint,
            "glass_ior": ior,
            "frosting_roughness": 0.0,
            "thin_walled": True,
        },
        tint,
        opacity,
        0.02,
    )
    sh = UsdShade.Shader.Get(st, f"{path}/Shader")
    sh.CreateInput("depth", Sdf.ValueTypeNames.Float).Set(0.45)
    return mat


def _add_textured_pbr(st, path: str, tex_asset: str, rgb: tuple[float, float, float], rough: float):
    import make_pitcher as mp
    from make_pitcher import Sdf, UsdShade

    mat = mp.add_material(
        st,
        path,
        "OmniPBR",
        {
            "diffuse_color_constant": rgb,
            "reflection_roughness_constant": rough,
            "metallic_constant": 0.0,
        },
        rgb,
        1.0,
        rough,
    )
    sh = UsdShade.Shader.Get(st, f"{path}/Shader")
    tex_in = sh.CreateInput("diffuse_texture", Sdf.ValueTypeNames.Asset)
    tex_in.Set(Sdf.AssetPath(tex_asset))
    tex_in.GetAttr().SetColorSpace("sRGB")

    pv = UsdShade.Shader.Get(st, f"{path}/Preview")
    reader = UsdShade.Shader.Define(st, f"{path}/STReader")
    reader.CreateIdAttr("UsdPrimvarReader_float2")
    reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
    uv_tex = UsdShade.Shader.Define(st, f"{path}/DiffuseTex")
    uv_tex.CreateIdAttr("UsdUVTexture")
    file_in = uv_tex.CreateInput("file", Sdf.ValueTypeNames.Asset)
    file_in.Set(Sdf.AssetPath(tex_asset))
    file_in.GetAttr().SetColorSpace("sRGB")
    uv_tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
    uv_tex.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
    uv_tex.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("clamp")
    uv_tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(
        reader.CreateOutput("result", Sdf.ValueTypeNames.Float2)
    )
    pv.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(
        uv_tex.CreateOutput("rgb", Sdf.ValueTypeNames.Color3f)
    )
    return mat


def write_usdz(out_path: Path, parts: dict, label_uv: np.ndarray, hulls: list[np.ndarray], label_png: Path) -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import make_pitcher as mp
    from make_pitcher import Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt
    import make_plastic_cups as pc

    tmp = Path(tempfile.mkdtemp()) / "object.usdc"
    st = Usd.Stage.CreateNew(str(tmp))
    UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(st, 1.0)
    root = mp.add_xform(st, "/root")
    st.SetDefaultPrim(root.GetPrim())
    UsdPhysics.RigidBodyAPI.Apply(root.GetPrim())
    UsdPhysics.MassAPI.Apply(root.GetPrim()).CreateMassAttr(float(SEALED_MASS_KG))

    mp.add_xform(st, "/root/_materials")
    mp.add_xform(st, "/root/visual")

    # True PET IOR 1.575 + cool-crystal tint gives crisp silver-glass specular edges on the sculpted mountain arches!
    mat_pet = _add_clear_glass(st, "/root/_materials/ClearPET", (0.955, 0.975, 0.985), 1.575, 0.14)
    mat_water = _add_clear_glass(st, "/root/_materials/PureWater", (0.94, 0.985, 0.995), 1.333, 0.16)
    mat_cap = mp.add_material(
        st,
        "/root/_materials/GreenCap",
        "OmniPBR",
        {
            "diffuse_color_constant": CAP_LOOK["rgb"],
            "reflection_roughness_constant": CAP_LOOK["rough"],
            "metallic_constant": CAP_LOOK["metal"],
        },
        CAP_LOOK["rgb"],
        1.0,
        CAP_LOOK["rough"],
    )
    mat_label = _add_textured_pbr(st, "/root/_materials/Label", LABEL_TEX, (0.96, 0.98, 0.97), 0.22)
    mat_label_back = mp.add_material(
        st,
        "/root/_materials/LabelBack",
        "OmniPBR",
        {
            "diffuse_color_constant": LABEL_BACK_LOOK["rgb"],
            "reflection_roughness_constant": LABEL_BACK_LOOK["rough"],
            "metallic_constant": 0.0,
        },
        LABEL_BACK_LOOK["rgb"],
        1.0,
        LABEL_BACK_LOOK["rough"],
    )

    spec = (
        ("model", mat_pet, True),
        ("water", mat_water, True),
        ("cap", mat_cap, False),
        ("label", mat_label, False),
        ("label_back", mat_label_back, False),
    )
    for name, mat, no_shadow in spec:
        pts, faces = parts[name]
        mesh = mp.add_mesh(st, f"/root/visual/{name}", pts, faces, vertex_normals(pts, faces))
        if name == "label":
            UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
                "st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying
            ).Set(Vt.Vec2fArray.FromNumpy(label_uv))
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)
        if no_shadow:
            UsdGeom.PrimvarsAPI(mesh.GetPrim()).CreatePrimvar("doNotCastShadows", Sdf.ValueTypeNames.Bool).Set(True)

    pc.add_collision(st, hulls)
    st.Save()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    zip_writer = getattr(Sdf, "ZipFileWriter", None) or Usd.ZipFileWriter
    zw = zip_writer.CreateNew(str(out_path))
    zw.AddFile(str(tmp), "object.usdc")
    zw.AddFile(str(label_png), LABEL_TEX)
    zw.Save()


def build_description(uid: str) -> dict:
    return {
        "uuid": uid,
        "caption": {
            "color": [
                "clear transparent PET bottle",
                "deep forest green ribbed screw cap",
                "white and deep emerald green wrap label with red Nongfu Spring logo",
            ],
            "material": ["clear PET plastic", "green PP plastic cap", "glossy BOPP label", "purified water"],
            "size": ["550 ml water bottle", "22.6 cm tall", "66.0 mm lower diameter"],
            "name": [
                "green Nongfu Spring water bottle",
                "Nongfu Spring purified drinking water bottle",
                "550 ml green-cap plastic water bottle",
            ],
            "shape": [
                "ogive-shoulder PET bottle with embossed mountain-wave arches",
                "two lower horizontal structural grooves and 10-lobe scalloped base",
                "ribbed deep green screw cap",
            ],
            "function": ["holding purified drinking water", "being picked up and placed", "being served as a beverage"],
        },
        "description": [
            (
                "sealed 550 ml clear PET Nongfu Spring Purified Drinking Water bottle (2024+ green-bottle mold) "
                "with deep forest-green ribbed screw cap and green-and-white wrap label"
            ),
            (
                "unopened full transparent water bottle featuring sculpted overlapping Seigaiha mountain-wave arches "
                "on the ogive shoulder, two deep lower horizontal grip grooves, and a 10-lobe scalloped petaloid base"
            ),
            (
                "550 ml green Nongfu Spring wrap label with emerald mountain-and-lake artwork, red Chinese brand logo, "
                "and deep emerald green purified drinking water band"
            ),
            "full 550 g drinking water bottle standing 22.6 cm tall and 6.6 cm wide at the flared lower base",
        ],
    }


def generate(rigid_dir: Path = RIGID_DIR, label_png: Path | None = None) -> Path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import make_plastic_cups as pc

    geo = build_geometry()
    parts = geo["parts"]
    all_pts = np.concatenate([p for p, _ in parts.values()], axis=0)
    shift = -(all_pts.min(0) + all_pts.max(0)) / 2.0
    moved = {k: (p + shift, f) for k, (p, f) in parts.items()}
    hulls = [h + shift for h in geo["hulls"]]
    all_shifted = all_pts + shift

    if label_png is None:
        label_png = Path(tempfile.mkdtemp()) / "nongfu_green_label.png"
        render_label_image().save(label_png)

    out_dir = rigid_dir / CATEGORY / f"{INDEX:05d}"
    out_dir.mkdir(parents=True, exist_ok=True)
    uid = str(uuid.uuid5(uuid.NAMESPACE_URL, f"robodojo/rigid/{CATEGORY}/{INDEX}"))
    write_usdz(out_dir / "object.usdz", moved, geo["label_uv"], hulls, label_png)

    all_faces = [f for _, fs in parts.values() for f in fs]
    meta = pc.metadata(uid, dict(pts=all_shifted, faces=all_faces, contact_r=FOOT_R), SEALED_MASS_KG, shift)
    meta["physics"]["mass_cap"] = 0.60
    meta["physics"]["static_friction"] = STATIC_FRICTION
    meta["physics"]["dynamic_friction"] = DYNAMIC_FRICTION
    meta["visual"] = {"color_parts": ["cap"]}
    meta["measurements_mm"] = {
        "高度": round(float(np.ptp(all_shifted[:, 2])) * 1000.0, 1),
        "底部最大直径": round(float(np.ptp(moved["model"][0][:, 0])) * 1000.0, 1),
        "瓶盖直径": round(float(np.ptp(moved["cap"][0][:, 0])) * 1000.0, 1),
    }
    meta["source_note"] = (
        "550 ml Nongfu Spring Green Purified Drinking Water (dedicated 2024+ ogive mold with sculpted Seigaiha "
        "mountain-wave shoulder arches, lower channels & 10-lobe scalloped base fitted from reference/front.jpg)"
    )
    (out_dir / "metadata.json").write_text(json.dumps(meta, indent=4, ensure_ascii=False) + "\n")
    (out_dir / "description.json").write_text(json.dumps(build_description(uid), indent=4, ensure_ascii=False) + "\n")
    print(
        f"[make_nongfu_green_bottle] wrote {out_dir} | mass={SEALED_MASS_KG:.3f} kg | size={meta['physics']['size']} | "
        f"water={geo['water_ml']:.1f} ml | hulls={len(hulls)} (max {max(len(h) for h in hulls)} verts) | "
        f"measurements_mm={meta['measurements_mm']}",
        flush=True,
    )
    return out_dir


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build Rigid/plastic_bottle_nongfu_green/00000 (550 ml green Nongfu Spring purified water)."
    )
    parser.add_argument("rigid_dir", nargs="?", default=str(RIGID_DIR), help="Output Rigid root directory")
    parser.add_argument("--label-png", type=Path, default=None, help="Optional pre-rendered label PNG")
    parser.add_argument(
        "--preview-label", type=Path, default=None, help="Only render the label PNG to this path and exit"
    )
    args = parser.parse_args()
    if args.preview_label is not None:
        args.preview_label.parent.mkdir(parents=True, exist_ok=True)
        render_label_image().save(args.preview_label)
        print(f"[make_nongfu_green_bottle] wrote preview label: {args.preview_label} ({TEX_SIZE[0]}x{TEX_SIZE[1]})")
        return
    generate(Path(args.rigid_dir), label_png=args.label_png)


if __name__ == "__main__":
    code = 0
    try:
        main()
    except Exception:
        traceback.print_exc()
        code = 1
    try:
        import make_pitcher as mp

        if mp.APP is not None:
            if code:
                os._exit(code)
            mp.APP.close()
    except Exception:
        pass
    sys.exit(code)
