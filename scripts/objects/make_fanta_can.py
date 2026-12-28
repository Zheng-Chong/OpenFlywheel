#!/usr/bin/env python3
"""Sealed 350 ml Fanta Orange sleek aluminum can as a OpenFlywheel `Rigid` asset (`Rigid/soda_can/00020`).

Standard commercial 350 ml sleek can (204 body / 202 sealed end, estimated from standard can specs; no platform
registration spec.json yet):
- Outer body diameter 58.0 mm, total height 153.0 mm (double seam OD 54.4 mm, 9.5 mm neck taper, 5.8 mm countersink,
  9.5 mm concave domed bottom, flat unopened two-hole ring-pull tab resting flush inside the countersink).
- Full sealed mass: 0.365 kg (350 g orange soda + 15 g aluminum can, matching `beverage_row_layouts.py`).
- High-resolution (2048 x 1600, ~11.2 px/mm) satin metallic tangerine-orange wrap artwork (`textures/label.png` inside
  `object.usdz`), photo-unwrapped from `real2sim/objects/Rigid/soda_can/00020/reference/front.jpg` via
  `fanta_can_label.py` (authentic 2023+ `芬达` deep-navy 3D badge, green citrus leaf, white ring, green `橙味汽水` tag,
  two overlapping orange wedges, lower-left energy lozenge + `净含量:350毫升`, centered at `-52 deg` for both G1-D `-Y`
  and `check_object.py`'s `-17 deg` preview camera; back white-ink nutrition table + EAN-13 barcode at `+128 deg`).
- Single 64-vertex 4-ring x 16-gon flat-bottom solid convex hull collider (`/root/collision/hull_00`, bottom ring
  strictly at `z_min` with an 8.0 mm step to the body ring for dead-flat PhysX GPU settling).

Usage:
    python3 scripts/objects/make_fanta_can.py [RIGID_DIR]
    python3 scripts/objects/make_fanta_can.py --preview-label /tmp/fanta_label.png
    python3 scripts/objects/make_fanta_can.py ovl/Rigid --label-png /tmp/fanta_label.png
Writes `<RIGID_DIR>/soda_can/00020/{object.usdz, metadata.json, description.json}`.

Frame: Z up, metres, origin at bounding-box centre. Hero Chinese logo faces `-Y`.
USD:   /root (defaultPrim, RigidBodyAPI, MassAPI 0.365 kg)
         -> /root/visual/model (FIRST mesh: painted cylindrical body + neck taper, textured)
         -> /root/visual/bottom (bare brushed aluminum domed bottom)
         -> /root/visual/top (bare brushed aluminum 202 double seam & countersink)
         -> /root/visual/lid (sealed aluminum lid panel + etched score groove)
         -> /root/visual/tab (flat unopened two-hole aluminum ring-pull tab + rivet)
         -> /root/_materials/{CanPaint, Aluminium, ScoreLine}
         -> /root/collision/hull_00 (purpose=guide, CollisionAPI + convexHull, 64 verts)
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
from scipy.spatial import ConvexHull

CATEGORY = "soda_can"
INDEX = 20
RIGID_DIR = Path(__file__).resolve().parents[2] / "Assets/Object/Real2Sim/Rigid"
LABEL_TEX = "textures/label.png"
TEX_SIZE = (2048, 1600)  # circumference 182.2 mm x painted height 143.5 mm (~11.2 px/mm)

MM = 0.001
N_THETA = 96  # circumferential resolution for smooth cylindrical silhouette

# Commercial 350 ml sleek can dimensions (all estimated from 204/202 sleek can standards)
BODY_D = 58.0 * MM
BODY_R = BODY_D / 2.0  # 29.0 mm
CAN_H = 153.0 * MM  # 153.0 mm (between 330 ml 146.5 mm and 355 ml 155.6 mm)
SEAM_R = 27.2 * MM  # 54.4 mm OD 202 double seam
NECK_R = SEAM_R - 0.5 * MM  # 26.7 mm neck under seam
SEAM_BOT = CAN_H - 3.0 * MM  # 150.0 mm
NECK_H = 9.5 * MM
Z_NECK0 = SEAM_BOT - NECK_H  # 140.5 mm
Z_BODY0 = 6.5 * MM  # bottom chime meets painted body
Z_PANEL = CAN_H - 5.8 * MM  # 147.2 mm countersink lid panel
CHIME_IN = SEAM_R - 1.9 * MM  # 25.3 mm
PANEL_R = CHIME_IN - 1.0 * MM  # 24.3 mm
DOME_H = 9.5 * MM  # concave bottom dome depth
FOOT_R = 0.78 * BODY_R  # 22.6 mm standing ring radius
SEALED_MASS_KG = 0.365  # 350 g soda + 15 g aluminum can

# Sealed flat ring-pull tab & teardrop score line (mm in lid plane)
TAB_DIR = math.radians(100.0)  # pointing toward back-left (+Y/-X), cleanly framed from front/top
SCORE_CIRCLES = ((5.2, 2.6), (13.8, 6.8))  # scored pour panel outline along -TAB_DIR
TAB_OUTLINE = ((1.2, 4.7), (12.2, 6.3))  # two-hole ring-pull outline along +TAB_DIR
TAB_FINGER = ((12.2, 4.0),)
TAB_LOWER = ((2.8, 2.2), (3.8, 2.2))
TAB_SPLIT = 7.0
TAB_THICK = 0.9 * MM

# Single 4-ring x 16-gon = 64-vertex solid flat-bottom convex hull (<= 64 PhysX GPU vertex limit)
HULL_SIDES = 16
HULL_RINGS = (
    (0.0, 23.0 * MM),  # z_min: dead flat standing foot
    (8.0 * MM, BODY_R),  # >= 1.5 mm above z_min (PhysX plane tolerance)
    (Z_NECK0, BODY_R),  # top of straight body
    (CAN_H, SEAM_R),  # top seam rim
)

ALU_LOOK = dict(rgb=(0.68, 0.70, 0.73), rough=0.34, metal=0.92)
SCORE_LOOK = dict(rgb=(0.40, 0.42, 0.45), rough=0.45, metal=0.85)
PAINT_LOOK = dict(rgb=(0.96, 0.45, 0.0), rough=0.25, metal=0.22)


# ------------------------------------------------------------------ geometry helpers (pure numpy/scipy)
def _unit_circle(n: int = N_THETA) -> np.ndarray:
    ang = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    return np.c_[np.cos(ang), np.sin(ang)]


SEC = _unit_circle(N_THETA)


def signed_volume(pts: np.ndarray, faces: list[list[int]]) -> float:
    """Signed volume of a closed polygon mesh (positive = outward-facing CCW winding)."""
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


def loft_rev(profile: list[tuple[float, float]]) -> tuple[np.ndarray, list[list[int]]]:
    """Loft a revolution profile [(r, z), ...] around Z using `SEC` (CCW from +X)."""
    pts: list[tuple[float, float, float]] = []
    rings: list[list[int]] = []
    for r, z in profile:
        if r == 0.0:
            rings.append([len(pts)] * N_THETA)
            pts.append((0.0, 0.0, float(z)))
        else:
            start = len(pts)
            rings.append(list(range(start, start + N_THETA)))
            pts.extend((float(r * x), float(r * y), float(z)) for x, y in SEC)
    faces: list[list[int]] = []
    for a, b in zip(rings, rings[1:]):
        for j in range(N_THETA):
            k = (j + 1) % N_THETA
            quad = [a[j], a[k], b[k], b[j]]
            dedup = [v for idx, v in enumerate(quad) if v not in quad[:idx]]
            if len(dedup) >= 3:
                faces.append(dedup)
    return np.asarray(pts, dtype=np.float64), faces


def circle_hull(circles: tuple[tuple[float, float], ...], n: int = 48) -> np.ndarray:
    pts = np.concatenate(
        [
            np.c_[c + r * np.cos(a), r * np.sin(a)]
            for c, r in circles
            for a in [np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)]
        ]
    )
    return pts[ConvexHull(pts).vertices]


def clip_half(poly: np.ndarray, val: float, keep: int) -> np.ndarray:
    """Clip a convex CCW 2D polygon [(a, b)] to keep * (b - val) >= 0."""
    out = []
    for p, q in zip(poly, np.roll(poly, -1, axis=0)):
        ip, iq = keep * (p[1] - val) >= 0.0, keep * (q[1] - val) >= 0.0
        if ip:
            out.append(p)
        if ip != iq:
            t = (val - p[1]) / (q[1] - p[1])
            out.append(p + t * (q - p))
    return np.asarray(out, dtype=np.float64)


def ray_poly(poly: np.ndarray, c: np.ndarray, u: np.ndarray) -> np.ndarray:
    p, q = poly, np.roll(poly, -1, axis=0)
    e = q - p
    best = np.full(len(u), np.inf)
    for (px, py), (ex, ey) in zip(p - c, e):
        den = u[:, 0] * ey - u[:, 1] * ex
        with np.errstate(divide="ignore", invalid="ignore"):
            t = (px * ey - py * ex) / den
            s = (px * u[:, 1] - py * u[:, 0]) / den
        ok = (np.abs(den) > 1e-12) & (t > 0.0) & (s >= -1e-9) & (s <= 1.0 + 1e-9)
        best[ok] = np.minimum(best[ok], t[ok])
    return best


def holed_slab(
    outer_fn, hole_fn, c: np.ndarray, z0: float, z1: float, k: int = 64
) -> tuple[np.ndarray, list[list[int]]]:
    ang = np.linspace(0.0, 2.0 * np.pi, k, endpoint=False)
    u = np.c_[np.cos(ang), np.sin(ang)]
    ro, rh = outer_fn(u), hole_fn(u)
    rings = [(rh, z1), (ro, z1), (ro, z0), (rh, z0)]
    pts = np.concatenate([np.c_[c + r[:, None] * u, np.full(k, z)] for r, z in rings])
    faces: list[list[int]] = []
    for i in range(4):
        a, b = i * k, ((i + 1) % 4) * k
        faces.extend([[a + j, b + j, b + (j + 1) % k, a + (j + 1) % k] for j in range(k)])
    return orient(pts, faces)


def merge_meshes(items: list[tuple[np.ndarray, list[list[int]]]]) -> tuple[np.ndarray, list[list[int]]]:
    pts_list, faces_list = [], []
    base = 0
    for pts, faces in items:
        pts_list.append(pts)
        faces_list.extend([[idx + base for idx in f] for f in faces])
        base += len(pts)
    return np.concatenate(pts_list, axis=0), faces_list


def outer_radius(z: float) -> float:
    if z <= Z_NECK0:
        return BODY_R
    t = min(max((z - Z_NECK0) / (SEAM_BOT - Z_NECK0), 0.0), 1.0)
    return NECK_R + (BODY_R - NECK_R) * (1.0 + math.cos(math.pi * t)) / 2.0


def build_geometry() -> dict:
    """Build watertight visual meshes for the sealed 350 ml Fanta sleek can and its 64-vertex PhysX hull."""
    # 1. Painted cylindrical body + neck taper.
    # Step the top closure down BELOW Z_PANEL (inside the can) so the painted shell NEVER occludes the bare brushed
    # aluminum recessed lid panel, score groove, rivet, or flat ring-pull tab!
    body_z = np.r_[np.linspace(Z_BODY0, Z_NECK0, 36)[:-1], np.linspace(Z_NECK0, SEAM_BOT, 14)]
    body_prof = (
        [(0.0, Z_BODY0)]
        + [(outer_radius(float(z)), float(z)) for z in body_z]
        + [(NECK_R - 0.8 * MM, SEAM_BOT), (NECK_R - 0.8 * MM, Z_PANEL - 2.0 * MM), (0.0, Z_PANEL - 2.0 * MM)]
    )
    model_pts, model_faces = orient(*loft_rev(body_prof))

    # Per-face-vertex UVs for `model`: u = angle / 2pi CCW from +X (left-to-right outside),
    # v = (z - Z_BODY0) / (SEAM_BOT - Z_BODY0)
    # Vertex indices: 0 is bottom pole, 1..len(body_z)*N_THETA are rings, last is top pole.
    uvs = []
    for f in model_faces:
        ring_verts = [idx for idx in f if 0 < idx < len(model_pts) - 1]
        if len(ring_verts) == len(f):
            cols = np.array([(idx - 1) % N_THETA for idx in f], dtype=float)
            if np.ptp(cols) > N_THETA / 2:
                cols[cols < N_THETA / 2] += N_THETA
            for c, idx in zip(cols, f):
                v = (model_pts[idx, 2] - Z_BODY0) / (SEAM_BOT - Z_BODY0)
                uvs.append((float(c / N_THETA), float(np.clip(v, 0.0, 1.0))))
        else:
            # Cap triangles (hidden inside bottom chime / top seam)
            for idx in f:
                v = 0.0 if model_pts[idx, 2] < (Z_BODY0 + SEAM_BOT) / 2 else 1.0
                uvs.append((0.0, v))
    model_uv = np.asarray(uvs, dtype=np.float32)

    # 2. Bare brushed-aluminum concave domed bottom + chime
    bot_prof = [
        (0.0, DOME_H),
        (0.30 * BODY_R, 0.94 * DOME_H),
        (0.55 * BODY_R, 0.72 * DOME_H),
        (0.68 * BODY_R, 0.24 * DOME_H),
        (0.73 * BODY_R, 0.0),
        (FOOT_R, 0.0),
        (0.85 * BODY_R, 2.0 * MM),
        (0.94 * BODY_R, 4.5 * MM),
        (BODY_R, Z_BODY0),
        (BODY_R - 0.8 * MM, Z_BODY0 + 0.5 * MM),
        (0.0, DOME_H + 1.2 * MM),
    ]
    bottom = orient(*loft_rev(bot_prof))

    # 3. Bare brushed-aluminum 202 double seam & countersink collar
    cx, cz = SEAM_R - 1.0 * MM, CAN_H - 1.0 * MM
    bead = [(cx + 1.0 * MM * math.cos(a), cz + 1.0 * MM * math.sin(a)) for a in np.radians(np.linspace(0, 180, 10))]
    top_prof = (
        [(0.0, Z_PANEL - 1.0 * MM), (NECK_R, SEAM_BOT), (SEAM_R, SEAM_BOT), (SEAM_R, cz)]
        + bead[1:]
        + [
            (CHIME_IN, Z_PANEL + 0.8 * MM),
            (CHIME_IN - 0.5 * MM, Z_PANEL - 0.5 * MM),
            (PANEL_R, Z_PANEL),
            (0.0, Z_PANEL),
        ]
    )
    top = orient(*loft_rev(top_prof))

    # 4. Sealed lid panel + etched teardrop score groove (slightly recessed/raised dark aluminum ring)
    lid_disc = orient(
        *loft_rev(
            [
                (0.0, Z_PANEL - 0.8 * MM),
                (PANEL_R + 0.2 * MM, Z_PANEL - 0.8 * MM),
                (PANEL_R + 0.2 * MM, Z_PANEL),
                (0.0, Z_PANEL),
            ]
        )
    )
    te = np.array([math.cos(TAB_DIR), math.sin(TAB_DIR)])
    tw = np.array([-te[1], te[0]])

    def to_lid_xy(ab: np.ndarray, flip: float = 1.0) -> np.ndarray:
        # ab[:, 0] across (tw), ab[:, 1] along (flip * te), in mm
        return (ab[:, 0:1] * tw + ab[:, 1:2] * (flip * te)) * MM

    # Score groove outline on the pour side (-te)
    score_outer = circle_hull(SCORE_CIRCLES, 48)[:, ::-1]  # (a, b)
    score_inner = circle_hull([(c, r - 0.55) for c, r in SCORE_CIRCLES], 48)[:, ::-1]
    sc = score_outer.mean(0)
    sp_pts, sp_faces = holed_slab(
        lambda u: ray_poly(score_outer, sc, u),
        lambda u: ray_poly(score_inner, sc, u),
        sc,
        Z_PANEL,
        Z_PANEL + 0.18 * MM,
        k=56,
    )
    sp_xy = to_lid_xy(sp_pts[:, :2], flip=-1.0)
    score_mesh = orient(np.c_[sp_xy, sp_pts[:, 2]], sp_faces)

    # 5. Sealed flat ring-pull tab resting horizontally inside countersink + central rivet
    tab_outline = circle_hull(TAB_OUTLINE, 48)[:, ::-1]  # (a, b)
    tab_parts = []
    for hole_spec, keep in ((TAB_LOWER, -1), (TAB_FINGER, 1)):
        region = clip_half(tab_outline, TAB_SPLIT, keep)
        hp = circle_hull(hole_spec, 40)[:, ::-1]
        hc = hp.mean(0)
        tp, tf = holed_slab(
            lambda u, r=region, c=hc: ray_poly(r, c, u),
            lambda u, h=hp, c=hc: ray_poly(h, c, u),
            hc,
            Z_PANEL + 0.35 * MM,
            Z_PANEL + 0.35 * MM + TAB_THICK,
            k=48,
        )
        txy = to_lid_xy(tp[:, :2], flip=1.0)
        tab_parts.append(orient(np.c_[txy, tp[:, 2]], tf))

    # Central rivet holding the tab tongue
    rivet = orient(
        *loft_rev(
            [
                (0.0, Z_PANEL),
                (2.1 * MM, Z_PANEL),
                (2.1 * MM, Z_PANEL + 1.35 * MM),
                (1.6 * MM, Z_PANEL + 1.65 * MM),
                (0.0, Z_PANEL + 1.65 * MM),
            ]
        )
    )
    tab_parts.append(rivet)
    tab_mesh = merge_meshes(tab_parts)

    parts = {
        "model": (model_pts, model_faces),
        "bottom": bottom,
        "top": top,
        "lid": lid_disc,
        "score": score_mesh,
        "tab": tab_mesh,
    }
    for name, (pts, faces) in parts.items():
        vol = signed_volume(pts, faces)
        assert vol > 0.0, f"{name} has non-positive signed volume: {vol}"

    # 6. 64-vertex flat-bottom convex collision hull
    ang_h = np.linspace(0.0, 2.0 * np.pi, HULL_SIDES, endpoint=False)
    ring_u = np.c_[np.cos(ang_h), np.sin(ang_h)]
    hull = np.vstack([np.c_[r * ring_u, np.full(HULL_SIDES, z)] for z, r in HULL_RINGS])
    assert len(hull) == 64 and len(hull) <= 64
    zs = hull[:, 2]
    assert np.all((zs == 0.0) | (zs >= 0.0015)), "bottom hull points within PhysX 1.5 mm plane tolerance"

    # Approximate internal brim volume check (ml)
    inner_r = BODY_R - 0.3 * MM
    inner_h = Z_PANEL - DOME_H
    brim_ml = math.pi * inner_r**2 * inner_h * 1e6
    assert 340.0 < brim_ml < 385.0, f"unexpected 350 ml can volume: {brim_ml:.1f} ml"

    return dict(parts=parts, model_uv=model_uv, hulls=[hull], brim_ml=brim_ml)


# ------------------------------------------------------------------ photo-unwrapped Fanta label artwork
def render_label_image(size: tuple[int, int] = TEX_SIZE) -> Image.Image:
    """Render the 2023+ Chinese 350 ml Fanta Orange cylindrical paint wrap from `reference/front.jpg`."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import fanta_can_label as fcl

    return fcl.render_photo_label(size=size)


# ------------------------------------------------------------------ USD authoring
def _add_textured_pbr(st, path: str, tex_asset: str, rgb: tuple[float, float, float], rough: float, metal: float):
    import make_pitcher as mp
    from make_pitcher import Sdf, UsdShade

    mat = mp.add_material(
        st,
        path,
        "OmniPBR",
        {
            "diffuse_color_constant": rgb,
            "reflection_roughness_constant": rough,
            "metallic_constant": metal,
        },
        rgb,
        1.0,
        rough,
    )
    sh = UsdShade.Shader.Get(st, f"{path}/Shader")
    tex_in = sh.CreateInput("diffuse_texture", Sdf.ValueTypeNames.Asset)
    tex_in.Set(Sdf.AssetPath(tex_asset))
    tex_in.GetAttr().SetColorSpace("sRGB")

    # Wire UsdUVTexture into UsdPreviewSurface too so usdview / Quick Look / fallback renderers show the label
    pv = UsdShade.Shader.Get(st, f"{path}/Preview")
    pv.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metal)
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


def _add_plain_pbr(st, path: str, look: dict):
    import make_pitcher as mp
    from make_pitcher import Sdf, UsdShade

    mat = mp.add_material(
        st,
        path,
        "OmniPBR",
        {
            "diffuse_color_constant": look["rgb"],
            "reflection_roughness_constant": look["rough"],
            "metallic_constant": look["metal"],
        },
        look["rgb"],
        1.0,
        look["rough"],
    )
    pv = UsdShade.Shader.Get(st, f"{path}/Preview")
    if pv:
        pv.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(look["metal"])
    return mat


def write_usdz(out_path: Path, parts: dict, model_uv: np.ndarray, hulls: list[np.ndarray], label_png: Path) -> None:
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

    mat_paint = _add_textured_pbr(
        st, "/root/_materials/CanPaint", LABEL_TEX, PAINT_LOOK["rgb"], PAINT_LOOK["rough"], PAINT_LOOK["metal"]
    )
    mat_alu = _add_plain_pbr(st, "/root/_materials/Aluminium", ALU_LOOK)
    mat_score = _add_plain_pbr(st, "/root/_materials/ScoreLine", SCORE_LOOK)

    mat_map = {
        "model": mat_paint,
        "bottom": mat_alu,
        "top": mat_alu,
        "lid": mat_alu,
        "score": mat_score,
        "tab": mat_alu,
    }
    # Write `model` FIRST so loaders read the primary cylindrical body mesh first
    for name in ("model", "bottom", "top", "lid", "score", "tab"):
        pts, faces = parts[name]
        mesh = mp.add_mesh(st, f"/root/visual/{name}", pts, faces, vertex_normals(pts, faces))
        if name == "model":
            UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
                "st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying
            ).Set(Vt.Vec2fArray.FromNumpy(model_uv))
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat_map[name])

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
                "glossy bright orange",
                "blue and white Fanta logo with green leaf",
                "brushed silver aluminum rim",
            ],
            "material": ["painted aluminum", "aluminum", "metal"],
            "size": ["350 ml sleek can", "15.3 cm tall", "58.0 mm diameter"],
            "name": ["Fanta can", "orange soda can", "350 ml slim soda can"],
            "shape": ["tall slim cylinder", "sealed flat ring-pull lid", "concave domed bottom"],
            "function": ["holding orange soda", "being picked up and placed", "being served as a beverage"],
        },
        "description": [
            "sealed 350 ml slim bright orange Fanta Orange sleek aluminum can with blue and white Fanta branding",
            (
                "unopened tall sleek orange soda can with Chinese and English Fanta logos, "
                "orange slice artwork, and nutrition label"
            ),
            "brushed silver aluminum top seam and flat ring-pull tab resting inside the countersink",
            "full 365 g sleek beverage can standing 15.3 cm tall and 5.8 cm wide",
            "cylindrical metal soft drink can grasped around its body or from overhead",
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
        label_png = Path(tempfile.mkdtemp()) / "fanta_label.png"
        render_label_image().save(label_png)

    out_dir = rigid_dir / CATEGORY / f"{INDEX:05d}"
    out_dir.mkdir(parents=True, exist_ok=True)
    uid = str(uuid.uuid5(uuid.NAMESPACE_URL, f"robodojo/rigid/{CATEGORY}/{INDEX}"))
    write_usdz(out_dir / "object.usdz", moved, geo["model_uv"], hulls, label_png)

    all_faces = [f for _, fs in parts.values() for f in fs]
    meta = pc.metadata(uid, dict(pts=all_shifted, faces=all_faces, contact_r=FOOT_R), SEALED_MASS_KG, shift)
    meta["physics"].pop("friction", None)  # default runtime friction applies
    meta["visual"] = {"color_parts": ["model"]}
    body_pts = moved["model"][0]
    shell_pts = np.concatenate([moved[k][0] for k in ("model", "bottom", "top")], axis=0)
    meta["measurements_mm"] = {
        "直径": round(float(np.ptp(body_pts[:, 0])) * 1000.0, 1),
        "高度": round(float(np.ptp(shell_pts[:, 2])) * 1000.0, 1),
    }
    meta["source_note"] = (
        "350 ml (204/202) Fanta Orange sleek can; hero logo photo-unwrapped from reference/front.jpg "
        "(dimensions/mass estimated from commercial 350 ml sleek can specs)"
    )
    (out_dir / "metadata.json").write_text(json.dumps(meta, indent=4, ensure_ascii=False) + "\n")
    (out_dir / "description.json").write_text(json.dumps(build_description(uid), indent=4, ensure_ascii=False) + "\n")
    print(
        f"[make_fanta_can] wrote {out_dir} | mass={SEALED_MASS_KG:.3f} kg | size={meta['physics']['size']} | "
        f"brim={geo['brim_ml']:.1f} ml | hulls={len(hulls)} (max {max(len(h) for h in hulls)} verts) | "
        f"measurements_mm={meta['measurements_mm']}",
        flush=True,
    )
    return out_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Rigid/soda_can/00020 (350 ml Fanta Orange sleek can).")
    parser.add_argument("rigid_dir", nargs="?", default=str(RIGID_DIR), help="Output Rigid root directory")
    parser.add_argument("--label-png", type=Path, default=None, help="Optional pre-rendered label PNG")
    parser.add_argument(
        "--preview-label", type=Path, default=None, help="Only render the label PNG to this path and exit"
    )
    args = parser.parse_args()
    if args.preview_label is not None:
        args.preview_label.parent.mkdir(parents=True, exist_ok=True)
        render_label_image().save(args.preview_label)
        print(f"[make_fanta_can] wrote preview label: {args.preview_label} ({TEX_SIZE[0]}x{TEX_SIZE[1]})")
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
