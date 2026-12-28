#!/usr/bin/env python3
"""Sealed 480 ml Genki Forest White Peach Sparkling Water PET bottle (`Rigid/plastic_bottle_genki/00000`).

Rebuilt from the two real upright reference photos (`real2sim/objects/Rigid/plastic_bottle_genki/00000/reference/`
`front.jpg` & `back.jpg`, 2025/2026 爆汁白桃 480 ml bottle):
- Curved hourglass PET silhouette extracted directly from the reference photos and calibrated to 480 ml fill volume
  (total height 214.0 mm with black cap, max upper belly OD 70.6 mm at z=138 mm, pinched ergonomic grip waist OD
  54.0 mm at z=76 mm, lower flared hip OD 63.2 mm at z=44 mm, 5-lobe petaloid carbonated pressure base, glossy black
  knurled 28 mm PCO-1881 screw cap OD 31.6 mm). All dimensions are photo-fitted / estimated (no caliper spec.json).
- Single watertight outer clear PET shell (`/root/visual/model`, FIRST mesh, `OmniGlass thin_walled=True`,
  `doNotCastShadows`) + full internal sparkling water volume (`/root/visual/water`, ~480 ml filled up to z=179 mm
  with concave capillary meniscus visible through the clear upper shoulder).
- Full-body curved shrink-sleeve label (`z = 10..177 mm`, `/root/visual/label` + matte white inner backing
  `/root/visual/label_back`): 360-deg texture unwrapped directly from `front.jpg` and `back.jpg` via
  `genki_bottle_label.py` (`2048 x 1760`, ~10.4 px/mm, packed at `textures/label.png` inside `object.usdz`).
- Sealed full mass 0.500 kg (real ~508 g, set to 0.500 kg at `RigidObject` default cap, `mass_cap=0.55`) and 10 solid
  24-sided convex collision frustums (50 verts each <= 64 PhysX GPU limit) accurately tracking the pinched waist,
  upper belly, hip, shoulder, neck, and black screw cap.

Usage:
    python3 scripts/objects/make_genki_bottle.py [RIGID_DIR]
    python3 scripts/objects/make_genki_bottle.py --preview-label /tmp/genki_label.png
    python3 scripts/objects/make_genki_bottle.py ovl/Rigid --label-png /tmp/genki_label.png
Writes `<RIGID_DIR>/plastic_bottle_genki/00000/{object.usdz, metadata.json, description.json}`.

Frame: Z up, metres, origin at bounding-box centre. Hero front (`气` + `爆汁白桃`) centered at -52 deg.
USD:   /root (defaultPrim, RigidBodyAPI, MassAPI 0.500 kg)
         -> /root/visual/model (FIRST mesh: clear PET curvy hourglass shell)
         -> /root/visual/water (full sparkling water column + meniscus)
         -> /root/visual/label_back (opaque matte-white inner sleeve backing)
         -> /root/visual/label (full-body photo-unwrapped curved shrink sleeve)
         -> /root/visual/cap (glossy black knurled 28 mm screw cap)
         -> /root/_materials/{ClearPET, SparklingWater, LabelBack, GenkiLabel, BlackCap}
         -> /root/collision/hull_00..hull_09 (purpose=guide, solid convex frustums, <= 50 verts each)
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
from scipy.interpolate import PchipInterpolator

sys.path.insert(0, str(Path(__file__).resolve().parent))
import genki_bottle_label  # noqa: E402

CATEGORY = "plastic_bottle_genki"
INDEX = 0
RIGID_DIR = Path(__file__).resolve().parents[2] / "Assets/Object/Real2Sim/Rigid"
LABEL_TEX = "textures/label.png"
TEX_SIZE = genki_bottle_label.TEX_SIZE

MM = 0.001
N_THETA = 96
BOTTOM_SIDES = 24  # 24-sided frustum + 2 axis centers = 50 vertices <= 64 PhysX GPU limit

# Photo-fitted dimensions of the 2025/2026 curvy hourglass 480 ml Genki Forest bottle (estimated from reference photos)
H_TOTAL = 214.0 * MM  # total height including black screw cap
CAP_TOP = 1.6 * MM  # cap top thickness above mouth lip
H_MOUTH = H_TOTAL - CAP_TOP  # 212.4 mm
DOME_H = 6.5 * MM  # bottom push-up dome height
FOOT_R = 16.5 * MM  # flat standing ring outer radius (dead flat on z=0)

# Monotonic-cubic-interpolated outer body profile (z_mm, radius_mm) from standing foot to clear neck base:
PROFILE_KNOTS_MM = (
    (0.0, 16.5),  # flat standing ring
    (4.5, 20.8),  # petaloid base fillet
    (10.0, 24.4),  # shrink-sleeve bottom edge
    (22.0, 29.4),  # lower hip rising
    (36.0, 31.4),  # lower hip shoulder
    (45.0, 31.6),  # widest lower hip (D = 63.2 mm)
    (60.0, 29.0),  # tapering into grip waist
    (76.0, 27.0),  # narrowest ergonomic grip waist (D = 54.0 mm)
    (92.0, 28.9),  # expanding to upper belly
    (110.0, 32.5),  # mid upper belly
    (128.0, 34.9),  # approaching widest belly
    (138.0, 35.3),  # widest upper belly (D = 70.6 mm)
    (150.0, 34.3),  # upper shoulder turn
    (164.0, 30.3),  # curved shoulder (red collar zone)
    (177.0, 23.2),  # shrink-sleeve top edge (clear PET starts above)
    (185.0, 16.6),  # clear transparent upper shoulder
    (188.5, 14.2),  # clear cylindrical neck base
)

# 28 mm PCO-1881 carbonated PET neck finish & glossy black knurled screw cap
R_NECK = 14.0 * MM
Z_NECK = 188.5 * MM
Z_RING0 = 191.5 * MM
Z_RING1 = 193.2 * MM
R_RING = 16.8 * MM
R_CORE = 13.4 * MM
R_THREAD = 14.2 * MM
R_BORE = 11.2 * MM
THREADS = (4.5 * MM, 8.8 * MM)

CAP_T = 1.6 * MM
CAP_R = R_THREAD + CAP_T  # 15.8 mm -> 31.6 mm OD
CAP_Z0 = Z_RING1 + 0.6 * MM  # 193.8 mm
CAP_Z1 = H_TOTAL  # 214.0 mm
CAP_RIBS = 64
RIB_D = 0.32 * MM
BAND_H = 4.4 * MM
CAP_RGB = (0.025, 0.025, 0.028)  # glossy black PP screw cap (matched to IMG_5297 / IMG_5298)

# Full-body shrink sleeve & sparkling water fill
SLEEVE_Z0 = 10.0 * MM
SLEEVE_Z1 = 177.0 * MM
T_WALL = 0.45 * MM
WATER_Z = 179.0 * MM  # visible right above the red collar in clear PET shoulder (~480 ml!)

# Physics: real filled mass ~508 g (480 g sparkling water + ~28 g PET/cap), capped at 0.500 kg RigidObject default
FULL_MASS_KG = 0.500
STATIC_FRICTION = 0.35
DYNAMIC_FRICTION = 0.35

_KNOT_Z = np.array([z * MM for z, _ in PROFILE_KNOTS_MM], dtype=np.float64)
_KNOT_R = np.array([r * MM for _, r in PROFILE_KNOTS_MM], dtype=np.float64)
_R_SPLINE = PchipInterpolator(_KNOT_Z, _KNOT_R)

BODY_D_MAX = float(2.0 * _KNOT_R.max())  # 70.6 mm widest upper belly
WAIST_D_MIN = float(2.0 * _R_SPLINE(76.0 * MM))  # 54.0 mm pinched grip waist
HIP_D_MAX = float(2.0 * _R_SPLINE(45.0 * MM))  # 63.2 mm lower hip


# ------------------------------------------------------------------ geometry helpers (pure numpy/scipy)
def _unit_circle(n: int = N_THETA) -> np.ndarray:
    ang = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    return np.c_[np.cos(ang), np.sin(ang)]


SEC = _unit_circle(N_THETA)
THETA = np.linspace(0.0, 2.0 * np.pi, N_THETA, endpoint=False)


def outer_r(z: float) -> float:
    z_clamped = float(np.clip(z, _KNOT_Z[0], _KNOT_Z[-1]))
    return float(_R_SPLINE(z_clamped))


def petaloid_ring(z: float, r_base: float, scale: float = 1.0) -> np.ndarray:
    """Subtle 5-lobe carbonated PET petaloid relief on the lower base (z in 2..20 mm), smooth circle elsewhere."""
    if z <= 0.5 * MM or z >= 22.0 * MM:
        return r_base * SEC
    # Smooth bell envelope peaking around z = 9 mm, zero at z = 0 (flat standing contact) and z >= 22 mm
    s = math.sin(math.pi * (z - 0.5 * MM) / (21.5 * MM)) ** 1.6
    # 5 gentle radial flutes recessed inward by up to 1.4 mm between the 5 standing lobes
    flute = 1.4 * MM * scale * s * (0.5 - 0.5 * np.cos(5.0 * THETA))
    return (r_base - flute)[:, None] * SEC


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


def loft_rings(profile: list[tuple[np.ndarray | float, float]]) -> tuple[np.ndarray, list[list[int]]]:
    """Loft rings [(r_or_xy, z), ...] around Z. Scalar r==0 creates a pole; scalar r>0 uses r * SEC."""
    pts: list[tuple[float, float, float]] = []
    rings: list[list[int]] = []
    for item, z in profile:
        if isinstance(item, int | float) and float(item) == 0.0:
            rings.append([len(pts)] * N_THETA)
            pts.append((0.0, 0.0, float(z)))
        else:
            xy = float(item) * SEC if isinstance(item, int | float) else np.asarray(item, dtype=np.float64)
            start = len(pts)
            rings.append(list(range(start, start + N_THETA)))
            pts.extend((float(x), float(y), float(z)) for x, y in xy)
    faces: list[list[int]] = []
    for a, b in zip(rings, rings[1:]):
        for j in range(N_THETA):
            k = (j + 1) % N_THETA
            quad = [a[j], a[k], b[k], b[j]]
            dedup = [v for idx, v in enumerate(quad) if v not in quad[:idx]]
            if len(dedup) >= 3:
                faces.append(dedup)
    return np.asarray(pts, dtype=np.float64), faces


def build_geometry() -> dict:
    """Build curvy hourglass PET shell, full sparkling water, curved photo sleeve, black cap & 10 solid hulls."""
    # 1. Single watertight outer clear PET shell (curvy hourglass + 5-lobe petaloid lower base + 28 mm finish)
    dome = [(s * (FOOT_R * 0.85), DOME_H * (1.0 - s * s) ** 2) for s in (0.25, 0.55, 0.85)]
    zs_body = np.unique(
        np.round(
            np.r_[
                np.linspace(0.0, 24.0 * MM, 18),
                np.linspace(24.0 * MM, Z_NECK, 72),
            ],
            7,
        )
    )
    outer: list[tuple[np.ndarray | float, float]] = [(0.0, DOME_H)] + dome
    for z in zs_body:
        r = outer_r(float(z))
        outer.append((petaloid_ring(float(z), r, scale=1.0), float(z)))

    # Neck + support ring + tamper bead + threads + mouth lip, closed at bore center inside opaque black cap
    finish: list[tuple[np.ndarray | float, float]] = (
        [(R_NECK, Z_RING0)] * 2
        + [(R_RING, Z_RING0)] * 2
        + [(R_RING, Z_RING1)] * 2
        + [(R_CORE, Z_RING1)] * 2
        + [
            (R_CORE, Z_RING1 + 0.002),
            (R_THREAD, Z_RING1 + 0.003),
            (R_THREAD, Z_RING1 + 0.004),
            (R_CORE, Z_RING1 + 0.005),
        ]
    )
    for d in THREADS:
        zt = H_MOUTH - d
        finish += [(R_CORE, zt - 0.001), (R_THREAD, zt - 0.0003), (R_THREAD, zt + 0.0003), (R_CORE, zt + 0.001)]
    finish += [
        (R_CORE, H_MOUTH - 0.001),
        ((R_CORE + R_BORE) / 2.0, H_MOUTH),
        (R_BORE, H_MOUTH - 0.001),
        (0.0, H_MOUTH - 0.001),
    ]
    outer += finish
    model_mesh = orient(*loft_rings(outer))

    # 2. Full internal sparkling water volume with subtle blush refraction and concave capillary meniscus
    inset = T_WALL + 0.0007  # 1.15 mm inside outer wall -> zero Z-fighting
    water_prof: list[tuple[np.ndarray | float, float]] = [(0.0, DOME_H + inset)]
    for s in (0.35, 0.72, 1.0):
        water_prof.append((s * max(0.005, FOOT_R - inset), DOME_H * (1.0 - s * s) ** 2 + inset))
    for z in np.linspace(3.5 * MM, WATER_Z, 54):
        r_w = max(0.006, outer_r(float(z)) - inset)
        water_prof.append((petaloid_ring(float(z), r_w, scale=0.8), float(z)))
    r_top = max(0.006, outer_r(WATER_Z) - inset)
    water_prof += [
        (r_top, WATER_Z + 0.0016),
        (r_top * 0.92, WATER_Z + 0.0004),
        (r_top * 0.72, WATER_Z),
        (r_top * 0.36, WATER_Z),
        (0.0, WATER_Z),
    ]
    water_mesh = orient(*loft_rings(water_prof))

    # 3. Full-body curved shrink-sleeve label (`z = SLEEVE_Z0..SLEEVE_Z1`) + matte-white inner backing
    zs_sl = np.linspace(SLEEVE_Z0, SLEEVE_Z1, 72)
    back_out = [(petaloid_ring(float(z), outer_r(float(z)) + 0.00014, scale=0.85), float(z)) for z in zs_sl]
    back_in = [(petaloid_ring(float(z), outer_r(float(z)) + 0.00005, scale=0.85), float(z)) for z in zs_sl[::-1]]
    label_back = orient(*loft_rings(back_out + [back_out[-1]] + back_in + [back_in[-1], back_out[0]]))

    lab_out = [(petaloid_ring(float(z), outer_r(float(z)) + 0.00032, scale=0.85), float(z)) for z in zs_sl]
    lab_in = [(petaloid_ring(float(z), outer_r(float(z)) + 0.00018, scale=0.85), float(z)) for z in zs_sl[::-1]]
    label_pts, label_faces = orient(*loft_rings(lab_out + [lab_out[-1]] + lab_in + [lab_in[-1], lab_out[0]]))
    label_uvs = []
    for f in label_faces:
        cols = np.array([idx % N_THETA for idx in f], dtype=float)
        if np.ptp(cols) > N_THETA / 2:
            cols[cols < N_THETA / 2] += N_THETA
        for c, idx in zip(cols, f):
            v = (label_pts[idx, 2] - SLEEVE_Z0) / (SLEEVE_Z1 - SLEEVE_Z0)
            label_uvs.append((float(c / N_THETA), float(np.clip(v, 0.0, 1.0))))
    label_uv = np.asarray(label_uvs, dtype=np.float32)

    # 4. Glossy black knurled 28 mm screw cap (matching IMG_5297 / IMG_5298)
    z0, z1, zb = CAP_Z0, CAP_Z1, CAP_Z0 + BAND_H
    rc, ri = CAP_R, R_THREAD + 0.0002
    knurl = RIB_D * (1.0 - np.abs(np.cos(np.pi * CAP_RIBS * np.arange(N_THETA) / N_THETA)))
    ribbed_xy = SEC * (rc - knurl)[:, None]
    cap_prof: list[tuple[np.ndarray | float, float]] = (
        [(0.0, H_MOUTH)]
        + [(ri, H_MOUTH)] * 2
        + [(ri, z0)] * 2
        + [(rc - 0.0003, z0)] * 2
        + [
            (rc - 0.0003, zb - 0.0004),
            (rc - 0.0008, zb - 0.0002),
            (rc - 0.0008, zb + 0.0002),
            (rc - 0.0003, zb + 0.0004),
            (ribbed_xy, zb + 0.0008),
            (ribbed_xy, z1 - 0.0012),
            (rc - 0.0005, z1 - 0.0003),
        ]
        + [(rc - 0.0012, z1)] * 2
        + [(0.0, z1)]
    )
    cap_mesh = orient(*loft_rings(cap_prof))

    parts = {
        "model": model_mesh,
        "water": water_mesh,
        "label_back": label_back,
        "label": (label_pts, label_faces),
        "cap": cap_mesh,
    }
    for name, (pts, faces) in parts.items():
        vol = signed_volume(pts, faces)
        assert vol > 0.0, f"{name} has non-positive signed volume: {vol}"

    # 5. 10 solid 24-sided convex collision frustums (50 verts each <= 64 PhysX GPU limit)
    # Accurately tracks the pinched grip waist, lower hip, wide upper belly, shoulder, neck & black cap!
    step = N_THETA // BOTTOM_SIDES
    ring_u = SEC[::step]

    def frustum(za: float, ra: float, zb_f: float, rb: float) -> np.ndarray:
        p0 = [(float(ra * x), float(ra * y), float(za)) for x, y in ring_u]
        p1 = [(float(rb * x), float(rb * y), float(zb_f)) for x, y in ring_u]
        return np.asarray(p0 + p1 + [(0.0, 0.0, float(za)), (0.0, 0.0, float(zb_f))], dtype=np.float64)

    body_cuts = (
        0.0,
        12.0 * MM,  # dead-flat standing base -> lower hip (12 mm >= 1.5 mm PhysX tolerance)
        45.0 * MM,  # widest lower hip
        76.0 * MM,  # narrowest ergonomic grip waist
        112.0 * MM,  # mid upper belly
        138.0 * MM,  # widest upper belly
        160.0 * MM,  # upper shoulder turn
        177.0 * MM,  # sleeve top edge
        Z_NECK,  # clear neck base
    )
    hulls = [frustum(za, outer_r(za), zb_s, outer_r(zb_s)) for za, zb_s in zip(body_cuts[:-1], body_cuts[1:])]
    hulls.append(frustum(Z_NECK, R_RING, Z_RING1, R_RING))  # neck + support ring
    hulls.append(frustum(CAP_Z0, CAP_R, CAP_Z1, CAP_R))  # black screw cap cylinder

    for i, h in enumerate(hulls):
        assert len(h) <= 64, f"solid hull {i} has {len(h)} vertices (> 64)"
    bot_z = hulls[0][:, 2]
    assert np.all((bot_z == 0.0) | (bot_z >= 0.0015)), "bottom hull points within PhysX 1.5 mm plane tolerance"

    # Internal sparkling water volume check (~480 ml commercial fill)
    water_ml = signed_volume(*water_mesh) * 1e6
    model_ml = signed_volume(*model_mesh) * 1e6
    assert 455.0 < water_ml < 505.0, f"unexpected 480 ml water volume: {water_ml:.1f} ml"
    assert 490.0 < model_ml < 560.0, f"unexpected 480 ml bottle outer volume: {model_ml:.1f} ml"

    return dict(parts=parts, label_uv=label_uv, hulls=hulls, water_ml=water_ml, model_ml=model_ml)


def render_label_image(ref_dir: Path | None = None) -> object:
    """Unwrap the 360-deg sleeve texture directly from the real reference photos."""
    return genki_bottle_label.render_photo_label(ref_dir=ref_dir or genki_bottle_label.REF_DIR)


# ------------------------------------------------------------------ USD authoring
def _clear_pet_material(st):
    import make_pitcher as mp
    from make_pitcher import Sdf, UsdShade

    clear_tint = (0.995, 0.996, 1.0)
    mat = mp.add_material(
        st,
        "/root/_materials/ClearPET",
        "OmniGlass",
        {
            "glass_color": clear_tint,
            "glass_ior": 1.49,
            "frosting_roughness": 0.0,
            "thin_walled": True,
        },
        clear_tint,
        0.12,
        0.03,
    )
    sh = UsdShade.Shader.Get(st, "/root/_materials/ClearPET/Shader")
    sh.CreateInput("depth", Sdf.ValueTypeNames.Float).Set(0.50)
    return mat


def _sparkling_water_material(st):
    import make_pitcher as mp
    from make_pitcher import Sdf, UsdShade

    # Subtle blush-peach reflection matching the clear shoulder above the red collar in IMG_5297/5298
    tint = (0.99, 0.94, 0.95)
    mat = mp.add_material(
        st,
        "/root/_materials/SparklingWater",
        "OmniGlass",
        {
            "glass_color": tint,
            "glass_ior": 1.333,
            "frosting_roughness": 0.0,
            "thin_walled": True,
        },
        tint,
        0.16,
        0.02,
    )
    sh = UsdShade.Shader.Get(st, "/root/_materials/SparklingWater/Shader")
    sh.CreateInput("depth", Sdf.ValueTypeNames.Float).Set(0.50)
    return mat


def _textured_label_material(st, tex_asset: str):
    import make_pitcher as mp
    from make_pitcher import Sdf, UsdShade

    rgb = (0.97, 0.92, 0.93)
    path = "/root/_materials/GenkiLabel"
    mat = mp.add_material(
        st,
        path,
        "OmniPBR",
        {
            "diffuse_color_constant": rgb,
            "reflection_roughness_constant": 0.30,
            "metallic_constant": 0.0,
        },
        rgb,
        1.0,
        0.30,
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
    UsdPhysics.MassAPI.Apply(root.GetPrim()).CreateMassAttr(float(FULL_MASS_KG))

    mp.add_xform(st, "/root/_materials")
    mp.add_xform(st, "/root/visual")

    mat_pet = _clear_pet_material(st)
    mat_water = _sparkling_water_material(st)
    mat_back = mp.add_material(
        st,
        "/root/_materials/LabelBack",
        "OmniPBR",
        {"diffuse_color_constant": (0.95, 0.94, 0.93), "reflection_roughness_constant": 0.60, "metallic_constant": 0.0},
        (0.95, 0.94, 0.93),
        1.0,
        0.60,
    )
    mat_label = _textured_label_material(st, LABEL_TEX)
    mat_cap = mp.add_material(
        st,
        "/root/_materials/BlackCap",
        "OmniPBR",
        {
            "diffuse_color_constant": CAP_RGB,
            "reflection_roughness_constant": 0.24,
            "metallic_constant": 0.0,
            "specular_level": 0.65,
        },
        CAP_RGB,
        1.0,
        0.24,
    )

    spec_list = (
        ("model", mat_pet, True),
        ("water", mat_water, True),
        ("label_back", mat_back, False),
        ("label", mat_label, False),
        ("cap", mat_cap, False),
    )
    for name, mat, no_shadow in spec_list:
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
                "white and blush-pink full-body shrink sleeve",
                "glossy black screw cap",
                "red top collar and sliced white peach graphic",
            ],
            "material": ["clear PET plastic", "glossy printed shrink film", "sparkling water"],
            "size": ["480 ml full sparkling water bottle", "21.4 cm tall with cap", "70.6 mm max belly diameter"],
            "name": ["Genki Forest bottle", "white peach sparkling water bottle", "480 ml hourglass drink bottle"],
            "shape": ["curved hourglass body with pinched waist", "5-lobe petaloid base", "black knurled screw cap"],
            "function": [
                "holding white peach sparkling water",
                "being picked up and placed",
                "being served as a drink",
            ],
        },
        "description": [
            "sealed 480 ml Genki Forest white peach sparkling water bottle with a curved hourglass body and black cap",
            (
                "full PET sparkling water bottle wrapped in a white, red-collar, and blush-pink shrink sleeve "
                "bearing the bold black Qi calligraphy and juicy white peach graphic"
            ),
            ("clear upper shoulder showing sparkling beverage meniscus beneath a glossy black 28 mm ribbed screw cap"),
            "500 g sealed hourglass plastic beverage bottle standing 21.4 cm tall with a 54 mm grip waist",
            "curved carbonated PET bottle grasped around its pinched waist or by its black screw cap",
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
        label_png = Path(tempfile.mkdtemp()) / "genki_label.png"
        render_label_image().save(label_png)

    out_dir = rigid_dir / CATEGORY / f"{INDEX:05d}"
    out_dir.mkdir(parents=True, exist_ok=True)
    uid = str(uuid.uuid5(uuid.NAMESPACE_URL, f"robodojo/rigid/{CATEGORY}/{INDEX}"))
    write_usdz(out_dir / "object.usdz", moved, geo["label_uv"], hulls, label_png)

    all_faces = [f for _, fs in parts.values() for f in fs]
    meta = pc.metadata(uid, dict(pts=all_shifted, faces=all_faces, contact_r=FOOT_R), FULL_MASS_KG, shift)
    meta["physics"].pop("friction", None)
    meta["physics"]["mass_cap"] = 0.55
    meta["physics"]["static_friction"] = STATIC_FRICTION
    meta["physics"]["dynamic_friction"] = DYNAMIC_FRICTION
    meta["visual"] = {"color_parts": ["label"]}
    body_pts = moved["model"][0]
    cap_pts = moved["cap"][0]
    meta["measurements_mm"] = {
        "高度": round(float(np.ptp(all_shifted[:, 2])) * 1000.0, 1),
        "瓶身最大直径": round(float(np.ptp(body_pts[:, 0])) * 1000.0, 1),
        "腰部直径": round(WAIST_D_MIN * 1000.0, 1),
        "瓶盖直径": round(float(np.ptp(cap_pts[:, 0])) * 1000.0, 1),
    }
    meta["source_note"] = (
        "silhouette and 360-deg photo-unwrapped shrink sleeve fitted from real reference photos "
        "(IMG_5297/IMG_5298, 2025/2026 480 ml Genki Forest 爆汁白桃); dimensions calibrated to 480 ml fill"
    )
    (out_dir / "metadata.json").write_text(json.dumps(meta, indent=4, ensure_ascii=False) + "\n")
    (out_dir / "description.json").write_text(json.dumps(build_description(uid), indent=4, ensure_ascii=False) + "\n")
    print(
        f"[make_genki_bottle] wrote {out_dir} | mass={FULL_MASS_KG:.3f} kg | size={meta['physics']['size']} | "
        f"water={geo['water_ml']:.1f} ml (outer {geo['model_ml']:.1f} ml) | hulls={len(hulls)} "
        f"(max {max(len(h) for h in hulls)} verts) | measurements_mm={meta['measurements_mm']}",
        flush=True,
    )
    return out_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Rigid/plastic_bottle_genki/00000 (480 ml Genki Forest bottle).")
    parser.add_argument("rigid_dir", nargs="?", default=str(RIGID_DIR), help="Output Rigid root directory")
    parser.add_argument("--label-png", type=Path, default=None, help="Optional pre-rendered label PNG")
    parser.add_argument(
        "--preview-label", type=Path, default=None, help="Only render the label PNG to this path and exit"
    )
    args = parser.parse_args()
    if args.preview_label is not None:
        args.preview_label.parent.mkdir(parents=True, exist_ok=True)
        render_label_image().save(args.preview_label)
        print(f"[make_genki_bottle] wrote preview label: {args.preview_label} ({TEX_SIZE[0]}x{TEX_SIZE[1]})")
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
