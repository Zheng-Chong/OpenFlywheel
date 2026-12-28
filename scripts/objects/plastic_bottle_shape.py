"""Geometry and profile of clear rigid PET water bottles (numpy-only).

Shared between:
- Capless clear rigid PET bottle (`Rigid/plastic_bottle/00000`, 227 mm tall, 64.7 mm body OD, 29.8 mm mouth OD)
- Sealed full clear PET bottle with silver metallic cap (`Rigid/plastic_bottle_silver_cap/00000`, 230 mm total height,
  33.4 mm silver cap OD, full ~550 ml internal water column)

Matches the exact outer profile of `Dynamic/plastic_bottle/00000` / `Clutter/plastic_bottle/00000`.
"""

from __future__ import annotations

import numpy as np

# Measured / matched parameters from Clutter/plastic_bottle/00000 & Dynamic/plastic_bottle/00000 (metres, kg).
H = 0.227  # outside bottom to mouth lip (227 mm)
R = 0.03235  # body outer radius (底部直径 64.7 mm / 2)
FIL = 0.004  # bottom edge fillet height
FOOT = 0.022  # standing ring inner radius
DOME = 0.006  # bottom push-up height
Z_SH = 0.158  # shoulder start height above bottom
SH_P = 1.3  # shoulder fullness exponent
R_NECK = 0.013  # outer radius under support ring
NECK_H = 0.005  # neck height below support ring
RING_T = 0.0015  # support ring thickness
R_RING = 0.0165  # support ring outer radius
FINISH_H = 0.0155  # support ring top to mouth lip
R_THREAD = 0.0149  # 开口直径 29.8 mm / 2 (outer radius of finish thread crests)
R_CORE = 0.0138  # finish root outer radius
R_BORE = 0.0102  # inner mouth bore radius
T_WALL = 0.0004  # visual PET wall thickness (0.4 mm)
T_COLL = 0.0028  # collider wall thickness
GROOVES = (0.008, 0.013, 0.018)
GROOVE_D = 0.0010
GROOVE_W = 0.003
LABEL = (0.026, 0.127, 0.60)
RECESS = 0.0006
THREADS = (0.0085, 0.0045)

MASS_KG = 0.018  # empty bottle mass (18 g)
STATIC_FRICTION = 0.35
DYNAMIC_FRICTION = 0.35

# Silver metallic screw cap & full sealed water bottle constants (`Rigid/plastic_bottle_silver_cap/00000`)
Z_RING0 = H - FINISH_H - RING_T  # 0.2100 m
Z_RING1 = H - FINISH_H  # 0.2115 m
Z_NECK = Z_RING0 - NECK_H  # 0.2050 m

CAP_T = 0.0018  # cap wall thickness beyond thread crests -> outer radius 16.7 mm (33.4 mm OD)
CAP_TOP = 0.0030  # metallic cap crown above mouth lip -> total capped height H_CAPPED = 0.2300 m
CAP_Z0 = Z_RING1 + 0.0005  # 0.2120 m (cap skirt bottom just above support ring)
CAP_Z1 = H + CAP_TOP  # 0.2300 m (top of silver metallic cap)
H_CAPPED = CAP_Z1  # 230.0 mm total height with silver metallic cap
CAP_R = R_THREAD + CAP_T  # 0.0167 m (33.4 mm outer diameter)
CAP_CENTER_Z = 0.5 * (CAP_Z0 + CAP_Z1)  # 0.2210 m above bottle bottom
FULL_WATER_Z = 0.194  # water surface height above bottom (filled into upper shoulder, ~530-550 ml full)
FULL_MASS_KG = 0.550  # full 550 ml water + PET bottle + aluminum cap (0.55 kg)
FULL_STATIC_FRICTION = 1.20  # high-grip knurled metallic cap + elastomer fingertip pads
FULL_DYNAMIC_FRICTION = 1.00
FULL_FRICTION_COMBINE = "max"  # preserve elastomer-on-knurled-cap grip instead of averaging down with default 0.5

# Recommended side-grasp height above bottom on the straight cylindrical body (near full-bottle CoM)
GRIP_UP = 0.095


def outer_radius(z: float, *, with_cap: bool = False) -> float:
    """Collider outer envelope radius r(z) measured from bottle bottom (m)."""
    h_max = H_CAPPED if with_cap else H
    z = float(np.clip(z, 0.0, h_max))
    if z < FIL:
        return float(R - FIL + np.sqrt(max(0.0, FIL * FIL - (FIL - z) ** 2)))
    if z <= Z_SH:
        return float(R)
    if z <= Z_NECK:
        t = (z - Z_SH) / (Z_NECK - Z_SH)
        return float(R_NECK + (R - R_NECK) * (1.0 + np.cos(np.pi * (t**SH_P))) / 2.0)
    if z <= Z_RING0:
        return float(R_NECK)
    if z <= Z_RING1:
        return float(R_RING)
    if with_cap and z >= CAP_Z0:
        return float(CAP_R)
    return float(R_THREAD)


def inner_collider_radius(z: float) -> float:
    """Inner cavity radius of the collision hulls at height z above bottom (m)."""
    z = float(z)
    if z < FIL:
        return 0.0
    if z <= Z_NECK:
        return max(0.0, outer_radius(z) - T_COLL)
    return float(R_BORE)


def bottle_cavity_profile(*, with_cap: bool = False) -> dict:
    """cup_profile-compatible cavity/body profile in bottle root frame (origin at bbox centre)."""
    h_tot = H_CAPPED if with_cap else H
    half_h = h_tot / 2.0
    z_cav_bot = np.unique(np.r_[np.linspace(FIL, Z_SH, 24), np.linspace(Z_SH, Z_NECK, 20), Z_RING0, Z_RING1, H])
    r_cav = [round(inner_collider_radius(z), 5) for z in z_cav_bot]
    z_cav = [round(float(z - half_h), 5) for z in z_cav_bot]

    z_body_pts = [0.0, np.linspace(FIL, Z_SH, 18), np.linspace(Z_SH, Z_NECK, 16), Z_RING0, Z_RING1]
    if with_cap:
        z_body_pts.extend([CAP_Z0, CAP_Z1])
    else:
        z_body_pts.append(H)
    z_body_bot = np.unique(np.r_[tuple(z_body_pts)])
    r_body = [round(outer_radius(z, with_cap=with_cap), 5) for z in z_body_bot]
    z_body = [round(float(z - half_h), 5) for z in z_body_bot]

    out = {
        "axis": [0.0, 0.0],
        "z": z_cav,
        "r": r_cav,
        "r_in": r_cav,
        "bottom": round(-half_h, 5),
        "top": round(half_h, 5),
        "body": {"z": z_body, "r": r_body},
        "handle": None,
        "grip_up": GRIP_UP,
    }
    if with_cap:
        out["cap"] = {
            "z0_above_bottom": round(CAP_Z0, 5),
            "z1_above_bottom": round(CAP_Z1, 5),
            "z_center_above_bottom": round(CAP_CENTER_Z, 5),
            "radius": round(CAP_R, 5),
        }
    return out


def bottle_envelope_points(n_ring: int = 16, *, with_cap: bool = False) -> np.ndarray:
    """3D sample points on the bottle's true axisymmetric outer surface in bottle frame (origin at bbox centre)."""
    h_tot = H_CAPPED if with_cap else H
    half_h = h_tot / 2.0
    angles = np.linspace(0.0, 2.0 * np.pi, n_ring, endpoint=False)
    ca, sa = np.cos(angles), np.sin(angles)
    zs = [0.0, FIL, 0.08, Z_SH, 0.175, 0.192, Z_NECK, Z_RING1, H]
    if with_cap:
        zs.extend([CAP_Z0, CAP_Z1])
    rings = []
    for z in zs:
        r = outer_radius(z, with_cap=with_cap)
        rings.append(np.column_stack([r * ca, r * sa, np.full(n_ring, z - half_h)]))
    return np.vstack(rings)
