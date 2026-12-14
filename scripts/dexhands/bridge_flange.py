"""Parametric white 3D-printed bridge adapter flange between G1-D wrist_yaw_link and Wuji mount.

Dimensions match `WUJIHand2_flange_s1.stp` (ZW3D STEP AP214, mm):
- Total height: 13.0 mm (z = -2.5..10.5 mm in STEP; mapped to z = 0..13.0 mm here)
- Bottom pilot / spigot (3.0 mm): Ø40 (R = 20.0 mm)
- Lower 4-ear cruciform flange (5.5 mm): body Ø49 -> Ø50 (R = 24.5..25.0 mm),
  4 diagonal ears at +/-45 deg, +/-135 deg on Ø65 PCD (ear_dist = 32.5 mm), ear outer R = 7.0 mm
  (overall width ~55.9 x 55.9 mm, matching Wuji {l,r}_mount bolt pattern)
- Middle stepped neck (2.5 mm): Ø40 (R = 20.0 mm)
- Top lip / flange (2.0 mm): Ø49 (R = 24.5 mm) mating with G1-D wrist_yaw_link

Coordinate convention (matches Wuji {l,r}_mount local frame, where +Z points toward
G1-D wrist_yaw_link and -Z points toward the fingertips):
- z = 0.0   : bottom mating face against Wuji {l,r}_mount (z = 0 face)
- z = H     : top mating face against G1-D {l,r}_wrist_yaw_link (x = 41.5 mm)
"""

from __future__ import annotations

import math
from pathlib import Path
import struct

import numpy as np

# Exact total height from WUJIHand2_flange_s1.stp (z = -2.5 .. 10.5 mm -> 13.0 mm).
# If the 3.0 mm Ø40 bottom spigot recesses inside the mating bore, set to 0.010.
WUJI_BRIDGE_FLANGE_THICKNESS_M = 0.013
WUJI_BRIDGE_FLANGE_MASS_KG = 0.025  # ~25 g 3D-printed flange

# Real CNC anodized aluminum adapter between G1-D wrist_yaw_link and Sharpa Wave W01 SE wrist
# (`sharp_flange.stp`, ZW3D AP214: z = -7.5 .. +10.5 mm = 18.0 mm total).
# - z_stp in [-7.5, +0.5] (8.0 mm): base_plate collar (OD 54.55 / rim pads 56.26, ID 40.0) wrapping
#   around Sharpa hand_wrist's Ø40 mm neck (z_wrist = 0..8 mm) with 6 radial M4 cap screws at z_stp=-3.5.
# - z_stp in [+0.5, +8.5] (8.0 mm): Ø51->Ø49 hub extending axially from G1-D wrist_yaw_link face (x=41.5 mm).
# - z_stp in [+8.5, +10.5] (2.0 mm): Ø45 centering pilot seating inside G1-D wrist_yaw_link.
# Net axial extension from wrist_yaw_link (x=41.5 mm) to hand_flange origin (z_flange=0, z_stp=+0.5): 8.0 mm.
SHARPA_ADAPTER_FLANGE_OFFSET_M = 0.008
SHARPA_ADAPTER_FLANGE_TOTAL_HEIGHT_M = 0.018
SHARPA_ADAPTER_FLANGE_MASS_KG = 0.042  # ~35 g CNC 6061 aluminum + ~7 g (6x M4 stainless cap screws)
SHARPA_ADAPTER_RADIAL_SCREW_ANGLES_DEG = (18.0, -18.0, 72.0, -72.0, 108.0, -108.0)


def _four_ear_radius(
    theta: np.ndarray,
    r_core: float = 0.0245,  # Ø49 body
    ear_dist: float = 0.0325,  # Ø65 ear center PCD
    ear_r: float = 0.0070,  # R7 ear outer arc
) -> np.ndarray:
    """Polar radius r(theta) of the 4-ear cruciform flange from WUJIHand2_flange_s1.stp."""
    r = np.full_like(theta, r_core, dtype=np.float64)
    for center_deg in (45.0, 135.0, -135.0, -45.0):
        dphi = theta - math.radians(center_deg)
        c = np.cos(dphi)
        s = np.sin(dphi)
        disc = ear_r**2 - (ear_dist * s) ** 2
        valid = (c > 0.0) & (disc > 0.0)
        r_ear = np.where(valid, ear_dist * c + np.sqrt(np.maximum(disc, 0.0)), 0.0)
        r = np.maximum(r, r_ear)
    kernel = np.array([0.15, 0.2, 0.3, 0.2, 0.15], dtype=np.float64)
    padded = np.concatenate([r[-2:], r, r[:2]])
    return np.convolve(padded, kernel, mode="valid")


def _ring_xy(r: np.ndarray, theta: np.ndarray) -> np.ndarray:
    return np.stack([r * np.cos(theta), r * np.sin(theta)], axis=-1)


def _add_strip(tris: list[tuple[np.ndarray, np.ndarray, np.ndarray]], ring0: np.ndarray, ring1: np.ndarray) -> None:
    """Connect two closed 3D rings (N, 3) with outward-facing quad strips (CCW from outside)."""
    n = len(ring0)
    for i in range(n):
        j = (i + 1) % n
        a0, b0 = ring0[i], ring0[j]
        a1, b1 = ring1[i], ring1[j]
        tris.append((a0, b0, b1))
        tris.append((a0, b1, a1))


def _add_cap(tris: list[tuple[np.ndarray, np.ndarray, np.ndarray]], ring: np.ndarray, z: float, top: bool) -> None:
    center = np.array([0.0, 0.0, z], dtype=np.float64)
    n = len(ring)
    for i in range(n):
        j = (i + 1) % n
        if top:
            tris.append((center, ring[i], ring[j]))
        else:
            tris.append((center, ring[j], ring[i]))


def generate_bridge_flange_triangles(
    thickness_m: float = WUJI_BRIDGE_FLANGE_THICKNESS_M,
    n_seg: int = 160,
) -> np.ndarray:
    """Build watertight triangle array (M, 3, 3) matching WUJIHand2_flange_s1.stp."""
    scale_z = float(thickness_m) / 0.013
    theta = np.linspace(0.0, 2.0 * math.pi, n_seg, endpoint=False)

    r_ears_49 = _four_ear_radius(theta, r_core=0.0245, ear_dist=0.0325, ear_r=0.0070)
    r_ears_50 = _four_ear_radius(theta, r_core=0.0250, ear_dist=0.0325, ear_r=0.0070)
    r_neck = np.full_like(theta, 0.0200)  # Ø40 stepped neck & bottom spigot
    r_top = np.full_like(theta, 0.0245)  # Ø49 top lip (2 mm)

    # Axial profile rings from z = 0 (Wuji mount face) to z = 13.0 mm (G1-D wrist face),
    # matching STEP layers: 0..3.0 (spigot/ears), 3.0..8.5 (4-ear flange Ø49->Ø50),
    # 8.5..11.0 (Ø40 stepped neck), 11.0..13.0 (Ø49 top lip).
    profile = [
        (0.0000 * scale_z, r_ears_49 - 0.0004),
        (0.0005 * scale_z, r_ears_49),
        (0.0075 * scale_z, r_ears_50),
        (0.0082 * scale_z, r_ears_49 - 0.0004),
        (0.0085 * scale_z, r_neck),
        (0.0108 * scale_z, r_neck),
        (0.0110 * scale_z, r_top),
        (0.0126 * scale_z, r_top),
        (0.0130 * scale_z, r_top - 0.0004),
    ]

    rings = []
    for z, r in profile:
        xy = _ring_xy(r, theta)
        rings.append(np.column_stack([xy, np.full(n_seg, z, dtype=np.float64)]))

    tris: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    _add_cap(tris, rings[0], profile[0][0], top=False)
    for k in range(len(rings) - 1):
        _add_strip(tris, rings[k], rings[k + 1])
    _add_cap(tris, rings[-1], profile[-1][0], top=True)
    return np.asarray(tris, dtype=np.float32)


def write_binary_stl(path: Path, triangles: np.ndarray, header_text: str = "OpenFlywheel Wuji bridge flange") -> Path:
    """Write (M, 3, 3) float32 triangles to a binary STL file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    v0, v1, v2 = triangles[:, 0], triangles[:, 1], triangles[:, 2]
    normals = np.cross(v1 - v0, v2 - v0)
    norms = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = np.where(norms > 1e-12, normals / np.maximum(norms, 1e-12), 0.0).astype(np.float32)

    header = header_text.encode("ascii", errors="ignore")[:80].ljust(80, b"\x00")
    buf = bytearray(header)
    buf += struct.pack("<I", len(triangles))
    rec = np.zeros(len(triangles), dtype=np.dtype([("n", "<3f4"), ("v", "<3f4", (3,)), ("a", "<u2")]))
    rec["n"] = normals
    rec["v"] = triangles
    buf += rec.tobytes()
    path.write_bytes(bytes(buf))
    return path


def build_bridge_flange_stl(path: Path, thickness_m: float = WUJI_BRIDGE_FLANGE_THICKNESS_M) -> Path:
    tris = generate_bridge_flange_triangles(thickness_m=thickness_m)
    return write_binary_stl(path, tris)


def _sharpa_base_plate_radius(
    theta: np.ndarray,
    *,
    with_y_notch: bool = False,
    with_screw_flats: bool = False,
) -> np.ndarray:
    """Polar outer radius r(theta) in meters for `sharp_flange.stp` base_plate (z_stp in [-7.5, 0.5]).

    In STEP coordinates:
    - Base OD = 54.55 mm (R = 27.275 mm)
    - 3 rim pads at 0, 90, 180 deg protruding to OD_max = 56.26 mm (R = 28.13 mm), ~1.86 mm flat crest
    - Optional 30 deg double-chamfered y_notch at 270 deg (normals (+/-0.866, -0.5, 0))
    - Optional flat/recessed seats at the 6 radial M4 bolt angles (+/-18, +/-72, +/-108 deg)
    """
    r_base = 0.05455 * 0.5  # 27.275 mm
    r_pad = 0.05626 * 0.5  # 28.130 mm
    r = np.full_like(theta, r_base, dtype=np.float64)

    # 3 rim pads at 0, 90, 180 deg: smooth raised bosses reaching R=28.13 mm with ~1.86 mm crest
    for ang_deg in (0.0, 90.0, 180.0):
        d = np.abs(np.arctan2(np.sin(theta - math.radians(ang_deg)), np.cos(theta - math.radians(ang_deg))))
        # Flat plateau over +/-2.0 deg (~1.96 mm arc), cosine blend out to +/-7.5 deg
        t = np.clip((d - math.radians(2.0)) / math.radians(5.5), 0.0, 1.0)
        bump = 0.5 * (1.0 + np.cos(math.pi * t))
        r = np.maximum(r, r_base + (r_pad - r_base) * bump)

    # Flat machined relief seats around the 6 radial screw bosses (r_seat ~ 26.2 mm)
    if with_screw_flats:
        for ang_deg in SHARPA_ADAPTER_RADIAL_SCREW_ANGLES_DEG:
            d = np.abs(np.arctan2(np.sin(theta - math.radians(ang_deg)), np.cos(theta - math.radians(ang_deg))))
            # Subtle flat plane perpendicular to bolt axis at r = 26.2 mm over +/-8 deg
            within = d < math.radians(8.5)
            r_flat = np.where(within, 0.0262 / np.maximum(np.cos(d), 0.5), r)
            blend = np.clip((d - math.radians(5.5)) / math.radians(3.0), 0.0, 1.0)
            r_target = r_flat * (1.0 - blend) + r * blend
            r = np.minimum(r, r_target)

    # Bottom-opening y_notch at 270 deg: two 30 deg oblique walls (normals (+/-0.866, -0.5, 0))
    if with_y_notch:
        # Notch centered at 270 deg (-y): V-cut indenting to r = 22.8 mm at 270 deg with +/-30 deg walls
        d_notch = np.abs(np.arctan2(np.sin(theta - math.radians(270.0)), np.cos(theta - math.radians(270.0))))
        # Half-width ~22 deg matching on_notch_face_deg [236.6, 303.4] (+/-33.4 deg outer, inner wall ~22 deg)
        # Wall plane: +/-0.866*x - 0.5*y = const => r_wall = c_wall / (0.866*|sin(d)| + 0.5*cos(d))
        denom = 0.8660254 * np.sin(d_notch) + 0.5 * np.cos(d_notch)
        r_notch = np.where(d_notch < math.radians(34.0), 0.0114 / np.maximum(denom, 0.25), r)
        r_notch = np.maximum(r_notch, 0.0218)  # Stay outside Ø40 bore wall (>= 1.8 mm wall)
        r = np.minimum(r, r_notch)

    return r


def _add_annular_cap(
    tris: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    outer_ring: np.ndarray,
    inner_ring: np.ndarray,
    *,
    top: bool,
) -> None:
    """Connect concentric outer and inner rings at the same Z with an outward-facing annular strip."""
    n = len(outer_ring)
    for i in range(n):
        j = (i + 1) % n
        o0, o1 = outer_ring[i], outer_ring[j]
        i0, i1 = inner_ring[i], inner_ring[j]
        if top:
            tris.append((i0, o0, o1))
            tris.append((i0, o1, i1))
        else:
            tris.append((i0, o1, o0))
            tris.append((i0, i1, o1))


def _build_socket_head_cap_screw_triangles(
    axis_unit: np.ndarray,
    seat_pos: np.ndarray,
    *,
    head_radius: float = 0.0035,  # M4 ISO 4762 head Ø7.0 mm
    head_height: float = 0.0034,  # exposed height 3.4 mm
    chamfer: float = 0.00045,
    socket_across_flats: float = 0.0030,  # 3 mm hex key
    socket_depth: float = 0.0018,
    n_seg: int = 24,
) -> np.ndarray:
    """Build a watertight M4 socket-head cap screw head oriented along `axis_unit` from `seat_pos`."""
    u = np.asarray(axis_unit, dtype=np.float64)
    u = u / np.linalg.norm(u)
    ref = np.array([0.0, 0.0, 1.0]) if abs(u[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    e1 = np.cross(ref, u)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(u, e1)

    def to_world(lx: float, ly: float, lz: float) -> np.ndarray:
        return seat_pos + lx * e1 + ly * e2 + lz * u

    theta = np.linspace(0.0, 2.0 * math.pi, n_seg, endpoint=False)
    r_hex_vert = socket_across_flats / math.sqrt(3.0)
    # Build 24-pt hexagonal inner socket contour (4 samples per hex edge) so annular top connects 1:1
    hex_ang = np.linspace(0.0, 2.0 * math.pi, 6, endpoint=False)
    hex_verts_2d = np.column_stack([r_hex_vert * np.cos(hex_ang), r_hex_vert * np.sin(hex_ang)])
    sock_2d = []
    sub = n_seg // 6
    for k in range(6):
        p0, p1 = hex_verts_2d[k], hex_verts_2d[(k + 1) % 6]
        for s in range(sub):
            t = s / sub
            sock_2d.append(p0 * (1.0 - t) + p1 * t)
    sock_2d = np.asarray(sock_2d, dtype=np.float64)

    def cyl_ring(rad: float, h: float) -> np.ndarray:
        return np.array([to_world(rad * math.cos(a), rad * math.sin(a), h) for a in theta])

    def sock_ring(h: float) -> np.ndarray:
        return np.array([to_world(p[0], p[1], h) for p in sock_2d])

    # Slight embed (-0.8 mm) into seat so screw never floats off the curved collar
    r_base = cyl_ring(head_radius - 0.0002, -0.0008)
    r_body0 = cyl_ring(head_radius, 0.0)
    r_body1 = cyl_ring(head_radius, head_height - chamfer)
    r_top_out = cyl_ring(head_radius - chamfer, head_height)
    r_sock_top = sock_ring(head_height)
    r_sock_bot = sock_ring(head_height - socket_depth)

    tris: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    # Bottom cap (outward normal -u)
    c_bot = to_world(0.0, 0.0, -0.0008)
    for i in range(n_seg):
        j = (i + 1) % n_seg
        tris.append((c_bot, r_base[j], r_base[i]))
    # Outer wall + top chamfer
    _add_strip(tris, r_base, r_body0)
    _add_strip(tris, r_body0, r_body1)
    _add_strip(tris, r_body1, r_top_out)
    # Top annular rim from hex socket to outer chamfer
    _add_annular_cap(tris, r_top_out, r_sock_top, top=True)
    # Recessed hex socket walls (inward-facing toward axis: reverse strip order)
    _add_strip(tris, r_sock_top, r_sock_bot)
    # Socket floor (outward normal +u)
    c_floor = to_world(0.0, 0.0, head_height - socket_depth)
    for i in range(n_seg):
        j = (i + 1) % n_seg
        tris.append((c_floor, r_sock_bot[i], r_sock_bot[j]))
    return np.asarray(tris, dtype=np.float32)


def generate_sharpa_adapter_flange_triangles(
    *,
    side: str = "left",
    n_seg: int = 192,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate watertight (body_tris, screw_tris) for `sharp_to_G1D_adapter_flange` (`sharp_flange.stp`).

    Coordinates are returned directly in `{side}_hand_flange` local frame (meters), where:
    - +Z points distally toward fingertips (`{side}_hand_wrist` starts at z = +0.5 mm)
    - z = -10.0 .. -8.0 mm : Ø45 top_step pilot (z_stp = +8.5 .. +10.5 mm, seats inside G1-D wrist)
    - z =  -8.0 ..  0.0 mm : Ø49 hub + Ø51->Ø49 base_transition (z_stp = +0.5 .. +8.5 mm, exposed 8 mm)
    - z =   0.0 .. +8.0 mm : Ø54.55/56.26 base_plate collar (z_stp = -7.5 .. +0.5 mm, wraps wrist neck)
    - z =  +4.0 mm         : 6 radial silver M4 socket-head cap screws at +/-18, +/-72, +/-108 deg
    - Left hand: STEP (x, y, z_stp) -> (x, -y, 0.5 - z_stp) mm (y_notch on pinky/+Y, rim_pad on thumb/-Y)
    - Right hand: exact Y-mirror of left hand (y_notch on pinky/-Y, rim_pad on thumb/+Y)
    """
    theta = np.linspace(0.0, 2.0 * math.pi, n_seg, endpoint=False)
    r_notch_wall = _sharpa_base_plate_radius(theta, with_y_notch=True, with_screw_flats=True)
    r_base_screw = _sharpa_base_plate_radius(theta, with_y_notch=False, with_screw_flats=True)
    r_base_full = _sharpa_base_plate_radius(theta, with_y_notch=False, with_screw_flats=False)
    r_trans = np.full_like(theta, 0.0510 * 0.5)  # Ø51.0 transition start
    r_hub = np.full_like(theta, 0.0490 * 0.5)  # Ø49.0 hub
    r_top = np.full_like(theta, 0.0450 * 0.5)  # Ø45.0 top_step

    r_bore_40 = np.full_like(theta, 0.0400 * 0.5)  # Ø40.0 central through bore
    r_bore_45 = np.full_like(theta, 0.0450 * 0.5)  # Ø45.0 top counterbore

    # Outer profile in STEP Z (meters), ascending from z_stp = -7.5 mm (Sharpa end) to +10.5 mm (G1-D end)
    outer_profile = [
        (-0.0075, r_notch_wall - 0.0005),  # R0.5 mouth chamfer
        (-0.0070, r_notch_wall),
        (-0.0046, r_notch_wall),
        (-0.0044, r_notch_wall),
        (-0.0016, r_notch_wall),
        (-0.0014, r_base_screw),
        (0.0000, r_base_full),
        (0.0005, r_base_full - 0.0004),  # top edge of base_plate (z_stp = +0.5)
        (0.0005, r_trans),  # base_transition start (Ø51)
        (0.0015, r_hub),  # hub start (Ø49)
        (0.0080, r_hub),
        (0.0085, r_hub - 0.0004),  # hub shoulder (mates flush with G1-D wrist_yaw_link!)
        (0.0085, r_top),  # top_step pilot (Ø45)
        (0.0101, r_top),
        (0.0105, r_top - 0.0004),
    ]
    # Inner bore profile in STEP Z (meters), ascending from z_stp = -7.5 mm to +10.5 mm
    inner_profile = [
        (-0.0075, r_bore_40 + 0.0005),  # R0.5 mouth fillet
        (-0.0070, r_bore_40),
        (0.0060, r_bore_40),  # Ø40 through bore up to 45 deg cone
        (0.0085, r_bore_45 - 0.0016),  # 45 deg cone transition (leaving >= 1.6 mm wall for top_step)
        (0.0105, r_bore_45 - 0.0016),
    ]

    def make_rings(profile: list[tuple[float, np.ndarray]]) -> list[np.ndarray]:
        out = []
        for z_stp, rad in profile:
            xy = _ring_xy(rad, theta)
            out.append(np.column_stack([xy, np.full(n_seg, z_stp, dtype=np.float64)]))
        return out

    outer_rings = make_rings(outer_profile)
    inner_rings = make_rings(inner_profile)

    body_tris: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    # Outer surface (CCW outward)
    for k in range(len(outer_rings) - 1):
        _add_strip(body_tris, outer_rings[k], outer_rings[k + 1])
    # Inner bore surface (normals face inward toward Z axis -> reverse ring order)
    for k in range(len(inner_rings) - 1):
        _add_strip(body_tris, inner_rings[k + 1], inner_rings[k])
    # Bottom annular face (z_stp = -7.5, normal -z_stp) & Top annular face (z_stp = +10.5, normal +z_stp)
    _add_annular_cap(body_tris, outer_rings[0], inner_rings[0], top=False)
    _add_annular_cap(body_tris, outer_rings[-1], inner_rings[-1], top=True)
    body_arr = np.asarray(body_tris, dtype=np.float32)

    # 6 radial M4 socket-head cap screws at z_stp = -3.5 mm, r_seat = 25.583 mm
    screw_chunks = []
    for ang_deg in SHARPA_ADAPTER_RADIAL_SCREW_ANGLES_DEG:
        ang = math.radians(ang_deg)
        axis = np.array([math.cos(ang), math.sin(ang), 0.0], dtype=np.float64)
        seat = np.array([0.0256 * math.cos(ang), 0.0256 * math.sin(ang), -0.0035], dtype=np.float64)
        screw_chunks.append(_build_socket_head_cap_screw_triangles(axis, seat))
    screw_arr = np.concatenate(screw_chunks, axis=0)

    # Transform STEP (x, y, z_stp) -> hand_flange frame:
    # Left hand:  180 deg rotation about X-axis + Z shift => (x, -y, 0.0005 - z_stp)  (det = +1, preserves winding!)
    # Right hand: mirror left across Y=0                  => (x, +y, 0.0005 - z_stp)  (det = -1, flip winding!)
    def to_flange_frame(arr: np.ndarray) -> np.ndarray:
        out = arr.copy()
        if side == "left":
            out[:, :, 1] = -out[:, :, 1]
            out[:, :, 2] = 0.0005 - out[:, :, 2]
        else:
            out[:, :, 2] = 0.0005 - out[:, :, 2]
            out = out[:, [0, 2, 1], :]
        return out.astype(np.float32)

    return to_flange_frame(body_arr), to_flange_frame(screw_arr)


def build_sharpa_adapter_flange_stls(
    body_path: Path,
    screws_path: Path,
    *,
    side: str = "left",
) -> tuple[Path, Path]:
    body_tris, screw_tris = generate_sharpa_adapter_flange_triangles(side=side)
    write_binary_stl(body_path, body_tris, header_text=f"OpenFlywheel sharp_to_G1D adapter flange ({side})")
    write_binary_stl(screws_path, screw_tris, header_text=f"OpenFlywheel sharp_to_G1D radial M4 screws ({side})")
    return body_path, screws_path
