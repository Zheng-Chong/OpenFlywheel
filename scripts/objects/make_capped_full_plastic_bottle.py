#!/usr/bin/env python3
"""Full clear rigid PET water bottle with silver metallic screw cap (`Rigid/plastic_bottle_silver_cap/00000`).

Derived directly from the exact outer PET silhouette of `Rigid/plastic_bottle/00000` / `Dynamic/plastic_bottle/00000`
(227 mm body to mouth lip, 64.7 mm outer body diameter, 29.8 mm threaded finish, no label):
- Filled full with crystal-clear water (`/root/visual/water` up to z=194 mm in upper shoulder with curved meniscus).
- Sealed with a brushed silver metallic knurled screw cap (`/root/visual/cap`, z=212..230 mm, 33.4 mm OD, 230 mm total).
- Realistic 550 g filled mass (`FULL_MASS_KG = 0.550 kg`) and 9 clean solid convex collision hulls (<= 48 vertices each,
  preserving the exact body, shoulder, narrow neck undercut, support ring, and 33.4 mm cap geometry for top grasping).

Usage (inside Isaac Sim / ofw-sim, or any Python env with pxr):
    PYTHONPATH=. python scripts/objects/make_capped_full_plastic_bottle.py [RIGID_DIR]

Frame: Z up, metres, origin at bbox centre.
USD:   /root (RigidBodyAPI) -> visual/model (clear PET shell)
                            -> visual/water (full internal water column + meniscus)
                            -> visual/cap (brushed silver metallic knurled screw cap)
                            -> collision/hull_NN (solid stacked convex slices + cap cylinder)
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import tempfile
import traceback
import uuid

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_pitcher as mp  # noqa: E402
from make_pitcher import Sdf, Usd, UsdGeom, UsdPhysics, UsdShade  # noqa: E402
import make_plastic_bottle as mpb  # noqa: E402
import make_plastic_cups as pc  # noqa: E402
import plastic_bottle_shape as pbs  # noqa: E402

RIGID_DIR = Path(__file__).resolve().parents[2] / "Assets/Object/Real2Sim/Rigid"
CATEGORY = "plastic_bottle_silver_cap"
INDEX = 0

SILVER_CAP_BOTTLE = dict(
    mpb.NONGFU,
    H=pbs.H,
    R=pbs.R,
    R_BORE=pbs.R_BORE,
    TINT=(0.985, 0.992, 1.0),
    FROST=0.0,
    MASS=pbs.FULL_MASS_KG,
    CAP_T=pbs.CAP_T,
    CAP_TOP=pbs.CAP_TOP,
    CAP_RGB=(0.84, 0.86, 0.90),
    CAP_RIBS=64,
    RIB_D=0.00035,
    BAND_H=0.0045,
)


def build_water_column_mesh(bottle: mpb.Bottle, z_fill: float = pbs.FULL_WATER_Z) -> tuple[np.ndarray, list[list[int]]]:
    """Build a watertight full internal water volume mesh inside the PET bottle with a subtle capillary meniscus."""
    g = bottle.g
    inset = pbs.T_WALL + 0.0006  # 1.0 mm inside outer surface -> zero Z-fighting with inner PET shell
    z_bot_center = g["DOME"] + inset
    r_foot = max(0.006, g["FOOT"] - inset)
    r_fil = g["R"] - g["FIL"]

    # Bottom dome -> standing foot -> fillet -> straight body -> shoulder up to z_fill -> concave meniscus top -> pole
    profile: list[tuple[float, float, float]] = [(0.0, z_bot_center, 1.0)]
    for s in (0.35, 0.70, 1.0):
        profile.append((s * r_foot, g["DOME"] * (1.0 - s * s) ** 2 + inset, 1.0))
    for r_arc, z_arc in mp.arc(r_fil, g["FIL"], max(0.0008, g["FIL"] - inset), -np.pi / 2, 0.0, 5):
        profile.append((r_arc, z_arc, 1.0))

    zs_body = np.linspace(g["FIL"] + 0.002, g["Z_SH"], 18)
    for z in zs_body:
        profile.append((bottle.visual_body(float(z)) - inset, float(z), 1.0))

    zs_sh = np.linspace(g["Z_SH"], z_fill, 14)[1:]
    for z in zs_sh:
        r_env, b_env = bottle.envelope(float(z))
        profile.append((max(0.004, r_env - inset), float(z), b_env))

    # Subtle capillary meniscus: rises +1.5 mm at outer PET wall, dips gently to flat water center
    r_top, b_top = bottle.envelope(float(z_fill))
    r_wall = max(0.004, r_top - inset)
    profile.append((r_wall, z_fill + 0.0015, b_top))
    profile.append((r_wall * 0.92, z_fill + 0.0004, b_top))
    profile.append((r_wall * 0.72, z_fill, b_top))
    profile.append((r_wall * 0.38, z_fill, b_top))
    profile.append((0.0, z_fill, b_top))

    pts, faces = bottle.loft(profile)
    assert mp.signed_volume(pts, faces) > 0, "water mesh has inward-facing winding"
    return pts, faces


def build_solid_hulls(bottle: mpb.Bottle) -> list[np.ndarray]:
    """Build 9 clean solid 24-sided convex collision hulls matching outer body, shoulder, neck undercut, ring & cap."""
    step = mpb.N_THETA // mpb.BOTTOM_SIDES  # 24 sides -> 48 vertices per frustum (<= 64 PhysX GPU convex limit)

    def ring_xy(r: float) -> np.ndarray:
        return bottle.ring(r, 0.0)[::step]

    def frustum(z0: float, r0: float, z1: float, r1: float) -> np.ndarray:
        p0 = [(*p, float(z0)) for p in ring_xy(r0)]
        p1 = [(*p, float(z1)) for p in ring_xy(r1)]
        # Include axis center points (50 verts <= 64) so RigidObject._pad_thin_stave_outward sees a solid frustum
        # rather than a hollow thin-walled cup stave and preserves exact 64.7 mm body / 33.4 mm cap dimensions.
        return np.array(p0 + p1 + [(0.0, 0.0, float(z0)), (0.0, 0.0, float(z1))], dtype=float)

    g = bottle.g
    hulls = [
        # 1. Bottom fillet slab
        frustum(0.0, g["R"] - g["FIL"], g["FIL"], g["R"]),
        # 2. Straight cylindrical body
        frustum(g["FIL"], g["R"], g["Z_SH"], g["R"]),
    ]
    # 3-6. Shoulder frustum bands (4 convex slices tracking the smooth cosine taper within < 0.4 mm)
    z_sh_levels = np.linspace(g["Z_SH"], bottle.z_neck, 5)
    for za, zb in zip(z_sh_levels[:-1], z_sh_levels[1:]):
        ra, _ = bottle.envelope(float(za))
        rb, _ = bottle.envelope(float(zb))
        hulls.append(frustum(za, ra, zb, rb))

    # 7. Narrow neck undercut below support ring (provides real mechanical lip under cap/ring!)
    hulls.append(frustum(bottle.z_neck, g["R_NECK"], bottle.z_ring0, g["R_NECK"]))
    # 8. Support ring collar
    hulls.append(frustum(bottle.z_ring0, g["R_RING"], bottle.z_ring1, g["R_RING"]))
    # 9. Silver metallic screw cap cylinder (z=212..230 mm, OD=33.4 mm)
    hulls.append(frustum(pbs.CAP_Z0, pbs.CAP_R, pbs.CAP_Z1, pbs.CAP_R))

    for i, h in enumerate(hulls):
        assert len(h) <= 64, f"solid hull {i} has {len(h)} vertices (> 64)"
    return hulls


def build_capped_full_bottle(g: dict = SILVER_CAP_BOTTLE) -> dict:
    """Build single-outer-wall clear PET visual shell, full internal water volume, silver cap, and solid convex hulls.

    Using a single watertight outer PET visual shell (instead of nested outer + inner PET walls enclosing the water
    volume) eliminates the artificial air gap between PET and water and cuts transparent surface crossings per ray
    from 6 to 4 so Isaac Sim Real-Time RTX renders the bottle crystal clear rather than dark/opaque.
    """
    b = mpb.Bottle(g)
    outer, _inner = b.profiles()
    # Close the outer silhouette at the mouth bore center (hidden inside the opaque silver cap) so the visual PET
    # shell is watertight with positive signed volume and identical outer bbox/silhouette to `outer + inner`.
    outer_closed = outer + [(0.0, outer[-1][1], 0.0)]
    shell = b.loft(outer_closed)
    assert mp.signed_volume(*shell) > 0, "PET shell has inward-facing winding"

    water = build_water_column_mesh(b, z_fill=pbs.FULL_WATER_Z)
    cap_visual, _ = b.cap()
    assert mp.signed_volume(*cap_visual) > 0, "silver cap has inward-facing winding"

    hulls = build_solid_hulls(b)
    return dict(
        shell=shell,
        water=water,
        cap=cap_visual,
        hulls=hulls,
        contact_r=g["R"] - g["FIL"],
        bottle=b,
    )


def clear_pet_material(st, tint):
    """Crystal-clear thin-walled PET OmniGlass so bottles stay bright & transparent in Real-Time RTX and --fast."""
    clear_tint = (0.995, 0.998, 1.0)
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


def full_water_material(st):
    """Sparkling crystal-clear water with subtle bright aqua sparkle and thin-walled transmission for Real-Time RTX."""
    tint = (0.94, 0.985, 1.0)
    mat = mp.add_material(
        st,
        "/root/_materials/FullWater",
        "OmniGlass",
        {
            "glass_color": tint,
            "glass_ior": 1.333,
            "frosting_roughness": 0.0,
            "thin_walled": True,
        },
        (0.86, 0.96, 1.0),
        0.16,
        0.02,
    )
    sh = UsdShade.Shader.Get(st, "/root/_materials/FullWater/Shader")
    sh.CreateInput("depth", Sdf.ValueTypeNames.Float).Set(0.50)
    return mat


def silver_metal_cap_material(st):
    """Bright brushed silver aluminum screw cap (stays bright silver even with indirectDiffuse=False)."""
    rgb = (0.90, 0.92, 0.95)
    mat = mp.add_material(
        st,
        "/root/_materials/SilverMetalCap",
        "OmniPBR",
        {
            "diffuse_color_constant": rgb,
            "metallic_constant": 0.84,
            "reflection_roughness_constant": 0.20,
            "specular_level": 0.90,
        },
        rgb,
        1.0,
        0.20,
    )
    pv = UsdShade.Shader.Get(st, "/root/_materials/SilverMetalCap/Preview")
    if pv:
        pv.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.84)
    return mat


def write_usdz(path: Path, shell, water, cap, hulls, tint) -> None:
    tmp = Path(tempfile.mkdtemp())
    usdc = tmp / "object.usdc"
    st = Usd.Stage.CreateNew(str(usdc))
    UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(st, 1.0)
    root = mp.add_xform(st, "/root")
    st.SetDefaultPrim(root.GetPrim())
    UsdPhysics.RigidBodyAPI.Apply(root.GetPrim())
    # Set full-bottle mass (550 g sealed water bottle)
    mass_api = UsdPhysics.MassAPI.Apply(root.GetPrim())
    mass_api.CreateMassAttr(float(pbs.FULL_MASS_KG))
    mp.add_xform(st, "/root/_materials")
    mp.add_xform(st, "/root/visual")

    mat_pet = clear_pet_material(st, tint)
    mat_water = full_water_material(st)
    mat_cap = silver_metal_cap_material(st)

    for name, (pts, faces), mat, no_shadow in (
        ("model", shell, mat_pet, True),
        ("water", water, mat_water, True),
        ("cap", cap, mat_cap, False),
    ):
        mesh = mp.add_mesh(st, f"/root/visual/{name}", pts, faces, mp.vertex_normals(pts, faces))
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)
        if no_shadow:
            # In Omniverse RTX Real-Time, OmniGlass casts opaque shadows onto the tabletop directly underneath,
            # darkening overhead camera views through the clear bottle; disable shadow casting on clear PET/water
            # while keeping the metallic cap's subtle shadow intact.
            UsdGeom.PrimvarsAPI(mesh.GetPrim()).CreatePrimvar("doNotCastShadows", Sdf.ValueTypeNames.Bool).Set(True)

    mpb.add_hulls(st, "/root/collision", hulls)
    st.Save()

    path.parent.mkdir(parents=True, exist_ok=True)
    zip_writer = getattr(Sdf, "ZipFileWriter", None) or Usd.ZipFileWriter
    zw = zip_writer.CreateNew(str(path))
    zw.AddFile(str(usdc), "object.usdc")
    zw.Save()


def build_metadata(uid: str, all_pts: np.ndarray, shell_faces, contact_r: float, shift: np.ndarray) -> dict:
    meta = pc.metadata(uid, {"pts": all_pts, "faces": shell_faces, "contact_r": contact_r}, pbs.FULL_MASS_KG, shift)
    meta["physics"]["mass_cap"] = max(0.60, round(pbs.FULL_MASS_KG + 0.05, 3))
    meta["physics"]["static_friction"] = pbs.FULL_STATIC_FRICTION
    meta["physics"]["dynamic_friction"] = pbs.FULL_DYNAMIC_FRICTION
    meta["physics"]["friction_combine"] = pbs.FULL_FRICTION_COMBINE
    meta["derived_from"] = "Rigid/plastic_bottle/00000 (full sealed water + brushed silver metallic screw cap)"
    meta["measurements_mm"] = {
        "总高(含银色瓶盖)": round(pbs.H_CAPPED * 1000.0, 1),
        "瓶盖直径": round(2.0 * pbs.CAP_R * 1000.0, 1),
        "底部直径": round(2.0 * pbs.R * 1000.0, 1),
        "水位高度": round(pbs.FULL_WATER_Z * 1000.0, 1),
    }
    meta["cavity"] = pbs.bottle_cavity_profile(with_cap=True)
    return meta


def build_description(uid: str) -> dict:
    return {
        "uuid": uid,
        "caption": {
            "color": ["clear transparent bottle", "silver metallic cap", "clear water inside"],
            "material": ["clear PET plastic", "brushed silver metal cap", "drinking water"],
            "size": ["550 ml full water bottle", "23.0 cm tall with cap", "64.7 mm diameter"],
            "name": [
                "full water bottle with silver metallic cap",
                "sealed mineral water bottle",
                "capped plastic bottle",
            ],
            "shape": ["round cylindrical body", "tapered shoulder", "knurled silver metallic screw cap"],
            "function": [
                "holding full drinking water",
                "being picked up by the silver cap",
                "being grasped around the body",
            ],
        },
        "description": [
            "full transparent plastic mineral water bottle sealed with a brushed silver metallic screw cap",
            "clear 550 ml PET bottle filled with water up to the shoulder and topped with a 33.4 mm silver metal cap",
            "sealed drinking water bottle matching Rigid/plastic_bottle/00000 with added water and silver cap",
        ],
    }


def generate(rigid_dir: Path = RIGID_DIR) -> Path:
    c = build_capped_full_bottle(SILVER_CAP_BOTTLE)
    all_raw = np.vstack([c["shell"][0], c["water"][0], c["cap"][0]])
    lo, hi = all_raw.min(0), all_raw.max(0)
    shift = -(lo + hi) / 2.0
    shell = (c["shell"][0] + shift, c["shell"][1])
    water = (c["water"][0] + shift, c["water"][1])
    cap = (c["cap"][0] + shift, c["cap"][1])
    hulls = [h + shift for h in c["hulls"]]
    all_shifted = all_raw + shift

    out_dir = rigid_dir / CATEGORY / f"{INDEX:05d}"
    out_dir.mkdir(parents=True, exist_ok=True)
    uid = str(uuid.uuid5(uuid.NAMESPACE_URL, f"robodojo/rigid/{CATEGORY}/{INDEX}"))
    write_usdz(out_dir / "object.usdz", shell, water, cap, hulls, SILVER_CAP_BOTTLE["TINT"])
    meta = build_metadata(uid, all_shifted, shell[1], c["contact_r"], shift)
    (out_dir / "metadata.json").write_text(json.dumps(meta, indent=4, ensure_ascii=False) + "\n")
    (out_dir / "description.json").write_text(json.dumps(build_description(uid), indent=4, ensure_ascii=False) + "\n")
    print(
        f"[make_capped_full_plastic_bottle] wrote {out_dir} | hulls={len(hulls)} | "
        f"mass={pbs.FULL_MASS_KG:.3f} kg | size={meta['physics']['size']} | measurements_mm={meta['measurements_mm']}",
        flush=True,
    )
    return out_dir


def main() -> None:
    rigid_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else RIGID_DIR
    generate(rigid_dir)


if __name__ == "__main__":
    code = 0
    try:
        main()
    except Exception:
        traceback.print_exc()
        code = 1
    if mp.APP is not None:
        if code:
            os._exit(code)
        mp.APP.close()
    sys.exit(code)
