"""Pour-quality PBD water as a RoboDojo `Fluid` asset, plus its clear-water material.

Writes, under --root (a directory holding Assets/):
- Assets/Object/Real2Sim/Fluid/water/00000/{object.usdz, metadata.json, description.json}: a 200 ml cylinder of water
  (the volume FluidObject fills with particles, /root/model) and the physics the platform's fluid loader reads
  (particle system offsets for 1.0 mm particles, max velocity, PBD material), with particle_mass matched to the
  platform's own cubic sampling so the water weighs 200 g either way; `physics.water` holds the recipe that
  env.water.upgrade applies on top (natural-spacing packing, mass from volume, isosurface / anisotropy / smoothing)
  and the physics step it was tuned at (env.water.stream draws the stream; see scripts/objects/check_water_pour.py).
- Assets/Material/Fluid/Water_Clear.mdl: clear water (GlassWithVolume, IOR 1.333, faint blue over 5 cm).

Platform registration Fluid/water/00000 (contributor, 2026-11-05; tap water, no photos): size and mass estimated (the
asset's water body, density x volume), water's properties from the literature.

    python scripts/objects/make_water_asset.py --root OUT [--renders a.png b.png ...]
    python scripts/objects/object_names.py apply OUT/Assets/Object/Real2Sim   # the instruction names
"""

import argparse
import json
import math
from pathlib import Path
import shutil
import tempfile
import uuid

import numpy as np
from scipy.spatial import Delaunay

try:
    from pxr import Sdf, Usd, UsdGeom, Vt

    APP = None
except ImportError:  # Isaac Sim pip env: pxr is importable only once Kit is running
    from isaacsim import SimulationApp

    APP = SimulationApp({"headless": True})
    from pxr import Sdf, Usd, UsdGeom, Vt

R, H, SEG = 0.030, 0.0707, 64  # 200 ml
SPACING = 0.0010  # natural spacing of the PBD fluid = 1.8 fluid rest offsets
FRO = SPACING / 1.8
DENSITY = 1000.0

MDL = """mdl 1.5;

using .::Templates::GlassWithVolume import GlassWithVolume;

// Clear water for PBD isosurfaces and jet surfaces: IOR 1.333, a faint blue reached over 5 cm of water.
export material Water_Clear(*)
 = GlassWithVolume(
    thin_walled: false,
    transmission_color: color(0.86f, 0.94f, 1.0f),
    roughness_texture: texture_2d(),
    ior: 1.333f,
    transmission_color_texture: texture_2d(),
    roughness_texture_influence: 0.f,
    roughness: 0.f,
    reflection_color_texture: texture_2d(),
    reflection_color: color(1.f, 1.f, 1.f),
    depth: 0.05f,
    normal_map_texture: texture_2d());
"""


def cylinder():
    th = np.linspace(0, 2 * math.pi, SEG, endpoint=False)
    ring = np.stack([R * np.cos(th), R * np.sin(th)], 1)
    V = np.vstack(
        [
            np.column_stack([ring, np.full(SEG, -H / 2)]),
            np.column_stack([ring, np.full(SEG, H / 2)]),
            [[0, 0, -H / 2], [0, 0, H / 2]],
        ]
    )
    j = np.arange(SEG)
    jn = (j + 1) % SEG
    b, t = 2 * SEG, 2 * SEG + 1
    F = np.vstack(
        [
            np.stack([j, jn, SEG + jn], 1),
            np.stack([j, SEG + jn, SEG + j], 1),
            np.stack([np.full(SEG, b), jn, j], 1),
            np.stack([np.full(SEG, t), SEG + j, SEG + jn], 1),
        ]
    )
    return V, F


def platform_count(V):
    """Particles the platform's FluidObject puts in V (cubic grid at 2 fluid rest offsets inside the hull)."""
    d = 2 * FRO
    lo, hi = V.min(0), V.max(0)
    axes = [np.arange(lo[k], hi[k] + d * 0.01, d) for k in range(3)]
    S = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    return int((Delaunay(V).find_simplex(S, tol=1e-6) >= 0).sum())


def write_usdz(out, V, F):
    tmp = Path(tempfile.mkdtemp()) / "object.usdc"
    st = Usd.Stage.CreateNew(str(tmp))
    UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(st, 1.0)
    root = UsdGeom.Xform.Define(st, "/root")
    st.SetDefaultPrim(root.GetPrim())
    m = UsdGeom.Mesh.Define(st, "/root/model")
    m.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(V.astype(np.float32)))
    m.CreateFaceVertexCountsAttr(Vt.IntArray([3] * len(F)))
    m.CreateFaceVertexIndicesAttr(Vt.IntArray(F.reshape(-1).tolist()))
    m.CreateSubdivisionSchemeAttr("none")
    st.Save()
    zip_writer = getattr(Sdf, "ZipFileWriter", None) or Usd.ZipFileWriter
    zw = zip_writer.CreateNew(str(out))
    zw.AddFile(str(tmp), "object.usdc")
    zw.Save()


def metadata(uid, V, F):
    lo, hi = V.min(0), V.max(0)
    corners = [[float(x), float(y), float(z)] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]
    volume = math.pi * R * R * H * (SEG / (2 * math.pi)) * math.sin(2 * math.pi / SEG)  # the polygonal cylinder
    n_platform = platform_count(V)
    ext = [float(v) for v in hi - lo]
    return {
        "uuid": uid,
        "geometry": {
            "faces": int(len(F)),
            "vertices": int(len(V)),
            "aligned_bbox": {"vertices": corners, "extents": ext},
            "radius": float(np.linalg.norm(V, axis=1).max()),
        },
        "visual": {
            "visible": True,
            "visual_mdl_path": "$Robodojo_ASSETS/Material/Fluid/Water_Clear.mdl",
            "scale": [1, 1, 1],
        },
        "physics": {
            "type": "fluid",
            "mass": round(DENSITY * volume, 4),
            "size": ext,  # shown by the platform; the fluid loader ignores them
            "particle_system": {
                "particle_contact_offset": round(2.5 / 1.5 * FRO, 7),
                "contact_offset": round(2.5 / 1.5 * FRO, 7),
                "rest_offset": round(2.0 / 1.5 * FRO, 7),
                "fluid_rest_offset": round(FRO, 7),
                "solid_rest_offset": round(FRO, 7),
                "max_velocity": 2.0,
                "smoothing": True,
                "anisotropy": True,
                "isosurface": True,
            },
            "particle_material": {
                "adhesion": None,
                "adhesion_offset_scale": None,
                "cohesion": 0.2,
                "particle_adhesion_scale": None,
                "particle_friction_scale": None,
                "drag": None,
                "lift": None,
                "friction": 0.1,
                "damping": 0.99,
                "gravity_scale": 1.0,
                "viscosity": 0.003,
                "vorticity_confinement": 1.0,
                "surface_tension": 0.5,
                "density": None,
                "cfl_coefficient": None,
            },
            "particle_mass": DENSITY * volume / n_platform,
            "interaction_with_object": True,
            "water": {
                "volume_ml": round(volume * 1e6, 1),
                "density": DENSITY,
                "spacing": SPACING,
                "packing": "hex",
                "physics_dt": 0.0005,
                "isosurface": {
                    "grid_spacing": round(1.5 * FRO, 7),
                    "surface_distance": round(2.5 * FRO, 7),
                    "smoothing_radius": round(1.5 * FRO, 7),
                    "filtering_passes": "GSRS",
                    "mesh_smoothing_passes": 1,
                    "normal_smoothing_passes": 2,
                },
                "anisotropy": {"scale": 5.0, "min": 1.0, "max": 2.0},
                "smoothing": {"strength": 0.3},
                "notes": "physics_dt: at 1.0 mm particles and up to 2 m/s, a particle must not move more than its "
                "contact offset per step. Render the stream and the water at rest with env.water.stream.",
            },
        },
    }


def description(uid):
    """caption / description like the rigid assets; the instruction names come from scripts/objects/object_names.json
    (python scripts/objects/object_names.py apply <root> after generating)."""
    caption = {
        "color": ["clear", "colourless", "transparent"], "material": ["water", "tap water", "liquid water"],
        "size": ["200 ml", "about a glassful", "200 g"], "name": ["water", "clear water", "drinking water"],
        "shape": ["no fixed shape", "takes the shape of its container", "pours as a smooth stream"],
        "function": ["pouring into a cup", "filling a glass", "drinking"],
    }  # fmt: skip
    desc = [
        "200 ml of clear water that pours as a smooth continuous stream",
        "colourless transparent water that takes the shape of its container",
        "a glassful of tap water ready to be poured into a cup",
        "clear liquid water that splashes and settles in the receiving cup",
        "water simulated as fine particles, drawn with a smooth refracting surface",
    ]
    return {"uuid": uid, "caption": caption, "description": desc}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument(
        "--renders", nargs="*", default=[], help="pictures copied into the object directory as 00_*.png, ..."
    )
    a = p.parse_args()
    V, F = cylinder()
    d = a.root / "Assets/Object/Real2Sim/Fluid/water/00000"
    d.mkdir(parents=True, exist_ok=True)
    uid = str(uuid.uuid5(uuid.NAMESPACE_URL, "robodojo/fluid/water/0"))
    write_usdz(d / "object.usdz", V, F)
    (d / "metadata.json").write_text(json.dumps(metadata(uid, V, F), indent=4) + "\n")
    (d / "description.json").write_text(json.dumps(description(uid), indent=4, ensure_ascii=False) + "\n")
    for k, src in enumerate(a.renders):
        shutil.copy(src, d / f"{k:02d}_{Path(src).stem}.png")
    mdl = a.root / "Assets/Material/Fluid/Water_Clear.mdl"
    mdl.parent.mkdir(parents=True, exist_ok=True)
    mdl.write_text(MDL)
    print(
        json.dumps(
            {"object": str(d), "material": str(mdl), "particle_mass": metadata(uid, V, F)["physics"]["particle_mass"]}
        )
    )
    if APP:
        APP.close()


if __name__ == "__main__":
    main()
