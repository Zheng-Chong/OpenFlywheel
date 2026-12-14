"""Pourable PBD cola with a foam model as a RoboDojo `Fluid` asset, plus its three looks.

Writes, under --root (a directory holding Assets/):
- Assets/Object/Real2Sim/Fluid/cola/00000/{object.usdz, metadata.json, description.json}: a 330 ml cylinder of cola
  (56 mm across, so it fits a 500-550 ml bottle; the volume FluidObject fills with particles, /root/model) and the
  physics the platform's fluid loader reads (particle system offsets for 1.0 mm particles, max velocity 2 m/s, the PBD
  material), with particle_mass matched to the platform's own cubic sampling so the cola weighs 343 g either way;
  `physics.cola` holds the approved recipe (env.cola.recipe: the liquid recipe env.cola.liquid applies, the looks, the
  foam model with its CO2 / drainage / decay / support amounts) and the literature sources of the calibrated amounts.
  env.cola.stream draws the stream and the cola at rest, env.cola.foam adds the foam (see check_cola_pour.py).
- Assets/Material/Fluid/Cola_Stream.mdl, Cola_Bulk.mdl: OmniGlass reaching dark brown over 3 mm (the thin stream) and
  near-black over 2 mm (cola in a cup or bottle), IOR 1.34; Cola_Foam.mdl: opaque white foam (UsdPreviewSurface, rough,
  slightly self-lit).

Platform registration Fluid/cola/00000 (2026-11-12; Coca-Cola, no photos): size and mass estimated (the asset's cola
body, density 1.04 g/ml x volume), CO2 and foam amounts from the literature.

    python scripts/objects/make_cola_asset.py --root OUT [--renders a.png b.png ...]
    python scripts/objects/object_names.py apply OUT/Assets/Object/Real2Sim   # the instruction names
"""

import argparse
import json
import math
from pathlib import Path
import shutil
import sys
import tempfile
import uuid

import numpy as np
from scipy.spatial import Delaunay

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from env.cola.recipe import RECIPE, SOURCES, merge  # noqa: E402

try:
    from pxr import Sdf, Usd, UsdGeom, Vt

    APP = None
except ImportError:  # Isaac Sim pip env: pxr is importable only once Kit is running
    from isaacsim import SimulationApp

    APP = SimulationApp({"headless": True})
    from pxr import Sdf, Usd, UsdGeom, Vt

R, H, SEG = 0.028, 0.1342, 64  # 330 ml
SPACING = RECIPE["liquid"]["spacing"]
FRO = SPACING / 1.8
DENSITY = RECIPE["liquid"]["density"]

GLASS_MDL = """mdl 1.7;

import ::OmniGlass::OmniGlass;

// {what}: OmniGlass reaching colour({r}, {g}, {b}) over {depth_mm:g} mm of cola, IOR {ior}.
export material {name}(*)
 = ::OmniGlass::OmniGlass(
    glass_color: color({r}f, {g}f, {b}f),
    depth: {depth}f,
    glass_ior: {ior}f);
"""

FOAM_MDL = """mdl 1.8;

import ::UsdPreviewSurface::UsdPreviewSurface;

// Cola foam: opaque white, rough, a little self-illumination so it stays white in the cup's shade and over the dark
// cola (the shading of a UsdPreviewSurface with these inputs).
export material Cola_Foam(*)
 = ::UsdPreviewSurface::UsdPreviewSurface(
    diffuseColor: float3({r}f, {g}f, {b}f),
    roughness: {roughness}f,
    emissiveColor: float3({er}f, {eg}f, {eb}f));
"""


def materials():
    look = RECIPE["look"]
    out = {}
    for key, what in (("stream", "Cola, thin (the airborne stream)"), ("bulk", "Cola, thick (in a cup or a bottle)")):
        lk = look[key]
        r, g, b = lk["glass_color"]
        out[lk["mdl"]] = GLASS_MDL.format(what=what, name=Path(lk["mdl"]).stem, r=r, g=g, b=b, depth=lk["depth"],
                                          depth_mm=lk["depth"] * 1e3, ior=lk["ior"])  # fmt: skip
    f = look["foam"]
    er, eg, eb = (round(f["emissive"] * c, 4) for c in f["color"])
    out[f["mdl"]] = FOAM_MDL.format(r=f["color"][0], g=f["color"][1], b=f["color"][2], roughness=f["roughness"],
                                    er=er, eg=eg, eb=eb)  # fmt: skip
    return out


def cylinder():
    th = np.linspace(0, 2 * math.pi, SEG, endpoint=False)
    ring = np.stack([R * np.cos(th), R * np.sin(th)], 1)
    V = np.vstack([np.column_stack([ring, np.full(SEG, -H / 2)]), np.column_stack([ring, np.full(SEG, H / 2)]),
                   [[0, 0, -H / 2], [0, 0, H / 2]]])  # fmt: skip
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
    ext = [float(v) for v in hi - lo]
    cola = merge(RECIPE, {"liquid": {"volume_ml": round(volume * 1e6, 1)}})
    cola["look"] = {
        k: dict(v, mdl="$Robodojo_ASSETS/" + v["mdl"]) if "mdl" in v else v for k, v in cola["look"].items()
    }
    cola["sources"] = SOURCES
    cola["notes"] = (
        "physics_dt: at 1.0 mm particles and up to 2 m/s, a particle must not move more than its contact offset per "
        "step. env.cola.liquid applies `liquid`; env.cola.stream draws the stream (look.stream) and the cola at rest "
        "(look.bulk); env.cola.foam adds the foam (look.foam), updated every foam.update_every physics steps. Lengths "
        "in m, times in s; foam.isosurface in multiples of the foam's fluid rest offset (spacing / 1.8)."
    )
    return {
        "uuid": uid,
        "geometry": {"faces": int(len(F)), "vertices": int(len(V)),
                     "aligned_bbox": {"vertices": corners, "extents": ext},
                     "radius": float(np.linalg.norm(V, axis=1).max())},
        "visual": {"visible": True, "visual_mdl_path": cola["look"]["bulk"]["mdl"], "scale": [1, 1, 1]},
        "physics": {
            "type": "fluid",
            "mass": round(DENSITY * volume, 4), "size": ext,  # shown by the platform; the fluid loader ignores them
            "particle_system": {
                "particle_contact_offset": round(2.5 / 1.5 * FRO, 7), "contact_offset": round(2.5 / 1.5 * FRO, 7),
                "rest_offset": round(2.0 / 1.5 * FRO, 7), "fluid_rest_offset": round(FRO, 7),
                "solid_rest_offset": round(FRO, 7), "max_velocity": 2.0,
                "smoothing": True, "anisotropy": True, "isosurface": True,
            },
            "particle_material": {
                "adhesion": 0.0, "adhesion_offset_scale": 0.0, "cohesion": 0.2, "particle_adhesion_scale": None,
                "particle_friction_scale": None, "drag": None, "lift": None, "friction": 0.1, "damping": 0.99,
                "gravity_scale": 1.0, "viscosity": 0.003, "vorticity_confinement": 1.0, "surface_tension": 0.5,
                "density": None, "cfl_coefficient": None,
            },
            "particle_mass": DENSITY * volume / platform_count(V),
            "interaction_with_object": True,
            "cola": cola,
        },
    }  # fmt: skip


def description(uid):
    """caption / description like the rigid assets; the instruction names come from scripts/objects/object_names.json
    (python scripts/objects/object_names.py apply <root> after generating)."""
    caption = {
        "color": ["dark brown", "near-black", "brown with white foam"],
        "material": ["cola", "carbonated soft drink", "fizzy cola"],
        "size": ["330 ml", "about a canful", "343 g"],
        "name": ["cola", "dark cola", "fizzy cola"],
        "shape": ["no fixed shape", "takes the shape of its container", "pours as a smooth stream"],
        "function": ["pouring into a cup", "filling a glass", "drinking"],
    }  # fmt: skip
    desc = [
        "330 ml of cola that pours as a smooth dark brown stream",
        "near-black fizzy cola that foams up white as it lands in the cup",
        "a canful of carbonated cola ready to be poured into a glass",
        "dark cola whose white head rises, drains and collapses within seconds",
        "cola simulated as fine particles with a foam of coarser particles on top",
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
    d = a.root / "Assets/Object/Real2Sim/Fluid/cola/00000"
    d.mkdir(parents=True, exist_ok=True)
    uid = str(uuid.uuid5(uuid.NAMESPACE_URL, "robodojo/fluid/cola/0"))
    write_usdz(d / "object.usdz", V, F)
    meta = metadata(uid, V, F)
    (d / "metadata.json").write_text(json.dumps(meta, indent=4, ensure_ascii=False) + "\n")
    (d / "description.json").write_text(json.dumps(description(uid), indent=4, ensure_ascii=False) + "\n")
    for k, src in enumerate(a.renders):
        shutil.copy(src, d / f"{k:02d}_{Path(src).stem}.png")
    mdls = []
    for rel, text in materials().items():
        f = a.root / "Assets" / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(text)
        mdls.append(str(f))
    print(
        json.dumps(
            {
                "object": str(d),
                "materials": mdls,
                "volume_ml": meta["physics"]["cola"]["liquid"]["volume_ml"],
                "mass_kg": meta["physics"]["mass"],
                "particle_mass": meta["physics"]["particle_mass"],
            }
        )
    )
    if APP:
        APP.close()


if __name__ == "__main__":
    main()
