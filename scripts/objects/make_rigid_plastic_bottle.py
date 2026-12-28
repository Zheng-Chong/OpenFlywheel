#!/usr/bin/env python3
"""Capless clear rigid PET mineral water bottle (`Rigid/plastic_bottle/00000`).

Matches the exact outer profile of `Dynamic/plastic_bottle/00000` (derived from `Clutter/plastic_bottle/00000`,
农夫山泉 550 ml registration by 徐鹤鸣 2026-10-23, with cap and label removed):
- 227 mm tall, 64.7 mm outer body diameter, 29.8 mm threaded neck finish outer diameter, 18 g empty mass.
- Crystal-clear transparent PET shell (OmniGlass, depth=50 mm so RTX does not darken thin walls), no cap, no label.
- Hollow PhysX convex-hull colliders (<= 64 vertices per hull, 2.8 mm wall staves + 4.0 mm bottom slab, open 20.4 mm
  mouth bore) engineered to hold and pour PBD liquid water (`Fluid/water/00000`) cleanly without leaking.

Usage:
    python scripts/objects/make_rigid_plastic_bottle.py [RIGID_DIR]   # default Assets/Object/Real2Sim/Rigid
    python scripts/objects/object_names.py apply <TYPE_PARENT_DIR>
    PYTHONPATH=. python scripts/objects/check_object.py <RIGID_DIR>/plastic_bottle/00000 --image-dir real2sim/objects

Frame: Z up, metres, origin at bbox centre.
USD:   /root (RigidBodyAPI) -> visual/model (clear capless PET shell)
                            -> collision/hull_NN (bottom slab + hollow wall staves up to open mouth)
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
from scipy.spatial import ConvexHull

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_pitcher as mp  # noqa: E402
from make_pitcher import Sdf, Usd, UsdGeom, UsdPhysics, UsdShade  # noqa: E402
import make_plastic_bottle as mpb  # noqa: E402
import make_plastic_cups as pc  # noqa: E402
import plastic_bottle_shape as pbs  # noqa: E402

RIGID_DIR = Path(__file__).resolve().parents[2] / "Assets/Object/Real2Sim/Rigid"
CATEGORY = "plastic_bottle"
INDEX = 0

# Override NONGFU with pbs collider bore/thickness so water never leaks while keeping identical outer shape.
CAPLESS_CLEAR_BOTTLE = dict(
    mpb.NONGFU,
    H=pbs.H,
    R=pbs.R,
    R_BORE=pbs.R_BORE,
    TINT=(0.985, 0.992, 1.0),
    FROST=0.0,
    MASS=pbs.MASS_KG,
)


def build_capless_bottle(g: dict) -> dict:
    """Build outer/inner visual shell (no label, no cap) and hollow PBD-safe convex collision hulls."""
    orig_t_coll = mpb.T_COLL
    try:
        mpb.T_COLL = pbs.T_COLL
        b = mpb.Bottle(g)
        outer, inner = b.profiles()
        model = b.loft(outer + inner)
        assert mp.signed_volume(*model) > 0, "model has inward-facing winding"
        hulls = b.hulls()

        # Verify no convex hull intrudes into the open inner cavity and every hull fits PhysX GPU 64-vertex limit.
        probe = np.array(
            [
                (*(f * p), z)
                for z in np.linspace(g["FIL"] + 0.001, g["H"] - 0.001, 60)
                for f in np.linspace(0.0, 0.94, 6)
                for p in b.cavity(z)[:: mpb.N_THETA // 48]
            ]
        )
        for i, h in enumerate(hulls):
            assert len(h) <= 64, f"collision hull {i} has {len(h)} points (> 64)"
            eq = ConvexHull(h).equations
            assert not np.any(np.all(probe @ eq[:, :3].T + eq[:, 3] < -1e-6, axis=1)), f"hull {i} intrudes cavity"
        bottom = hulls[0][:, 2]
        assert np.all((bottom == 0.0) | (bottom >= 0.0015)), "bottom slab violates PhysX plane tolerance"
        return dict(
            model=model,
            hulls=hulls,
            ml=b.brim_ml(),
            contact_r=g["R"] - g["FIL"],
            bottle=b,
        )
    finally:
        mpb.T_COLL = orig_t_coll


def clear_pet_material(st, tint):
    """Crystal-clear PET OmniGlass with depth=0.05 m so thin walls do not darken in RTX."""
    mat = mp.add_material(
        st,
        "/root/_materials/ClearPET",
        "OmniGlass",
        {
            "glass_color": tint,
            "glass_ior": 1.49,
            "frosting_roughness": 0.0,
            "thin_walled": False,
        },
        tint,
        0.18,
        0.04,
    )
    sh = UsdShade.Shader.Get(st, "/root/_materials/ClearPET/Shader")
    sh.CreateInput("depth", Sdf.ValueTypeNames.Float).Set(0.05)
    return mat


def write_usdz(path: Path, model, hulls, tint) -> None:
    tmp = Path(tempfile.mkdtemp())
    usdc = tmp / "object.usdc"
    st = Usd.Stage.CreateNew(str(usdc))
    UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(st, 1.0)
    root = mp.add_xform(st, "/root")
    st.SetDefaultPrim(root.GetPrim())
    UsdPhysics.RigidBodyAPI.Apply(root.GetPrim())
    mp.add_xform(st, "/root/_materials")
    mp.add_xform(st, "/root/visual")

    pts, faces = model
    mesh = mp.add_mesh(st, "/root/visual/model", pts, faces, mp.vertex_normals(pts, faces))
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(clear_pet_material(st, tint))
    mpb.add_hulls(st, "/root/collision", hulls)
    st.Save()

    path.parent.mkdir(parents=True, exist_ok=True)
    zip_writer = getattr(Sdf, "ZipFileWriter", None) or Usd.ZipFileWriter
    zw = zip_writer.CreateNew(str(path))
    zw.AddFile(str(usdc), "object.usdc")
    zw.Save()


def measure_from_mesh(pts: np.ndarray) -> dict[str, float]:
    """Measure 开口直径 and 底部直径 directly from the shifted visual mesh (mm, 1 decimal)."""
    z_min = float(pts[:, 2].min())
    z_rel = pts[:, 2] - z_min
    r = np.hypot(pts[:, 0], pts[:, 1])
    # 开口直径: max outer diameter in the threaded finish zone above support ring
    mouth_mask = z_rel >= pbs.Z_RING1 + 0.001
    mouth_d_mm = float(2.0 * r[mouth_mask].max() * 1000.0)
    # 底部直径: max outer body diameter in lower body above bottom fillet
    body_mask = (z_rel >= pbs.FIL) & (z_rel <= pbs.Z_SH)
    bottom_d_mm = float(2.0 * r[body_mask].max() * 1000.0)
    return {"开口直径": round(mouth_d_mm, 1), "底部直径": round(bottom_d_mm, 1)}


def build_metadata(uid: str, model, contact_r: float, shift: np.ndarray) -> dict:
    pts, faces = model
    meta = pc.metadata(uid, {"pts": pts, "faces": faces, "contact_r": contact_r}, pbs.MASS_KG, shift)
    meta["physics"]["static_friction"] = pbs.STATIC_FRICTION
    meta["physics"]["dynamic_friction"] = pbs.DYNAMIC_FRICTION
    meta["derived_from"] = "Dynamic/plastic_bottle/00000 (rigid clear PET counterpart, identical outer profile)"
    meta["measurements_mm"] = measure_from_mesh(pts)
    meta["cavity"] = pbs.bottle_cavity_profile()
    return meta


def build_description(uid: str) -> dict:
    return {
        "uuid": uid,
        "caption": {
            "color": ["clear", "transparent", "colourless"],
            "material": ["clear PET plastic", "transparent plastic", "rigid plastic"],
            "size": ["550 ml water bottle", "about 22.7 cm tall", "fits in one hand"],
            "name": ["clear plastic water bottle", "capless water bottle", "mineral water bottle"],
            "shape": ["round cylindrical body", "tapered shoulder and narrow open mouth", "no cap or label"],
            "function": ["holding drinking water", "pouring water into a cup", "being grasped and tilted"],
        },
        "description": [
            "clear transparent capless plastic mineral water bottle without a label",
            "rigid PET water bottle matching the exact outer silhouette of Dynamic/plastic_bottle/00000",
            "hollow 22.7 cm tall bottle with an open 29.8 mm threaded neck finish for pouring water",
            "colourless transparent drinking water bottle with subtle grip grooves near the base",
            "lightweight rigid plastic bottle grasped around its cylindrical body to pour liquid",
        ],
    }


def generate(rigid_dir: Path = RIGID_DIR) -> Path:
    c = build_capless_bottle(CAPLESS_CLEAR_BOTTLE)
    pts, faces = c["model"]
    lo, hi = pts.min(0), pts.max(0)
    shift = -(lo + hi) / 2.0
    model = (pts + shift, faces)
    hulls = [h + shift for h in c["hulls"]]

    out_dir = rigid_dir / CATEGORY / f"{INDEX:05d}"
    out_dir.mkdir(parents=True, exist_ok=True)
    uid = str(uuid.uuid5(uuid.NAMESPACE_URL, f"robodojo/rigid/{CATEGORY}/{INDEX}"))
    write_usdz(out_dir / "object.usdz", model, hulls, CAPLESS_CLEAR_BOTTLE["TINT"])
    meta = build_metadata(uid, model, c["contact_r"], shift)
    (out_dir / "metadata.json").write_text(json.dumps(meta, indent=4, ensure_ascii=False) + "\n")
    (out_dir / "description.json").write_text(json.dumps(build_description(uid), indent=4, ensure_ascii=False) + "\n")
    print(
        f"[make_rigid_plastic_bottle] wrote {out_dir} | brim={c['ml']:.1f} ml | "
        f"hulls={len(hulls)} | size={meta['physics']['size']} | measurements_mm={meta['measurements_mm']}",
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
