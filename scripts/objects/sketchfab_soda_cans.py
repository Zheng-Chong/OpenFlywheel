#!/usr/bin/env python3
"""Import the 6 sealed 355 ml sleek soda cans from Sketchfab as OpenFlywheel Rigid objects.

Source model:
    "Soda Cans - Sleek 355ml | Free Download" by Mark Peters (mark-peters)
    https://sketchfab.com/3d-models/soda-cans-sleek-355ml-free-download-d0ee432e38ac47a390745824e23fd762
    UID:     d0ee432e38ac47a390745824e23fd762
    License: CC Attribution-NonCommercial 4.0 (CC-BY-NC-4.0) — non-commercial research only,
             author must be credited, must not enter commercial/RSI pools.

Asset IDs written under `<out>/soda_can/<index>/` (default `<out>` = `Assets/Object/Real2Sim/Rigid`):
    00014  Coca-Cola Original Taste   (node `Coca-Cola.001`)
    00015  Coca-Cola Zero Sugar       (node `Coca-Cola_Zero_Sugar`)
    00016  Sprite Lemon-Lime          (node `Sprite.001`)
    00017  Pepsi                      (node `Pepsi.001`)
    00018  Pepsi Zero Sugar           (node `Pepsi_Zero_Sugar`)
    00019  Dr Pepper                  (node `Dr_Pepper`)

Coordinate frame & USD structure:
    - Z up, metres, origin at bounding-box centre (native 58.0 mm diameter x 155.6 mm height, 1:1 355 ml sleek can).
    - Printed brand logo faces -Y (matching `make_soda_can.py` so G1-D cameras face the label).
    - `/root` (defaultPrim, RigidBodyAPI, MassAPI 0.375 kg sealed 355 ml estimate)
    - `/root/visual/model` (first Mesh under `/root`, textured with UsdPreviewSurface + sRGB BaseColor + raw MetalRough)
    - `/root/_materials/CanPBR`
    - `/root/collision/hull_00` (purpose=guide, CollisionAPI + convexHull, 64-vertex 4-ring flat-bottom hull)
    - Packed self-contained into `object.usdz` (`object.usdc` + `textures/{base_color,metallic_roughness}.png`).

Usage:
    python3 scripts/objects/sketchfab_soda_cans.py fetch --out /tmp/soda_cans_sleek_355ml.glb
    ofw-sim python scripts/objects/sketchfab_soda_cans.py convert --glb /tmp/soda_cans_sleek_355ml.glb --out ovl/Rigid
    python3 scripts/objects/object_names.py apply ovl
    ofw-sim python scripts/objects/check_object.py ovl/Rigid/soda_can/0001{4..9} --white-background --image-dir check
    python3 scripts/objects/sketchfab_soda_cans.py ready --out ovl/Rigid --check-dir check
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import struct
import sys
import tempfile
import urllib.request
import uuid

import numpy as np

SCRIPT = "scripts/objects/sketchfab_soda_cans.py"
VERSION = 1

SKETCHFAB_UID = "d0ee432e38ac47a390745824e23fd762"
SKETCHFAB_TITLE = "Soda Cans - Sleek 355ml | Free Download"
SKETCHFAB_AUTHOR = "mark-peters"
SKETCHFAB_AUTHOR_DISPLAY = "Mark Peters"
SKETCHFAB_URL = f"https://sketchfab.com/3d-models/soda-cans-sleek-355ml-free-download-{SKETCHFAB_UID}"
LICENSE_SPDX = "CC-BY-NC-4.0"
LICENSE_URL = "https://creativecommons.org/licenses/by-nc/4.0/"

CATEGORY = "soda_can"
DEFAULT_RIGID_DIR = Path(__file__).resolve().parents[2] / "Assets/Object/Real2Sim/Rigid"
TOKEN_FILE = Path("~/.config/bzf/sketchfab_token").expanduser()

# Sealed full 355 ml sleek aluminum can: ~355 g liquid + ~15 g aluminum + ~5 g CO2 = 0.375 kg (<= 0.5 kg cap).
SEALED_CAN_MASS_KG = 0.375

# glTF Y-up -> USD Z-up rotation matrix (det = +1, preserves triangle outward winding).
Y_UP_TO_Z_UP = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]], dtype=float)

# Explicit 4-ring x 16-gon = 64-vertex convex hull (<= 64 PhysX GPU vertex limit).
# Bottom ring sits strictly on z_min with 8 mm (> 1.5 mm) vertical step to body ring so PhysX keeps bottom dead flat.
HULL_SIDES = 16
HULL_FOOT_RADIUS_M = 0.0245
HULL_BODY_RADIUS_M = 0.0290
HULL_TOP_RADIUS_M = 0.0265
HULL_BOTTOM_TAPER_M = 0.0080
HULL_TOP_TAPER_M = 0.0110

COMPONENTS = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
WIDTH = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


@dataclass(frozen=True)
class CanSpec:
    index: int
    slug: str
    node_name: str
    material_name: str
    brand_en: str
    brand_zh: str
    colors: tuple[str, str, str]
    names_en: tuple[str, str, str]
    names_zh: tuple[str, str, str]
    look: str


CAN_SPECS: tuple[CanSpec, ...] = (
    CanSpec(
        index=14,
        slug="coca_cola_original",
        node_name="Coca-Cola.001",
        material_name="Coca-Cola_Baked",
        brand_en="Coca-Cola Original Taste",
        brand_zh="经典原味可口可乐",
        colors=("glossy red", "white Coca-Cola script logo", "brushed silver aluminum rim"),
        names_en=("cola can", "Coca-Cola can", "sealed slim red Coca-Cola Original Taste sleek can"),
        names_zh=("可乐罐", "可口可乐罐", "未开封的细长红色经典原味可口可乐易拉罐"),
        look="sealed 355 ml slim red Coca-Cola Original Taste sleek aluminum can with white script branding",
    ),
    CanSpec(
        index=15,
        slug="coca_cola_zero_sugar",
        node_name="Coca-Cola_Zero_Sugar",
        material_name="Coca-Cola_Zero_Sugar_Baked",
        brand_en="Coca-Cola Zero Sugar",
        brand_zh="零度无糖可口可乐",
        colors=("glossy red", "black Coca-Cola Zero Sugar script", "brushed silver aluminum rim"),
        names_en=("cola can", "Coke Zero can", "sealed slim red Coca-Cola Zero Sugar sleek can with black lettering"),
        names_zh=("无糖可乐罐", "零度可口可乐罐", "未开封的细长红底黑字零度无糖可口可乐易拉罐"),
        look="sealed 355 ml slim red Coca-Cola Zero Sugar sleek aluminum can with black script lettering",
    ),
    CanSpec(
        index=16,
        slug="sprite_lemon_lime",
        node_name="Sprite.001",
        material_name="Sprite_Baked",
        brand_en="Sprite Lemon-Lime",
        brand_zh="雪碧柠檬味汽水",
        colors=("glossy emerald green", "white vertical Sprite logo", "yellow lemon-lime accents"),
        names_en=("Sprite can", "green Sprite can", "sealed slim green Sprite lemon-lime sleek can"),
        names_zh=("雪碧罐", "绿色雪碧罐", "未开封的细长绿色柠檬味雪碧易拉罐"),
        look="sealed 355 ml slim emerald green Sprite lemon-lime sleek aluminum can with vertical white logo",
    ),
    CanSpec(
        index=17,
        slug="pepsi_original",
        node_name="Pepsi.001",
        material_name="Pepsi_Baked",
        brand_en="Pepsi",
        brand_zh="百事可乐",
        colors=("metallic royal blue", "red white and blue Pepsi globe", "brushed silver aluminum rim"),
        names_en=("Pepsi can", "blue Pepsi can", "sealed slim blue Pepsi sleek can"),
        names_zh=("百事罐", "百事可乐罐", "未开封的细长蓝色经典百事可乐易拉罐"),
        look="sealed 355 ml slim metallic blue Pepsi sleek aluminum can with the classic globe logo",
    ),
    CanSpec(
        index=18,
        slug="pepsi_zero_sugar",
        node_name="Pepsi_Zero_Sugar",
        material_name="Pepsi_Zero_Sugar_Baked",
        brand_en="Pepsi Zero Sugar",
        brand_zh="无糖百事可乐",
        colors=("matte black", "red white and blue Pepsi globe", "white Zero Sugar lettering"),
        names_en=("Pepsi can", "Pepsi Zero can", "sealed slim matte black Pepsi Zero Sugar sleek can"),
        names_zh=("无糖百事罐", "黑色无糖百事罐", "未开封的细长哑光黑色无糖百事可乐易拉罐"),
        look="sealed 355 ml slim matte black Pepsi Zero Sugar sleek aluminum can with the globe logo",
    ),
    CanSpec(
        index=19,
        slug="dr_pepper",
        node_name="Dr_Pepper",
        material_name="Dr_Pepper_Baked",
        brand_en="Dr Pepper",
        brand_zh="胡椒博士汽水",
        colors=("metallic burgundy", "white Dr Pepper script logo", "brushed silver aluminum rim"),
        names_en=("Dr Pepper can", "burgundy Dr Pepper can", "sealed slim burgundy Dr Pepper sleek can"),
        names_zh=("胡椒博士罐", "酒红胡椒博士罐", "未开封的细长酒红色胡椒博士汽水易拉罐"),
        look="sealed 355 ml slim metallic burgundy Dr Pepper sleek aluminum can with white vintage lettering",
    ),
)


def _quat_matrix(q: list[float]) -> np.ndarray:
    x, y, z, w = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=float,
    )


def _node_matrix(node: dict) -> np.ndarray:
    if "matrix" in node:
        return np.array(node["matrix"], dtype=float).reshape(4, 4).T
    m = np.eye(4, dtype=float)
    m[:3, :3] = _quat_matrix(node.get("rotation", [0, 0, 0, 1])) * np.array(node.get("scale", [1, 1, 1]), dtype=float)
    m[:3, 3] = node.get("translation", [0, 0, 0])
    return m


def signed_volume(pts: np.ndarray, faces: np.ndarray) -> float:
    """Signed volume of a triangulated mesh (> 0 for outward-facing winding)."""
    v0 = pts[faces[:, 0]]
    v1 = pts[faces[:, 1]]
    v2 = pts[faces[:, 2]]
    return float(np.einsum("ij,ij->i", v0, np.cross(v1, v2)).sum() / 6.0)


def build_can_collider(lo: np.ndarray, hi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Build a closed 64-vertex 4-ring convex hull approximating the sleek can with a dead-flat bottom."""
    z_min, z_max = float(lo[2]), float(hi[2])
    rx = float(hi[0] - lo[0]) / 2.0
    ry = float(hi[1] - lo[1]) / 2.0
    body_r = min(HULL_BODY_RADIUS_M, (rx + ry) / 2.0)
    foot_r = min(HULL_FOOT_RADIUS_M, body_r * 0.85)
    top_r = min(HULL_TOP_RADIUS_M, body_r * 0.92)

    rings = [
        (z_min, foot_r),
        (z_min + HULL_BOTTOM_TAPER_M, body_r),
        (z_max - HULL_TOP_TAPER_M, body_r),
        (z_max, top_r),
    ]
    n = HULL_SIDES
    angles = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)
    cos_a, sin_a = np.cos(angles), np.sin(angles)

    pts_list = []
    for z, r in rings:
        for ca, sa in zip(cos_a, sin_a, strict=True):
            pts_list.append((r * ca, r * sa, z))
    pts = np.asarray(pts_list, dtype=np.float64)

    faces: list[tuple[int, int, int]] = []
    # Side quads split into outward CCW triangles.
    for ring_i in range(len(rings) - 1):
        b0 = ring_i * n
        b1 = (ring_i + 1) * n
        for k in range(n):
            kn = (k + 1) % n
            faces.append((b0 + k, b0 + kn, b1 + kn))
            faces.append((b0 + k, b1 + kn, b1 + k))
    # Bottom fan (outward normal = -Z).
    for k in range(1, n - 1):
        faces.append((0, k + 1, k))
    # Top fan (outward normal = +Z).
    top_base = (len(rings) - 1) * n
    for k in range(1, n - 1):
        faces.append((top_base, top_base + k, top_base + k + 1))

    tri = np.asarray(faces, dtype=np.int64)
    assert len(pts) <= 64, f"collider exceeds PhysX 64-vertex hull limit: {len(pts)}"
    assert signed_volume(pts, tri) > 0.0, "collider has inward-facing winding"
    return pts, tri


class GlbReader:
    """Minimal self-contained GLB parser (stdlib + numpy only)."""

    def __init__(self, path: Path):
        data = Path(path).read_bytes()
        if data[:4] != b"glTF":
            raise ValueError(f"{path} is not a valid GLB file")
        off, self.bin = 12, b""
        self.doc: dict = {}
        while off < len(data):
            ln, typ = struct.unpack("<II", data[off : off + 8])
            chunk = data[off + 8 : off + 8 + ln]
            off += 8 + ln
            if typ == 0x4E4F534A:
                self.doc = json.loads(chunk)
            elif typ == 0x004E4942:
                self.bin = chunk

    def accessor(self, idx: int) -> np.ndarray:
        a = self.doc["accessors"][idx]
        v = self.doc["bufferViews"][a["bufferView"]]
        dt, w = COMPONENTS[a["componentType"]], WIDTH[a["type"]]
        size = np.dtype(dt).itemsize * w
        stride = v.get("byteStride", 0) or size
        start = v.get("byteOffset", 0) + a.get("byteOffset", 0)
        buf = np.frombuffer(self.bin, np.uint8, count=stride * (a["count"] - 1) + size, offset=start)
        rows = np.lib.stride_tricks.as_strided(buf, shape=(a["count"], size), strides=(stride, 1))
        out = np.ascontiguousarray(rows).view(dt).reshape(a["count"], w)
        if a.get("normalized"):
            out = out.astype(np.float32) / np.iinfo(dt).max
        return out

    def image_bytes(self, tex_index: int) -> bytes:
        img = self.doc["images"][self.doc["textures"][tex_index]["source"]]
        v = self.doc["bufferViews"][img["bufferView"]]
        start = v.get("byteOffset", 0)
        return self.bin[start : start + v["byteLength"]]

    def extract_cans(self) -> dict[str, dict]:
        """Return mapping `parent_node_name -> mesh + material + texture bytes` in Z-up bbox-centred coordinates."""
        doc = self.doc
        found: dict[str, dict] = {}

        def walk(ni: int, parent: np.ndarray, ancestors: list[str]) -> None:
            n = doc["nodes"][ni]
            m = parent @ _node_matrix(n)
            name = n.get("name", "")
            path = [*ancestors, name]
            if "mesh" in n:
                mesh = doc["meshes"][n["mesh"]]
                if len(mesh["primitives"]) != 1:
                    raise ValueError(f"Expected 1 primitive for {name}, got {len(mesh['primitives'])}")
                prim = mesh["primitives"][0]
                at = prim["attributes"]
                pts = (self.accessor(at["POSITION"]).astype(np.float64) @ m[:3, :3].T + m[:3, 3]) @ Y_UP_TO_Z_UP.T
                shift = -(pts.min(0) + pts.max(0)) / 2.0
                pts = pts + shift
                nrm = None
                if "NORMAL" in at:
                    nrm = self.accessor(at["NORMAL"]).astype(np.float64) @ np.linalg.inv(m[:3, :3])
                    nrm = nrm @ Y_UP_TO_Z_UP.T
                    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-12
                uv = self.accessor(at["TEXCOORD_0"]).astype(np.float64) if "TEXCOORD_0" in at else None
                if "indices" in prim:
                    faces = self.accessor(prim["indices"]).reshape(-1, 3).astype(np.int64)
                else:
                    faces = np.arange(len(pts), dtype=np.int64).reshape(-1, 3)
                if np.linalg.det(m[:3, :3]) < 0:
                    faces = faces[:, ::-1]

                mat_idx = prim["material"]
                mat = doc["materials"][mat_idx]
                pbr = mat.get("pbrMetallicRoughness", {})
                base_png = self.image_bytes(pbr["baseColorTexture"]["index"])
                mr_png = self.image_bytes(pbr["metallicRoughnessTexture"]["index"])

                key = ancestors[-1] if ancestors else name
                found[key] = {
                    "node_name": key,
                    "mesh_name": name,
                    "material_name": mat.get("name", ""),
                    "pts": pts,
                    "normals": nrm,
                    "uv": uv,
                    "faces": faces,
                    "base_png": base_png,
                    "mr_png": mr_png,
                    "roughness_factor": float(pbr.get("roughnessFactor", 1.0)),
                    "metallic_factor": float(pbr.get("metallicFactor", 1.0)),
                }
            for child in n.get("children", []):
                walk(child, m, path)

        for root_ni in doc["scenes"][doc.get("scene", 0)]["nodes"]:
            walk(root_ni, np.eye(4, dtype=float), [])
        return found


def r4(xs) -> list[float]:
    return [round(float(x), 4) for x in xs]


def build_metadata(spec: CanSpec, uid: str, pts: np.ndarray, faces: np.ndarray) -> dict:
    """Build OpenFlywheel rigid object metadata.json matching make_plastic_cups / make_soda_can."""
    lo, hi = pts.min(0), pts.max(0)
    extents = hi - lo
    center = (lo + hi) / 2.0
    corners = [[float(x), float(y), float(z)] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]
    corners_r = [r4(c) for c in corners]
    radius = float(np.linalg.norm(pts - center, axis=1).max())
    proj_r = float(np.hypot(pts[:, 0], pts[:, 1]).max())
    return {
        "uuid": uid,
        "physics": {
            "mass": SEALED_CAN_MASS_KG,
            "size": r4(extents),
        },
        "geometry": {
            "faces": int(len(faces)),
            "vertices": int(len(pts)),
            "aligned_bbox": {"vertices": corners_r, "extents": r4(extents)},
            "oriented_bbox": {"vertices": corners_r, "extents": r4(extents)},
            "radius": round(radius, 4),
            "bbox": r4(extents),
            "center": r4(center),
        },
        "active": {
            "place": {
                "up": {
                    "orientation": [1.0, 0.0, 0.0, 0.0],
                    "projection_circle": {
                        "center": [*r4([0.0, 0.0, lo[2]]), 1.0, 0.0, 0.0, 0.0],
                        "radius": round(proj_r, 4),
                    },
                    "contact_circle": {
                        "center": [*r4([0.0, 0.0, lo[2]]), 1.0, 0.0, 0.0, 0.0],
                        "radius": round(HULL_FOOT_RADIUS_M, 4),
                    },
                }
            },
            "functional": {},
        },
        "passive": {"functional": {}, "support": {}},
        "provenance": {
            "source": "sketchfab",
            "uid": SKETCHFAB_UID,
            "title": SKETCHFAB_TITLE,
            "author": SKETCHFAB_AUTHOR,
            "author_display": SKETCHFAB_AUTHOR_DISPLAY,
            "url": SKETCHFAB_URL,
            "license": LICENSE_SPDX,
            "license_url": LICENSE_URL,
            "commercial": False,
            "source_node": spec.node_name,
            "source_material": spec.material_name,
            "script": SCRIPT,
            "version": VERSION,
        },
        "runtime_ready": False,
    }


def build_description(spec: CanSpec, uid: str, extents: np.ndarray) -> dict:
    """Build description.json including bilingual 4-level instruction names."""
    h_cm = float(extents[2]) * 100.0
    d_mm = float((extents[0] + extents[1]) / 2.0) * 1000.0
    return {
        "uuid": uid,
        "caption": {
            "color": list(spec.colors),
            "material": ["aluminum", "painted aluminum", "metal"],
            "size": ["355 ml sleek can", f"about {h_cm:.1f} cm tall", f"about {d_mm:.0f} mm diameter"],
            "name": [f"{spec.brand_en} can", spec.names_en[0], "sleek soda can"],
            "shape": ["tall slim cylinder", "sealed ring-pull top", "tapered neck and base"],
            "function": ["holding a carbonated soft drink", "being picked up and placed", "serving a cold beverage"],
        },
        "description": [
            spec.look,
            f"unopened {spec.brand_en} 355 ml sleek aluminum beverage can with a flush pull-tab lid",
            f"slim painted aluminum soda can about {h_cm:.1f} cm tall and {d_mm:.0f} mm wide",
            "tall slender cylindrical drink can with tapered top seam and domed recessed base",
            f"full sealed {spec.brand_en} drink can suitable for tabletop grasping and placement",
        ],
        "names": {
            "category": {"en": "can", "zh": "罐子"},
            "en": list(spec.names_en),
            "zh": list(spec.names_zh),
        },
    }


_SIM_APP = None


def _ensure_pxr():
    """Import pxr directly (usd-core) or initialize headless Isaac Sim once."""
    global _SIM_APP
    try:
        from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt
    except ImportError:
        if _SIM_APP is None:
            from isaacsim import SimulationApp

            _SIM_APP = SimulationApp({"headless": True})
        from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt
    return Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt


def write_usdz(out_usdz: Path, can_data: dict, coll_pts: np.ndarray, coll_faces: np.ndarray) -> None:
    """Author a self-contained Z-up object.usdz with UsdPreviewSurface PBR textures and convex hull collider."""
    Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt = _ensure_pxr()

    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        usdc_path = td_path / "object.usdc"
        tex_dir = td_path / "textures"
        tex_dir.mkdir(parents=True, exist_ok=True)
        base_file = tex_dir / "base_color.png"
        mr_file = tex_dir / "metallic_roughness.png"
        base_file.write_bytes(can_data["base_png"])
        mr_file.write_bytes(can_data["mr_png"])

        stage = Usd.Stage.CreateNew(str(usdc_path))
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)

        root = UsdGeom.Xform.Define(stage, "/root")
        stage.SetDefaultPrim(root.GetPrim())
        UsdPhysics.RigidBodyAPI.Apply(root.GetPrim())
        mass_api = UsdPhysics.MassAPI.Apply(root.GetPrim())
        mass_api.CreateMassAttr(SEALED_CAN_MASS_KG)

        # Visual subtree: /root/visual/model MUST be first Mesh under /root.
        UsdGeom.Xform.Define(stage, "/root/visual")
        pts = can_data["pts"]
        faces = can_data["faces"]
        mesh = UsdGeom.Mesh.Define(stage, "/root/visual/model")
        mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(pts.astype(np.float32)))
        mesh.CreateFaceVertexCountsAttr(Vt.IntArray([3] * len(faces)))
        mesh.CreateFaceVertexIndicesAttr(Vt.IntArray(faces.reshape(-1).tolist()))
        mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
        mesh.CreateExtentAttr(Vt.Vec3fArray([Gf.Vec3f(*map(float, pts.min(0))), Gf.Vec3f(*map(float, pts.max(0)))]))
        if can_data["normals"] is not None:
            mesh.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(can_data["normals"].astype(np.float32)))
            mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
        if can_data["uv"] is not None:
            uv = can_data["uv"]
            st = np.c_[uv[:, 0], 1.0 - uv[:, 1]].astype(np.float32)  # flip V: glTF top-down -> USD bottom-up
            UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
                "st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex
            ).Set(Vt.Vec2fArray.FromNumpy(st))

        # PBR Material: UsdPreviewSurface with sRGB BaseColor + raw MetalRough (G=roughness, B=metallic).
        UsdGeom.Scope.Define(stage, "/root/_materials")
        mat_path = "/root/_materials/CanPBR"
        mat = UsdShade.Material.Define(stage, mat_path)
        sh = UsdShade.Shader.Define(stage, f"{mat_path}/Shader")
        sh.CreateIdAttr("UsdPreviewSurface")
        st_reader = UsdShade.Shader.Define(stage, f"{mat_path}/stReader")
        st_reader.CreateIdAttr("UsdPrimvarReader_float2")
        st_reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
        st_reader.CreateOutput("result", Sdf.ValueTypeNames.Float2)

        base_tx = UsdShade.Shader.Define(stage, f"{mat_path}/BaseColor")
        base_tx.CreateIdAttr("UsdUVTexture")
        base_tx.CreateInput("file", Sdf.ValueTypeNames.Asset).Set("textures/base_color.png")
        base_tx.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
        base_tx.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
        base_tx.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
        base_tx.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(st_reader.ConnectableAPI(), "result")
        base_tx.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
        sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(base_tx.ConnectableAPI(), "rgb")

        mr_tx = UsdShade.Shader.Define(stage, f"{mat_path}/MetalRough")
        mr_tx.CreateIdAttr("UsdUVTexture")
        mr_tx.CreateInput("file", Sdf.ValueTypeNames.Asset).Set("textures/metallic_roughness.png")
        mr_tx.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("raw")
        mr_tx.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
        mr_tx.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
        mr_tx.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(
            Gf.Vec4f(1.0, float(can_data["roughness_factor"]), float(can_data["metallic_factor"]), 1.0)
        )
        mr_tx.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(st_reader.ConnectableAPI(), "result")
        mr_tx.CreateOutput("g", Sdf.ValueTypeNames.Float)
        mr_tx.CreateOutput("b", Sdf.ValueTypeNames.Float)
        sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).ConnectToSource(mr_tx.ConnectableAPI(), "g")
        sh.CreateInput("metallic", Sdf.ValueTypeNames.Float).ConnectToSource(mr_tx.ConnectableAPI(), "b")

        mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)

        # Collision subtree: explicit 64-vertex convex hull with purpose=guide.
        UsdGeom.Xform.Define(stage, "/root/collision")
        cmesh = UsdGeom.Mesh.Define(stage, "/root/collision/hull_00")
        cmesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(coll_pts.astype(np.float32)))
        cmesh.CreateFaceVertexCountsAttr(Vt.IntArray([3] * len(coll_faces)))
        cmesh.CreateFaceVertexIndicesAttr(Vt.IntArray(coll_faces.reshape(-1).tolist()))
        cmesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
        cmesh.CreateExtentAttr(
            Vt.Vec3fArray([Gf.Vec3f(*map(float, coll_pts.min(0))), Gf.Vec3f(*map(float, coll_pts.max(0)))])
        )
        cmesh.CreatePurposeAttr(UsdGeom.Tokens.guide)
        UsdPhysics.CollisionAPI.Apply(cmesh.GetPrim())
        mcol = UsdPhysics.MeshCollisionAPI.Apply(cmesh.GetPrim())
        mcol.CreateApproximationAttr(UsdPhysics.Tokens.convexHull)

        stage.GetRootLayer().Save()

        out_usdz.parent.mkdir(parents=True, exist_ok=True)
        zip_writer = getattr(Sdf, "ZipFileWriter", None) or Usd.ZipFileWriter
        zw = zip_writer.CreateNew(str(out_usdz))
        zw.AddFile(str(usdc_path), "object.usdc")
        zw.AddFile(str(base_file), "textures/base_color.png")
        zw.AddFile(str(mr_file), "textures/metallic_roughness.png")
        zw.Save()


def cmd_fetch(args: argparse.Namespace) -> int:
    token = os.environ.get("SKETCHFAB_TOKEN", "").strip()
    if not token and TOKEN_FILE.is_file():
        token = TOKEN_FILE.read_text(encoding="utf-8").strip()
    if not token:
        raise SystemExit(f"Set SKETCHFAB_TOKEN or write your Sketchfab API token to {TOKEN_FILE}")
    req = urllib.request.Request(
        f"https://api.sketchfab.com/v3/models/{SKETCHFAB_UID}/download",
        headers={"Authorization": f"Token {token}", "User-Agent": "curl/8.0"},
    )
    resp = json.loads(urllib.request.urlopen(req, timeout=90).read())
    url = resp["glb"]["url"]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".part")
    urllib.request.urlretrieve(url, tmp)
    tmp.rename(out)
    print(f"Downloaded {out} ({out.stat().st_size / 1e6:.2f} MB)")
    return 0


def cmd_convert(args: argparse.Namespace) -> int:
    reader = GlbReader(Path(args.glb))
    cans = reader.extract_cans()
    rigid_dir = Path(args.out)
    for spec in CAN_SPECS:
        if spec.node_name not in cans:
            raise KeyError(f"Expected node {spec.node_name!r} not found in GLB; found {sorted(cans)}")
        can_data = cans[spec.node_name]
        if can_data["material_name"] != spec.material_name:
            raise ValueError(
                f"Material mismatch for {spec.node_name}: "
                f"got {can_data['material_name']!r}, want {spec.material_name!r}"
            )
        pts = can_data["pts"]
        faces = can_data["faces"]
        lo, hi = pts.min(0), pts.max(0)
        vol = signed_volume(pts, faces)
        assert vol > 0.0, f"{spec.node_name} visual mesh has inward winding (signed_volume={vol})"
        coll_pts, coll_faces = build_can_collider(lo, hi)

        out_dir = rigid_dir / CATEGORY / f"{spec.index:05d}"
        out_dir.mkdir(parents=True, exist_ok=True)
        uid = str(uuid.uuid5(uuid.NAMESPACE_URL, f"robodojo/rigid/{CATEGORY}/{spec.index}"))
        write_usdz(out_dir / "object.usdz", can_data, coll_pts, coll_faces)
        meta = build_metadata(spec, uid, pts, faces)
        desc = build_description(spec, uid, hi - lo)
        (out_dir / "metadata.json").write_text(json.dumps(meta, indent=4, ensure_ascii=False) + "\n", encoding="utf-8")
        (out_dir / "description.json").write_text(
            json.dumps(desc, indent=4, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        print(
            f"{out_dir}: {spec.brand_en} | size={meta['physics']['size']} m | "
            f"mass={SEALED_CAN_MASS_KG} kg | faces={len(faces)} | hull_verts={len(coll_pts)}",
            flush=True,
        )
    return 0


def cmd_ready(args: argparse.Namespace) -> int:
    rigid_dir = Path(args.out)
    check_dir = Path(args.check_dir)
    passed = 0
    for spec in CAN_SPECS:
        idx = f"{spec.index:05d}"
        meta_path = rigid_dir / CATEGORY / idx / "metadata.json"
        check_path = check_dir / "Rigid" / CATEGORY / idx / "preview" / "check.json"
        if not meta_path.is_file():
            raise FileNotFoundError(f"Missing {meta_path}")
        if not check_path.is_file():
            raise FileNotFoundError(f"Missing {check_path}")
        check = json.loads(check_path.read_text(encoding="utf-8"))
        settle = check.get("settle")
        if settle != "pass":
            raise RuntimeError(f"Rigid/{CATEGORY}/{idx} failed settle check: {check}")
        z_m = check.get("z_m")
        expect_z = check.get("expect_z_m")
        z_err_m = round(abs(float(z_m) - float(expect_z)), 4) if z_m is not None and expect_z is not None else None
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        meta["runtime_ready"] = True
        meta["validation"] = {
            "settle": settle,
            "tilt_deg": check.get("tilt_deg"),
            "z_m": z_m,
            "expect_z_m": expect_z,
            "z_err_m": z_err_m,
            "speed_m_s": check.get("speed_m_s"),
            "checked_at": check.get("checked_at"),
        }
        meta_path.write_text(json.dumps(meta, indent=4, ensure_ascii=False) + "\n", encoding="utf-8")
        passed += 1
        print(
            f"READY Rigid/{CATEGORY}/{idx} ({spec.brand_en}): "
            f"settle={settle}, tilt={check.get('tilt_deg')} deg, z_err={z_err_m} m, speed={check.get('speed_m_s')} m/s"
        )
    print(f"Stamped runtime_ready=True on {passed}/{len(CAN_SPECS)} cans.")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Import 6 Sketchfab 355 ml sleek soda cans as Rigid objects.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_fetch = sub.add_parser("fetch", help="Download the Sketchfab GLB using SKETCHFAB_TOKEN.")
    p_fetch.add_argument("--out", required=True, help="Destination .glb path")

    p_conv = sub.add_parser("convert", help="Split GLB into 6 self-contained object.usdz + metadata/description dirs.")
    p_conv.add_argument("--glb", required=True, help="Downloaded Sketchfab .glb file")
    p_conv.add_argument("--out", default=str(DEFAULT_RIGID_DIR), help="Target Rigid/ dir (writes soda_can/00014-00019)")

    p_ready = sub.add_parser("ready", help="Stamp check_object.py settle results into metadata.json.")
    p_ready.add_argument("--out", required=True, help="Rigid/ dir containing soda_can/00014-00019")
    p_ready.add_argument("--check-dir", required=True, help="Directory passed to check_object.py --image-dir")

    args = parser.parse_args(argv)
    if args.cmd == "fetch":
        return cmd_fetch(args)
    if args.cmd == "convert":
        return cmd_convert(args)
    if args.cmd == "ready":
        return cmd_ready(args)
    return 1


if __name__ == "__main__":
    try:
        rc = main()
    except Exception:
        if _SIM_APP is None:
            raise
        import traceback

        traceback.print_exc()
        sys.stderr.flush()
        os._exit(1)
    if _SIM_APP is not None:
        _SIM_APP.close()
    sys.exit(rc)
